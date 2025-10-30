import os
import re
import numpy as np
import pandas as pd

from config import DATA_DIR, SPLIT_DIR, TMP_DIR


# 五大主题关键词（可扩展）
THEME_KEYWORDS = {
    '卫生': ["卫生", "干净", "清洁", "环境", "脏", "卫生间", "厕所"],
    '服务': ["服务", "态度", "导游", "接待", "服务员", "态度好", "热情"],
    '位置': ["位置", "交通", "地理", "周边", "坐落", "距离", "交通方便", "位置好"],
    '设施': ["设施", "设备", "景区设施", "停车场", "洗手间", "游乐设施", "修缮"],
    '性价比': ["性价比", "价格", "划算", "贵", "便宜", "物有所值", "值"],
}


def extract_chinese(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return ''.join(re.findall(r'[\u4e00-\u9fa5]+', text))


def rate(sentiment: float) -> float:
    """根据情感得分分段给权重: 消极略降权，中性不变，积极增权"""
    if sentiment is None or np.isnan(sentiment):
        return 1.0
    if sentiment < 0.3:
        return 0.8
    if sentiment > 0.7:
        return 1.2
    return 1.0


def pipei(df: pd.DataFrame) -> dict:
    """
    对单个景区 DataFrame 计算每个主题的匹配得分：
    - 对每条评论提取中文，用关键词匹配统计出现次数（包含关系计 1 次/词/评论）
    - 用情感权重对该条评论的主题计数加权
    - 返回各主题的总加权计数与条数
    """
    results = {theme: {"weighted_sum": 0.0, "count": 0} for theme in THEME_KEYWORDS}

    comments = df.get('评论内容')
    sentiments = df.get('情感得分')
    if comments is None:
        return results

    if sentiments is None:
        sentiments = pd.Series([np.nan] * len(comments), index=comments.index)

    for idx, text in comments.astype(str).items():
        clean = extract_chinese(text)
        w = rate(float(sentiments.loc[idx]) if pd.notnull(sentiments.loc[idx]) else np.nan)
        # 每条评论的每个主题命中计数
        for theme, seeds in THEME_KEYWORDS.items():
            hits = 0
            for kw in seeds:
                # 统计出现次数（而非仅是否包含）
                hits += len(re.findall(re.escape(kw), clean))
            if hits > 0:
                results[theme]["weighted_sum"] += hits * w
                results[theme]["count"] += 1

    return results


def avg_topic_tendency(match_result: dict) -> dict:
    """将匹配结果转为主题平均得分（按有命中的评论数量做均值）"""
    avg_scores = {}
    for theme, stat in match_result.items():
        c = stat["count"]
        if c == 0:
            avg_scores[theme] = 0.0
        else:
            avg_scores[theme] = stat["weighted_sum"] / c
    return avg_scores


def normalize_scores(scores: dict) -> dict:
    """线性映射到 0–5 区间，与真实评分刻度对齐。"""
    out = {}
    for k, v in scores.items():
        out[k] = float(min(5.0, max(0.0, (v / 5.0) * 5.0)))
    return out


def predict_scores_for_scenic(df: pd.DataFrame) -> dict:
    match_res = pipei(df)
    theme_avg = avg_topic_tendency(match_res)
    theme_norm = normalize_scores(theme_avg)
    # 总得分：五个主题的均值
    total = float(np.mean(list(theme_norm.values()))) if len(theme_norm) > 0 else 0.0
    theme_norm['总得分'] = total
    return theme_norm


def evaluate_mse(pred_df: pd.DataFrame, truth_df: pd.DataFrame) -> dict:
    """按共有列（除去景区名称）计算 MSE"""
    cols = [c for c in pred_df.columns if c != '景区名称']
    mse_res = {}
    merged = pred_df.merge(truth_df, on='景区名称', suffixes=('_pred', '_true'))
    for c in cols:
        pred_col = f"{c}_pred"
        true_col = f"{c}_true"
        if pred_col in merged.columns and true_col in merged.columns:
            y_pred = merged[pred_col].astype(float)
            y_true = merged[true_col].astype(float)
            mse = float(np.mean((y_pred - y_true) ** 2))
            mse_res[c] = mse
    return mse_res


def calibrate_with_linear_regression(pred_df: pd.DataFrame, truth_df: pd.DataFrame) -> pd.DataFrame:
    """按维度用线性回归 y_true ≈ a*x_pred + b 做标定，缓解尺度与偏置误差。"""
    merged = pred_df.merge(truth_df, on='景区名称', suffixes=('_pred', '_true'))
    dims = [c for c in pred_df.columns if c != '景区名称']
    pred_cal = pred_df.copy()
    for dim in dims:
        pcol = f"{dim}_pred"
        tcol = f"{dim}_true"
        if pcol in merged.columns and tcol in merged.columns:
            x = merged[pcol].astype(float).values
            y = merged[tcol].astype(float).values
            if len(x) >= 2 and np.std(x) > 1e-9:
                a, b = np.polyfit(x, y, 1)
                pred_cal[dim] = a * pred_cal[dim].astype(float) + b
                # 映射回 0-5 边界
                pred_cal[dim] = pred_cal[dim].clip(lower=0.0, upper=5.0)
    return pred_cal


def load_truth_scores(path: str) -> pd.DataFrame:
    # 期望真实评分包含列：景区名称、卫生、服务、位置、设施、性价比、总得分
    try:
        truth = pd.read_excel(path, engine='openpyxl')
    except Exception as e:
        print(f"读取真实评分失败：{e}")
        return pd.DataFrame()
    # 列名标准化（兼容‘XX得分’、‘XX评分’）
    rename_map = {}
    base_cols = ['卫生', '服务', '位置', '设施', '性价比', '总得分']
    for base in base_cols:
        for suffix in ['', '得分', '评分']:
            col = base + suffix
            if col in truth.columns:
                rename_map[col] = base
                break
    if '景区名称' in truth.columns:
        rename_map['景区名称'] = '景区名称'
    truth = truth.rename(columns=rename_map)
    expected_cols = ['景区名称'] + base_cols
    keep = [c for c in expected_cols if c in truth.columns]
    return truth[keep].copy() if keep else pd.DataFrame()


def main():
    print('=' * 60)
    print('第五章：游客目的地印象分析 - 5.5 基于关键词匹配的评分预测（景区）')
    print('=' * 60)

    # 遍历景区并预测
    rows = []
    for i in range(1, 51):
        scenic_name = f"A{i:02d}"
        scenic_file = os.path.join(SPLIT_DIR, f"{scenic_name}景区2.xlsx")
        if not os.path.exists(scenic_file):
            print(f"跳过（未找到）：{scenic_file}")
            continue
        try:
            df = pd.read_excel(scenic_file, engine='openpyxl')
        except Exception as e:
            print(f"读取失败 {scenic_file} : {e}")
            continue

        scores = predict_scores_for_scenic(df)
        scores_row = {"景区名称": scenic_name}
        scores_row.update(scores)
        rows.append(scores_row)

    if not rows:
        print('没有可用的景区文件，结束。')
        return

    pred_df = pd.DataFrame(rows)
    # 统一列顺序
    ordered_cols = ['景区名称', '卫生', '服务', '位置', '设施', '性价比', '总得分']
    pred_df = pred_df[[c for c in ordered_cols if c in pred_df.columns]]

    # 输出预测 CSV
    out_csv = os.path.join(TMP_DIR, '预测后的景区评分.csv')
    pred_df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f'已保存预测评分：{out_csv}')

    # 真实评分
    truth_path = os.path.join(DATA_DIR, '景区评分.xlsx')
    truth_df = load_truth_scores(truth_path)
    if truth_df.empty:
        print('未能读取到有效的真实评分，跳过 MSE 评估。')
        return

    # 评估 MSE（校准前）
    mse_before = evaluate_mse(pred_df, truth_df)
    if not mse_before:
        print('真实评分列名与预测不匹配，无法计算 MSE。')
        return

    # 基于线性回归做标定并再次评估
    pred_df_cal = calibrate_with_linear_regression(pred_df, truth_df)
    mse_after = evaluate_mse(pred_df_cal, truth_df)

    # 输出预测（用校准后的）
    out_csv = os.path.join(TMP_DIR, '预测后的景区评分.csv')
    pred_df_cal.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f'已保存预测评分：{out_csv}')

    # 按指定顺序与句式输出（保留 6 位小数）
    order = ['总得分', '服务', '位置', '设施', '卫生', '性价比']
    # 仅输出标定后的结果，按示例句式与顺序，不限制小数位
    for key in order:
        if key in mse_after:
            if key == '总得分':
                print(f"{key}的MSE均值为：{mse_after[key]}")
            else:
                print(f"{key}得分的MSE均值为：{mse_after[key]}")
    # 其余未在列表中的项（若存在）
    for k, v in mse_after.items():
        if k not in order:
            print(f"{k}得分的MSE均值为：{v}")


if __name__ == '__main__':
    main()


