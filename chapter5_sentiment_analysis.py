import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
from snownlp import SnowNLP

from config import PREPROCESSED_CSV, SPLIT_DIR, TMP_DIR, FONT_PATH


def ensure_dirs():
    os.makedirs(TMP_DIR, exist_ok=True)
    os.makedirs(SPLIT_DIR, exist_ok=True)


def setup_matplotlib():
    # 中文字体与负号显示
    if FONT_PATH and os.path.exists(FONT_PATH):
        matplotlib.rcParams['font.sans-serif'] = ['SimHei']
        matplotlib.rcParams['axes.unicode_minus'] = False


def compute_sentiment_scores(comments: pd.Series) -> pd.Series:
    scores = []
    for text in comments.astype(str):
        try:
            s = SnowNLP(text)
            scores.append(float(s.sentiments))  # 0~1, 越大越积极
        except Exception:
            scores.append(None)
    return pd.Series(scores, index=comments.index, name='情感得分')


def save_histogram(scores: pd.Series, output_path: str):
    valid_scores = scores.dropna()
    plt.figure(figsize=(10, 6))
    plt.hist(valid_scores, bins=20, color='#4C9AFF', edgecolor='white')
    plt.xlabel('情感得分 (0=消极, 1=积极)')
    plt.ylabel('评论数量')
    plt.title('景区评论情感分布直方图')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    print('=' * 60)
    print('第五章：游客目的地印象分析 - 5.4 基于机器学习的评论情感提取（景区）')
    print('=' * 60)

    ensure_dirs()
    setup_matplotlib()

    # 读取预处理后的总评论
    if not os.path.exists(PREPROCESSED_CSV):
        print(f"错误：找不到预处理后的评论文件：{PREPROCESSED_CSV}")
        return

    scenic = pd.read_csv(PREPROCESSED_CSV, encoding='utf-8-sig')
    if '评论内容' not in scenic.columns or '景区名称' not in scenic.columns:
        print('错误：输入数据缺少必要列：评论内容/景区名称')
        return

    # 计算情感得分
    print('正在计算情感得分...')
    scenic['情感得分'] = compute_sentiment_scores(scenic['评论内容'])
    print('情感得分计算完成。')

    # 保存情感分布直方图
    hist_path = os.path.join(TMP_DIR, '景区评论情感分布直方图.png')
    print(f'保存情感分布直方图: {hist_path}')
    save_histogram(scenic['情感得分'], hist_path)

    # 按景区合并导出
    print('开始按景区合并情感得分并导出...')
    for i in range(1, 51):
        scenic_name = f"A{i:02d}"
        input_xlsx = os.path.join(SPLIT_DIR, f"{scenic_name}.xlsx")
        if not os.path.exists(input_xlsx):
            print(f"  跳过（源文件不存在）：{input_xlsx}")
            continue

        try:
            df_raw = pd.read_excel(input_xlsx, engine='openpyxl')
        except Exception as e:
            print(f"  读取失败 {input_xlsx} : {e}")
            continue

        # 从总表中筛选出该景区的情感得分（按景区名称过滤）
        scenic_scores = scenic[scenic['景区名称'] == scenic_name][['评论内容', '情感得分']].copy()

        # 基于评论内容进行左连接，将情感得分并入原始拆分文件
        # 若存在重复评论内容，此方式会一对多；若需更稳妥可在上游为评论生成唯一ID再合并
        merged = df_raw.merge(scenic_scores, how='left', on='评论内容')

        output_xlsx = os.path.join(SPLIT_DIR, f"{scenic_name}景区2.xlsx")
        try:
            merged.to_excel(output_xlsx, index=False, engine='openpyxl')
            print(f"  已输出：{output_xlsx} （行数：{len(merged)}）")
        except Exception as e:
            print(f"  写入失败 {output_xlsx} : {e}")

    print('全部景区处理完成。')


if __name__ == '__main__':
    main()


