import os
import re
import argparse
import jieba
import numpy as np
import pandas as pd
from typing import List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from config import SPLIT_DIR, TMP_DIR


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def extract_chinese(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return ''.join(re.findall(r'[\u4e00-\u9fa5]+', text))


def fileCut(file_name: str, writeFile: str):
    """
    从 Excel 提取 '评论内容'，中文分词，写入空格分隔的文本文件（每行一条评论）。
    若目标文件已存在则跳过（避免覆盖）。
    """
    if os.path.exists(writeFile):
        return

    try:
        df = pd.read_excel(file_name, engine='openpyxl')
    except Exception as e:
        print(f"读取失败 {file_name}: {e}")
        return

    if '评论内容' not in df.columns:
        print(f"文件缺少列 '评论内容'：{file_name}")
        return

    lines: List[str] = []
    for txt in df['评论内容'].dropna().astype(str):
        cn = extract_chinese(txt)
        if not cn:
            continue
        words = [w for w in jieba.lcut(cn) if len(w.strip()) > 0]
        if not words:
            continue
        lines.append(' '.join(words))

    if not lines:
        print(f"无有效文本：{file_name}")
        return

    with open(writeFile, 'w', encoding='utf-8') as f:
        for line in lines:
            f.write(line + "\n")


def loadDataSet(fileName: str, fileType: str = 'str') -> List:
    """
    读取切词文本，每行一条样本。
    fileType='str' 原样返回字符串；'float' 则尝试转为 float 数值列表（保留接口一致性）。
    """
    data = []
    if not os.path.exists(fileName):
        return data
    with open(fileName, 'r', encoding='utf-8') as f:
        for line in f:
            ln = line.strip()
            if not ln:
                continue
            if fileType == 'float':
                try:
                    arr = [float(x) for x in ln.split()]
                    data.append(arr)
                except Exception:
                    pass
            else:
                data.append(ln)
    return data


def transform(dataset: List[str]) -> Tuple[np.ndarray, TfidfVectorizer]:
    """TF-IDF 特征提取，返回矩阵和向量器。"""
    vectorizer = TfidfVectorizer(max_features=3000, token_pattern=r"[^\s]+")
    X = vectorizer.fit_transform(dataset)
    return X, vectorizer


def train(X, vectorizer: TfidfVectorizer, true_k: int, showLable: bool = False, choice_k: bool = False):
    """训练 KMeans，可选打印每个聚类的主题词。"""
    if true_k < 2:
        true_k = 2
    model = KMeans(n_clusters=true_k, n_init=10, random_state=42)
    model.fit(X)

    if showLable:
        terms = np.array(vectorizer.get_feature_names_out())
        order_centroids = np.argsort(model.cluster_centers_, axis=1)[:, ::-1]
        print(f"K={true_k} 聚类主题词：")
        for i in range(true_k):
            top_terms = terms[order_centroids[i, :15]]
            print(f"  聚类 {i}: {' '.join(top_terms)}")

    labels = model.labels_
    return model, labels


def k_determin(dataset: List[str], showS: bool = False) -> int:
    """通过轮廓系数选择最佳 K（2..10）。"""
    if len(dataset) < 5:
        return 2
    X, vec = transform(dataset)
    best_k, best_s = 2, -1.0
    for k in range(2, min(10, X.shape[0]) + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X)
        try:
            s = silhouette_score(X, labels)
        except Exception:
            s = -1.0
        if showS:
            print(f"  k={k}, silhouette={s:.4f}")
        if s > best_s:
            best_s, best_k = s, k
    # 仅返回最佳K，不在此处打印主题词，避免与后续重复
    return best_k


def k_means(data_dir: str, save_dir: str, spot_name: List[str], hotel_name: List[str]):
    ensure_dir(save_dir)

    def handle_one(name: str, is_spot: bool):
        # 约定：景区使用 Axx.xlsx；酒店文件名直接用 name.xlsx（若存在则处理）
        xlsx = os.path.join(data_dir, f"{name}.xlsx")
        cut_txt = os.path.join(save_dir, f"{name}_cut.txt")

        if not os.path.exists(xlsx):
            print(f"跳过（未找到文件）：{xlsx}")
            return

        fileCut(xlsx, cut_txt)
        dataset = loadDataSet(cut_txt, fileType='str')
        if len(dataset) == 0:
            print(f"跳过（无有效文本）：{name}")
            return

        entity_type = "景区" if is_spot else "酒店"
        print(f"\n{entity_type} {name} - 选择最佳聚类数")
        best_k = k_determin(dataset, showS=False)
        X, vec = transform(dataset)
        model, labels = train(X, vec, best_k, showLable=True)
        # 输出聚类结果（最佳K、轮廓系数、簇分布）
        counts = np.bincount(labels)
        try:
            s = silhouette_score(X, labels)
        except Exception:
            s = float('nan')
        print(f"{entity_type} {name} 最佳聚类数K={best_k}，轮廓系数={s:.4f}，簇分布={counts.tolist()}")

    # 景区
    for sn in spot_name:
        handle_one(sn, is_spot=True)

    # 酒店（如对应的 Excel 在拆分目录内存在也会处理）
    for hn in hotel_name:
        handle_one(hn, is_spot=False)


def main():
    print('=' * 60)
    print('第五章：游客目的地印象分析 - 5.7 目的地特色挖掘（K-Means）')
    print('=' * 60)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--only-hotels', action='store_true', help='仅处理酒店')
    parser.add_argument('--only-spots', action='store_true', help='仅处理景区')
    parser.add_argument('--hotel-names', type=str, default='', help='逗号分隔的酒店名称白名单（不含扩展名）')
    args, _ = parser.parse_known_args()

    data_dir = SPLIT_DIR
    save_dir = os.path.join(TMP_DIR, '已拆分评论内容')
    ensure_dir(save_dir)

    # 分析 A01..A50 景区
    spot_name: List[str] = [] if args.only_hotels else [f"A{i:02d}" for i in range(1, 51)]

    # 自动收集酒店文件名（在拆分目录下，排除所有景区相关文件）
    hotel_name: List[str] = [] if args.only_spots else []
    if not args.only_spots:
        auto_hotels: List[str] = []
        if os.path.exists(data_dir):
            for fn in os.listdir(data_dir):
                if not fn.lower().endswith('.xlsx'):
                    continue
                base = os.path.splitext(fn)[0]
                # 排除所有景区相关文件：Axx、Axx景区2等格式，以及包含"景区"关键字的文件
                if re.fullmatch(r'A\d{2}(景区2)?', base) or '景区' in base:
                    continue
                auto_hotels.append(base)
        # 白名单过滤（若提供）
        if args.hotel_names.strip():
            allow = {name.strip() for name in args.hotel_names.split(',') if name.strip()}
            hotel_name = [h for h in auto_hotels if h in allow]
        else:
            hotel_name = auto_hotels

    k_means(data_dir, save_dir, spot_name, hotel_name)


if __name__ == '__main__':
    main()


