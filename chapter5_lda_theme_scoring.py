import os
import re
import pandas as pd
import jieba
from gensim import corpora, models
import numpy as np
from config import SPLIT_DIR, STOPWORDS_PATH

DATA_DIR = SPLIT_DIR
FILES = [f"A{str(i).zfill(2)}.xlsx" for i in range(1, 51)]
COMMENT_COL = "评论内容"
NUM_TOPICS = 20
PASSES = 50
ALPHA = 10

TARGET_THEMES = {
    "卫生": ["卫生", "干净", "清洁", "环境", "脏", "卫生间", "厕所"],
    "服务": ["服务", "态度", "导游", "接待", "服务员", "态度好", "热情"],
    "位置": ["位置", "交通", "地理", "周边", "坐落", "距离", "交通方便", "位置好"],
    "设施": ["设施", "设备", "景区设施", "停车场", "洗手间", "游乐设施", "修缮"],
    "性价比": ["性价比", "价格", "划算", "贵", "便宜", "物有所值", "值"],
}


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"[^\u4e00-\u9fff0-9a-zA-Z]+", " ", text)
    return text.strip()


def load_stopwords(path):
    stop = set()
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for ln in f:
                w = ln.strip()
                if w:
                    stop.add(w)
    stop |= {" ", "", "\n", "\t", "的", "了", "和", "是"}
    return stop


def tokenize_series(series, stopwords):
    out = []
    for s in series:
        s_clean = clean_text(s)
        if not s_clean:
            out.append([])
            continue
        words = jieba.lcut(s_clean)
        words = [w for w in words if w not in stopwords and len(w.strip()) > 0]
        out.append(words)
    return out


# 读取合并评论
comments = []
for fname in FILES:
    path = os.path.join(DATA_DIR, fname)
    if not os.path.exists(path):
        print(f"[WARNING] 文件不存在，跳过: {path}")
        continue
    try:
        df = pd.read_excel(path, engine="openpyxl")
    except Exception as e:
        print(f"[ERROR] 打开文件失败 {path} : {e}")
        continue
    if COMMENT_COL in df.columns:
        series = df[COMMENT_COL].dropna().astype(str)
        comments.extend(series.tolist())
    else:
        print(f"[WARNING] 文件 {path} 中不存在列 '{COMMENT_COL}'")

print(f"已读取评论数：{len(comments)} 条")

stopwords = load_stopwords(STOPWORDS_PATH)
tokenized = tokenize_series(pd.Series(comments), stopwords)
nonempty_idx = [i for i, t in enumerate(tokenized) if len(t) > 0]
tokenized_nonempty = [tokenized[i] for i in nonempty_idx]

dictionary = corpora.Dictionary(tokenized_nonempty)
dictionary.filter_extremes(no_below=5, no_above=0.5)
corpus = [dictionary.doc2bow(text) for text in tokenized_nonempty]
print(f"字典大小：{len(dictionary)}，文档数：{len(corpus)}")

lda = models.LdaModel(
    corpus=corpus,
    id2word=dictionary,
    num_topics=NUM_TOPICS,
    passes=PASSES,
    alpha=ALPHA,
    random_state=42,
)

print("\nLDA 模型主题（展示前 5 个主题，每个主题 20 个词）\n")
for tid in range(min(5, NUM_TOPICS)):
    terms = lda.show_topic(tid, topn=20)
    terms_str = ", ".join([f"{w}:{round(float(p), 4)}" for w, p in terms])
    print(f"主题 {tid}: {terms_str}")

topic_top_words = {}
TOPN = 20
for tid in range(NUM_TOPICS):
    words = [w for w, p in lda.show_topic(tid, topn=TOPN)]
    topic_top_words[tid] = set(words)

theme_to_topic_scores = {theme: {} for theme in TARGET_THEMES.keys()}
for theme, seeds in TARGET_THEMES.items():
    seed_set = set(seeds)
    for tid, words in topic_top_words.items():
        overlap = len(seed_set & words)
        theme_to_topic_scores[theme][tid] = overlap

TOP_K = 2
theme_to_topics = {}
for theme, scoredict in theme_to_topic_scores.items():
    sorted_tids = sorted(scoredict.items(), key=lambda x: x[1], reverse=True)
    selected = [tid for tid, score in sorted_tids[:TOP_K] if score > 0]
    theme_to_topics[theme] = selected
    print(f"目标主题 '{theme}' 匹配到的 LDA 主题: {selected} (分数前 {TOP_K})")

doc_topic_probs = [lda.get_document_topics(doc, minimum_probability=0.0) for doc in corpus]
n_doc = len(doc_topic_probs)
topic_prob_matrix = np.zeros((n_doc, NUM_TOPICS))
for i, dist in enumerate(doc_topic_probs):
    for tid, prob in dist:
        topic_prob_matrix[i, tid] = prob

theme_scores_raw = {theme: np.zeros(n_doc) for theme in TARGET_THEMES.keys()}
for theme, tids in theme_to_topics.items():
    if len(tids) == 0:
        continue
    theme_scores_raw[theme] = topic_prob_matrix[:, tids].sum(axis=1)

theme_scores_norm = {}
for theme, scores in theme_scores_raw.items():
    if scores.max() - scores.min() < 1e-9:
        norm = np.zeros_like(scores)
    else:
        norm = (scores - scores.min()) / (scores.max() - scores.min())
    theme_scores_norm[theme] = norm

result_df = pd.DataFrame({"原始评论": [comments[i] for i in nonempty_idx]})
for theme, arr in theme_scores_norm.items():
    result_df[theme + "_得分"] = arr

OUT_PATH = "lda_theme_scores.csv"
result_df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
print(f"\n已将每条（非空）评论的主题得分保存到：{OUT_PATH}")
print("示例输出（前5条）：")
print(result_df.head())

