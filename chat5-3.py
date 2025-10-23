# lda_theme_scoring.py
import os
import re
import pandas as pd
import jieba
from gensim import corpora, models
from collections import defaultdict
import numpy as np

# -----------------------
# 配置
# -----------------------
DATA_DIR = r"C:/datamine/tmp/已拆分数据文件夹"  # 文件所在目录
FILES = [f"A{str(i).zfill(2)}.xlsx" for i in range(1, 51)]
COMMENT_COL = "评论内容"
STOPWORDS_PATH = r"C:/datamine/stopword.txt"
# LDA 参数
NUM_TOPICS = 20
PASSES = 50
ALPHA = 10  # gensim 接受数字或 'auto' 等

# 这是用于将 LDA 主题映射到目标主题（可扩充）的种子关键词（用于自动匹配）
TARGET_THEMES = {
    "卫生": ["卫生", "干净", "清洁", "环境", "脏", "卫生间", "厕所"],
    "服务": ["服务", "态度", "导游", "接待", "服务员", "态度好", "热情"],
    "位置": ["位置", "交通", "地理", "周边", "坐落", "距离", "交通方便", "位置好"],
    "设施": ["设施", "设备", "景区设施", "停车场", "洗手间", "游乐设施", "修缮"],
    "性价比": ["性价比", "价格", "划算", "贵", "便宜", "物有所值", "值"]
}

# -----------------------
# 文本清洗与分词
# -----------------------
def clean_text(text):
    if not isinstance(text, str):
        return ""
    # 保留中文、数字和英文、去掉其它符号
    text = re.sub(r"[^\u4e00-\u9fff0-9a-zA-Z]+", " ", text)
    text = text.strip()
    return text

def load_stopwords(path):
    stop = set()
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            for ln in f:
                w = ln.strip()
                if w:
                    stop.add(w)
    # 常见补充停用词
    stop |= {" ", "", "\n", "\t", "的", "了", "和", "是"}
    return stop

def tokenize_series(series, stopwords):
    # 返回 list[list[str]] 的分词结果
    out = []
    for s in series:
        s_clean = clean_text(s)
        if not s_clean:
            out.append([])
            continue
        words = jieba.lcut(s_clean)
        words = [w for w in words if w not in stopwords and len(w.strip())>0]
        out.append(words)
    return out

# -----------------------
# 读取所有 Excel 文件并合并评论列
# -----------------------
comments = []
for fname in FILES:
    path = os.path.join(DATA_DIR, fname)
    if not os.path.exists(path):
        # 如果某些文件不存在，跳过并打印提示
        print(f"[WARNING] 文件不存在，跳过: {path}")
        continue
    try:
        df = pd.read_excel(path, engine="openpyxl")
    except Exception as e:
        print(f"[ERROR] 打开文件失败 {path} : {e}")
        continue
    if COMMENT_COL in df.columns:
        # dropna 保证只取非空评论
        series = df[COMMENT_COL].dropna().astype(str)
        comments.extend(series.tolist())
    else:
        print(f"[WARNING] 文件 {path} 中不存在列 '{COMMENT_COL}'")

print(f"已读取评论数：{len(comments)} 条")

# -----------------------
# 分词与停用词
# -----------------------
stopwords = load_stopwords(STOPWORDS_PATH)
# 若需要加入自定义词典，请在此加载，例如：jieba.load_userdict("userdict.txt")
tokenized = tokenize_series(pd.Series(comments), stopwords)

# 过滤掉空文档
nonempty_idx = [i for i,t in enumerate(tokenized) if len(t)>0]
tokenized_nonempty = [tokenized[i] for i in nonempty_idx]

# -----------------------
# 构建字典与语料（doc2bow）
# -----------------------
dictionary = corpora.Dictionary(tokenized_nonempty)
# 过滤过于常见或过罕见的词（可选）
dictionary.filter_extremes(no_below=5, no_above=0.5)
corpus = [dictionary.doc2bow(text) for text in tokenized_nonempty]
print(f"字典大小：{len(dictionary)}，文档数：{len(corpus)}")

# -----------------------
# 训练 LDA 模型
# -----------------------
# gensim LdaModel 的 alpha 参数如果传入 int，会被解释为 symmetric alpha（每个主题相同）
lda = models.LdaModel(corpus=corpus,
                      id2word=dictionary,
                      num_topics=NUM_TOPICS,
                      passes=PASSES,
                      alpha=ALPHA,
                      random_state=42)

# -----------------------
# 输出前 20 个词的每个主题（打印前 5 个主题，每个主题 20 词）
# -----------------------
print("\nLDA 模型主题（展示前 5 个主题，每个主题 20 个词，格式：主题id: (词, 权重) ...）\n")
for tid in range(min(5, NUM_TOPICS)):
    terms = lda.show_topic(tid, topn=20)
    terms_str = ", ".join([f"{w}:{round(float(p),4)}" for w,p in terms])
    print(f"主题 {tid}: {terms_str}")

# -----------------------
# 将 LDA 主题映射到目标 5 主题（自动匹配）
# 思路：对每个 LDA 主题取 top 20 词，与每个目标主题的种子关键词计算交集得分，取每个目标主题匹配得分最高的若干 LDA 主题
# -----------------------
# 先获取每个 LDA 主题的 topn 词集合
topic_top_words = {}
TOPN = 20
for tid in range(NUM_TOPICS):
    words = [w for w,p in lda.show_topic(tid, topn=TOPN)]
    topic_top_words[tid] = set(words)

# 计算主题与目标关键词的匹配度（简单计数）
theme_to_topic_scores = {theme: {} for theme in TARGET_THEMES.keys()}
for theme, seeds in TARGET_THEMES.items():
    seed_set = set(seeds)
    for tid, words in topic_top_words.items():
        overlap = len(seed_set & words)
        theme_to_topic_scores[theme][tid] = overlap

# 为每个目标主题选择 top_k 个匹配的 LDA 主题（这里取 top 2，可调整）
TOP_K = 2
theme_to_topics = {}
for theme, scoredict in theme_to_topic_scores.items():
    sorted_tids = sorted(scoredict.items(), key=lambda x: x[1], reverse=True)
    selected = [tid for tid,score in sorted_tids[:TOP_K] if score>0]
    theme_to_topics[theme] = selected
    print(f"目标主题 '{theme}' 匹配到的 LDA 主题: {selected} (分数前 {TOP_K})")

# -----------------------
# 对每条评论计算主题分布并给出 5 个目标主题评分
# 评分方法：对每条评论，先得到 lda.get_document_topics(doc_bow) -> [(topic_id, prob), ...]
# 对于每个目标主题，累计归属到该目标主题下的 LDA 主题概率之和，得到该条评论在该目标主题上的原始分数
# 最后对每个目标主题在所有文档上做 min-max 归一化（0-1）
# -----------------------
# 得到每个非空文档的主题分布
doc_topic_probs = [lda.get_document_topics(doc, minimum_probability=0.0) for doc in corpus]
# 转成矩阵 shape=(n_doc, NUM_TOPICS)
n_doc = len(doc_topic_probs)
topic_prob_matrix = np.zeros((n_doc, NUM_TOPICS))
for i, dist in enumerate(doc_topic_probs):
    for tid, prob in dist:
        topic_prob_matrix[i, tid] = prob

# 计算每个目标主题的原始分数（每个文档）
theme_scores_raw = {theme: np.zeros(n_doc) for theme in TARGET_THEMES.keys()}
for theme, tids in theme_to_topics.items():
    if len(tids)==0:
        # 如果没有匹配到任何 LDA 主题，保留 0 向量
        continue
    theme_scores_raw[theme] = topic_prob_matrix[:, tids].sum(axis=1)

# 归一化到 0-1
theme_scores_norm = {}
for theme, scores in theme_scores_raw.items():
    if scores.max() - scores.min() < 1e-9:
        # 全零或无差异，直接保 0
        norm = np.zeros_like(scores)
    else:
        norm = (scores - scores.min()) / (scores.max() - scores.min())
    theme_scores_norm[theme] = norm

# 将得分回填到原始评论索引（comments 中非空的那些）
# 初始化 DataFrame
result_df = pd.DataFrame({"原始评论": [comments[i] for i in nonempty_idx]})
for theme, arr in theme_scores_norm.items():
    result_df[theme + "_得分"] = arr

# 为方便起见，把非空评论索引映射回完整索引，如果需要也可以把空评论设为 NaN
# 保存结果
OUT_PATH = "lda_theme_scores.csv"
result_df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
print(f"\n已将每条（非空）评论的主题得分保存到：{OUT_PATH}")
print("示例输出（前5条）：")
print(result_df.head())

# -----------------------
# 结束提示
# -----------------------
print("\n脚本运行完成。备注：")
print("1) 若要改为打印 LDA 的所有 20 个主题，请修改上方打印循环的范围。")
print("2) 若希望更准确地把 LDA 主题映射到目标主题（卫生/服务/...），建议：")
print("   - 使用人工检查 LDA 的 topic words，或")
print("   - 扩充 TARGET_THEMES 中的种子词，或")
print("   - 将主题-关键词相似度改为基于词向量的相似度计算。")
