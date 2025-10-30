import pandas as pd
import numpy as np
import jieba
import os
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from collections import Counter
import re
from config import DATA_DIR, TMP_DIR, SPLIT_DIR

# 5.1 景区数据预处理部分
print("=" * 50)
print("第五章：游客目的地印象分析 - 景区数据预处理")
print("=" * 50)

# 创建输出目录（来自配置）
output_dir = TMP_DIR
split_dir = SPLIT_DIR
os.makedirs(output_dir, exist_ok=True)
os.makedirs(split_dir, exist_ok=True)

# 1. 数据读取与去重
print("\n1. 数据读取与去重")
print("-" * 30)

# 读取景区评论数据
try:
    scenic_data = pd.read_excel(os.path.join(DATA_DIR, '景区评论.xlsx'))
    print(f"原始数据维度: {scenic_data.shape}")
    print(f"原始数据列名: {list(scenic_data.columns)}")
    
    # 显示前几行数据
    print("\n原始数据预览:")
    print(scenic_data.head())
    
    # 去重处理
    before_dedup = len(scenic_data)
    scenic_data = scenic_data.drop_duplicates()
    after_dedup = len(scenic_data)
    print(f"\n去重前数据量: {before_dedup}")
    print(f"去重后数据量: {after_dedup}")
    print(f"去除重复数据: {before_dedup - after_dedup} 条")
    
except Exception as e:
    print(f"读取数据时出错: {e}")
    exit()

# 2. 长度过滤
print("\n2. 长度过滤")
print("-" * 30)

# 计算评论长度
scenic_data['评论长度'] = scenic_data['评论内容'].astype(str).map(len)
print(f"过滤前数据量: {len(scenic_data)}")

# 去除长度小于8个字符的评论
scenic_data = scenic_data[scenic_data['评论长度'] >= 8]
print(f"过滤后数据量: {len(scenic_data)}")
print(f"去除短评论: {before_dedup - len(scenic_data)} 条")

# 3. 内容过滤
print("\n3. 内容过滤")
print("-" * 30)

def delete_comment(text):
    """
    检查评论内容是否包含特定关键词，过滤掉满足条件的评论
    """
    if pd.isna(text):
        return True
    
    text = str(text)
    # 检查是否包含特定关键词
    keywords = ['字数', '个字', '要求', '广告', '推广', '营销', '刷单', '好评返现']
    
    for keyword in keywords:
        if keyword in text:
            return True
    
    # 检查是否包含数字+字数的模式
    if re.search(r'\d+字', text):
        return True
    
    return False

# 应用内容过滤
before_content_filter = len(scenic_data)
scenic_data = scenic_data[~scenic_data['评论内容'].apply(delete_comment)]
after_content_filter = len(scenic_data)
print(f"内容过滤前: {before_content_filter}")
print(f"内容过滤后: {after_content_filter}")
print(f"去除垃圾内容: {before_content_filter - after_content_filter} 条")

# 4. 垃圾评论检测
print("\n4. 垃圾评论检测")
print("-" * 30)

def delete(text_list, threshold=0.8):
    """
    通过分析评论中的词频，去除内容性垃圾评论
    """
    if len(text_list) == 0:
        return []
    
    # 计算词频
    word_freq = Counter(text_list)
    total_words = len(text_list)
    
    # 计算高频词比例
    high_freq_words = sum(1 for count in word_freq.values() if count / total_words > threshold)
    high_freq_ratio = high_freq_words / len(word_freq) if len(word_freq) > 0 else 0
    
    # 如果高频词比例过高，认为是垃圾评论
    return high_freq_ratio > 0.3

# 对评论进行分词，用于垃圾评论检测
print("正在进行垃圾评论检测...")
scenic_data['分词结果'] = scenic_data['评论内容'].apply(lambda x: list(jieba.cut(str(x))))

# 检测垃圾评论
scenic_data['是否垃圾评论'] = scenic_data['分词结果'].apply(delete)
before_spam_filter = len(scenic_data)
scenic_data = scenic_data[~scenic_data['是否垃圾评论']]
after_spam_filter = len(scenic_data)
print(f"垃圾评论检测前: {before_spam_filter}")
print(f"垃圾评论检测后: {after_spam_filter}")
print(f"去除垃圾评论: {before_spam_filter - after_spam_filter} 条")

# 5. 停用词处理
print("\n5. 停用词处理")
print("-" * 30)

# 读取停用词
try:
    with open(os.path.join(DATA_DIR, 'stopword.txt'), 'r', encoding='utf-8') as f:
        stopwords = set(f.read().split())
    print(f"加载停用词数量: {len(stopwords)}")
except Exception as e:
    print(f"读取停用词文件出错: {e}")
    stopwords = set()

# 添加自定义停用词
custom_stopwords = {'的', '了', '在', '是', '我', '有', '和', '就', '不', '人', '都', '一', '一个', '上', '也', '很', '到', '说', '要', '去', '你', '会', '着', '没有', '看', '好', '自己', '这'}
stopwords.update(custom_stopwords)

# 6. 分词处理
print("\n6. 分词处理")
print("-" * 30)

def clean_and_tokenize(text):
    """
    对评论进行中文分词并去除停用词
    """
    if pd.isna(text):
        return []
    
    # 分词
    words = list(jieba.cut(str(text)))
    
    # 去除停用词和单字符词
    cleaned_words = [word for word in words if word not in stopwords and len(word) > 1]
    
    return cleaned_words

# 应用分词处理
scenic_data['清洗后分词'] = scenic_data['评论内容'].apply(clean_and_tokenize)
print("分词处理完成")

# 7. 特征提取
print("\n7. 特征提取")
print("-" * 30)

# 将分词结果转换为文本
scenic_data['分词文本'] = scenic_data['清洗后分词'].apply(lambda x: ' '.join(x))

# 使用CountVectorizer和TfidfTransformer计算TF-IDF
print("正在计算TF-IDF...")
vectorizer = CountVectorizer(max_features=1000, min_df=2)
tfidf_transformer = TfidfTransformer()

# 计算词频矩阵
count_matrix = vectorizer.fit_transform(scenic_data['分词文本'])
print(f"词频矩阵形状: {count_matrix.shape}")

# 计算TF-IDF
tfidf_matrix = tfidf_transformer.fit_transform(count_matrix)
print(f"TF-IDF矩阵形状: {tfidf_matrix.shape}")

# 计算每条评论的TIS（文本重要性评分）
print("正在计算TIS评分...")
tis_scores = []
for i in range(tfidf_matrix.shape[0]):
    # 计算该评论的TF-IDF值之和作为TIS评分
    tis_score = np.sum(tfidf_matrix[i].toarray())
    tis_scores.append(tis_score)

scenic_data['TIS评分'] = tis_scores

# 筛选出TIS评分大于等于0.1的评论
before_tis_filter = len(scenic_data)
scenic_data = scenic_data[scenic_data['TIS评分'] >= 0.1]
after_tis_filter = len(scenic_data)
print(f"TIS过滤前: {before_tis_filter}")
print(f"TIS过滤后: {after_tis_filter}")
print(f"去除低质量评论: {before_tis_filter - after_tis_filter} 条")

# 8. 结果保存
print("\n8. 结果保存")
print("-" * 30)

# 保存预处理后的数据
output_file = f"{output_dir}/预处理后的景区评论.csv"
scenic_data_clean = scenic_data[['景区名称', '评论内容', '评论日期', 'TIS评分', '评论长度']].copy()
scenic_data_clean.to_csv(output_file, index=False, encoding='utf-8-sig')
print(f"预处理后的数据已保存到: {output_file}")
print(f"最终数据量: {len(scenic_data_clean)}")

# 9. 按景区名称拆分数据
print("\n9. 按景区名称拆分数据")
print("-" * 30)

def split_data(data, output_path):
    """
    将预处理后的评论按景区名称拆分为多个Excel文件
    """
    scenic_names = data['景区名称'].unique()
    print(f"共有 {len(scenic_names)} 个景区")
    
    for scenic_name in scenic_names:
        # 过滤该景区的数据
        scenic_subset = data[data['景区名称'] == scenic_name]
        
        # 清理文件名中的特殊字符
        safe_filename = re.sub(r'[<>:"/\\|?*]', '_', str(scenic_name))
        filename = os.path.join(output_path, f"{safe_filename}.xlsx")
        
        # 保存为Excel文件（处理目标文件被占用的情况）
        try:
            scenic_subset.to_excel(filename, index=False, engine='openpyxl')
            print(f"已保存 {scenic_name}: {len(scenic_subset)} 条评论 -> {filename}")
        except PermissionError:
            # 若文件被占用，改存为 *_new.xlsx
            alt_filename = os.path.join(output_path, f"{safe_filename}_new.xlsx")
            scenic_subset.to_excel(alt_filename, index=False, engine='openpyxl')
            print(f"目标文件被占用，已改存 -> {alt_filename}")

# 执行数据拆分
split_data(scenic_data_clean, split_dir)

# 10. 数据统计报告
print("\n10. 数据统计报告")
print("=" * 50)

print(f"原始数据量: {before_dedup}")
print(f"去重后数据量: {after_dedup}")
print(f"长度过滤后: {len(scenic_data)}")
print(f"最终有效数据量: {len(scenic_data_clean)}")

# 按景区统计
scenic_stats = scenic_data_clean.groupby('景区名称').size().sort_values(ascending=False)
print(f"\n各景区评论数量统计:")
print(scenic_stats.head(10))

# TIS评分统计
print(f"\nTIS评分统计:")
print(f"平均TIS评分: {scenic_data_clean['TIS评分'].mean():.4f}")
print(f"TIS评分中位数: {scenic_data_clean['TIS评分'].median():.4f}")
print(f"TIS评分标准差: {scenic_data_clean['TIS评分'].std():.4f}")

print("\n景区数据预处理完成！")
print("=" * 50)
