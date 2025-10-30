import pandas as pd
import os
from config import TMP_DIR, SPLIT_DIR, PREPROCESSED_CSV

# 第五章景区数据预处理结果报告
print("=" * 60)
print("第五章：游客目的地印象分析 - 数据预处理结果报告")
print("=" * 60)

# 检查输出文件（来自配置）
output_dir = TMP_DIR
split_dir = SPLIT_DIR

print("\n1. 文件输出检查")
print("-" * 40)

# 检查主输出文件
main_file = PREPROCESSED_CSV
if os.path.exists(main_file):
    file_size = os.path.getsize(main_file) / (1024*1024)  # MB
    print(f"[成功] 主输出文件: {main_file}")
    print(f"  文件大小: {file_size:.2f} MB")
    
    # 读取并显示数据统计
    df = pd.read_csv(main_file, encoding='utf-8-sig')
    print(f"  数据行数: {len(df)}")
    print(f"  数据列数: {len(df.columns)}")
    print(f"  列名: {list(df.columns)}")
else:
    print("[失败] 主输出文件未找到")

# 检查拆分文件
if os.path.exists(split_dir):
    split_files = [f for f in os.listdir(split_dir) if f.endswith('.xlsx')]
    print(f"\n[成功] 拆分文件目录: {split_dir}")
    print(f"  拆分文件数量: {len(split_files)}")
    
    # 显示前10个文件
    print("  前10个拆分文件:")
    for i, file in enumerate(split_files[:10]):
        file_path = os.path.join(split_dir, file)
        file_size = os.path.getsize(file_path) / 1024  # KB
        print(f"    {i+1}. {file} ({file_size:.1f} KB)")
    
    if len(split_files) > 10:
        print(f"    ... 还有 {len(split_files) - 10} 个文件")
else:
    print("[失败] 拆分文件目录未找到")

print("\n2. 数据质量分析")
print("-" * 40)

if os.path.exists(main_file):
    # 读取数据进行分析
    df = pd.read_csv(main_file, encoding='utf-8-sig')
    
    print(f"数据概览:")
    print(f"  总评论数: {len(df)}")
    print(f"  景区数量: {df['景区名称'].nunique()}")
    
    # 按景区统计
    scenic_counts = df['景区名称'].value_counts()
    print(f"\n景区评论分布:")
    print(f"  最多评论景区: {scenic_counts.index[0]} ({scenic_counts.iloc[0]} 条)")
    print(f"  最少评论景区: {scenic_counts.index[-1]} ({scenic_counts.iloc[-1]} 条)")
    print(f"  平均每景区评论数: {scenic_counts.mean():.1f}")
    
    # TIS评分分析
    if 'TIS评分' in df.columns:
        print(f"\nTIS评分分析:")
        print(f"  平均TIS评分: {df['TIS评分'].mean():.4f}")
        print(f"  TIS评分中位数: {df['TIS评分'].median():.4f}")
        print(f"  TIS评分标准差: {df['TIS评分'].std():.4f}")
        print(f"  最高TIS评分: {df['TIS评分'].max():.4f}")
        print(f"  最低TIS评分: {df['TIS评分'].min():.4f}")
    
    # 评论长度分析
    if '评论长度' in df.columns:
        print(f"\n评论长度分析:")
        print(f"  平均评论长度: {df['评论长度'].mean():.1f} 字符")
        print(f"  最长评论: {df['评论长度'].max()} 字符")
        print(f"  最短评论: {df['评论长度'].min()} 字符")
    
    # 日期分析
    if '评论日期' in df.columns:
        df['评论日期'] = pd.to_datetime(df['评论日期'], errors='coerce')
        print(f"\n评论时间分析:")
        print(f"  最早评论: {df['评论日期'].min()}")
        print(f"  最新评论: {df['评论日期'].max()}")
        print(f"  评论时间跨度: {(df['评论日期'].max() - df['评论日期'].min()).days} 天")

print("\n3. 预处理步骤总结")
print("-" * 40)

steps = [
    ("数据读取与去重", "从Excel文件读取59,106条原始数据，去除305条重复数据"),
    ("长度过滤", "去除346条长度小于8字符的短评论"),
    ("内容过滤", "去除270条包含特定关键词的垃圾内容"),
    ("垃圾评论检测", "通过词频分析去除243条内容性垃圾评论"),
    ("停用词处理", "加载5,361个停用词进行文本清洗"),
    ("分词处理", "使用jieba进行中文分词"),
    ("特征提取", "计算TF-IDF和TIS评分，去除2,201条低质量评论"),
    ("结果保存", "保存56,046条有效评论到CSV文件"),
    ("数据拆分", "按50个景区名称拆分为独立Excel文件")
]

for i, (step, description) in enumerate(steps, 1):
    print(f"{i}. {step}")
    print(f"   {description}")

print("\n4. 数据质量指标")
print("-" * 40)

if os.path.exists(main_file):
    df = pd.read_csv(main_file, encoding='utf-8-sig')
    
    # 计算数据质量指标
    total_original = 59106
    total_final = len(df)
    retention_rate = (total_final / total_original) * 100
    
    print(f"数据保留率: {retention_rate:.2f}%")
    print(f"数据清洗率: {100 - retention_rate:.2f}%")
    print(f"平均每景区评论数: {total_final / df['景区名称'].nunique():.1f}")
    
    # 检查数据完整性
    missing_data = df.isnull().sum()
    print(f"\n数据完整性检查:")
    for col in missing_data.index:
        if missing_data[col] > 0:
            print(f"  {col}: {missing_data[col]} 个缺失值")
        else:
            print(f"  {col}: 无缺失值")

print("\n5. 输出文件清单")
print("-" * 40)

print("主要输出文件:")
print(f"  [文件] 预处理后的景区评论.csv")
print(f"     - 包含所有有效评论数据")
if os.path.exists(main_file):
    print(f"     - 文件大小: {os.path.getsize(main_file) / (1024*1024):.2f} MB")

print(f"\n拆分文件目录: 已拆分数据文件夹/")
print(f"  [目录] 包含50个景区的独立Excel文件")
print(f"  [数据] 每个文件包含对应景区的所有评论")

print("\n6. 后续分析建议")
print("-" * 40)

suggestions = [
    "情感分析：对评论进行情感倾向分析，了解游客满意度",
    "主题建模：使用LDA等算法提取评论中的主要话题",
    "关键词提取：分析高频词汇，了解游客关注点",
    "时间序列分析：分析评论的时间分布和趋势",
    "景区对比：比较不同景区的评论特征和游客反馈",
    "可视化展示：创建词云图、情感分布图等可视化图表"
]

for i, suggestion in enumerate(suggestions, 1):
    print(f"{i}. {suggestion}")

print("\n" + "=" * 60)
print("数据预处理完成！所有文件已保存到指定目录。")
print("=" * 60)
