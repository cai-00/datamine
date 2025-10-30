import pandas as pd
import numpy as np
import jieba
import os
import re
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from PIL import Image
import matplotlib
from config import WORDCLOUD_DIR, BACKGROUND_IMAGE, FONT_PATH, SPLIT_DIR
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 设置中文字体
matplotlib.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 5.2 绘制目的地印象词云图（景区）
print("=" * 60)
print("第五章：游客目的地印象分析 - 景区词云图生成")
print("=" * 60)

# 创建输出目录（来自配置）
output_dir = WORDCLOUD_DIR
os.makedirs(output_dir, exist_ok=True)

# 设置文件路径（来自配置）
background_image_path = BACKGROUND_IMAGE
font_path = FONT_PATH
data_dir = SPLIT_DIR

print(f"输出目录: {output_dir}")
print(f"背景图片: {background_image_path}")
print(f"字体文件: {font_path}")
print(f"数据目录: {data_dir}")

# 检查必要文件是否存在
if not os.path.exists(background_image_path):
    print(f"警告: 背景图片文件不存在: {background_image_path}")
    background_image_path = None

if not os.path.exists(font_path):
    print(f"警告: 字体文件不存在: {font_path}")
    font_path = None

if not os.path.exists(data_dir):
    print(f"错误: 数据目录不存在: {data_dir}")
    exit()

def draw_wordcloud(content, scenic_name):
    """
    生成词云图的函数
    
    参数:
    content: 评论内容文本
    scenic_name: 景区名称
    """
    if not content or len(content.strip()) == 0:
        print(f"警告: {scenic_name} 没有有效的评论内容")
        return
    
    print(f"正在为 {scenic_name} 生成词云图...")
    
    try:
        # 使用jieba进行中文分词
        words = jieba.cut(content)
        word_list = [word for word in words if len(word) > 1]  # 过滤单字符词
        
        if not word_list:
            print(f"警告: {scenic_name} 分词后没有有效词汇")
            return
        
        # 统计词频
        word_freq = pd.Series(word_list).value_counts()
        
        # 过滤低频词（出现次数少于2次）
        word_freq = word_freq[word_freq >= 2]
        
        if len(word_freq) == 0:
            print(f"警告: {scenic_name} 没有足够的词频数据")
            return
        
        print(f"  {scenic_name} 有效词汇数量: {len(word_freq)}")
        print(f"  最高频词汇: {word_freq.index[0]} (出现 {word_freq.iloc[0]} 次)")
        
        # 创建词云对象
        wordcloud_params = {
            'width': 1200,
            'height': 800,
            'background_color': 'white',
            'max_words': 100,
            'relative_scaling': 0.5,
            'colormap': 'viridis'
        }
        
        # 设置字体
        if font_path and os.path.exists(font_path):
            wordcloud_params['font_path'] = font_path
        
        # 设置背景图片
        if background_image_path and os.path.exists(background_image_path):
            try:
                mask = np.array(Image.open(background_image_path))
                wordcloud_params['mask'] = mask
                wordcloud_params['background_color'] = None
                print(f"  使用背景图片: {background_image_path}")
            except Exception as e:
                print(f"  背景图片加载失败: {e}")
        
        # 创建词云
        wordcloud = WordCloud(**wordcloud_params)
        wordcloud.fit_words(word_freq.to_dict())
        
        # 创建图形
        plt.figure(figsize=(15, 10))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(f'{scenic_name} 景区评论词云图', fontsize=16, fontweight='bold', pad=20)
        
        # 保存词云图
        output_file = f"{output_dir}/{scenic_name}.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"  词云图已保存: {output_file}")
        
    except Exception as e:
        print(f"  生成 {scenic_name} 词云图时出错: {e}")

def extract_chinese_text(text):
    """
    使用正则表达式提取中文字符
    """
    if pd.isna(text):
        return ""
    
    # 提取中文字符
    chinese_chars = re.findall(r'[\u4e00-\u9fa5]', str(text))
    return ''.join(chinese_chars)

# 主处理逻辑
print("\n开始处理景区评论数据...")
print("-" * 40)

scenics = []  # 存储所有景区的评论内容
processed_count = 0
error_count = 0

# 循环处理50个景区 (A01 到 A50)
for i in range(1, 51):
    scenic_name = f"A{i:02d}"  # 格式化为 A01, A02, ..., A50
    file_path = f"{data_dir}/{scenic_name}.xlsx"
    
    print(f"\n处理景区: {scenic_name}")
    
    try:
        # 检查文件是否存在
        if not os.path.exists(file_path):
            print(f"  文件不存在: {file_path}")
            error_count += 1
            continue
        
        # 读取景区数据
        scenic_data = pd.read_excel(file_path)
        print(f"  数据行数: {len(scenic_data)}")
        
        # 检查是否有评论内容列
        if '评论内容' not in scenic_data.columns:
            print(f"  警告: 文件中没有'评论内容'列")
            error_count += 1
            continue
        
        # 提取所有评论内容
        all_comments = []
        for comment in scenic_data['评论内容']:
            chinese_text = extract_chinese_text(comment)
            if chinese_text and len(chinese_text) > 5:  # 过滤太短的文本
                all_comments.append(chinese_text)
        
        if not all_comments:
            print(f"  警告: {scenic_name} 没有有效的中文评论内容")
            error_count += 1
            continue
        
        # 合并所有评论内容
        combined_content = ' '.join(all_comments)
        print(f"  有效评论数: {len(all_comments)}")
        print(f"  总字符数: {len(combined_content)}")
        
        # 生成词云图
        draw_wordcloud(combined_content, scenic_name)
        
        # 添加到景区列表
        scenics.append({
            'name': scenic_name,
            'content': combined_content,
            'comment_count': len(all_comments)
        })
        
        processed_count += 1
        
    except Exception as e:
        print(f"  处理 {scenic_name} 时出错: {e}")
        error_count += 1

# 生成统计报告
print("\n" + "=" * 60)
print("词云图生成完成统计报告")
print("=" * 60)

print(f"成功处理景区数量: {processed_count}")
print(f"处理失败数量: {error_count}")
print(f"总景区数量: 50")

if processed_count > 0:
    print(f"\n成功生成的词云图文件:")
    for scenic in scenics:
        output_file = f"{output_dir}/{scenic['name']}.png"
        if os.path.exists(output_file):
            file_size = os.path.getsize(output_file) / 1024  # KB
            print(f"  {scenic['name']}.png ({file_size:.1f} KB) - {scenic['comment_count']} 条评论")

print(f"\n词云图保存目录: {output_dir}")
print("所有词云图已生成完成！")

# 生成汇总词云图（所有景区合并）
if len(scenics) > 0:
    print("\n正在生成汇总词云图...")
    all_content = ' '.join([scenic['content'] for scenic in scenics])
    draw_wordcloud(all_content, "所有景区汇总")
    print("汇总词云图已生成: 所有景区汇总.png")

print("\n" + "=" * 60)
print("景区词云图生成任务完成！")
print("=" * 60)
