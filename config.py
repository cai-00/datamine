import os

# 项目根目录（以当前文件所在目录为基准）
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据与输出目录
DATA_DIR = os.path.join(BASE_DIR, "data")
TMP_DIR = os.path.join(BASE_DIR, "tmp")
SPLIT_DIR = os.path.join(TMP_DIR, "已拆分数据文件夹")
WORDCLOUD_DIR = os.path.join(TMP_DIR, "词云图")

# 资源文件
BACKGROUND_IMAGE = os.path.join(DATA_DIR, "aixin.jpg")
FONT_PATH = os.path.join(DATA_DIR, "simhei.ttf")
STOPWORDS_PATH = os.path.join(DATA_DIR, "stopword.txt")

# 常用文件名
PREPROCESSED_CSV = os.path.join(TMP_DIR, "预处理后的景区评论.csv")

