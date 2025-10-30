import os
import pandas as pd
from typing import List

from config import DATA_DIR


def standardize_columns(df: pd.DataFrame, entity: str) -> pd.DataFrame:
    # 统一列名：兼容“XX/XX得分/XX评分”到基本列
    rename_map = {}
    base_cols = ['总得分', '服务', '位置', '设施', '卫生', '性价比']
    for base in base_cols:
        for suffix in ['', '得分', '评分']:
            col = base + suffix
            if col in df.columns:
                rename_map[col] = base
                break

    # 名称列兼容
    if entity == 'hotel':
        for name_col in ['酒店名称', '名称']:
            if name_col in df.columns:
                rename_map[name_col] = '酒店名称'
                break
    else:
        for name_col in ['景区名称', '名称']:
            if name_col in df.columns:
                rename_map[name_col] = '景区名称'
                break

    df = df.rename(columns=rename_map)
    return df


def sort_and_tier(df: pd.DataFrame, by_cols: List[str], name_col: str, top: int, mid_end: int):
    exist_cols = [c for c in by_cols if c in df.columns]
    if not exist_cols:
        raise ValueError('待排序的评分列在数据表中不存在。')

    sorted_df = df.sort_values(by=exist_cols, ascending=False)

    high = sorted_df.iloc[:top]
    mid = sorted_df.iloc[top:mid_end]
    low = sorted_df.iloc[mid_end:]

    return high, mid, low


def print_tier(title: str, df: pd.DataFrame, name_col: str):
    names = []
    if name_col in df.columns:
        names = df[name_col].astype(str).tolist()
    print(title)
    if names:
        for n in names:
            print(n)
    else:
        print('(无)')


def main():
    print('=' * 60)
    print('第五章：游客目的地印象分析 - 5.6 筛选各层次景区或酒店')
    print('=' * 60)

    # 读取酒店评分（索引列为 序号）
    hotel_path = os.path.join(DATA_DIR, '酒店评分.xlsx')
    scenic_path = os.path.join(DATA_DIR, '景区评分.xlsx')

    if not os.path.exists(hotel_path):
        print(f'未找到酒店评分文件：{hotel_path}')
        return
    if not os.path.exists(scenic_path):
        print(f'未找到景区评分文件：{scenic_path}')
        return

    hotel = pd.read_excel(hotel_path, engine='openpyxl', index_col='序号')
    scenic = pd.read_excel(scenic_path, engine='openpyxl')

    hotel = standardize_columns(hotel, 'hotel')
    scenic = standardize_columns(scenic, 'scenic')

    sort_by = ['总得分', '服务', '位置', '设施', '卫生', '性价比']

    # 酒店分层：高(前17)、中(18-34)、低(35+)
    try:
        h_high, h_mid, h_low = sort_and_tier(hotel, sort_by, '酒店名称', 17, 34)
    except ValueError as e:
        print(f'酒店评分排序失败：{e}')
        h_high = h_mid = h_low = pd.DataFrame()

    # 景区分层：高(前17)、中(18-34)、低(35+)
    try:
        s_high, s_mid, s_low = sort_and_tier(scenic, sort_by, '景区名称', 17, 34)
    except ValueError as e:
        print(f'景区评分排序失败：{e}')
        s_high = s_mid = s_low = pd.DataFrame()

    print('\n酒店 - 高评分（前17名）：')
    print_tier('—— 名单 ——', h_high, '酒店名称')
    print('\n酒店 - 中评分（18-34名）：')
    print_tier('—— 名单 ——', h_mid, '酒店名称')
    print('\n酒店 - 低评分（35名及以下）：')
    print_tier('—— 名单 ——', h_low, '酒店名称')

    print('\n景区 - 高评分（前17名）：')
    print_tier('—— 名单 ——', s_high, '景区名称')
    print('\n景区 - 中评分（18-34名）：')
    print_tier('—— 名单 ——', s_mid, '景区名称')
    print('\n景区 - 低评分（35名及以下）：')
    print_tier('—— 名单 ——', s_low, '景区名称')


if __name__ == '__main__':
    main()


