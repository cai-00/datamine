import os
import re
import pandas as pd

from config import DATA_DIR, SPLIT_DIR


def safe_name(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', '_', str(name))


def split_hotel_comments():
    print('=' * 60)
    print('第五章：游客目的地印象分析 - 酒店评论按名称拆分')
    print('=' * 60)

    os.makedirs(SPLIT_DIR, exist_ok=True)

    hotel_path = os.path.join(DATA_DIR, '酒店评论.xlsx')
    if not os.path.exists(hotel_path):
        print(f'未找到酒店评论文件：{hotel_path}')
        return

    try:
        df = pd.read_excel(hotel_path, engine='openpyxl')
    except Exception as e:
        print(f'读取失败：{e}')
        return

    if '酒店名称' not in df.columns or '评论内容' not in df.columns:
        print('输入缺少必要列：酒店名称/评论内容')
        return

    names = df['酒店名称'].dropna().astype(str).unique().tolist()
    print(f'共检测到 {len(names)} 家酒店')

    saved = 0
    for name in names:
        sub = df[df['酒店名称'].astype(str) == name]
        fn = os.path.join(SPLIT_DIR, f'{safe_name(name)}.xlsx')
        try:
            sub.to_excel(fn, index=False, engine='openpyxl')
            print(f'已保存 {name}: {len(sub)} 条评论 -> {fn}')
            saved += 1
        except PermissionError:
            alt = os.path.join(SPLIT_DIR, f'{safe_name(name)}_new.xlsx')
            sub.to_excel(alt, index=False, engine="openpyxl")
            print(f'文件占用，改存 -> {alt}')

    print(f'完成，成功输出 {saved} 个文件。')


if __name__ == '__main__':
    split_hotel_comments()


