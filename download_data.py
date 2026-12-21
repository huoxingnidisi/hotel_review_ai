"""下载 ChnSentiCorp 酒店评论数据集。"""
from pathlib import Path
import requests
URL = ("https://raw.githubusercontent.com/SophonPlus/ChineseNlpCorpus/"
       "master/datasets/ChnSentiCorp_htl_all/ChnSentiCorp_htl_all.csv")
OUT = Path("data/raw/hotel_reviews.csv")
def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print("开始下载酒店评论数据集……")
    try:
        response = requests.get(URL, timeout=60)
        response.raise_for_status()
        if len(response.content) < 1000:
            raise RuntimeError("下载内容异常，请检查数据集地址或手动下载。")
        OUT.write_bytes(response.content)
        print(f"下载完成：{OUT}（{len(response.content)} bytes）")
    except Exception as exc:
        raise SystemExit(f"下载失败：{exc}\n请手动下载：{URL}\n并将 CSV 文件放到：{OUT}")
if __name__ == "__main__":
    main()
