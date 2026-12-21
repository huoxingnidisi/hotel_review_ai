"""清洗评论，并按 8:1:1 划分训练集、验证集和测试集。"""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
SOURCE = Path("data/raw/hotel_reviews.csv")
OUT_DIR = Path("data/processed")
def read_csv(path):
    last_error = None
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try: return pd.read_csv(path, encoding=encoding)
        except Exception as exc: last_error = exc
    raise RuntimeError(f"无法读取 CSV 文件：{last_error}")
def main():
    if not SOURCE.exists(): raise SystemExit("找不到数据集，请先运行：python download_data.py")
    df = read_csv(SOURCE)
    if not {"label", "review"}.issubset(df.columns): raise SystemExit("数据集必须包含 label 和 review 两列。")
    df = df[["label", "review"]].dropna().copy()
    df["review"] = df["review"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce")
    df = df.dropna(subset=["label"])
    df = df[df["label"].isin([0, 1])]
    df = df[df["review"].str.len() > 0].drop_duplicates(subset="review").reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    if df["label"].nunique() != 2 or df["label"].value_counts().min() < 3:
        raise SystemExit("有效数据不足，无法进行分层划分。")
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
    valid_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42, stratify=temp_df["label"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(OUT_DIR / "train.csv", index=False, encoding="utf-8-sig")
    valid_df.to_csv(OUT_DIR / "valid.csv", index=False, encoding="utf-8-sig")
    test_df.to_csv(OUT_DIR / "test.csv", index=False, encoding="utf-8-sig")
    print(f"清洗后总样本数：{len(df)}")
    print(f"训练集：{len(train_df)}，验证集：{len(valid_df)}，测试集：{len(test_df)}")
    print("标签统计（0=负向，1=正向）：")
    print(df["label"].value_counts().sort_index().to_string())
if __name__ == "__main__": main()
