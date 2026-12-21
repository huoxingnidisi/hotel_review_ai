"""训练轻量级情感分类模型：字符 TF-IDF + 逻辑回归。"""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
TRAIN=Path("data/processed/train.csv"); VALID=Path("data/processed/valid.csv")
MODEL_PATH=Path("artifacts/sentiment_model.joblib")
def main():
    if not TRAIN.exists() or not VALID.exists(): raise SystemExit("未找到处理后的数据，请先运行：python prepare_data.py")
    train_df=pd.read_csv(TRAIN).dropna(subset=["review","label"])
    valid_df=pd.read_csv(VALID).dropna(subset=["review","label"])
    model=Pipeline([("tfidf",TfidfVectorizer(analyzer="char",ngram_range=(1,2),max_features=30000)),
                    ("classifier",LogisticRegression(max_iter=1000,class_weight="balanced"))])
    print("开始训练轻量级文本分类模型……")
    model.fit(train_df["review"].astype(str),train_df["label"].astype(int))
    pred=model.predict(valid_df["review"].astype(str))
    acc=accuracy_score(valid_df["label"].astype(int),pred)
    f1=f1_score(valid_df["label"].astype(int),pred,average="macro")
    MODEL_PATH.parent.mkdir(parents=True,exist_ok=True); joblib.dump(model,MODEL_PATH)
    metrics={"validation_accuracy":float(acc),"validation_macro_f1":float(f1),
             "train_samples":int(len(train_df)),"validation_samples":int(len(valid_df))}
    Path("results").mkdir(exist_ok=True)
    Path("results/validation_metrics.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"验证集 Accuracy：{acc:.4f}"); print(f"验证集 Macro-F1：{f1:.4f}"); print(f"模型已保存：{MODEL_PATH}")
if __name__=="__main__": main()
