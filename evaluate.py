"""使用独立测试集评估模型。"""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
MODEL=Path("artifacts/sentiment_model.joblib"); TEST=Path("data/processed/test.csv")
def main():
    if not MODEL.exists(): raise SystemExit("模型不存在，请先运行：python train.py")
    if not TEST.exists(): raise SystemExit("测试集不存在，请先运行：python prepare_data.py")
    model=joblib.load(MODEL); data=pd.read_csv(TEST).dropna(subset=["review","label"])
    y_true=data["label"].astype(int); y_pred=model.predict(data["review"].astype(str))
    report=classification_report(y_true,y_pred,labels=[0,1],target_names=["负向","正向"],digits=4)
    matrix=confusion_matrix(y_true,y_pred,labels=[0,1]); accuracy=accuracy_score(y_true,y_pred)
    Path("results").mkdir(exist_ok=True)
    Path("results/test_report.txt").write_text(f"测试集 Accuracy：{accuracy:.4f}\n\n分类报告：\n{report}\n\n混淆矩阵（行=真实，列=预测；顺序为负向、正向）：\n{matrix}\n",encoding="utf-8")
    print(f"测试集 Accuracy：{accuracy:.4f}"); print(report); print(matrix)
if __name__=="__main__": main()
