"""在同一数据划分与 TF-IDF 特征下比较三种情感分类器。"""
from __future__ import annotations
import json,platform,time
from pathlib import Path
import joblib,pandas as pd,sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix,f1_score,precision_score,recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
DATA_DIR=Path("data/processed"); RESULT_DIR=Path("results"); MODEL_PATH=Path("artifacts/sentiment_model.joblib")
def load_split(name):
    path=DATA_DIR/f"{name}.csv"
    if not path.exists(): raise FileNotFoundError(f"找不到 {path}，请先运行 python prepare_data.py")
    frame=pd.read_csv(path).dropna(subset=["review","label"])
    return frame["review"].astype(str),frame["label"].astype(int)
def calculate_metrics(y_true,y_pred):
    return {"accuracy":float(accuracy_score(y_true,y_pred)),
      "precision_macro":float(precision_score(y_true,y_pred,average="macro",zero_division=0)),
      "recall_macro":float(recall_score(y_true,y_pred,average="macro",zero_division=0)),
      "f1_macro":float(f1_score(y_true,y_pred,average="macro",zero_division=0)),
      "precision_weighted":float(precision_score(y_true,y_pred,average="weighted",zero_division=0)),
      "recall_weighted":float(recall_score(y_true,y_pred,average="weighted",zero_division=0)),
      "f1_weighted":float(f1_score(y_true,y_pred,average="weighted",zero_division=0)),
      "confusion_matrix":confusion_matrix(y_true,y_pred,labels=[0,1]).tolist()}
def main():
    X_train,y_train=load_split("train"); X_valid,y_valid=load_split("valid"); X_test,y_test=load_split("test")
    vectorizer=TfidfVectorizer(analyzer="char",ngram_range=(1,2),max_features=30000)
    start=time.perf_counter(); X_train_vec=vectorizer.fit_transform(X_train); X_valid_vec=vectorizer.transform(X_valid); X_test_vec=vectorizer.transform(X_test)
    vectorize_seconds=time.perf_counter()-start
    classifiers={"LogisticRegression":LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42),
      "MultinomialNB":MultinomialNB(alpha=1.0),"LinearSVC":LinearSVC(class_weight="balanced",random_state=42)}
    result={"environment":{"python":platform.python_version(),"scikit_learn":sklearn.__version__,"pandas":pd.__version__,"joblib":joblib.__version__},
      "data":{"train_samples":int(len(y_train)),"validation_samples":int(len(y_valid)),"test_samples":int(len(y_test)),
      "test_label_counts":{str(int(k)):int(v) for k,v in y_test.value_counts().sort_index().items()}},
      "tfidf":{"analyzer":"char","ngram_range":[1,2],"max_features":30000,"vocabulary_size":int(len(vectorizer.vocabulary_)),"transform_seconds":round(vectorize_seconds,4)},"models":{}}
    for name,classifier in classifiers.items():
        start=time.perf_counter(); classifier.fit(X_train_vec,y_train); train_seconds=time.perf_counter()-start
        start=time.perf_counter(); valid_pred=classifier.predict(X_valid_vec); test_pred=classifier.predict(X_test_vec); predict_seconds=time.perf_counter()-start
        result["models"][name]={"validation":calculate_metrics(y_valid,valid_pred),"test":calculate_metrics(y_test,test_pred),
          "train_seconds":round(train_seconds,4),"valid_and_test_predict_seconds":round(predict_seconds,4)}
        if name=="LogisticRegression":
            MODEL_PATH.parent.mkdir(parents=True,exist_ok=True); joblib.dump(Pipeline([("tfidf",vectorizer),("classifier",classifier)]),MODEL_PATH)
            report=classification_report(y_test,test_pred,labels=[0,1],target_names=["负向","正向"],digits=4,zero_division=0)
            RESULT_DIR.mkdir(parents=True,exist_ok=True)
            (RESULT_DIR/"test_report.txt").write_text("最终系统分类器：Logistic Regression\n"+f"测试集 Accuracy：{accuracy_score(y_test,test_pred):.4f}\n\n分类报告：\n{report}\n混淆矩阵（行=真实类别，列=预测类别；顺序为负向、正向）：\n"+str(confusion_matrix(y_test,test_pred,labels=[0,1]))+"\n",encoding="utf-8")
            (RESULT_DIR/"validation_metrics.json").write_text(json.dumps({"validation_accuracy":result["models"][name]["validation"]["accuracy"],"validation_macro_f1":result["models"][name]["validation"]["f1_macro"],"train_samples":len(y_train),"validation_samples":len(y_valid)},ensure_ascii=False,indent=2),encoding="utf-8")
    RESULT_DIR.mkdir(parents=True,exist_ok=True)
    (RESULT_DIR/"model_comparison.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print("模型对比完成（以下为独立测试集结果）")
    for name,values in result["models"].items():
        m=values["test"]; print(f"{name:18s} Accuracy={m['accuracy']:.4f} Macro-F1={m['f1_macro']:.4f} 训练时间={values['train_seconds']:.4f}s")
    print(f"结果已保存到：{RESULT_DIR}；系统模型已保存到：{MODEL_PATH}")
if __name__=="__main__": main()
