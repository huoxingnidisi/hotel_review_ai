"""命令行测试一条酒店评论。"""
import sys
import joblib
MODEL_PATH="artifacts/sentiment_model.joblib"
def main():
    if len(sys.argv)<2:
        print('用法：python predict.py "房间很干净，服务很好。"'); raise SystemExit(1)
    model=joblib.load(MODEL_PATH); text=" ".join(sys.argv[1:])
    label=int(model.predict([text])[0]); probability=model.predict_proba([text])[0]
    print(f"情感分类：{'正向' if label==1 else '负向'}")
    print(f"模型置信度：{float(max(probability)):.2%}")
if __name__=="__main__": main()
