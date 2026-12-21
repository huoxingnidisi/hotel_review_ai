"""Streamlit 页面：比较大模型单独生成与小模型辅助生成。"""
from pathlib import Path
import joblib
import streamlit as st
from llm_client import generate_reply

MODEL_PATH = Path("artifacts/sentiment_model.joblib")
st.set_page_config(page_title="酒店评论智能回复助手", page_icon="🏨", layout="centered")
st.title("🏨 酒店评论智能回复助手")
st.caption("轻量级情感分类模型 + 大语言模型")
st.write("输入一条酒店评论，选择生成模式和回复风格，系统会生成一条参考回复。")
review = st.text_area("顾客评论", placeholder="例如：房间卫生很好，前台服务热情，下次还会选择这家酒店。", height=130)
mode = st.radio("生成模式", ["仅使用大模型", "小模型辅助 + 大模型"], horizontal=True, help="可切换两种模式，便于观察小模型提供情感标签后是否改善回复。")
style = st.selectbox("回复风格", ["正式诚恳", "亲切自然", "简洁专业"])
length = st.selectbox("回复长度", ["简短", "标准"])
if st.button("分析并生成回复", type="primary", use_container_width=True):
    if not review.strip():
        st.warning("请先输入一条评论。")
    else:
        sentiment = None
        if mode == "小模型辅助 + 大模型":
            if not MODEL_PATH.exists():
                st.error("尚未训练小模型。请依次运行 download_data.py、prepare_data.py 和 train.py。")
                st.stop()
            model = joblib.load(MODEL_PATH)
            label = int(model.predict([review])[0])
            probabilities = model.predict_proba([review])[0]
            confidence = float(max(probabilities))
            sentiment = "正向" if label == 1 else "负向"
            st.info(f"小模型判断：**{sentiment}**（置信度 {confidence:.1%}）")
        try:
            with st.spinner("正在生成回复……"):
                answer = generate_reply(review, style, length, sentiment)
            st.subheader("生成的商家回复")
            st.write(answer)
            st.caption(f"生成模式：{mode}；风格：{style}；长度：{length}")
        except Exception as exc:
            st.error(f"生成失败：{exc}")
with st.expander("使用说明"):
    st.markdown("1. 先完成数据下载、处理和模型训练。\n2. 配置 `.env` 中的大模型 API 信息。\n3. 运行 `streamlit run app.py`。\n4. 可分别选择两种生成模式，比较输出差异。")
