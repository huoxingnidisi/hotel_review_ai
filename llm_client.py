"""调用 OpenAI 兼容格式的大模型接口。"""
import os
import requests
from dotenv import load_dotenv
load_dotenv()

def generate_reply(review: str, style: str, length: str, sentiment: str | None = None) -> str:
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    base_url = os.getenv("OPENAI_BASE_URL", "").strip().rstrip("/")
    model = os.getenv("OPENAI_MODEL", "").strip()
    if not api_key or not base_url or not model:
        raise RuntimeError("请先将 .env.sample 复制为 .env，并填写 API Key、Base URL 和模型名称。")
    if sentiment:
        context = f"本地情感分类模型判断该评论为：{sentiment}。请将此结果作为辅助信息，并结合评论原文判断。"
    else:
        context = "请仅根据评论原文判断顾客情绪，不要假设任何未提供的事实。"
    system_prompt = ("你是一名酒店客服回复助手。请针对顾客评论撰写自然、得体的商家回复。"
        "不要编造酒店已经采取的措施，不要承诺未经确认的赔偿或整改，不要泄露个人信息。只输出可直接发送给顾客的回复，不要解释你的推理过程。")
    user_prompt = f"顾客评论：{review}\n{context}\n回复风格：{style}\n回复长度：{length}\n请生成一段适合酒店官方账号发布的回复。"
    response = requests.post(f"{base_url}/chat/completions", headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}, json={"model": model, "messages": [{"role":"system","content":system_prompt},{"role":"user","content":user_prompt}],"temperature":0.7}, timeout=90)
    response.raise_for_status()
    data = response.json()
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"大模型接口返回格式不符合预期：{data}") from exc
