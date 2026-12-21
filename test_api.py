"""使用本地 .env 配置测试 OpenAI 兼容 API。"""
import os,sys,requests
from dotenv import load_dotenv
def main():
    load_dotenv()
    api_key=os.getenv("OPENAI_API_KEY","").strip()
    base_url=os.getenv("OPENAI_BASE_URL","").strip().rstrip("/")
    model=os.getenv("OPENAI_MODEL","").strip()
    missing=[n for n,v in (("OPENAI_API_KEY",api_key),("OPENAI_BASE_URL",base_url),("OPENAI_MODEL",model)) if not v]
    if missing: print("请在 .env 中配置："+", ".join(missing)); return 1
    url=f"{base_url}/chat/completions"
    payload={"model":model,"messages":[{"role":"system","content":"你是一个酒店客服助手，请用中文简短、礼貌地回复顾客。"},{"role":"user","content":"顾客评论：房间很干净，前台服务热情。请生成一句简短的感谢回复。"}],"max_tokens":200}
    print(f"测试接口：{url}；模型：{model}")
    try:
        response=requests.post(url,headers={"Authorization":f"Bearer {api_key}","Content-Type":"application/json"},json=payload,timeout=60)
        if not response.ok: print(f"请求失败（HTTP {response.status_code}）：{response.text[:1500]}"); return 1
        data=response.json(); answer=data["choices"][0]["message"].get("content")
        if not answer: print("接口已响应，但没有返回文本内容。"); return 1
        print("API 连接成功，示例回复：\n"); print(answer.strip()); return 0
    except requests.RequestException as exc: print(f"网络或请求错误：{exc}"); return 1
if __name__=="__main__": sys.exit(main())
