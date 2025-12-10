import base64
import re
import requests


class CloudLLM:
    """
    SiliconFlow LLM 客户端
    支持：
    - chat()：文本对话
    - chat_with_image()：多模态图文输入
    """

    def __init__(self, api_key: str):
        # 清洗 API Key（防止复制写入中文符号）
        api_key = api_key.strip()
        api_key = re.sub(r"[^\x00-\x7F]+", "", api_key)
        self.api_key = api_key

        # SiliconFlow OpenAI 兼容端点
        self.url = "https://api.siliconflow.cn/v1/chat/completions"

    def headers(self):
        """HTTP 请求头"""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    # ----------------------------------------------------------
    # 文本对话（自动转换为 SiliconFlow 兼容格式）
    # ----------------------------------------------------------
    def chat(self, model: str, messages: list, temperature=0.7, max_tokens=4096):
        sf_messages = []
        for m in messages:
            if isinstance(m["content"], str):
                sf_messages.append({
                    "role": m["role"],
                    "content": [
                        {
                            "type": "text",
                            "text": m["content"]
                        }
                    ]
                })
            else:
                sf_messages.append(m)

        payload = {
            "model": model,
            "messages": sf_messages,
            "stream": False,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.7,
            "top_k": 50,
            "enable_thinking": False,
            "thinking_budget": max_tokens,
            "response_format": {"type": "text"}
        }

        resp = requests.post(self.url, json=payload, headers=self.headers(), timeout=600)
        resp.raise_for_status()
        data = resp.json()

        return data["choices"][0]["message"]["content"]

    # ----------------------------------------------------------
    # 图片 + 文本 多模态输入
    # ----------------------------------------------------------
    def chat_with_image(self, model, prompt: str, image_bytes: bytes,
                        temperature=0.7, max_tokens=4096):

        b64 = base64.b64encode(image_bytes).decode()

        sf_messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"}
                    }
                ]
            }
        ]

        payload = {
            "model": model,
            "messages": sf_messages,
            "stream": False,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": 0.7,
        }

        resp = requests.post(self.url, json=payload, headers=self.headers(), timeout=600)
        resp.raise_for_status()

        return resp.json()["choices"][0]["message"]["content"]
