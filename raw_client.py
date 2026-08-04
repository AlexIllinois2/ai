import json

import requests

from . import config


class RawLLMClient:
    def __init__(self, base_url: str | None = None, timeout: int = 120) -> None:
        self.base_url = (base_url or config.BASE_URL).rstrip("/")
        self.api_key = config.API_KEY
        self.timeout = timeout

    def chat(self, messages: list[dict], stream: bool = True, **kwargs) -> str:
        """Non-streaming convenience: returns full response string.
        For reasoning_content, it is also extracted and printed."""
        if not stream:
            payload = {
                "model": config.MODEL or "",
                "messages": messages,
                "stream": False,
                **kwargs,
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }
            url = f"{self.base_url}/chat/completions"
            resp = requests.post(url, json=payload, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]
            # Print reasoning_content if present
            reasoning = msg.get("reasoning_content")
            if reasoning:
                print(f"[思考过程] {reasoning}")
                print("---")
            return msg["content"] or ""

        # streaming — collect all chunks
        chunks = list(self.chat_stream(messages, **kwargs))
        return "".join(c for t, c in chunks if t == "content")

    def chat_stream(self, messages: list[dict], **kwargs):
        """Streaming generator: yields (type, text) tuples.
        type is 'reasoning' for thinking process, 'content' for final answer."""
        payload = {
            "model": config.MODEL or "",
            "messages": messages,
            "stream": True,
            **kwargs,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        url = f"{self.base_url}/chat/completions"

        try:
            response = requests.post(
                url, json=payload, headers=headers, stream=True, timeout=self.timeout
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if not line:
                    continue
                decoded = line.decode("utf-8")
                if not decoded.startswith("data: "):
                    continue
                data_str = decoded[6:]
                if data_str.strip() == "[DONE]":
                    break
                try:
                    data = json.loads(data_str)
                    if "choices" in data and len(data["choices"]) > 0:
                        delta = data["choices"][0].get("delta", {})
                        reasoning = delta.get("reasoning_content")
                        content = delta.get("content")
                        if reasoning:
                            yield ("reasoning", reasoning)
                        if content:
                            yield ("content", content)
                except json.JSONDecodeError:
                    continue
        except requests.exceptions.RequestException as e:
            yield ("error", f"[ERROR: {e}]")
        finally:
            if "response" in locals():
                response.close()