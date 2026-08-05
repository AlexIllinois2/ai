import json

import requests

import config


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

    def chat_stream(self, messages: list[dict], tools: list | None = None, **kwargs):
        """Streaming generator: yields (type, text) tuples.

        type is one of:
          - 'reasoning' — thinking process text
          - 'content'   — final answer text
          - 'tool_calls' — finish_reason=tool_calls, text is list of tool call dicts
          - 'progress'  — non-standard server progress/metadata (dict or str)
          - 'error'     — error message
        """
        payload = {
            "model": config.MODEL or "",
            "messages": messages,
            "stream": True,
            **kwargs,
        }
        if tools:
            payload["tools"] = tools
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

            # Accumulate tool_calls across streaming chunks (keyed by index)
            tool_calls_acc: dict[int, dict] = {}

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
                except json.JSONDecodeError:
                    continue

                # Progress / timing info (may coexist with choices)
                if "timings" in data or "prompt_progress" in data:
                    yield ("progress", data)

                # Non-standard metadata (no "choices" key)
                if "choices" not in data:
                    continue

                if len(data["choices"]) > 0:
                    delta = data["choices"][0].get("delta", {})
                    finish_reason = data["choices"][0].get("finish_reason")

                    # Tool calls — accumulate by index across chunks
                    if "tool_calls" in delta:
                        for tc_delta in delta["tool_calls"]:
                            idx = tc_delta["index"]
                            if idx not in tool_calls_acc:
                                tool_calls_acc[idx] = {
                                    "id": "",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                }
                            acc = tool_calls_acc[idx]
                            if "id" in tc_delta:
                                acc["id"] = tc_delta["id"]
                            if "type" in tc_delta:
                                acc["type"] = tc_delta["type"]
                            if "function" in tc_delta:
                                fn = tc_delta["function"]
                                if "name" in fn:
                                    acc["function"]["name"] += fn["name"]
                                if "arguments" in fn:
                                    acc["function"]["arguments"] += fn["arguments"]

                    # Reasoning and content (mutually exclusive with tool_calls)
                    reasoning = delta.get("reasoning_content")
                    content = delta.get("content")
                    if reasoning:
                        yield ("reasoning", reasoning)
                    if content:
                        yield ("content", content)

                    # Finish reason
                    if finish_reason == "tool_calls":
                        yield ("tool_calls", list(tool_calls_acc.values()))
                        return
        except requests.exceptions.RequestException as e:
            yield ("error", f"[ERROR: {e}]")
        finally:
            if "response" in locals():
                response.close()