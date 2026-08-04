import tiktoken

from . import config

_ENC = tiktoken.get_encoding("cl100k_base")


def _num_tokens_from_messages(messages: list[dict]) -> int:
    num = 0
    for m in messages:
        content = m.get("content")
        if isinstance(content, str):
            num += len(_ENC.encode(content))
    return num


class HistoryManager:
    def __init__(self, system_prompt: str) -> None:
        self.messages: list[dict] = [
            {"role": "system", "content": system_prompt}
        ]

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_assistant(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text})

    def get_messages(self) -> list[dict]:
        return self.messages

    def estimate_tokens(self) -> int:
        return _num_tokens_from_messages(self.messages)

    def get_usage_str(self) -> str:
        return f"[ctx {self.estimate_tokens()}/{config.MAX_CONTEXT_TOKENS}]"