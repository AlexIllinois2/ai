import os


BASE_URL = os.getenv("MY_AGENT_BASE_URL", "http://localhost:8080/v1")
MODEL = os.getenv("MY_AGENT_MODEL", "")
API_KEY = os.getenv("MY_AGENT_API_KEY", "sk-noop")
SYSTEM_PROMPT = os.getenv(
    "MY_AGENT_SYSTEM_PROMPT",
    "你是一个专业助手。",
)

AUTOCOMPRESS_PERCENT = int(os.getenv("MY_AGENT_AUTOCOMPRESS_PERCENT", "85"))

# MAX_CONTEXT_TOKENS = int(os.getenv("MY_AGENT_MAX_CONTEXT_TOKENS", "8000"))
MAX_CONTEXT_TOKENS: int | None = None

def get_max_context_tokens() -> int:
    """优先用探测值，否则用环境变量或默认值。"""
    global MAX_CONTEXT_TOKENS
    if MAX_CONTEXT_TOKENS is not None:
        return MAX_CONTEXT_TOKENS

    # 尝试从环境变量读取
    env_val = os.getenv("MY_AGENT_MAX_CONTEXT_TOKENS", "")
    if env_val.isdigit():
        MAX_CONTEXT_TOKENS = int(env_val)
        return MAX_CONTEXT_TOKENS

    # 探测值在 cli 里设置，先返回默认值
    return 8000

def set_detected_context_length(value: int) -> None:
    global MAX_CONTEXT_TOKENS
    MAX_CONTEXT_TOKENS = value
