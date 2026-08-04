from __future__ import annotations

import requests
from typing import Optional


def detect_context_length(
    base_url: str,
    model_name: Optional[str] = None,
    timeout_seconds: int = 2,
) -> int:
    """
    从多种 OpenAI 兼容 server 探测模型的 context_length。
    优先级：
      1. vLLM 风格：/v1/models 里的 max_model_len
      2. llama.cpp：/props 里的 n_ctx
      3. Ollama：/api/show 里的 context_length
      4. 默认值：4096
    """
    base = base_url.rstrip("/")

    # 1. 尝试 vLLM 风格的 /v1/models
    try:
        models_url = base.rstrip("v1") + "v1/models"
        resp = requests.get(models_url, timeout=timeout_seconds)
        if resp.status_code == 200:
            data = resp.json()
            for m in data.get("data", []):
                max_len = m.get("max_model_len")
                if max_len:
                    return int(max_len)
    except Exception:
        pass

    # 2. 尝试 llama.cpp 的 /props
    try:
        props_url = base.rstrip("v1").rstrip("/") + "/props"
        resp = requests.get(props_url, timeout=timeout_seconds)
        if resp.status_code == 200:
            data = resp.json()
            dgs = data.get("default_generation_settings")
            if dgs and "n_ctx" in dgs:
                return int(dgs["n_ctx"])
    except Exception:
        pass

    # 3. 尝试 Ollama 的 /api/show
    try:
        import os
        ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        show_url = ollama_host.rstrip("/") + "/api/show"
        payload = {"name": model_name or "current"}
        resp = requests.post(show_url, json=payload, timeout=timeout_seconds)
        if resp.status_code == 200:
            data = resp.json()
            ctx = data.get("model_info", {}).get("context_length")
            if ctx:
                return int(ctx)
    except Exception:
        pass

    # 4. 默认值
    return 4096