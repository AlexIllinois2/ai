"""Sliding window + hierarchical summarization for reading large files.

Usage:
    from file_reader import read_file_with_summarization
    content = read_file_with_summarization(path, client, config.get_max_context_tokens())

If the file fits within the token budget, it is returned as raw text.
Otherwise, sliding window summarization and hierarchical compression are used
to produce a concise summary that fits within the budget.
"""

import os

import tiktoken

from raw_client import RawLLMClient

_ENC = tiktoken.get_encoding("cl100k_base")

_SUMMARIZE_CHUNK_PROMPT = (
    "你是文件内容摘要助手。将以下文件内容压缩为简洁摘要。\n"
    "保留：\n"
    "- 关键数据结构、类、函数签名及其用途\n"
    "- 重要配置值、常量、环境变量\n"
    "- 关键逻辑流程、业务规则、算法\n"
    "- 文件结构与组织方式\n"
    "省略明显模板代码、重复注释、琐碎细节。\n"
    "使用紧凑要点形式（- 项）。保持事实性，不要添加原文没有的信息。\n"
    "用与内容相同的语言回答。\n\n"
    "```\n{content}\n```"
)

_COMBINE_PROMPT = (
    "以下是同一文件不同部分的摘要，合并为一份连贯的完整摘要。\n"
    "去除冗余，保留所有独特信息，维持整体结构。\n"
    "如果不同部分有矛盾，指出矛盾。\n\n"
    "{combined}"
)


def count_tokens(text: str) -> int:
    return len(_ENC.encode(text))


def _split_windows(content: str, max_window_tokens: int, overlap_ratio: float = 0.1) -> list[str]:
    """Split content into overlapping token windows on line boundaries."""
    lines = content.splitlines(keepends=True)
    windows: list[str] = []
    start = 0

    while start < len(lines):
        window_lines: list[str] = []
        token_count = 0
        for i in range(start, len(lines)):
            line_tokens = count_tokens(lines[i])
            if token_count + line_tokens > max_window_tokens and window_lines:
                break
            window_lines.append(lines[i])
            token_count += line_tokens

        if not window_lines:
            # Single line exceeds budget — force include it
            window_lines = [lines[start]]

        windows.append("".join(window_lines))

        if start + len(window_lines) >= len(lines):
            break

        # Slide: overlap by keeping last N lines
        overlap = max(1, int(len(window_lines) * overlap_ratio))
        start = start + len(window_lines) - overlap

    return windows


def _summarize_chunk(client: RawLLMClient, chunk: str, max_window: int) -> str:
    """Summarize a single chunk using the LLM."""
    # Safety: truncate if chunk is still too large for the prompt
    if count_tokens(chunk) > int(max_window * 0.9):
        encoded = _ENC.encode(chunk)[: int(max_window * 0.9)]
        chunk = _ENC.decode(encoded)

    messages = [
        {"role": "system", "content": "你是精确的文件摘要助手。"},
        {"role": "user", "content": _SUMMARIZE_CHUNK_PROMPT.format(content=chunk)},
    ]
    try:
        return client.chat(
            messages, stream=False, chat_template_kwargs={"enable_thinking": False}
        )
    except Exception as e:
        return f"[summarization error: {e}]"


def _hierarchical_summarize(
    client: RawLLMClient,
    chunks: list[str],
    budget: int,
    max_window: int,
) -> str:
    """Recursively compress summaries until they fit within budget."""
    combined = "\n\n---\n\n".join(
        f"### 部分 {i+1}\n{s}" for i, s in enumerate(chunks)
    )
    if count_tokens(combined) <= budget:
        return combined

    # Batch chunks into groups that fit within max_window * 0.5
    batch_max = int(max_window * 0.5)
    batches: list[list[str]] = []
    current_batch: list[str] = []
    current_tokens = 0

    for c in chunks:
        ct = count_tokens(c)
        if current_tokens + ct > batch_max and current_batch:
            batches.append(current_batch)
            current_batch = [c]
            current_tokens = ct
        else:
            current_batch.append(c)
            current_tokens += ct

    if current_batch:
        batches.append(current_batch)

    # Summarize each batch
    new_summaries: list[str] = []
    for batch in batches:
        batch_text = "\n\n---\n\n".join(
            f"### 子部分 {j+1}\n{s}" for j, s in enumerate(batch)
        )
        summary = _summarize_chunk(client, batch_text, max_window)
        new_summaries.append(summary)

    # Recurse
    return _hierarchical_summarize(client, new_summaries, budget, max_window)


def read_file_with_summarization(
    path: str,
    client: RawLLMClient,
    max_context_tokens: int,
    budget_ratio: float = 0.4,
    overlap_ratio: float = 0.1,
) -> str:
    """Read a file, using sliding window + hierarchical summarization if needed.

    Args:
        path: Absolute or relative file path.
        client: LLM client for summarization.
        max_context_tokens: Maximum context window size.
        budget_ratio: Fraction of max_context_tokens to use for file content.
        overlap_ratio: Fraction of each window to overlap with the previous one.

    Returns:
        File content (raw if small, summarized if large).

    Raises:
        FileNotFoundError: File does not exist.
        ValueError: File is binary or is a directory.
    """
    if not os.path.isfile(path):
        if os.path.isdir(path):
            raise ValueError(f"Is a directory: {path}")
        raise FileNotFoundError(f"File not found: {path}")

    file_size = os.path.getsize(path)
    if file_size == 0:
        return "(empty file)"

    # Binary detection: check first 8KB for null bytes
    with open(path, "rb") as f:
        header = f.read(8192)
        if b"\x00" in header:
            raise ValueError(f"Binary file detected: {path}")

    # Read full content
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        content = f.read()

    budget = int(max_context_tokens * budget_ratio)
    total_tokens = count_tokens(content)

    if total_tokens <= budget:
        return content

    # Sliding window: split into overlapping chunks
    max_window = int(budget * 0.8)  # leave room for prompt + overhead
    windows = _split_windows(content, max_window, overlap_ratio)

    # First-level: summarize each window
    first_level: list[str] = []
    for w in windows:
        summary = _summarize_chunk(client, w, max_window)
        first_level.append(summary)

    # Check if combined fits
    combined = "\n\n".join(
        f"### 小节 {i+1}\n{s}" for i, s in enumerate(first_level)
    )
    if count_tokens(combined) <= budget:
        return combined

    # Hierarchical: recursively compress
    return _hierarchical_summarize(client, first_level, budget, max_window)