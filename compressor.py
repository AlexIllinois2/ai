from . import config
from .history import HistoryManager, _num_tokens_from_messages
from .raw_client import RawLLMClient

_SUMMARY_INSTRUCTION = (
    "你是对话摘要助手。将以下早期对话压缩为极简摘要。\n"
    "规则：\n"
    "1. 只保留关键决策、结论、事实、用户明确偏好；\n"
    "2. 省略寒暄、过程、重复内容、代码细节、已废弃的中间方案；\n"
    "3. 用紧凑要点形式（- 项），不要分段铺陈；\n"
    "4. 不超过 200 字。"
)


def summarize_messages(client: RawLLMClient, messages: list[dict]) -> str:
    summary_messages = [
        {"role": "system", "content": _SUMMARY_INSTRUCTION},
        {
            "role": "user",
            "content": "\n\n".join(
                f"{m['role']}: {m['content']}"
                for m in messages
                if m["role"] in ("user", "assistant")
            ),
        },
    ]
    return client.chat(
        summary_messages,
        stream=False,
        chat_template_kwargs={"enable_thinking": False},
    )


def should_compress(history: HistoryManager) -> bool:
    if config.AUTOCOMPRESS_PERCENT <= 0:
        return False
    used = history.estimate_tokens()
    limit = config.get_max_context_tokens()
    if limit <= 0:
        return False
    return used >= limit * config.AUTOCOMPRESS_PERCENT / 100


def _select_recent_by_token_budget(
    msgs: list[dict], budget_tokens: int
) -> tuple[list[dict], list[dict]]:
    """从末尾往前累加消息到 token 预算，返回 (older, recent)。

    older 是被压缩的旧消息，recent 是保留原文的最近消息。
    至少保留最后一条，保证上下文连续。
    """
    recent: list[dict] = []
    used = 0
    for i in range(len(msgs) - 1, -1, -1):
        t = _num_tokens_from_messages([msgs[i]])
        if used + t > budget_tokens and recent:
            break
        recent.insert(0, msgs[i])
        used += t
    split_idx = len(msgs) - len(recent)
    older = msgs[:split_idx]
    return older, recent


def compress_history(
    client: RawLLMClient,
    history: HistoryManager,
    keep_last_n: int = 4,
    recent_token_ratio: float = 0.3,
    verbose: bool = False,
) -> bool:
    """压缩历史。返回是否实际执行了压缩。

    recent 预算基于当前对话实际 token 量（而非 max_context），
    这样无论上下文窗口是 8K 还是 128K，压缩比例都稳定。
    recent_token_ratio: recent 部分占当前对话 body 的比例上限。
    不按消息条数拦截——条数少但单条很长（如代码）也应当能压缩。
    """
    msgs = history.messages
    if len(msgs) < 2:  # 至少 system + 1 body
        if verbose:
            print(f"[compress] 跳过: 无对话内容 ({len(msgs)} msgs)")
        return False
    system_msg = msgs[0]
    body = msgs[1:]  # exclude system

    # Token budget for recent, based on actual body size (not max_context)
    body_tokens = _num_tokens_from_messages(body)
    recent_budget = int(body_tokens * recent_token_ratio)

    older, recent = _select_recent_by_token_budget(body, recent_budget)

    if verbose:
        print(
            f"[compress] body={len(body)} msgs/{body_tokens} tokens, "
            f"budget={recent_budget}, older={len(older)}, recent={len(recent)}"
        )

    # 若 token 预算把全部 body 都当 recent（对话短或预算大），
    # 或最后一条消息过大导致 older 极小，则调整切分策略。
    if not older:
        if len(body) >= 2:
            recent = body[-1:]
            older = body[:-1]
            if verbose:
                print(f"[compress] 强制保留最后 1 条: older={len(older)}, recent={len(recent)}")
        else:
            # 只有 1 条 body，全部压缩
            older = body
            recent = []
            if verbose:
                print(f"[compress] 全部压缩 (单条 body): older={len(older)}, recent=0")
    else:
        # older 非空但 token 量极小（最后一条消息占了绝大部分），
        # 压缩这么小的 older 毫无意义（摘要开销可能更大）。
        # 改为全部压缩，把大消息也纳入摘要。
        older_tokens_now = _num_tokens_from_messages(older)
        if older_tokens_now < body_tokens * 0.2:
            older = body
            recent = []
            if verbose:
                print(
                    f"[compress] older 太小 ({older_tokens_now}<{int(body_tokens*0.2)}), "
                    f"全部压缩: older={len(older)}, recent=0"
                )

    if not older:
        if verbose:
            print("[compress] 跳过: 无旧消息可压缩")
        return False

    older_tokens = _num_tokens_from_messages(older)
    if verbose:
        print(f"[compress] 压缩 {len(older)} 条/{older_tokens} tokens 中...")

    summary_text = summarize_messages(client, older)

    summary_msg = {
        "role": "assistant",
        "content": f"<summary>{summary_text}</summary>",
    }
    history.messages = [system_msg, summary_msg] + recent

    if verbose:
        new_tokens = _num_tokens_from_messages(history.messages)
        print(
            f"[compress] 完成: {len(older)} 条 -> 摘要, "
            f"总量 {body_tokens + _num_tokens_from_messages([system_msg])} -> {new_tokens} tokens"
        )
    return True