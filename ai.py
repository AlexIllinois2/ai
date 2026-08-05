#!/usr/bin/env python3

# -*- coding: utf-8 -*-

import os

from prompt_toolkit import prompt as pt_prompt
from prompt_toolkit.history import FileHistory

import config
from compressor import compress_history, should_compress
from detector import detect_context_length
from executor import run_command
from file_reader import count_tokens, read_file_with_summarization
from history import HistoryManager
from raw_client import RawLLMClient
from terminal import ESC, RawMode, read_key_nonblocking
from tools import TOOLS, execute_tool_call
from progress import Spinner
from utils import discover_server


def _fmt_progress(data: dict | str) -> str:
    """Format server progress/metadata into a short spinner message."""
    if isinstance(data, str):
        return data[:60]
    parts: list[str] = []

    # prompt_progress: {total, cache, processed, time_ms}
    if "prompt_progress" in data:
        pp = data["prompt_progress"]
        if isinstance(pp, dict) and pp.get("total", 0) > 0:
            pct = pp.get("processed", 0) / pp["total"]
            parts.append(f"{pct * 100:.0f}%")
            parts.append(f"{pp['processed']}/{pp['total']} tok")
        if pp.get("time_ms"):
            parts.append(f"{pp['time_ms'] / 1000:.1f}s")

    # timings: {prompt_n, prompt_ms, prompt_per_second, ...}
    if "timings" in data:
        t = data["timings"]
        if isinstance(t, dict):
            if t.get("prompt_per_second"):
                parts.append(f"{t['prompt_per_second']:.0f} tok/s")
            elif t.get("prompt_n") and t.get("prompt_ms", 0) > 0:
                parts.append(f"{t['prompt_n'] / (t['prompt_ms'] / 1000):.0f} tok/s")

    if not parts:
        # Fallback: top-level progress fields
        if "progress" in data:
            pct = data["progress"]
            if isinstance(pct, (int, float)):
                parts.append(f"{pct * 100:.0f}%" if pct <= 1 else f"{pct:.0f}%")
        if "n_tokens" in data:
            parts.append(f"{data['n_tokens']} tok")
        if "tokens_per_second" in data:
            parts.append(f"{data['tokens_per_second']:.0f} tok/s")

    if not parts:
        k = next(iter(data.keys()), "?")
        v = data[k]
        return f"{k}: {v}"[:60]
    return "Prompt processing: " + ", ".join(parts)


def handle_command(cmd: str, history: HistoryManager, client: RawLLMClient) -> bool:
    cmd = cmd.strip().lower()
    if cmd == "/quit":
        print("Bye.")
        return False
    if cmd == "/reset":
        history.messages = [history.messages[0]]
        print("Context reset.")
        return True
    if cmd == "/compress":
        before = history.estimate_tokens()
        done = compress_history(client, history, verbose=True)
        after = history.estimate_tokens()
        if done:
            print(f"Compressed: {before} -> {after} tokens.")
        else:
            print(f"No compression performed ({before} tokens).")
        print(history.get_usage_str())
        return True
    if cmd == "/status":
        print(f"BASE_URL={config.BASE_URL}")
        print(f"MODEL={config.MODEL or '<auto>'}")
        print(f"MAX_CONTEXT_TOKENS={config.get_max_context_tokens()}")
        print(f"AUTOCOMPRESS_PERCENT={config.AUTOCOMPRESS_PERCENT}%")
        print(history.get_usage_str())
        return True
    print("Unknown command. Available: /quit /reset /compress /status")
    return True


def main() -> None:
    base_url = discover_server()
    client = RawLLMClient(base_url=base_url)
    history = HistoryManager(config.SYSTEM_PROMPT)
    detected = detect_context_length(base_url, config.MODEL or None)
    config.set_detected_context_length(detected)

    # prompt_toolkit 提供行编辑 + bracketed paste（多行粘贴不拆行）+ 历史持久化
    pt_history = FileHistory(os.path.expanduser("~/.my_agent_history"))

    thinking_enabled = False
    print("My agent CLI. Type /quit to exit. Prefix /tk to toggle thinking mode.")
    print("Press ESC during generation to abort.")
    print(f"[thinking: OFF] {history.get_usage_str()}")

    while True:
        try:
            user_input = pt_prompt("User> ", history=pt_history, multiline=False).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break

        if not user_input:
            continue

        # 命令仅在单行输入时识别，避免多行粘贴（含 / 开头的内容）被误判为命令
        # /tk prefix: toggle thinking mode, then use rest as message
        if user_input.startswith("/tk") and "\n" not in user_input:
            thinking_enabled = not thinking_enabled
            rest = user_input[3:].strip()
            tag = "ON" if thinking_enabled else "OFF"
            print(f"[thinking: {tag}] {history.get_usage_str()}")
            if not rest:
                continue
            user_input = rest
        elif user_input.startswith("/") and "\n" not in user_input:
            if not handle_command(user_input, history, client):
                break
            continue

        # /exec <shell command>: execute and add output to context
        if user_input.startswith("/exec ") and "\n" not in user_input:
            cmd = user_input[6:].strip()
            if not cmd:
                print("Usage: /exec <shell command>")
                continue
            result = run_command(cmd)
            output = f"[shell: `{cmd}`]\n```\n{result.stdout}"
            if result.stderr:
                output += f"\n--- stderr ---\n{result.stderr}"
            output += f"\n```\n(exit code: {result.returncode})"
            history.add_user(output)
            print(output)
            continue

        # /read <file_path>: read file with smart summarization, add to context
        if user_input.startswith("/read ") and "\n" not in user_input:
            path = user_input[6:].strip()
            if not path:
                print("Usage: /read <file_path>")
                continue
            try:
                content = read_file_with_summarization(
                    path, client, config.get_max_context_tokens()
                )
            except (FileNotFoundError, ValueError) as e:
                print(f"Error: {e}")
                continue
            output = f"[file: `{path}`]\n```\n{content}\n```"
            history.add_user(output)
            print(f"File '{path}' loaded ({count_tokens(content)} tokens).")
            continue

        if should_compress(history):
            before = history.estimate_tokens()
            compress_history(client, history)
            after = history.estimate_tokens()
            print(f"Context auto-compressed: {before} -> {after} tokens.")
            print(history.get_usage_str())

        history.add_user(user_input)

        # Tool loop: LLM 可以自主调用工具，结果回注后继续
        max_tool_rounds = 10
        full_response: list[str] = []
        aborted = False

        for _ in range(max_tool_rounds):
            in_reasoning = False
            round_content: list[str] = []
            tool_calls: list[dict] | None = None
            first_chunk = True
            spinner = Spinner("Processing prompt")
            spinner.start()

            with RawMode():
                for msg_type, text in client.chat_stream(
                    history.get_messages(),
                    tools=TOOLS,
                    chat_template_kwargs={"enable_thinking": thinking_enabled},
                ):
                    # Progress events — update spinner, don't stop it
                    if msg_type == "progress":
                        spinner.update(_fmt_progress(text))
                        continue
                    # 首 chunk 到达时停掉 spinner
                    if first_chunk:
                        spinner.stop()
                        first_chunk = False
                    # 非阻塞检测 ESC 中止
                    key = read_key_nonblocking()
                    if key == ESC:
                        print("\n[已中止生成]")
                        aborted = True
                        break
                    if msg_type == "tool_calls":
                        tool_calls = text
                        break
                    if msg_type == "reasoning":
                        if not in_reasoning:
                            print("[思考中] ", end="", flush=True)
                            in_reasoning = True
                        print(text, end="", flush=True)
                    elif msg_type == "content":
                        if in_reasoning:
                            print("\n---\n", end="", flush=True)
                            in_reasoning = False
                        if len(round_content) == 0 and len(full_response) == 0:
                            print("Assistant> ", end="", flush=True)
                        print(text, end="", flush=True)
                        round_content.append(text)
                    elif msg_type == "error":
                        print(f"\n{text}")
                        break
                else:
                    # for 循环正常结束（无 break）— 空流，停掉 spinner
                    if first_chunk:
                        spinner.stop()

            if aborted:
                break

            if tool_calls:
                for tc in tool_calls:
                    name = tc["function"]["name"]
                    args_preview = tc["function"]["arguments"][:100]
                    print(f"\n[Tool: {name}({args_preview}...)]")
                    result = execute_tool_call(
                        tc,
                        client=client,
                        max_context_tokens=config.get_max_context_tokens(),
                    )
                    preview = result[:200].replace("\n", " ")
                    print(f"[Result: {preview}{'...' if len(result) > 200 else ''}]")
                    # 回注到历史
                    history.add_tool_call(
                        {"role": "assistant", "content": None, "tool_calls": [tc]}
                    )
                    history.add_tool_result(tc["id"], result)
                continue  # 下一轮，带上工具结果

            # 无 tool_calls — 正常内容响应
            full_response.extend(round_content)
            break

        print()
        if not aborted and full_response:
            history.add_assistant("".join(full_response))
        mode = "ON" if thinking_enabled else "OFF"
        print(f"[thinking: {mode}] {history.get_usage_str()}")


if __name__ == "__main__":
    main()
