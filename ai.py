#!/usr/bin/env python3

# -*- coding: utf-8 -*-

import os

from prompt_toolkit import prompt as pt_prompt
from prompt_toolkit.history import FileHistory

import config
from compressor import compress_history, should_compress
from detector import detect_context_length
from history import HistoryManager
from raw_client import RawLLMClient
from terminal import ESC, RawMode, read_key_nonblocking
from utils import discover_server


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

        if should_compress(history):
            before = history.estimate_tokens()
            compress_history(client, history)
            after = history.estimate_tokens()
            print(f"Context auto-compressed: {before} -> {after} tokens.")
            print(history.get_usage_str())

        history.add_user(user_input)

        full_response: list[str] = []
        in_reasoning = False
        aborted = False
        # 生成阶段切到 cbreak 模式，检测 ESC 中止
        with RawMode():
            for msg_type, text in client.chat_stream(
                history.get_messages(),
                chat_template_kwargs={"enable_thinking": thinking_enabled},
            ):
                # 非阻塞检测 ESC
                key = read_key_nonblocking()
                if key == ESC:
                    print("\n[已中止生成]")
                    aborted = True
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
                    if len(full_response) == 0:
                        print("Assistant> ", end="", flush=True)
                    print(text, end="", flush=True)
                    full_response.append(text)
                elif msg_type == "error":
                    print(f"\n{text}")
                    break
        print()
        history.add_assistant("".join(full_response))
        mode = "ON" if thinking_enabled else "OFF"
        print(f"[thinking: {mode}] {history.get_usage_str()}")


if __name__ == "__main__":
    main()
