"""Tool definitions and execution for LLM function calling.

Each tool is an OpenAI-compatible function definition.
Execution is dispatched via execute_tool_call().
"""

import json

from executor import run_command
from file_reader import read_file_with_summarization

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "exec_command",
            "description": "执行 shell 命令并返回输出。用于运行代码、检查文件内容、系统操作等。",
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {
                        "type": "string",
                        "description": "要执行的 shell 命令",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "超时秒数（默认 30）",
                        "default": 30,
                    },
                },
                "required": ["cmd"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取本地文件。大文件会自动使用滑动窗口 + 分层摘要压缩以适配上下文窗口。",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "文件路径（绝对或相对路径）",
                    },
                },
                "required": ["path"],
            },
        },
    },
]


def _format_exec_result(result) -> str:
    output = result.stdout
    if result.stderr:
        output += f"\n--- stderr ---\n{result.stderr}"
    if result.returncode != 0:
        output += f"\n(exit code: {result.returncode})"
    return output


def execute_tool_call(
    tc: dict,
    client=None,
    max_context_tokens: int = 8000,
) -> str:
    """Execute a single tool call and return the result string.

    Args:
        tc: Tool call dict from the API response, with keys:
            {"id", "type", "function": {"name", "arguments"}}
        client: RawLLMClient instance (required by read_file).
        max_context_tokens: Max context tokens (required by read_file).

    Returns:
        Result string to be sent back as a tool message.
    """
    name = tc["function"]["name"]
    try:
        args = json.loads(tc["function"]["arguments"])
    except json.JSONDecodeError as e:
        return f"Error parsing arguments: {e}"

    if name == "exec_command":
        result = run_command(
            args["cmd"],
            timeout=args.get("timeout", 30),
        )
        return _format_exec_result(result)

    if name == "read_file":
        if client is None:
            return "Error: read_file requires an LLM client (not available)"
        try:
            content = read_file_with_summarization(
                args["path"],
                client,
                max_context_tokens,
            )
            return content
        except (FileNotFoundError, ValueError) as e:
            return f"Error: {e}"

    return f"Unknown tool: {name}"