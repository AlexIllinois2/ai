# ai
> 简单、轻量的 LLM Agent 交互终端，适配兼容 OpenAI Chat Completions API 的服务（如 llama.cpp 的服务器），支持自动压缩上下文、内置工具调用（执行 shell 命令、读取本地文件）与流式输出。
---
## 主要特性
- 兼容 OpenAI Chat Completions API（默认指向本地 llama.cpp 服务器）
- 流式输出，可实时显示响应
- 支持推理过程（reasoning_content）显示
- 内置工具调用：
  - exec_command：执行 shell 命令并返回输出
  - read_file：读取本地文件，大文件自动使用滑动窗口+分层摘要压缩以适配上下文窗口
- 上下文管理：
  - 自动探测上下文窗口长度（可选）
  - 当上下文占用达到阈值时，支持手动/自动压缩历史对话
  - 基于文件持久化会话历史（prompt_toolkit FileHistory）
- 命令行指令：/quit、/reset、/compress、/status
- 配置通过环境变量灵活控制（BASE_URL、MODEL、API_KEY、SYSTEM_PROMPT、AUTOCOMPRESS_PERCENT 等）
---
## 环境要求
- Python >= 3.10
- uv（可选，用于依赖安装与管理）
---
## 安装
- 使用 uv（推荐）：
```bash
uv sync
```
- 或直接使用 pip（需确保使用 Python 3.10+）：
```bash
pip install -r requirements.txt
```
依赖项（见 pyproject.toml）：
- requests>=2.32.0
- tiktoken>=0.7.0
- prompt-toolkit>=3.0.53
---
## 配置
通过环境变量配置（通常在 .env 或 shell 中设置）：
- MY_AGENT_BASE_URL：服务端地址（默认 http://localhost:8080/v1）
- MY_AGENT_MODEL：模型名称（留空则由服务端决定）
- MY_AGENT_API_KEY：API Key（默认 sk-noop）
- MY_AGENT_SYSTEM_PROMPT：系统提示词（默认“你是一个专业助手。”）
- MY_AGENT_AUTOCOMPRESS_PERCENT：自动压缩阈值（百分比，默认 85）
- MY_AGENT_MAX_CONTEXT_TOKENS：上下文窗口上限（默认 8000；若启用探测则会被覆盖）
示例（bash）：
```bash
export MY_AGENT_BASE_URL="http://localhost:8080/v1"
export MY_AGENT_MODEL=""
export MY_AGENT_API_KEY="sk-noop"
export MY_AGENT_SYSTEM_PROMPT="你是一个专业助手。"
export MY_AGENT_AUTOCOMPRESS_PERCENT="85"
export MY_AGENT_MAX_CONTEXT_TOKENS="8000"
```
---
## 使用方法
### 启动交互终端
```bash
uv run python ai.py
```
或在安装依赖后：
```bash
python ai.py
```
### 交互指令
- 直接输入对话内容与 Agent 交互
- /quit：退出程序
- /reset：重置会话上下文（仅保留系统提示）
- /compress：手动触发上下文压缩
- /status：显示当前配置与上下文占用情况（BASE_URL、MODEL、MAX_CONTEXT_TOKENS、AUTOCOMPRESS_PERCENT、已用 token 等）
### 工具调用（Function Calling）
Agent 当前内置两个工具（OpenAI 兼容的 function definitions）：
- exec_command：执行 shell 命令并返回输出。用于运行代码、检查文件内容、系统操作等。参数：cmd（string，必需）、timeout（integer，默认 30）。
- read_file：读取本地文件。大文件会自动使用滑动窗口+分层摘要压缩以适配上下文窗口。参数：path（string，必需）。
当模型决定调用工具时，终端会执行相应操作并将结果回传，继续对话。
---
## 项目结构
- ai.py：主入口，交互终端与命令处理逻辑
- raw_client.py：与兼容 OpenAI API 的服务端通信，支持流式与非流式 chat，并解析 reasoning_content、tool_calls、progress 等字段
- config.py：配置项读取与上下文窗口探测/设置
- executor.py：shell 命令执行（带超时与输出截断）
- file_reader.py：文件读取与分块/摘要逻辑（适配上下文）
- tools.py：工具定义（exec_command、read_file）与工具调用分发
- history.py：会话历史管理
- compressor.py：上下文压缩策略与执行
- detector.py：上下文长度探测
- progress.py：进度提示（Spinner 等）
- terminal.py：终端原始模式与按键读取
- utils.py：通用工具（如服务端发现）
- pyproject.toml：项目元数据与依赖声明
---
## 适配说明
- 本项目主要面向 llama.cpp 提供的本地 OpenAI 兼容服务器，但理论上适用于任何兼容 OpenAI Chat Completions API 的端点。
- 若服务端返回非标准字段（如 timings、prompt_progress 等），客户端会尝试解析并在流式输出中显示进度信息。
---
## License
本仓库未在文件中显式声明许可证。请根据作者意图自行确认使用许可，或联系作者补充 LICENSE 文件。
