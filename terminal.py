"""终端交互工具：行编辑历史 + 按键检测。

- readline 提供 input() 的左右键移动、退格、上下键浏览历史
- RawMode + read_key_nonblocking 用于生成阶段检测 ESC 中止
"""
import atexit
import select
import sys
import termios
import tty


def setup_readline_history(history_file: str | None = None) -> None:
    """配置 readline 历史记录，支持上下键浏览历史输入。

    Args:
        history_file: 历史文件路径。None 则不持久化。
    """
    try:
        import readline
    except ImportError:
        return
    if history_file:
        try:
            readline.read_history_file(history_file)
        except FileNotFoundError:
            pass
        atexit.register(_safe_write_history, history_file)
        readline.set_history_length(1000)


def _safe_write_history(path: str) -> None:
    try:
        import readline
        readline.write_history_file(path)
    except Exception:
        pass


def add_history(line: str) -> None:
    """添加一行到 readline 历史（空行跳过）。"""
    if not line.strip():
        return
    try:
        import readline
        readline.add_history(line)
    except (ImportError, Exception):
        pass


class RawMode:
    """上下文管理器：临时切换到 cbreak 模式以逐字符读取按键。

    退出时恢复原始终端设置。仅在生成阶段使用，不影响 input() 的 readline 行编辑。
    非 TTY 环境（管道/重定向）下自动降级为 no-op。
    """

    def __init__(self) -> None:
        self.fd = sys.stdin.fileno()
        self.old: list | None = None
        self.active = False

    def __enter__(self) -> "RawMode":
        if not sys.stdin.isatty():
            return self
        try:
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
            self.active = True
        except (termios.error, OSError):
            self.old = None
        return self

    def __exit__(self, *args) -> None:
        if self.old is not None:
            try:
                termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
            except (termios.error, OSError):
                pass
        self.active = False


def read_key_nonblocking() -> str | None:
    """非阻塞读取一个按键。无按键时返回 None。

    需在 RawMode 上下文中使用。非 TTY 环境或 RawMode 未激活时返回 None。
    """
    try:
        if select.select([sys.stdin], [], [], 0.0) == ([sys.stdin], [], []):
            return sys.stdin.read(1)
    except (OSError, ValueError):
        pass
    return None


ESC = "\x1b"
