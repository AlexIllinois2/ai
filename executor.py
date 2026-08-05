"""Shell command execution with timeout and output capture."""

import subprocess
from dataclasses import dataclass


@dataclass
class ExecResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool


def run_command(cmd: str, timeout: int = 30, max_output_chars: int = 100_000) -> ExecResult:
    """Run a shell command and return captured output.

    Args:
        cmd: Shell command string.
        timeout: Maximum execution time in seconds.
        max_output_chars: Maximum combined stdout/stderr characters to capture.

    Returns:
        ExecResult with stdout, stderr, returncode, and timed_out flag.
    """
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            timeout=timeout,
        )
        stdout = proc.stdout.decode("utf-8", errors="replace")[:max_output_chars]
        stderr = proc.stderr.decode("utf-8", errors="replace")[:max_output_chars]
        if len(proc.stdout) > max_output_chars or len(proc.stderr) > max_output_chars:
            stderr += "\n[output truncated]"
        return ExecResult(
            stdout=stdout,
            stderr=stderr,
            returncode=proc.returncode,
            timed_out=False,
        )
    except subprocess.TimeoutExpired:
        return ExecResult(
            stdout="",
            stderr=f"Command timed out after {timeout}s",
            returncode=-1,
            timed_out=True,
        )
    except FileNotFoundError as e:
        return ExecResult(
            stdout="",
            stderr=str(e),
            returncode=-1,
            timed_out=False,
        )