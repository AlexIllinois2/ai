"""Background-thread spinner with elapsed time for long waits.

Usage:
    spinner = Spinner("Processing prompt")
    spinner.start()
    # ... long operation ...
    spinner.stop()
"""

import threading
import time


class Spinner:
    """A daemon-thread spinner that shows elapsed time while waiting.

    Prints to stderr so it doesn't interfere with captured stdout.
    The spinner line is cleared when stop() is called.
    """

    def __init__(self, message: str = "Processing") -> None:
        self.message = message
        self._running = False
        self._thread: threading.Thread | None = None
        self._start_time: float = 0.0

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._start_time = time.time()
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def update(self, message: str) -> None:
        """Update the message displayed by the spinner."""
        self.message = message

    def stop(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=1)
        # Clear the spinner line
        print("\r" + " " * 60 + "\r", end="", flush=True)

    def _spin(self) -> None:
        chars = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        i = 0
        while self._running:
            elapsed = int(time.time() - self._start_time)
            c = chars[i % len(chars)]
            print(f"\r⏳ {self.message}... ({elapsed}s) {c}", end="", flush=True)
            i += 1
            time.sleep(0.15)