import requests

from . import config


def check_server_health(url: str | None = None) -> bool:
    """Check if an OpenAI-compatible server is reachable at the given URL."""
    target = url or config.BASE_URL
    models_url = target.rstrip("/").rstrip("v1") + "v1/models"
    try:
        resp = requests.get(models_url, timeout=3.0)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def discover_server() -> str:
    """Try default port 8080; if unreachable, ask user interactively."""
    default_url = "http://localhost:8080/v1"
    if check_server_health(default_url):
        return default_url

    print(f"[INFO] Server not found at {default_url}")
    while True:
        port = input("Enter llama.cpp server port (or leave empty to abort): ").strip()
        if not port:
            print("[INFO] No port entered. Exiting.")
            raise SystemExit(0)
        try:
            port_num = int(port)
        except ValueError:
            print("[ERROR] Invalid port number. Try again.")
            continue
        url = f"http://localhost:{port_num}/v1"
        if check_server_health(url):
            return url
        print(f"[ERROR] Server not reachable at {url}. Try again.")