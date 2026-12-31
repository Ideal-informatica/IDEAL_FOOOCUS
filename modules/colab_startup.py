"""Colab-only readiness handling for the pinned Gradio 3.41.2 server."""
import http.client
import time
from urllib.parse import urlsplit

LOOPBACK = frozenset(("127.0.0.1", "localhost", "::1"))
READY_CODES = frozenset((200, 302, 401))


def local_head(url, timeout):
    """HEAD the real local HTTP server without following redirects or proxies."""
    parts = urlsplit(url)
    connection = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
    target = parts.path or "/"
    if parts.query:
        target += "?" + parts.query
    try:
        connection.request("HEAD", target)
        return connection.getresponse().status
    finally:
        connection.close()


def wait_for_local_server(url, *, wait_seconds=180, probe=local_head,
                          clock=time.monotonic, sleep=time.sleep):
    """Retry connection/read failures during boot; never report a false success."""
    deadline = clock() + wait_seconds
    last = "sem resposta"
    announced = False
    while (remaining := deadline - clock()) > 0:
        try:
            status = probe(url, min(8.0, remaining))
            if status in READY_CODES:
                return True
            last = f"HTTP {status}"
        except (OSError, http.client.HTTPException) as exc:
            last = f"{type(exc).__name__}: {exc}"
        if not announced:
            print(f"[IDEAL] Aguardando o servidor web local (até {wait_seconds} segundos)...", flush=True)
            announced = True
        delay = min(1.0, deadline - clock())
        if delay > 0:
            sleep(delay)
    raise RuntimeError(
        f"[IDEAL] O Gradio não respondeu em {wait_seconds}s em {url}. Último resultado: {last}"
    )


def install_readiness_check(networking):
    """Limit the workaround to Gradio's local HTTP check, not other destinations."""
    original = networking.url_ok

    def url_ok(url):
        parts = urlsplit(url)
        if parts.scheme == "http" and parts.hostname in LOOPBACK:
            return wait_for_local_server(url)
        return original(url)

    networking.url_ok = url_ok
