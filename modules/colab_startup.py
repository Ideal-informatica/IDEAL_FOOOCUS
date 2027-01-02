"""Colab-only readiness handling for the pinned Gradio 3.41.2 server."""
import http.client
import hashlib
import hmac
import ssl
from pathlib import Path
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


def pin_https_head(cert_path):
    """Verify the exact local TLS leaf, even for an Origin CA certificate."""
    pem = Path(cert_path).read_text(encoding="ascii").split("-----END CERTIFICATE-----", 1)[0] + "-----END CERTIFICATE-----"
    expected = hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).digest()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE

    def probe(url, timeout):
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.hostname not in LOOPBACK:
            raise ValueError("O teste TLS fixado é exclusivo para loopback.")
        connection = http.client.HTTPSConnection(parts.hostname, parts.port, timeout=timeout, context=context)
        try:
            connection.connect()
            actual = hashlib.sha256(connection.sock.getpeercert(binary_form=True)).digest()
            if not hmac.compare_digest(actual, expected):
                raise RuntimeError("O certificado HTTPS local não corresponde ao certificado esperado.")
            target = parts.path or "/"
            if parts.query:
                target += "?" + parts.query
            connection.request("HEAD", target)
            return connection.getresponse().status
        finally:
            connection.close()

    return probe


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


def install_readiness_check(networking, cert_path=None):
    """Limit the workaround to Gradio's local HTTP check, not other destinations."""
    original = networking.url_ok
    https_probe = pin_https_head(cert_path) if cert_path else None

    def url_ok(url):
        parts = urlsplit(url)
        if parts.scheme == "http" and parts.hostname in LOOPBACK:
            return wait_for_local_server(url)
        if https_probe and parts.scheme == "https" and parts.hostname in LOOPBACK:
            return wait_for_local_server(url, probe=https_probe)
        return original(url)

    networking.url_ok = url_ok
