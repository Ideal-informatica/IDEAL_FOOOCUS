"""Local TLS 1.2/1.3 bridge using the successful IDEAL Tunnel 1.2 architecture.

Only bind to loopback. WireProxy exposes the HTTPS port; the authenticated
Gradio HTTP socket is never forwarded directly in WIREGUARD_DIRETO.
"""
import argparse
import asyncio
import hashlib
import hmac
import http.client
import socket
import ssl
import subprocess
import sys
import time
from pathlib import Path


def server_context(cert, key):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.set_alpn_protocols(["http/1.1"])
    context.load_cert_chain(cert, key)
    return context


async def relay(reader, writer):
    while chunk := await reader.read(65536):
        writer.write(chunk)
        await writer.drain()


async def handle(client_reader, client_writer, upstream_port):
    upstream_writer = None
    tasks = []
    try:
        upstream_reader, upstream_writer = await asyncio.wait_for(
            asyncio.open_connection("127.0.0.1", upstream_port), 10)
        tasks = [asyncio.create_task(relay(client_reader, upstream_writer)),
                 asyncio.create_task(relay(upstream_reader, client_writer))]
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    except (OSError, asyncio.TimeoutError):
        pass
    finally:
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        for writer in (upstream_writer, client_writer):
            if writer is not None:
                writer.close()
        for writer in (upstream_writer, client_writer):
            if writer is not None:
                try:
                    await asyncio.wait_for(writer.wait_closed(), 3)
                except (OSError, asyncio.TimeoutError):
                    pass


async def serve(cert, key, port, upstream_port):
    context = server_context(cert, key)
    loop = asyncio.get_running_loop()
    # asyncio reports handshake failures before the HTTP relay; expose a
    # sanitized reason for diagnostics, without dumping headers or credentials.
    def report_error(_loop, info):
        exc = info.get("exception")
        if isinstance(exc, ssl.SSLError):
            print("[IDEAL TLS] Falha na negociação:", exc.reason or type(exc).__name__, flush=True)
        elif isinstance(exc, ConnectionAbortedError):
            print("[IDEAL TLS] Negociação interrompida ou expirou.", flush=True)
        elif not isinstance(exc, (ConnectionResetError, BrokenPipeError)):
            loop.default_exception_handler(info)

    loop.set_debug(True)
    loop.slow_callback_duration = 2.0
    loop.set_exception_handler(report_error)
    server = await asyncio.start_server(
        lambda r, w: handle(r, w, upstream_port), "127.0.0.1", port,
        ssl=context, ssl_handshake_timeout=15, ssl_shutdown_timeout=3)
    print(f"[IDEAL TLS] Ponte HTTPS: 127.0.0.1:{port} → HTTP 127.0.0.1:{upstream_port} | ALPN http/1.1", flush=True)
    async with server:
        await server.serve_forever()


def probe(cert, domain, port, *, timeout=4):
    """Real HTTPS/SNI/ALPN + pin of the configured leaf, on loopback only."""
    pem = Path(cert).read_text(encoding="ascii").split("-----END CERTIFICATE-----", 1)[0] + "-----END CERTIFICATE-----"
    expected = hashlib.sha256(ssl.PEM_cert_to_DER_cert(pem)).digest()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE  # exclusively pin this local endpoint
    context.set_alpn_protocols(["http/1.1"])
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as raw:
        with context.wrap_socket(raw, server_hostname=domain) as tls:
            actual = hashlib.sha256(tls.getpeercert(binary_form=True)).digest()
            if not hmac.compare_digest(actual, expected):
                raise RuntimeError("Certificado da ponte TLS diferente do esperado.")
            if tls.selected_alpn_protocol() != "http/1.1":
                raise RuntimeError("A ponte TLS não negociou HTTP/1.1.")
            tls.sendall(f"GET / HTTP/1.1\r\nHost: {domain}\r\nConnection: close\r\n\r\n".encode("ascii"))
            with http.client.HTTPResponse(tls) as response:
                response.begin()
                return response.status


class TLSBridgeProcess:
    def __init__(self, cert, key, domain, port, upstream_port):
        self.cert, self.key, self.domain = cert, key, domain
        self.port, self.upstream_port = port, upstream_port
        self.process = None

    def start(self):
        if self.active:
            return
        self.process = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--cert", str(self.cert),
             "--key", str(self.key), "--port", str(self.port),
             "--upstream-port", str(self.upstream_port)])
        try:
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                if not self.active:
                    raise RuntimeError("A ponte TLS encerrou antes de ficar pronta.")
                try:
                    if probe(self.cert, self.domain, self.port) in (200, 302, 401):
                        print("[IDEAL TLS] HTTPS local validado: certificado, SNI e ALPN conferidos.", flush=True)
                        return
                except (OSError, http.client.HTTPException):
                    pass
                time.sleep(0.4)
            raise RuntimeError("A ponte TLS não respondeu no tempo esperado.")
        except BaseException:
            self.close()
            raise

    @property
    def active(self):
        return self.process is not None and self.process.poll() is None

    def close(self):
        if self.active:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cert", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--upstream-port", required=True, type=int)
    args = parser.parse_args()
    asyncio.run(serve(args.cert, args.key, args.port, args.upstream_port))
