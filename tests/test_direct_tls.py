import http.server
import ssl
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from modules.colab_startup import pin_https_head


class DirectTLSTest(unittest.TestCase):
    def test_local_https_probe_pins_real_certificate(self):
        try:
            from cryptography import x509
            from cryptography.hazmat.primitives import hashes, serialization
            from cryptography.hazmat.primitives.asymmetric import rsa
            from cryptography.x509.oid import NameOID
        except ImportError:
            self.skipTest("cryptography unavailable")
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_HEAD(self):
                self.send_response(401)
                self.end_headers()
            def log_message(self, *_):
                pass
        class Server(http.server.ThreadingHTTPServer):
            def handle_error(self, request, address):
                if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
                    super().handle_error(request, address)
        def cert_pair(folder, name):
            key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
            subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)])
            now = datetime.now(timezone.utc)
            cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
                    .public_key(key.public_key()).serial_number(x509.random_serial_number())
                    .not_valid_before(now-timedelta(days=1)).not_valid_after(now+timedelta(days=1))
                    .sign(key, hashes.SHA256()))
            crt, pem = folder / (name+".pem"), folder / (name+".key")
            crt.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
            pem.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                              serialization.NoEncryption()))
            return crt, pem
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            cert, key = cert_pair(folder, "ia.example.com")
            wrong, _ = cert_pair(folder, "wrong.example.com")
            server = Server(("127.0.0.1",0), Handler)
            try:
                ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ctx.load_cert_chain(cert, key)
                server.socket = ctx.wrap_socket(server.socket, server_side=True)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    url = f"https://127.0.0.1:{server.server_port}/"
                    self.assertEqual(pin_https_head(cert)(url, 3), 401)
                    with self.assertRaisesRegex(RuntimeError, "não corresponde"):
                        pin_https_head(wrong)(url, 3)
                    with self.assertRaises(ValueError):
                        pin_https_head(cert)("https://example.com", 3)
                finally:
                    server.shutdown()
                    thread.join(timeout=5)
            finally:
                server.server_close()


if __name__ == "__main__":
    unittest.main()
