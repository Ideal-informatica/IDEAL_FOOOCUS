import hashlib
import http.client
import http.server
import socket
import ssl
import tempfile
import threading
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from modules.tls_bridge import TLSBridgeProcess, probe


class TLSBridgeTests(unittest.TestCase):
    def test_bridge_preserves_http_and_tls_alpn_and_certificate(self):
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                body = b'{"auth_required":true}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                data = self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
            name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "ia.example.com")])
            now = datetime.now(timezone.utc)
            certificate = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
                           .public_key(key.public_key()).serial_number(x509.random_serial_number())
                           .not_valid_before(now-timedelta(days=1)).not_valid_after(now+timedelta(days=1))
                           .add_extension(x509.SubjectAlternativeName([x509.DNSName("ia.example.com")]), False)
                           .sign(key, hashes.SHA256()))
            cert, private = folder/"origin.pem", folder/"origin.key"
            cert.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
            private.write_bytes(key.private_bytes(serialization.Encoding.PEM,
                                serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                bridge_port = sock.getsockname()[1]
            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            bridge = TLSBridgeProcess(cert, private, "ia.example.com", bridge_port, server.server_port)
            try:
                bridge.start()
                self.assertTrue(bridge.active)
                self.assertEqual(probe(cert, "ia.example.com", bridge_port), 200)
                for version in (ssl.TLSVersion.TLSv1_2, ssl.TLSVersion.TLSv1_3):
                    with self.subTest(version=version):
                        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                        ctx.load_verify_locations(cafile=str(cert))
                        ctx.minimum_version = ctx.maximum_version = version
                        ctx.set_alpn_protocols(["h2", "http/1.1"])
                        with socket.create_connection(("127.0.0.1", bridge_port), timeout=5) as raw:
                            with ctx.wrap_socket(raw, server_hostname="ia.example.com") as tls:
                                self.assertEqual(tls.selected_alpn_protocol(), "http/1.1")
                                self.assertEqual(hashlib.sha256(tls.getpeercert(binary_form=True)).digest(),
                                                 certificate.fingerprint(hashes.SHA256()))
                                payload = b"test-upload"
                                tls.sendall(b"POST /login HTTP/1.1\r\nHost: ia.example.com\r\nContent-Length: 11\r\nConnection: close\r\n\r\n" + payload)
                                with http.client.HTTPResponse(tls) as response:
                                    response.begin()
                                    self.assertEqual(response.status, 200)
                                    self.assertEqual(response.read(), payload)
            finally:
                bridge.close()
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)
            self.assertFalse(bridge.active)


if __name__ == "__main__":
    unittest.main()
