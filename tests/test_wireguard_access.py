import tempfile
import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from colab_launcher import (resolve_access, tunnel_root, prepare_tunnel, access_flags,
                            TunnelSession, TUNNEL_DOMAIN, TUNNEL_REV, DIRECT_ACCESS, configure_direct_access)


class WireGuardTests(unittest.TestCase):
    def test_auto_reuses_existing_profile_and_explicit_modes(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            self.assertEqual(resolve_access(home, "AUTO"), "GRADIO")
            with self.assertRaises(ValueError):
                resolve_access(home, "WIREGUARD")
            self.assertEqual(resolve_access(home, "WIREGUARD", "vpn.example.com", "public"), "WIREGUARD")
            profile = tunnel_root(home) / "profiles/colab/config.json"
            profile.parent.mkdir(parents=True)
            profile.write_text("{}")
            self.assertEqual(resolve_access(home, "AUTO"), "WIREGUARD")
            self.assertEqual(resolve_access(home, DIRECT_ACCESS), DIRECT_ACCESS)
            self.assertEqual(resolve_access(home, "GRADIO"), "GRADIO")
        self.assertEqual(access_flags("WIREGUARD"), ["--listen", "127.0.0.1", "--port", "7860"])
        self.assertEqual(access_flags("GRADIO"), ["--share"])
        self.assertEqual(access_flags(DIRECT_ACCESS), access_flags("WIREGUARD"))

    def test_connector_reuses_identity_and_only_forwards_fooocus(self):
        tunnel = Mock()
        tunnel.config = dict(http_port=9000, client_ip="10.77.77.2", extra_services=[{"local_port": 22, "vpn_port": 22}])
        tunnel.prepare_identity.return_value = "public-key"
        connector = Mock(return_value=tunnel)
        with patch.dict(sys.modules, {"ideal_tunnel": SimpleNamespace(TunnelConnector=connector)}), patch("colab_launcher.subprocess.run") as run:
            result = prepare_tunnel(Path("/drive"))
        self.assertIs(result, tunnel)
        connector.assert_called_once_with(tunnel_root(Path("/drive")), "colab", {"domain": TUNNEL_DOMAIN})
        tunnel.prepare_identity.assert_called_once_with()
        tunnel.forward.assert_called_once_with(7860, 9000)
        self.assertEqual(tunnel.config["extra_services"], [])
        self.assertIn(TUNNEL_REV, run.call_args.args[0][-1])
        self.assertNotIn("[demo]", run.call_args.args[0][-1])

    def test_direct_uses_only_https_port_and_rejects_missing_certificate(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            tunnel = Mock()
            tunnel.config = dict(https_port=8443, client_ip="10.77.77.2", extra_services=[])
            tunnel.cert_kind = "origin"
            connector = Mock(return_value=tunnel)
            with patch.dict(sys.modules, {"ideal_tunnel": SimpleNamespace(TunnelConnector=connector)}), patch("colab_launcher.subprocess.run"):
                with self.assertRaisesRegex(RuntimeError, "Certificado de origem ausente"):
                    prepare_tunnel(home, direct=True)
                tunnel.close.assert_called_once()
                tunnel.forward.assert_not_called()
                cert_dir = tunnel_root(home) / "profiles/colab/ssl"
                cert_dir.mkdir(parents=True)
                (cert_dir / "origin.pem").touch()
                (cert_dir / "origin.key").touch()
                self.assertIs(prepare_tunnel(home, direct=True), tunnel)
                self.assertEqual(tunnel.config["tls_mode"], "origin")
                tunnel.prepare_tls.assert_called_once()
                tunnel.forward.assert_called_once_with(7860, 8443)

    def test_configure_direct_environment(self):
        tunnel = SimpleNamespace(cert_path="/tmp/origin.pem", key_path="/tmp/origin.key")
        setup = Mock()
        with patch("colab_launcher.runpy.run_path", return_value={"ensure_auth": setup}):
            env = {}
            configure_direct_access(env, tunnel, Path("/repo"), Path("/drive"))
        self.assertEqual(env["IDEAL_DIRECT_TLS"], "1")
        self.assertEqual(env["IDEAL_TLS_CERTFILE"], tunnel.cert_path)
        setup.assert_called_once_with(tunnel_root(Path("/drive")) / "profiles/colab/fooocus_auth.json")

    def test_session_lifecycle(self):
        tunnel = Mock()
        tunnel.status.return_value = dict(processo_ativo=True, vpn=True)
        session = TunnelSession(tunnel)
        session.start()
        session.start()
        session.close()
        tunnel.connect.assert_called_once()
        tunnel.close.assert_called_once()
        self.assertFalse(session.thread.is_alive())


if __name__ == "__main__":
    unittest.main()
