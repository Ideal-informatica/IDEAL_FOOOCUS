import tempfile
import unittest
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from colab_launcher import (resolve_access, tunnel_root, prepare_tunnel, access_flags,
                            TunnelSession, TUNNEL_DOMAIN, TUNNEL_REV, DIRECT_ACCESS, configure_direct_access,
                            normalize_domain, profile_path, tunnel_overrides)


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
        tunnel.config = dict(http_port=9000, client_ip="10.77.77.2", domain=TUNNEL_DOMAIN,
                             endpoint="vpn.example.com", wireguard_port=51820, router_ip="10.77.77.1", extra_services=[{"local_port": 22, "vpn_port": 22}])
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
            tunnel.config = dict(https_port=8443, client_ip="10.77.77.2", extra_services=[],
                                 endpoint="vpn.example.com", wireguard_port=51820,
                                 router_ip="10.77.77.1", domain=TUNNEL_DOMAIN)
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
                tunnel.forward.assert_called_once_with(8443, 8443)

    def test_configure_direct_environment(self):
        tunnel = SimpleNamespace(cert_path="/tmp/origin.pem", key_path="/tmp/origin.key")
        setup = Mock()
        with patch("colab_launcher.runpy.run_path", return_value={"ensure_auth": setup}):
            env = {}
            configure_direct_access(env, tunnel, Path("/repo"), Path("/drive"))
        self.assertEqual(env["IDEAL_DIRECT_ACCESS"], "1")
        self.assertNotIn("IDEAL_DIRECT_TLS", env)
        self.assertEqual(env["IDEAL_TLS_CERTFILE"], tunnel.cert_path)
        setup.assert_called_once_with(tunnel_root(Path("/drive")) / "profiles/colab/fooocus_auth.json")

    def test_custom_domain_normalization_and_validation(self):
        self.assertEqual(normalize_domain("  https://IA2.example.com/ "), "ia2.example.com")
        self.assertEqual(normalize_domain("ia2.example.com"), "ia2.example.com")
        self.assertEqual(normalize_domain(""), "")
        for bad in ("http://example.com", "https://example.com:8443", "example.com/path",
                    "https://user@example.com", "https://example.com?q=1", "127.0.0.1",
                    "../", "a..example.com"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalize_domain(bad)

    def test_blank_fields_reuse_saved_profile_and_custom_fields_override(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            path = profile_path(home, "colab")
            path.mkdir(parents=True)
            (path / "config.json").write_text('{"domain":"ia1.example.com","client_ip":"10.77.77.2"}')
            self.assertEqual(tunnel_overrides(home), {})
            self.assertEqual(tunnel_overrides(home, profile="second",
                                             domain="https://ia2.example.com", client_ip="10.77.77.3",
                                             router_ip="10.77.77.1", wireguard_port="51820", https_port="8443"),
                             {"domain": "ia2.example.com", "client_ip": "10.77.77.3",
                              "router_ip": "10.77.77.1", "wireguard_port": 51820, "https_port": 8443})
            with self.assertRaises(ValueError):
                resolve_access(home, DIRECT_ACCESS, profile="second")
            for kwargs in ({"profile": "../colab"}, {"client_ip": "10.77.77.999"},
                           {"wireguard_port": "0"}, {"endpoint": "https://vpn.example.com"}):
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    tunnel_overrides(home, **kwargs)
            self.assertEqual(resolve_access(home, DIRECT_ACCESS, profile="colab"), DIRECT_ACCESS)

    def test_second_profile_certificate_and_auth_are_isolated(self):
        with tempfile.TemporaryDirectory() as temp:
            home = Path(temp)
            cert_dir = profile_path(home, "second") / "ssl"
            cert_dir.mkdir(parents=True)
            for name in ("origin.pem", "origin.key"):
                (cert_dir / name).touch()
            tunnel = Mock()
            tunnel.config = dict(domain="ia2.example.com", https_port=8443,
                                 endpoint="vpn.example.com", wireguard_port=51820,
                                 client_ip="10.77.77.3", router_ip="10.77.77.1")
            tunnel.cert_kind = "origin"
            connector = Mock(return_value=tunnel)
            with patch.dict(sys.modules, {"ideal_tunnel": SimpleNamespace(TunnelConnector=connector)}), patch("colab_launcher.subprocess.run"):
                prepare_tunnel(home, "vpn.example.com", "router-public", direct=True,
                               domain="https://ia2.example.com", client_ip="10.77.77.3", profile="second")
            connector.assert_called_once_with(tunnel_root(home), "second",
                                              {"endpoint": "vpn.example.com", "router_public_key": "router-public",
                                               "domain": "ia2.example.com", "client_ip": "10.77.77.3"})
            setup = Mock()
            with patch("colab_launcher.runpy.run_path", return_value={"ensure_auth": setup}):
                configure_direct_access({}, tunnel, Path("/repo"), home, "second")
            setup.assert_called_once_with(profile_path(home, "second") / "fooocus_auth.json")

    def test_bridge_ready_before_tunnel_connect_and_closed_after(self):
        events = Mock()
        tunnel, bridge = events.tunnel, events.bridge
        tunnel.status.return_value = dict(processo_ativo=True, vpn=True)
        tunnel.config = {"domain": "ia2.example.com"}
        bridge.active = True
        session = TunnelSession(tunnel, bridge)
        session.start()
        session.close()
        names = [call[0] for call in events.mock_calls]
        self.assertLess(names.index("bridge.start"), names.index("tunnel.connect"))
        self.assertLess(names.index("tunnel.close"), names.index("bridge.close"))

    def test_session_lifecycle(self):
        tunnel = Mock()
        tunnel.status.return_value = dict(processo_ativo=True, vpn=True)
        tunnel.config = {"domain": "ia2.example.com"}
        session = TunnelSession(tunnel)
        session.start()
        session.start()
        session.close()
        tunnel.connect.assert_called_once()
        tunnel.close.assert_called_once()
        self.assertFalse(session.thread.is_alive())


if __name__ == "__main__":
    unittest.main()
