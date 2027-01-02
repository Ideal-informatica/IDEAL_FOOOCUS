import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from modules.direct_auth import ensure_auth, build_auth, load_auth


class TestDirectAuth(unittest.TestCase):
    def test_new_login_and_reuse(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fooocus_auth.json"
            password = "uma-senha-longa-de-teste"
            ensure_auth(path, Mock(side_effect=[password, password]))
            original = path.read_bytes()
            self.assertNotIn(password.encode(), original)
            self.assertEqual(load_auth(path)["user"], "ideal")
            prompt = Mock()
            ensure_auth(path, prompt)
            prompt.assert_not_called()
            self.assertEqual(path.read_bytes(), original)
            check = build_auth(path)
            self.assertTrue(check("ideal", password))
            self.assertFalse(check("ideal", "wrong"))
            self.assertFalse(check("other", password))

    def test_mismatch_and_invalid_file_fail_closed(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fooocus_auth.json"
            with self.assertRaises(ValueError):
                ensure_auth(path, Mock(side_effect=["first-long-password", "second-long-password"]))
            self.assertFalse(path.exists())
            path.write_text("{}")
            with self.assertRaises(ValueError):
                build_auth(path)


if __name__ == "__main__":
    unittest.main()
