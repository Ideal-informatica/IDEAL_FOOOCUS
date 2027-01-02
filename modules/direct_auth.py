"""Persistent login for the direct TLS WireGuard origin; never print passwords."""
import getpass
import hashlib
import hmac
import json
import os
import secrets
import tempfile
from pathlib import Path

ITERATIONS = 600_000


def password_hash(password, salt):
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS).hex()


def load_auth(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (not isinstance(data, dict) or data.get("version") != 1 or
            not isinstance(data.get("user"), str) or not data["user"] or
            not isinstance(data.get("salt"), str) or not isinstance(data.get("hash"), str)):
        raise ValueError("Arquivo de autenticação inválido.")
    salt = bytes.fromhex(data["salt"])
    if len(salt) != 16 or len(bytes.fromhex(data["hash"])) != 32:
        raise ValueError("Arquivo de autenticação inválido.")
    return data


def ensure_auth(path, prompt=None):
    path = Path(path)
    if path.exists():
        data = load_auth(path)
        print("[IDEAL] Login HTTPS existente:", data["user"], flush=True)
        return
    prompt = prompt or getpass.getpass
    print("[IDEAL] Primeiro acesso HTTPS: crie uma senha de pelo menos 12 caracteres para o usuário ideal.", flush=True)
    password = prompt("Senha do Fooocus: ")
    if len(password) < 12 or len(password) > 256:
        raise ValueError("Use uma senha entre 12 e 256 caracteres.")
    if not hmac.compare_digest(password.encode(), prompt("Confirme a senha: ").encode()):
        raise ValueError("As senhas não coincidem.")
    salt = secrets.token_bytes(16)
    data = {"version": 1, "user": "ideal", "salt": salt.hex(), "hash": password_hash(password, salt)}
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".fooocus-auth-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(data, file)
            file.flush()
            os.fsync(file.fileno())
        if path.exists():
            raise RuntimeError("O login foi criado por outra sessão; execute novamente.")
        os.replace(tmp, path)
        try:
            path.chmod(0o600)
        except OSError:
            pass
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def build_auth(path):
    data = load_auth(path)
    salt = bytes.fromhex(data["salt"])

    def validate(user, password):
        if not isinstance(user, str) or not isinstance(password, str) or len(password) > 256:
            return False
        candidate = password_hash(password, salt)
        return hmac.compare_digest(user.encode(), data["user"].encode()) and hmac.compare_digest(candidate, data["hash"])

    return validate
