"""Inicializador mantido no GitHub. Executado pela célula permanente do Colab."""
import os
import json
import re
import ipaddress
from urllib.parse import urlsplit
from collections import deque
import shutil
import runpy
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = "https://github.com/Ideal-informatica/IDEAL_FOOOCUS.git"
PYTHON = sys.executable
TUNNEL_REPO = "https://github.com/Ideal-informatica/ideal-tunnel.git"
TUNNEL_REV = "2fd32aa78cea589b144ac4dd61eb9b3627843d54"
TUNNEL_DOMAIN = "ia.idealinformatica.shop"
TUNNEL_LOCAL_PORT = 7860
TUNNEL_LOCAL_TLS_PORT = 8443
DIRECT_ACCESS = "WIREGUARD_DIRETO"


def tunnel_root(home):
    # Same profile and private key as the standalone connector notebook.
    return home / "IDEAL" / "IDEAL-Tunnel-Connector"


def profile_path(home, profile="colab"):
    profile = profile.strip() or "colab"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", profile):
        raise ValueError("WIREGUARD_PROFILE: use apenas letras, números, hífen e sublinhado.")
    return tunnel_root(home) / "profiles" / profile


def normalize_domain(value):
    value = value.strip()
    if not value:
        return ""
    parsed = urlsplit(value if "://" in value else "https://" + value)
    domain = parsed.hostname or ""
    labels = domain.split(".")
    if (parsed.scheme != "https" or parsed.netloc.lower() != domain
            or parsed.path not in ("", "/") or parsed.query or parsed.fragment
            or len(domain) > 253 or len(labels) < 2
            or not all(re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
                       for label in labels)
            or labels[-1].isdigit()):
        raise ValueError("DOMINIO_FOOOCUS: informe um domínio ou URL https:// sem porta ou caminho.")
    return domain


def tunnel_overrides(home, endpoint="", router_public_key="", *, domain="", profile="colab",
                     client_ip="", router_ip="", wireguard_port="", https_port=""):
    path = profile_path(home, profile) / "config.json"
    stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    overrides = {}
    domain = normalize_domain(domain)
    if domain or not stored.get("domain"):
        overrides["domain"] = domain or TUNNEL_DOMAIN
    for key, value in (("endpoint", endpoint), ("router_public_key", router_public_key)):
        if value.strip():
            overrides[key] = value.strip()
    if "endpoint" in overrides and not re.fullmatch(r"[A-Za-z0-9.-]+", overrides["endpoint"]):
        raise ValueError("WIREGUARD_ENDPOINT: informe o IP público ou DNS sem https:// e sem porta.")
    for key, value in (("client_ip", client_ip), ("router_ip", router_ip)):
        if str(value).strip():
            overrides[key] = str(ipaddress.IPv4Address(str(value).strip()))
    for key, value in (("wireguard_port", wireguard_port), ("https_port", https_port)):
        if str(value).strip():
            port = int(value)
            if not 1 <= port <= 65535:
                raise ValueError(f"{key}: informe uma porta entre 1 e 65535.")
            overrides[key] = port
    return overrides


def resolve_access(home, mode, endpoint="", router_public_key="", *, profile="colab"):
    if mode not in ("AUTO", "WIREGUARD", DIRECT_ACCESS, "GRADIO"):
        raise ValueError("MODO_ACESSO deve ser AUTO, WIREGUARD, WIREGUARD_DIRETO ou GRADIO.")
    if mode == "GRADIO":
        return mode
    profile = profile_path(home, profile) / "config.json"
    if profile.is_file() or (endpoint.strip() and router_public_key.strip()):
        return DIRECT_ACCESS if mode == DIRECT_ACCESS else "WIREGUARD"
    if mode in ("WIREGUARD", DIRECT_ACCESS) or endpoint.strip() or router_public_key.strip():
        raise ValueError("Configure o perfil IDEAL Tunnel Connector no Drive ou informe o endpoint "
                         "e a chave PÚBLICA do MikroTik nos parâmetros do notebook.")
    print("[IDEAL] Perfil WireGuard ainda não encontrado. AUTO mantém o acesso Gradio anterior.", flush=True)
    return "GRADIO"


def prepare_tunnel(home, endpoint="", router_public_key="", direct=False, *, domain="",
                   profile="colab", client_ip="", router_ip="", wireguard_port="", https_port=""):
    profile_dir = profile_path(home, profile)
    overrides = tunnel_overrides(home, endpoint, router_public_key, domain=domain, profile=profile,
                                 client_ip=client_ip, router_ip=router_ip,
                                 wireguard_port=wireguard_port, https_port=https_port)
    # Pin the connector code. Do not install the demo extra (Gradio 5/6).
    subprocess.run([PYTHON, "-m", "pip", "install",
                    f"ideal-tunnel-connector @ git+{TUNNEL_REPO}@{TUNNEL_REV}"], check=True)
    from ideal_tunnel import TunnelConnector
    tunnel = TunnelConnector(tunnel_root(home), profile_dir.name, overrides)
    try:
        # Keep the profile's stored extra services intact, but expose only Fooocus
        # in this runtime. HTTP is private inside the encrypted WireGuard path;
        # HTTPS and authentication belong at the existing reverse proxy.
        tunnel.config["extra_services"] = []
        tunnel.config["reconnect"] = True
        print("[IDEAL] Perfil WireGuard:", profile_dir.name, flush=True)
        print(f"[IDEAL] Endpoint: {tunnel.config['endpoint']}:{tunnel.config['wireguard_port']} (UDP)", flush=True)
        print(f"[IDEAL] IP cliente: {tunnel.config['client_ip']}/32 | Roteador: {tunnel.config['router_ip']}", flush=True)
        print("[IDEAL] Chave pública WireGuard:", tunnel.prepare_identity(), flush=True)
        if direct:
            # Use the original connector's certificate storage; do not accept
            # a self-signed fallback for a Cloudflare Full (strict) origin.
            tunnel.config["tls_mode"] = "origin"
            cert_dir = profile_dir / "ssl"
            if not (cert_dir / "origin.pem").is_file() or not (cert_dir / "origin.key").is_file():
                raise RuntimeError(f"Certificado de origem ausente. Salve origin.pem e origin.key em {cert_dir} "
                                   "e execute novamente. Não compartilhe a chave privada.")
            tunnel.prepare_tls()
            if tunnel.cert_kind != "origin":
                raise RuntimeError("O modo direto exige um certificado de origem válido.")
            port = tunnel.config["https_port"]
            tunnel.forward(TUNNEL_LOCAL_TLS_PORT, port)
            print(f"[IDEAL] Destino MikroTik (HTTPS da origem): {tunnel.config['client_ip']}:{port} (HTTPS)", flush=True)
            print("[IDEAL] Domínio: https://" + tunnel.config["domain"] + " (requer DNS, NAT e Cloudflare Access)", flush=True)
        else:
            port = tunnel.config["http_port"]
            tunnel.forward(TUNNEL_LOCAL_PORT, port)
            print(f"[IDEAL] Upstream Nginx: http://{tunnel.config['client_ip']}:{port}", flush=True)
            print("[IDEAL] Domínio: https://" + tunnel.config["domain"] + " (requer DNS, proxy e autenticação configurados)", flush=True)
        return tunnel
    except BaseException:
        tunnel.close()
        raise


def access_flags(access):
    if access in ("WIREGUARD", DIRECT_ACCESS):
        return ["--listen", "127.0.0.1", "--port", str(TUNNEL_LOCAL_PORT)]
    return ["--share"]


def configure_direct_access(env, tunnel, repo, home, profile="colab"):
    auth_path = profile_path(home, profile) / "fooocus_auth.json"
    ensure_auth = runpy.run_path(str(repo / "modules/direct_auth.py"))["ensure_auth"]
    ensure_auth(auth_path)
    env.update(IDEAL_DIRECT_ACCESS="1", IDEAL_TLS_CERTFILE=str(tunnel.cert_path),
               IDEAL_TLS_KEYFILE=str(tunnel.key_path), IDEAL_DIRECT_AUTH_FILE=str(auth_path),
               IDEAL_TUNNEL_PRIVATE_ROOT=str(tunnel_root(home)))


class TunnelSession:
    """Start after Gradio is listening; log readiness changes, stop with Fooocus."""
    def __init__(self, tunnel, bridge=None):
        self.tunnel = tunnel
        self.bridge = bridge
        self.stop = threading.Event()
        self.thread = None

    def start(self):
        if self.thread is not None:
            return
        if self.bridge is not None:
            self.bridge.start()
        self.tunnel.connect()
        self.thread = threading.Thread(target=self._monitor, name="ideal-wireguard", daemon=True)
        self.thread.start()

    def _monitor(self):
        previous = None
        while not self.stop.is_set():
            try:
                if self.bridge is not None and not self.bridge.active:
                    print("[IDEAL TLS] Ponte HTTPS encerrou. Reinicie a célula; nenhum HTTP público foi aberto.", flush=True)
                    return
                status = self.tunnel.status()
                state = (bool(status["processo_ativo"]), bool(status["vpn"]))
            except Exception:
                state = (False, False)
            if state != previous:
                if state[1]:
                    print("[IDEAL] WireGuard ativo (roteador respondeu). Teste https://" + self.tunnel.config["domain"], flush=True)
                elif state[0]:
                    print("[IDEAL] WireGuard iniciado; aguardando resposta do MikroTik. "
                          "Confira peer, UDP e firewall se persistir.", flush=True)
                else:
                    print("[IDEAL] WireGuard indisponível; supervisor tentará reconectar.", flush=True)
                previous = state
            self.stop.wait(2)

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=5)
        try:
            self.tunnel.close()
        finally:
            if self.bridge is not None:
                self.bridge.close()


def git(folder, *args):
    return subprocess.check_output(["git", "-C", str(folder), *args], text=True).strip()


def compatible(folder, repo_url):
    if not (folder / ".git").is_dir():
        return False
    try:
        return git(folder, "remote", "get-url", "origin").removesuffix(".git").lower() == repo_url.removesuffix(".git").lower()
    except subprocess.CalledProcessError:
        return False


def prepare_repository(content=Path("/content"), repo_url=REPO):
    """Never reset, delete or silently launch an outdated local checkout."""
    candidates = [content / "Fooocus", content / "Fooocus-IDEAL-2.5.6", content / "Fooocus-IDEAL"]
    candidates.extend(sorted(content.glob("Fooocus-IDEAL-[0-9][0-9]")))
    for folder in candidates:
        if not compatible(folder, repo_url):
            continue
        if git(folder, "status", "--porcelain") or git(folder, "rev-parse", "--abbrev-ref", "HEAD") != "main":
            print(f"Cópia local preservada: {folder}")
            continue
        subprocess.run(["git", "-C", str(folder), "fetch", "origin", "main"], check=True)
        # FETCH_HEAD is the actual revision requested, not a stale tracking ref.
        remote = git(folder, "rev-parse", "FETCH_HEAD")
        if subprocess.run(["git", "-C", str(folder), "merge", "--ff-only", remote]).returncode:
            print(f"Histórico local divergente preservado: {folder}")
            continue
        if git(folder, "rev-parse", "HEAD") == remote:
            print("Código atualizado:", folder, remote[:12])
            return folder
        print(f"Commits locais preservados: {folder}")
    # Use an unused folder, retaining even incompatible/dirty installations.
    for folder in [*candidates, *(content / f"Fooocus-IDEAL-{i:02d}" for i in range(1, 100))]:
        if not folder.exists() and not folder.is_symlink():
            subprocess.run(["git", "clone", "--depth", "1", "--branch", "main", repo_url, str(folder)], check=True)
            print("Código instalado:", folder, git(folder, "rev-parse", "--short", "HEAD"))
            return folder
    raise RuntimeError("Não há pasta livre para instalar o Fooocus em /content.")


def select_library(home, selected=""):
    roots = [home / name for name in ("IDEAL_FOOOCUS", "IDEAL_FOOOCUS_COLAB")]
    if selected:
        root = home / selected
        if root not in roots:
            raise ValueError("Pasta do projeto inválida.")
        return root
    checkpoint = "models/checkpoints/realisticStockPhoto_v20.safetensors"
    return next((p for p in roots if (p / checkpoint).is_file()),
                next((p for p in roots if p.is_dir()), roots[0]))


def local_proxy_exceptions(env):
    # Preserve existing user exceptions; bypass proxies for local startup/queue traffic.
    values = [item.strip() for key in ("NO_PROXY", "no_proxy")
              for item in env.get(key, "").split(",") if item.strip()]
    value = ",".join(dict.fromkeys(values + ["127.0.0.1", "localhost", "::1"]))
    env["NO_PROXY"] = env["no_proxy"] = value


def normalize_mode(mode):
    if mode not in ("GPU", "CPU"):
        raise ValueError("MODO_EXECUCAO deve ser GPU ou CPU.")
    return mode


def device_flags(mode):
    if normalize_mode(mode) == "GPU":
        return ["--always-high-vram", "--all-in-fp16"]
    # Store UNet weights in FP16 to reduce RAM. Fooocus manually casts layers
    # to FP32 for CPU inference (unet_manual_cast in model_management.py).
    return ["--always-cpu", "--all-in-fp32", "--unet-in-fp16",
            "--vae-in-cpu", "--disable-xformers", "--attention-pytorch"]


def check_device(mode):
    if normalize_mode(mode) == "GPU":
        subprocess.run([PYTHON, "-c", """
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Selecione GPU T4 no Colab ou escolha CPU no modo de execução.")
print("GPU:", torch.cuda.get_device_name(0))
"""], check=True, timeout=90)
    else:
        # No CUDA requirement or initialization in CPU mode.
        subprocess.run([PYTHON, "-c", """
import torch
import platform
import os
x = torch.ones((32, 32), device="cpu")
assert (x @ x)[0, 0].item() == 32
print("CPU:", platform.processor() or platform.machine(), "| threads PyTorch:", torch.get_num_threads())
try:
    with open("/proc/meminfo") as file:
        available = next(int(line.split()[1]) for line in file if line.startswith("MemAvailable:")) / 1024**2
    print(f"RAM disponível: {available:.1f} GiB")
    if available < 12:
        print("Aviso: pouca RAM para SDXL em CPU. A geração pode encerrar por falta de memória.")
except (OSError, StopIteration, ValueError):
    pass
"""], check=True, timeout=90, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))


def configure_execution(env, mode, config):
    env["IDEAL_EXECUTION_MODE"] = normalize_mode(mode)
    if mode == "CPU":
        # Keep CPU experimentation separate from the user's GPU configuration.
        env.update(
            CUDA_VISIBLE_DEVICES="",
            config_path=str(config / "config_cpu.txt"),
            config_example_path=str(config / "config_modification_tutorial_cpu.txt"),
        )
    return env


def main(pasta_drive="", modo_execucao="GPU", modo_acesso="AUTO", endpoint="", router_public_key="",
         *, domain="", profile="colab", client_ip="", router_ip="", wireguard_port="", https_port=""):
    from google.colab import drive

    mode = normalize_mode(modo_execucao)
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Selecione o ambiente 2026.04 do Colab com Python 3.12.")
    print(f"Modo de execução: {mode}", flush=True)
    if mode == "CPU":
        print("Modo experimental: SDXL pode levar muitos minutos por imagem e exigir mais RAM.")
        print("Modo CPU sem restrições adicionais de geração. Escolha qualidade, resolução, passos e demais parâmetros na interface.")
    check_device(mode)

    drive.mount("/content/drive")
    home = Path("/content/drive/MyDrive")
    if not home.is_dir():
        raise RuntimeError("O Drive não foi montado. Verifique a autorização.")

    access = resolve_access(home, modo_acesso, endpoint, router_public_key, profile=profile)
    print("[IDEAL] Acesso:", access, flush=True)

    # As duas versões anteriores usavam nomes diferentes. Nunca mover ou apagar uma biblioteca.
    root = select_library(home, pasta_drive)
    print("Biblioteca selecionada:", root)
    outputs = root / "outputs"
    prompts = root / "prompts"
    config = root / "config"
    logs = root / "logs"
    for folder in (outputs, prompts, config, logs, root / "backups"):
        folder.mkdir(parents=True, exist_ok=True)
    # Este é o tamanho da pasta do projeto, não a cota total da conta Google.
    def report_usage():
        try:
            used = sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) / 1e9
            print(f"Uso do projeto no Drive: {used:.2f} GB")
            if used >= 24:
                print("Aviso: uso acima de 80% dos 30 GB reservados. Confira a cota do Drive.")
        except OSError as exc:
            print("Não foi possível medir o armazenamento:", exc)

    report_usage()
    with tempfile.NamedTemporaryFile(dir=outputs) as probe:
        probe.write(b"IDEAL")
        probe.flush()

    repo = prepare_repository()

    # Instala as versões usadas no Colab sem alterar o arquivo de requisitos do fork.
    pip = [PYTHON, "-m", "pip"]
    subprocess.run(pip + ["uninstall", "-y", "cupy", "cupy-cuda12x"], check=True)
    # O arquivo Colab inclui os requisitos nativos e os pinos de compatibilidade web.
    subprocess.run(pip + ["install", "--prefer-binary", "-r", "requirements_colab.txt"],
                   cwd=repo, check=True)

    env = dict(os.environ, IDEAL_COLAB_STARTUP="1", GRADIO_DEBUG="0", REQS_FILE=str(repo / "requirements_versions.txt"), TZ="America/Sao_Paulo", USE_TF="0", USE_FLAX="0",
               config_path=str(config / "config.txt"),
               config_example_path=str(config / "config_modification_tutorial.txt"),
               default_save_metadata_to_images="True", default_output_format="png",
               path_outputs=str(outputs), IDEAL_PROMPTS_PATH=str(prompts),
               IDEAL_PROJECT_ROOT=str(root))
    for key in ("IDEAL_DIRECT_ACCESS", "IDEAL_DIRECT_TLS", "IDEAL_TLS_CERTFILE", "IDEAL_TLS_KEYFILE", "IDEAL_DIRECT_AUTH_FILE", "IDEAL_TUNNEL_PRIVATE_ROOT"):
        env.pop(key, None)
    configure_execution(env, mode, config)
    local_proxy_exceptions(env)
    # O carregador nativo reutiliza os pesos já presentes no Drive.
    for name in ("checkpoints", "loras", "embeddings", "vae_approx", "vae", "upscale_models",
                 "inpaint", "controlnet", "clip_vision", "safety_checker", "sam", "fooocus_expansion"):
        relative = Path("prompt_expansion/fooocus_expansion" if name == "fooocus_expansion" else name)
        dest = root / "models" / relative
        dest.mkdir(parents=True, exist_ok=True)
        env["path_" + name] = str(dest)
        # O modelo de expansão também precisa dos arquivos do tokenizador incluídos no Git.
        if name == "fooocus_expansion":
            for source in (repo / "models" / relative).iterdir():
                if source.is_file() and source.suffix in (".json", ".txt") and not (dest / source.name).exists():
                    shutil.copyfile(source, dest / source.name)

    session = datetime.now(ZoneInfo(env["TZ"])).strftime("%Y%m%d_%H%M%S_%f")
    print("Imagens e histórico:", outputs)
    print("Prompts:", prompts)
    if access == "GRADIO":
        print("Atenção: o link Gradio é público. Compartilhe-o apenas com pessoas de confiança.")
    else:
        print("WireGuard direto: ponte TLS Python com ALPN HTTP/1.1, sem Nginx." if access == DIRECT_ACCESS else
              "WireGuard: acesso privado ao Fooocus; proteja o domínio com autenticação no proxy/Cloudflare.")
        local_proxy_exceptions(os.environ)
    print("Cada clique em Gerar cria uma pasta. Mantenha esta célula em execução.")
    # O modo WireGuard não cria link público Gradio e mantém o servidor em loopback.
    with tempfile.TemporaryDirectory(prefix="ideal-", dir="/content" if mode == "CPU" else None) as work:
        if mode == "CPU":
            env["IDEAL_CPU_BACKUP_DIR"] = str(Path(work) / "weight_backups")
            free_gib = shutil.disk_usage(work).free / 1024**3
            print(f"[IDEAL] Backups temporários das LoRAs em disco local: {free_gib:.1f} GiB livres.",
                  flush=True)
        command = [PYTHON, "-u", "-X", "faulthandler", "-c", "import launch", *access_flags(access), *device_flags(mode),
                   "--disable-in-browser", "--disable-analytics", "--preset", "realistic",
                   "--output-path", str(outputs), "--temp-path", str(Path(work) / "temp")]
        log_path = logs / f"{session}_{mode}.log"
        recent = deque(maxlen=60)
        with log_path.open("x", encoding="utf-8", buffering=1) as logfile:
            monitor = None
            if mode == "CPU":
                try:
                    Monitor = runpy.run_path(str(repo / "colab_diagnostics.py"))["MemoryMonitor"]
                    monitor = Monitor(logs / f"{session}_CPU_diagnostico.jsonl")
                    print("Diagnóstico de memória:", monitor.filename)
                except (OSError, KeyError) as exc:
                    print("[IDEAL] Diagnóstico indisponível:", exc)
            tunnel_session = None
            process = None
            try:
                if access in ("WIREGUARD", DIRECT_ACCESS):
                    tunnel_session = TunnelSession(prepare_tunnel(home, endpoint, router_public_key,
                                                                   direct=access == DIRECT_ACCESS,
                                                                   domain=domain, profile=profile,
                                                                   client_ip=client_ip, router_ip=router_ip,
                                                                   wireguard_port=wireguard_port, https_port=https_port))
                    if access == DIRECT_ACCESS:
                        configure_direct_access(env, tunnel_session.tunnel, repo, home, profile)
                        Bridge = runpy.run_path(str(repo / "modules/tls_bridge.py"))["TLSBridgeProcess"]
                        tunnel_session.bridge = Bridge(tunnel_session.tunnel.cert_path, tunnel_session.tunnel.key_path,
                                                       tunnel_session.tunnel.config["domain"],
                                                       TUNNEL_LOCAL_TLS_PORT, TUNNEL_LOCAL_PORT)
                process = subprocess.Popen(command, cwd=repo, env=env, text=True, errors="replace",
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                if monitor is not None:
                    monitor.start(process.pid)
                for line in process.stdout:
                    print(line, end="", flush=True)
                    if "gradio.live" not in line:
                        logfile.write(line)
                        recent.append(line)
                    if "Servidor web inicializado" in line and tunnel_session is not None:
                        tunnel_session.start()
                    if "App started successful" in line:
                        logfile.flush()
                        report_usage()
                code = process.wait()
                if code:
                    print(f"\n[ERRO] Código de saída: {code} | Log: {log_path}")
                    print("".join(recent))
                    if code == -9:
                        print("[IDEAL] O processo recebeu SIGKILL (-9). "
                              "Isso pode ocorrer por falta de RAM ou encerramento externo da VM. "
                              "Confira a memória da sessão do Colab.")
                    if code == -11:
                        print("[IDEAL] O processo encerrou com SIGSEGV. "
                              "Reinicie a sessão do Colab antes de tentar novamente.")
                    raise RuntimeError(f"Fooocus encerrou com código {code}. Log: {log_path}")
            finally:
                if tunnel_session is not None:
                    tunnel_session.close()
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                if monitor is not None:
                    monitor.finish(process.returncode if process is not None else None)


if __name__ == "__main__":
    main(globals().get("PASTA_DRIVE", ""), globals().get("MODO_EXECUCAO", "GPU"),
         globals().get("MODO_ACESSO", "AUTO"), globals().get("WIREGUARD_ENDPOINT", ""),
         globals().get("WIREGUARD_ROUTER_PUBLIC_KEY", ""),
         domain=globals().get("DOMINIO_FOOOCUS", ""),
         profile=globals().get("WIREGUARD_PROFILE", "colab"),
         client_ip=globals().get("WIREGUARD_CLIENT_IP", ""),
         router_ip=globals().get("WIREGUARD_ROUTER_IP", ""),
         wireguard_port=globals().get("WIREGUARD_PORT", ""),
         https_port=globals().get("WIREGUARD_HTTPS_PORT", ""))
