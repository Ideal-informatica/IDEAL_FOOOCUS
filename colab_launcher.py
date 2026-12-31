"""Inicializador mantido no GitHub. Executado pela célula permanente do Colab."""
import os
from collections import deque
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = "https://github.com/Ideal-informatica/IDEAL_FOOOCUS.git"
PYTHON = sys.executable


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


def main(pasta_drive=""):
    from google.colab import drive

    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Selecione o ambiente 2026.04 do Colab com Python 3.12 e GPU T4.")
    subprocess.run([PYTHON, "-c", """
import torch
if not torch.cuda.is_available():
    raise RuntimeError("Selecione a GPU T4 no Colab.")
print(torch.cuda.get_device_name(0))
"""], check=True, timeout=90)

    drive.mount("/content/drive")
    home = Path("/content/drive/MyDrive")
    if not home.is_dir():
        raise RuntimeError("O Drive não foi montado. Verifique a autorização.")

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
               path_outputs=str(outputs), IDEAL_PROMPTS_PATH=str(prompts))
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
    print("Atenção: o link Gradio é público. Compartilhe-o apenas com pessoas de confiança.")
    print("Cada clique em Gerar cria uma pasta. Mantenha esta célula em execução.")
    # Inicialização original, sem autenticação adicional. O link é público.
    with tempfile.TemporaryDirectory(prefix="ideal-") as work:
        command = [PYTHON, "-u", "-X", "faulthandler", "-c", "import launch", "--share", "--always-high-vram", "--all-in-fp16",
                   "--disable-in-browser", "--disable-analytics", "--preset", "realistic",
                   "--output-path", str(outputs), "--temp-path", str(Path(work) / "temp")]
        log_path = logs / f"{session}.log"
        recent = deque(maxlen=60)
        with log_path.open("x", encoding="utf-8", buffering=1) as logfile:
            process = subprocess.Popen(command, cwd=repo, env=env, text=True, errors="replace",
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            try:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    if "gradio.live" not in line:
                        logfile.write(line)
                        recent.append(line)
                    if "App started successful" in line:
                        logfile.flush()
                        report_usage()
                code = process.wait()
                if code:
                    print(f"\n[ERRO] Código de saída: {code} | Log: {log_path}")
                    print("".join(recent))
                    if code == -11:
                        print("[IDEAL] O processo encerrou com SIGSEGV. "
                              "Reinicie a sessão do Colab antes de tentar novamente.")
                    raise RuntimeError(f"Fooocus encerrou com código {code}. Log: {log_path}")
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


if __name__ == "__main__":
    main(globals().get("PASTA_DRIVE", ""))
