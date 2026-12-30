"""Where LATO.2's code and weights live, and how the runner is started.

LATO.2 runs with ComfyUI's own Python: its pinned source is vendored in vendor/LATO.2 and its compiled dependencies
are replaced by the pure PyTorch stand-ins in runners/portable.py. Its weights are downloaded into ComfyUI's
models/lato2 on first use. lato2_config.json next to this file can override paths, as can LATO2_<KEY> environment
variables (LATO2_PYTHON, LATO2_REPO, LATO2_CKPT, LATO2_DINO_HUB_DIR, LATO2_TIMEOUT).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

NODE_DIR = Path(__file__).resolve().parent
RUNNER = NODE_DIR / "runners" / "lato2_runner.py"
CONFIG_PATH = NODE_DIR / "lato2_config.json"
REQUIRED = ("python", "repo")
PROGRESS_PREFIX = "[lato2 progress]"
WEIGHT_FILES = ("vflow.pt", "vvae.pt", "offset_head.pt", "tflow.pt", "tvae.pt", "voxel_encoder.pt")
WEIGHTS_REPO = "0x4c48/LATO.2"
WEIGHTS_REVISION = "a91090e8077b9318ab87ac08fd9eb905903d4515"  # 2026-08-15, the weights this node was tested with
DINO_MODEL = "dinov2_vitl14_reg"
DINO_REPO_DIR = "facebookresearch_dinov2_main"
# On Windows a runner started from a ComfyUI without a console would otherwise open a console window.
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def models_dir() -> Path:
    """ComfyUI/models/lato2 (or the same place relative to this folder outside ComfyUI)."""
    try:
        import folder_paths  # type: ignore
        return Path(folder_paths.models_dir) / "lato2"
    except Exception:
        return NODE_DIR.parents[1] / "models" / "lato2"


def config() -> dict:
    """This extension's layout, then lato2_config.json, then LATO2_* environment variables."""
    ckpt = models_dir()
    data = {"python": sys.executable, "repo": str(NODE_DIR / "vendor" / "LATO.2"),
            "ckpt": str(ckpt), "dino_hub_dir": str(ckpt / "dinov2"), "timeout": 1800}
    if CONFIG_PATH.is_file():
        with open(CONFIG_PATH, "r", encoding="utf-8") as handle:
            data.update(json.load(handle))
    for key, value in os.environ.items():
        if key.startswith("LATO2_") and key != "LATO2_PORTABLE":
            data[key[len("LATO2_"):].lower()] = value
    return data


def problems() -> list[str]:
    """What prevents running at all (code or Python missing). Missing weights are downloaded on first use."""
    settings = config()
    found = []
    for key in REQUIRED:
        value = settings.get(key)
        if not value:
            found.append(f"{key} is not set")
        elif not Path(value).exists():
            found.append(f"{key} does not exist: {value}")
    return found


def missing_models(settings: dict | None = None) -> list[str]:
    """Names of the weight files / DINOv2 cache entries not downloaded yet."""
    settings = config() if settings is None else settings
    ckpt = Path(settings.get("ckpt") or "")
    missing = [name for name in WEIGHT_FILES if not (ckpt / name).is_file()]
    dino = Path(settings.get("dino_hub_dir") or (ckpt / "dinov2"))
    if not (dino / DINO_REPO_DIR).is_dir():
        missing.append("DINOv2 code")
    if not any((dino / "checkpoints").glob("*.pth")):
        missing.append("DINOv2 weights")
    return missing


def status_text() -> str:
    found = problems()
    settings = config()
    missing = missing_models(settings)
    if found:
        state = "not available"
    elif missing:
        state = "ready (weights download automatically on first use)"
    else:
        state = "ready"
    lines = [f"LATO.2: {state}"]
    lines += [f"  {key}: {settings.get(key)}" for key in ("python", "repo", "ckpt", "dino_hub_dir")]
    if found:
        lines += [f"  problem: {p}" for p in found]
        lines.append(f"  install this extension (ComfyUI Manager or git clone) and its requirements; then restart ComfyUI")
    if missing:
        lines.append(f"  to download: {', '.join(missing)}")
    return "\n".join(lines)


def _echo(text: str) -> None:
    """Show a runner's line in ComfyUI's console. A console that cannot encode a character (Windows' cp1252 meets
    tqdm's block characters) gets a stand-in for it rather than failing the node."""
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        print(text.encode("ascii", "replace").decode("ascii"), flush=True)


def _stream(command: list[str], env: dict, cwd: str | None = None, timeout: float | None = None,
            lines: list[str] | None = None, on_line=None) -> int:
    """Run a helper process with its output echoed as [LATO.2] lines; returns its exit code."""
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                               encoding="utf-8", errors="replace", bufsize=1, creationflags=_NO_WINDOW)
    stored = lines if lines is not None else []

    def watchdog():
        if timeout is None:
            return
        deadline = time.time() + timeout
        while process.poll() is None:
            if time.time() > deadline:
                process.kill()
                return
            time.sleep(2)

    if timeout is not None:
        threading.Thread(target=watchdog, daemon=True).start()
    assert process.stdout is not None
    try:
        for line in process.stdout:
            line = line.rstrip("\n")
            stored.append(line)
            _echo(f"[LATO.2] {line}")
            if on_line is not None:
                on_line(line)
    except BaseException:
        process.kill()
        raise
    return process.wait()


def _download_weights(settings: dict, on_progress=None) -> None:
    ckpt = Path(settings["ckpt"])
    ckpt.mkdir(parents=True, exist_ok=True)
    _echo(f"[LATO.2] Downloading LATO.2 weights (about 3.4 GB) to {ckpt} ...")
    if on_progress is not None:
        on_progress(0, "Downloading LATO.2 weights")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError("huggingface_hub is missing: install this extension's requirements "
                           "(pip install -r requirements.txt, or ComfyUI Manager's Install Missing Dependencies) "
                           "and restart ComfyUI") from error
    snapshot_download(repo_id=WEIGHTS_REPO, revision=WEIGHTS_REVISION, local_dir=str(ckpt),
                      allow_patterns=list(WEIGHT_FILES))
    _echo(f"[LATO.2] LATO.2 weights downloaded to {ckpt}")


def _download_dinov2(settings: dict, on_progress=None) -> None:
    hub = Path(settings.get("dino_hub_dir") or (Path(settings["ckpt"]) / "dinov2"))
    hub.mkdir(parents=True, exist_ok=True)
    _echo(f"[LATO.2] Downloading DINOv2 ({DINO_MODEL}, about 1.1 GB) to {hub} ...")
    if on_progress is not None:
        on_progress(0, "Downloading DINOv2")
    script = ("import sys, torch\n"
              "hub = sys.argv[1]\n"
              "torch.hub.set_dir(hub)\n"
              f"torch.hub.load('facebookresearch/dinov2', {DINO_MODEL!r}, pretrained=True)\n"
              "print('DINOv2 ready')\n")
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    lines: list[str] = []
    code = _stream([settings.get("python") or sys.executable, "-u", "-c", script, str(hub)], env,
                   cwd=str(NODE_DIR), lines=lines)
    if code != 0:
        raise RuntimeError("downloading DINOv2 failed with exit code %d\n%s" % (code, "\n".join(lines[-20:])))


def ensure_models(settings: dict | None = None, on_progress=None) -> None:
    """Download LATO.2's weights and DINOv2 into the configured folders when they are not there yet."""
    settings = config() if settings is None else settings
    ckpt = Path(settings["ckpt"])
    missing_weights = [name for name in WEIGHT_FILES if not (ckpt / name).is_file()]
    if missing_weights:
        _download_weights(settings, on_progress)
    dino = Path(settings.get("dino_hub_dir") or (ckpt / "dinov2"))
    need_dino_code = not (dino / DINO_REPO_DIR).is_dir()
    need_dino_weights = not any((dino / "checkpoints").glob("*.pth"))
    if need_dino_code or need_dino_weights:
        _download_dinov2(settings, on_progress)
    still = missing_models(settings)
    if still:
        raise RuntimeError("LATO.2 model download did not complete: missing " + ", ".join(still))


def run(args: list[str], *, on_progress=None) -> str:
    """Run the LATO.2 runner with ComfyUI's Python. Lines starting with "[lato2 progress] N stage" call
    on_progress(N, stage). Returns the combined output; raises RuntimeError with its tail on failure."""
    found = problems()
    if found:
        raise RuntimeError("LATO.2 is not available: " + "; ".join(found)
                           + ". Reinstall this extension (ComfyUI Manager or git clone) and restart ComfyUI.")
    settings = config()
    ensure_models(settings, on_progress)
    timeout = float(settings.get("timeout") or 1800)
    command = [settings["python"], "-u", str(RUNNER), "--repo", settings["repo"], "--ckpt", settings["ckpt"],
               "--dino_hub_dir", settings.get("dino_hub_dir") or str(Path(settings["ckpt"]) / "dinov2"), *args]
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    lines: list[str] = []

    def on_line(line: str) -> None:
        if line.startswith(PROGRESS_PREFIX) and on_progress is not None:
            rest = line[len(PROGRESS_PREFIX):].strip().split(" ", 1)
            try:
                on_progress(float(rest[0]), rest[1] if len(rest) > 1 else "")
            except ValueError:
                pass

    started = time.time()
    code = _stream(command, env, cwd=str(NODE_DIR), timeout=timeout, lines=lines, on_line=on_line)
    output = "\n".join(lines)
    if code != 0:
        tail = "\n".join(lines[-25:])
        if time.time() - started >= timeout:
            raise RuntimeError(f"LATO.2 timed out after {timeout:.0f} s\n{tail}")
        raise RuntimeError(f"LATO.2 failed with exit code {code}\n{tail}")
    return output
