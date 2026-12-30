"""Remove Background - Blender 5.x Video Sequence Editor add-on.

Ported from tin2tin/remove_background (Blender 3.x/4.x) to Blender 5.x:

* uses the new ``sequence_editor.strips`` API (``strips.new_image`` etc.)
* runs rembg in a separate, user-configurable Python environment instead of
  pip-installing it into Blender (no administrator rights needed)
* keeps the source strip (muted) and puts the cut-out image sequence above it,
  copying its transform, crop, timing and audio
* refines the mask edge and removes the old backdrop colour from the edge
  pixels (no grey halo)
* runs in the background: the worker process is polled with a Blender
  application timer, so the interface stays responsive and progress is shown
  in the status bar.  Strip > Remove Background starts the job and
  Strip > Cancel Background Removal stops it.

Auto-installer:  the Preferences panel has a one-click **Install / Update
Worker Environment** button that creates a virtual environment, downloads
the required Python packages, and writes back the path automatically.
A CUDA-capable GPU build (onnxruntime-gpu) can also be installed directly.
If the built-in venv/pip are unusable the installer falls back to downloading
``uv`` (a standalone binary) which fetches its own CPython — so the addon
works even when no Python is installed on the system.  The Preferences panel
and the "environment not ready" dialog show the estimated download/installed
sizes and where the dependencies and AI models are stored.
"""

import json
import os
import platform
import queue
import shutil
import ssl
import subprocess
import sys
import textwrap
import threading
import time
import urllib.request

import bpy


# ---------------------------------------------------------------------------
# Built-in Worker Environment Installer
# ---------------------------------------------------------------------------

NUMPY_CONSTRAINT = "numpy<2.6"
REQUIRED_PACKAGES = ["rembg", "onnxruntime", "pillow", NUMPY_CONSTRAINT, "av"]
REQUIRED_IMPORTS = ["rembg", "onnxruntime", "PIL", "numpy", "av"]
_REQUIRED_NO_ONNX = ["rembg", "pillow", NUMPY_CONSTRAINT, "av"]
GPU_PKG = "onnxruntime-gpu"
CPU_PKG = "onnxruntime"

# Approximate footprint of the worker environment. Measured Dec 2026 on
# Windows x64 with Python 3.12 (rembg 2.0.98, onnxruntime 1.32.0, pillow 13.0.0,
# numpy 2.5.5, av 19.1.0, scipy 1.18.1, numba 0.68.1, llvmlite 0.50.0, ...).
# Package downloads are compressed wheels; installed sizes are unpacked.
# Other platforms and future package versions will differ somewhat.
CPU_DOWNLOAD_MB = 210
CPU_DISK_MB = 430
CUDA_DOWNLOAD_MB = 345
CUDA_DISK_MB = 850
# uv fallback (only used when no usable Python interpreter is found):
# uv binary (~30 MB) + its managed CPython 3.12 if needed.
UV_FALLBACK_DOWNLOAD_MB = 50
UV_FALLBACK_DISK_MB = 160
# Approximate size of each AI model file, downloaded on first use.
MODEL_SIZES_MB = {
    "u2net_human_seg": 168,
    "birefnet-general-lite": 214,
    "u2net": 176,
}
DEFAULT_MODEL_KEY = "u2net_human_seg"


class InstallerState:
    """Holds progress state shared between the background thread and UI timer."""

    def __init__(self):
        self.status = "idle"          # idle | checking | installing | done | error
        self.detail = ""              # human-readable description
        self.progress = 0             # 0–100
        self.cancelled = False
        self.success = False
        self.error_log = []
        self.result_python = None


def _base_env_dir():
    return os.path.join(os.path.expanduser("~"), ".remove_background")


def _default_env_dir():
    """Default virtual environment folder created by the installer."""
    return os.path.join(_base_env_dir(), "venv")


def _default_python():
    if os.name == "nt":
        return os.path.join(_default_env_dir(), "Scripts", "python.exe")
    return os.path.join(_default_env_dir(), "bin", "python")


def _subproc_kwargs():
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return kwargs


def _inst_run(cmd, timeout=120):
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
    env.setdefault("UV_PYTHON_DOWNLOADS", "automatic")
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        env=env,
        timeout=timeout,
        **_subproc_kwargs(),
    )


def _inst_run_streaming(cmd, cancel_check=None, line_callback=None, timeout=900):
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
    env.setdefault("UV_PYTHON_DOWNLOADS", "automatic")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
        **_subproc_kwargs(),
    )
    tail = []
    t0 = time.time()
    try:
        for raw in proc.stdout:
            line = raw.strip()
            if line:
                tail.append(line)
                if len(tail) > 50:
                    tail.pop(0)
                if line_callback:
                    line_callback(line[:95])
            if cancel_check and cancel_check():
                proc.terminate()
                return -1, "Cancelled by user."
            if timeout and (time.time() - t0) > timeout:
                proc.terminate()
                return -1, "Installation timed out."
        proc.wait(timeout=10)
    except Exception as exc:
        try:
            proc.terminate()
        except Exception:
            pass
        return -1, str(exc)
    return proc.returncode, "\n".join(tail)


def _find_candidate_pythons():
    candidates = []
    exe = getattr(sys, "executable", None)
    if exe and isinstance(exe, str) and os.path.isfile(exe):
        if "python" in os.path.basename(exe).lower():
            candidates.append(exe)

    bp = getattr(bpy.app, "binary_path_python", None)
    if bp and isinstance(bp, str) and os.path.isfile(bp):
        candidates.append(bp)

    for prefix in (getattr(sys, "prefix", ""), getattr(sys, "base_prefix", "")):
        if not prefix:
            continue
        for sub in (
            os.path.join(prefix, "bin", "python.exe"),
            os.path.join(prefix, "bin", "python3"),
            os.path.join(prefix, "bin", "python"),
            os.path.join(prefix, "Scripts", "python.exe"),
            os.path.join(prefix, "python.exe"),
        ):
            if os.path.isfile(sub):
                candidates.append(sub)

    for name in ("python3", "python"):
        found = shutil.which(name)
        if found:
            candidates.append(found)

    seen = set()
    result = []
    for c in candidates:
        norm = os.path.normcase(os.path.normpath(c))
        if norm not in seen:
            seen.add(norm)
            result.append(c)
    return result


def _get_usable_python():
    for p in _find_candidate_pythons():
        try:
            r = _inst_run([p, "-c", "import sys; print(sys.version_info[:2])"], timeout=10)
            if r.returncode == 0:
                return p
        except Exception:
            pass
    return None


def _verify_worker_imports(python_exe):
    ok, _ = _verify_worker_imports_detail(python_exe)
    return ok


def _verify_worker_imports_detail(python_exe, retries=2):
    """Return (ok, error_summary) when verifying required worker packages."""
    if not python_exe or not os.path.isfile(python_exe):
        return False, "Python executable not found."
    imports = ", ".join(REQUIRED_IMPORTS)
    last_err = ""
    for attempt in range(max(1, retries)):
        try:
            r = _inst_run(
                [python_exe, "-c", f"import {imports}; print('OK')"],
                timeout=180,
            )
            if r.returncode == 0 and "OK" in (r.stdout or ""):
                return True, ""
            detail = (r.stderr or r.stdout or f"exit code {r.returncode}").strip()
            lines = [ln.strip() for ln in detail.splitlines() if ln.strip()]
            last_err = " | ".join(lines[-2:])[:260]
        except Exception as exc:
            last_err = str(exc)[:260]
        if attempt + 1 < retries:
            time.sleep(1.5)
    return False, last_err or "Verification failed."


def _uv_platform_info():
    """Return (is_windows, download_url, archive_extension) for standalone uv."""
    is_arm = platform.machine().lower() in {"arm64", "aarch64"}
    if os.name == "nt":
        target = "aarch64-pc-windows-msvc" if is_arm else "x86_64-pc-windows-msvc"
        return (
            True,
            f"https://github.com/astral-sh/uv/releases/latest/download/uv-{target}.zip",
            ".zip",
        )
    sysname = platform.system().lower()
    if "darwin" in sysname:
        target = "aarch64-apple-darwin" if is_arm else "x86_64-apple-darwin"
    else:
        target = "aarch64-unknown-linux-gnu" if is_arm else "x86_64-unknown-linux-gnu"
    return (
        False,
        f"https://github.com/astral-sh/uv/releases/latest/download/uv-{target}.tar.gz",
        ".tar.gz",
    )


def _find_uv_exe(directory, is_win):
    base_name = "uv.exe" if is_win else "uv"
    direct = os.path.join(directory, base_name)
    if os.path.isfile(direct):
        return direct
    try:
        for entry in os.listdir(directory):
            sub = os.path.join(directory, entry, base_name)
            if os.path.isfile(sub):
                return sub
    except Exception:
        pass
    return None


def _ensure_uv_binary(dest_dir):
    existing = shutil.which("uv")
    if existing:
        return existing

    os.makedirs(dest_dir, exist_ok=True)
    is_win, url, ext = _uv_platform_info()
    cached = _find_uv_exe(dest_dir, is_win)
    if cached:
        return cached

    tmp_file = os.path.join(dest_dir, "uv_download_tmp" + ext)
    req = urllib.request.Request(url, headers={"User-Agent": "Blender-RemoveBackground/1.4"})
    try:
        try:
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_file, "wb") as out:
                shutil.copyfileobj(resp, out)
        except Exception:
            ctx = ssl._create_unverified_context()
            with urllib.request.urlopen(req, context=ctx, timeout=60) as resp, open(tmp_file, "wb") as out:
                shutil.copyfileobj(resp, out)

        if ext == ".zip":
            import zipfile
            with zipfile.ZipFile(tmp_file) as zf:
                zf.extractall(dest_dir)
        else:
            import tarfile
            with tarfile.open(tmp_file) as tf:
                tf.extractall(dest_dir)
        try:
            os.remove(tmp_file)
        except OSError:
            pass

        uv_bin = _find_uv_exe(dest_dir, is_win)
        if uv_bin and os.name != "nt" and not os.access(uv_bin, os.X_OK):
            try:
                os.chmod(uv_bin, 0o755)
            except OSError:
                pass
        return uv_bin
    except Exception:
        try:
            if os.path.exists(tmp_file):
                os.remove(tmp_file)
        except OSError:
            pass
        return None


def install_worker_environment(state, output_callback=None, cancel_check=None, gpu_cuda=False):
    """Create the virtual environment and install all worker dependencies."""
    venv_dir = _default_env_dir()
    venv_py = _default_python()

    state.status = "checking"
    state.detail = "Detecting Python interpreter ..."
    state.progress = 4

    py = _get_usable_python()
    pip_err = ""

    # ---------- 1. Try standard venv + pip ----------
    if py is not None:
        if output_callback:
            output_callback("Found Python: %s" % os.path.basename(py), 8)
        state.status = "installing"
        if output_callback:
            output_callback("Creating virtual environment ...", 12)

        os.makedirs(os.path.dirname(venv_dir), exist_ok=True)
        try:
            r_venv = _inst_run([py, "-m", "venv", "--clear", venv_dir], timeout=120)
            venv_ok = r_venv.returncode == 0 and os.path.isfile(venv_py)
        except Exception:
            venv_ok = False

        if venv_ok:
            if output_callback:
                output_callback("Ensuring pip is ready ...", 22)
            r_pip = _inst_run([venv_py, "-m", "pip", "--version"], timeout=30)
            if r_pip.returncode != 0:
                _inst_run([venv_py, "-m", "ensurepip", "--upgrade"], timeout=120)

            _inst_run_streaming(
                [venv_py, "-m", "pip", "install", "--upgrade", "pip"],
                cancel_check=cancel_check,
                line_callback=(lambda ln: output_callback(ln, 28)) if output_callback else None,
                timeout=180,
            )

            if cancel_check and cancel_check():
                state.status = "error"
                state.detail = "Cancelled by user."
                return False, state.detail, None

            if gpu_cuda:
                if output_callback:
                    output_callback("Installing rembg, pillow, numpy, av ...", 40)
                rc, pip_err = _inst_run_streaming(
                    [venv_py, "-m", "pip", "install", "--no-input", "--progress-bar", "off", *_REQUIRED_NO_ONNX],
                    cancel_check=cancel_check,
                    line_callback=(lambda ln: output_callback(ln, 55)) if output_callback else None,
                    timeout=900,
                )
                if rc == 0:
                    _inst_run([venv_py, "-m", "pip", "uninstall", "-y", CPU_PKG], timeout=120)
                    if output_callback:
                        output_callback("Installing onnxruntime-gpu ...", 75)
                    rc, pip_err = _inst_run_streaming(
                        [venv_py, "-m", "pip", "install", "--no-input", "--progress-bar", "off", GPU_PKG, NUMPY_CONSTRAINT],
                        cancel_check=cancel_check,
                        line_callback=(lambda ln: output_callback(ln, 85)) if output_callback else None,
                        timeout=900,
                    )
            else:
                if output_callback:
                    output_callback("Installing rembg, onnxruntime, pillow, numpy, av ...", 40)
                rc, pip_err = _inst_run_streaming(
                    [venv_py, "-m", "pip", "install", "--no-input", "--progress-bar", "off", *REQUIRED_PACKAGES],
                    cancel_check=cancel_check,
                    line_callback=(lambda ln: output_callback(ln, 65)) if output_callback else None,
                    timeout=900,
                )

            if cancel_check and cancel_check():
                state.status = "error"
                state.detail = "Cancelled by user."
                return False, state.detail, None

            if rc == 0:
                if output_callback:
                    output_callback("Verifying installed packages ...", 96)
                ok_imp, imp_err = _verify_worker_imports_detail(venv_py)
                if ok_imp:
                    state.result_python = venv_py
                    state.progress = 100
                    state.detail = "Done! Environment ready."
                    state.status = "done"
                    return True, state.detail, venv_py
                state.status = "error"
                state.detail = "Import check failed: %s" % imp_err
                return False, state.detail, None

    # ---------- 2. Fallback to standalone uv (fetches CPython 3.12) ----------
    if cancel_check and cancel_check():
        state.status = "error"
        state.detail = "Cancelled by user."
        return False, state.detail, None

    state.status = "installing"
    if output_callback:
        output_callback("Downloading standalone uv installer ...", 58)

    uv_bin = _ensure_uv_binary(os.path.join(_base_env_dir(), "uv_bin"))
    if uv_bin is None:
        state.status = "error"
        msg = "Could not download 'uv'. Check your internet connection, or install Python 3.10–3.12 and set Python Executable manually."
        if pip_err:
            msg = "pip failed: %s | %s" % (pip_err.splitlines()[-1][:140], msg)
        state.detail = msg
        return False, state.detail, None

    if output_callback:
        output_callback("Creating Python 3.12 virtual environment via uv ...", 64)

    rc_venv, out_venv = _inst_run_streaming(
        [uv_bin, "venv", "--clear", "--python", "3.12", venv_dir],
        cancel_check=cancel_check,
        line_callback=(lambda ln: output_callback(ln, 68)) if output_callback else None,
        timeout=300,
    )
    if rc_venv != 0 or not os.path.isfile(venv_py):
        state.status = "error"
        state.detail = "uv venv failed: %s" % (out_venv or "unknown error")[-300:]
        return False, state.detail, None

    if output_callback:
        output_callback("Installing rembg, pillow, numpy, av ...", 74)
    rc1, out1 = _inst_run_streaming(
        [uv_bin, "pip", "install", "--python", venv_py, *_REQUIRED_NO_ONNX],
        cancel_check=cancel_check,
        line_callback=(lambda ln: output_callback(ln, 82)) if output_callback else None,
        timeout=900,
    )
    if rc1 != 0:
        state.status = "error"
        state.detail = "uv pip install failed: %s" % (out1 or "unknown error")[-300:]
        return False, state.detail, None

    target_onnx = GPU_PKG if gpu_cuda else CPU_PKG
    if gpu_cuda:
        _inst_run([uv_bin, "pip", "uninstall", "--python", venv_py, CPU_PKG], timeout=120)

    if output_callback:
        output_callback("Installing %s ..." % target_onnx, 88)
    rc2, out2 = _inst_run_streaming(
        [uv_bin, "pip", "install", "--reinstall-package", target_onnx, "--python", venv_py, target_onnx, NUMPY_CONSTRAINT],
        cancel_check=cancel_check,
        line_callback=(lambda ln: output_callback(ln, 94)) if output_callback else None,
        timeout=900,
    )
    if rc2 != 0:
        state.status = "error"
        state.detail = "Failed installing %s: %s" % (target_onnx, (out2 or "")[-260:])
        return False, state.detail, None

    if output_callback:
        output_callback("Verifying installed packages ...", 98)

    ok_imp, imp_err = _verify_worker_imports_detail(venv_py)
    if not ok_imp:
        state.status = "error"
        state.detail = "Import check failed: %s" % imp_err
        return False, state.detail, None

    state.result_python = venv_py
    state.progress = 100
    state.detail = "Installation complete!"
    state.status = "done"
    return True, state.detail, venv_py


def _resolve_env_root(python_path):
    """Derive the virtual environment folder from *python_path*, or default."""
    if python_path:
        norm = os.path.normpath(python_path)
        parent = os.path.dirname(norm)
        if os.path.basename(parent).lower() in ("scripts", "bin"):
            return os.path.dirname(parent)
        if os.path.isdir(norm):
            return norm
        if os.path.isdir(parent):
            return parent
    return _default_env_dir()


def _resolve_models_dir():
    """Return the active AI model cache directory (~/.u2net or ~/.rembg)."""
    env_override = os.environ.get("U2NET_HOME", "").strip()
    if env_override:
        return os.path.abspath(os.path.expanduser(env_override))
    home = os.path.expanduser("~")
    legacy = os.path.join(home, ".u2net")
    if os.path.isdir(legacy):
        return legacy
    rembg_models = os.path.join(home, ".rembg", "models")
    if os.path.isdir(rembg_models):
        return rembg_models
    return os.path.join(home, ".rembg")


MODEL_ITEMS = [
    (
        "u2net_human_seg",
        "People - U2-Net Human (fast)",
        "Best for a person in front of a clean background; about 0.6 s per frame on CPU",
    ),
    (
        "birefnet-general-lite",
        "People / objects - BiRefNet Lite (slow, finer)",
        "Finer hair detail, but roughly 15-25 s per frame on CPU",
    ),
    (
        "u2net",
        "General objects - U2-Net (fast)",
        "General purpose objects; the model is downloaded on first use if missing",
    ),
]


# Currently running job state (module level so the timer keeps it alive).
_ACTIVE = None
_INSTALL_STATE = None
_POLL_INTERVAL = 0.2
_STATUS_GEN = 0


def _is_installing():
    """Return True only while a worker environment install is actively running."""
    return _INSTALL_STATE is not None and _INSTALL_STATE.status in ("checking", "installing")

# Cache environment check so UI draw() never blocks Blender's main thread.
# Maps (norm_path, mtime) -> bool
_ENV_CACHE = {}
_ENV_CHECKING = set()


def _invalidate_env_cache():
    _ENV_CACHE.clear()
    _ENV_CHECKING.clear()


def _env_cache_key(python_path):
    norm = os.path.normcase(os.path.abspath(python_path))
    try:
        mtime = os.path.getmtime(norm)
    except OSError:
        mtime = 0.0
    return (norm, mtime)


def _mark_env_ready(python_path):
    """Pre-warm the cache right after background installation verifies imports."""
    if python_path and os.path.isfile(python_path):
        _ENV_CACHE[_env_cache_key(python_path)] = True


def _get_prefs(context):
    try:
        return context.preferences.addons[__package__].preferences
    except Exception:
        return None


def _tag_redraw_all():
    """Force Preferences and Status Bar regions to redraw."""
    try:
        wm = bpy.context.window_manager
        if not wm:
            return
        for win in wm.windows:
            scr = win.screen
            if not scr:
                continue
            for area in scr.areas:
                if area.type in {"PREFERENCES", "STATUSBAR", "SEQUENCE_EDITOR"}:
                    area.tag_redraw()
    except Exception:
        pass


def _status_text(text):
    global _STATUS_GEN
    _STATUS_GEN += 1
    applied = False
    if text is None:
        try:
            wm = bpy.context.window_manager
            if wm:
                for win in wm.windows:
                    if win.workspace is not None:
                        win.workspace.status_text_set(None)
                        applied = True
        except Exception:
            pass
    if not applied:
        try:
            ws = getattr(bpy.context, "workspace", None)
            if ws is not None:
                ws.status_text_set(text)
                applied = True
        except Exception:
            pass
    if not applied:
        try:
            wm = bpy.context.window_manager
            if wm:
                for win in wm.windows:
                    if win.workspace is not None:
                        win.workspace.status_text_set(text)
        except Exception:
            pass
    _tag_redraw_all()


def _schedule_status_clear(delay):
    """Clear the status bar after *delay* seconds unless newer activity started."""
    gen = _STATUS_GEN

    def _clear():
        if _ACTIVE is None and not _is_installing() and _STATUS_GEN == gen:
            _status_text(None)
        return None

    bpy.app.timers.register(_clear, first_interval=delay)


def _draw_progress_bar(layout, factor, text):
    """Draw a Blender 4.0+/5.x progress bar, with label fallback."""
    clamped = max(0.0, min(1.0, float(factor)))
    if hasattr(layout, "progress"):
        try:
            layout.progress(factor=clamped, type="BAR", text=text)
            return
        except Exception:
            pass
    layout.label(text="%s (%d%%)" % (text, int(clamped * 100)))


def _draw_folder_row(layout, label, folder_path):
    """Draw a labeled folder path row with a compact Open button."""
    exists = bool(folder_path) and os.path.isdir(folder_path)
    row = layout.row(align=True)
    info = row.row(align=True)
    info.enabled = False
    suffix = "" if exists else "  (created on install / first run)"
    info.label(text="%s: %s%s" % (label, folder_path, suffix), icon="FILE_FOLDER")

    btn_row = row.row(align=True)
    btn_row.enabled = exists
    btn_row.ui_units_x = 4.2
    op = btn_row.operator("wm.path_open", text="Open", icon="FOLDER_REDIRECT")
    op.filepath = folder_path if exists else os.path.expanduser("~")


def _wrap_text_lines(text, width=80):
    """Wrap *text* into display lines, preserving blank lines and indentation.

    Long words (for example file paths) are kept intact instead of being split.
    """
    lines = []
    for raw in str(text).splitlines():
        if not raw.strip():
            lines.append("")
            continue
        indent = raw[: len(raw) - len(raw.lstrip())]
        parts = textwrap.wrap(
            raw.strip(),
            width=max(20, width - len(indent)),
            break_long_words=False,
            break_on_hyphens=False,
        )
        for part in parts or [""]:
            lines.append(indent + part)
    return lines


def _format_size_mb(mb):
    """Format a megabyte figure as '~123 MB' or '~1.2 GB'."""
    try:
        value = float(mb)
    except (TypeError, ValueError):
        return "unknown size"
    if value >= 1000.0:
        return "~%.1f GB" % (value / 1024.0)
    return "~%d MB" % int(round(value))


def _selected_model_size_mb(model_key):
    """Estimated size (MB) of the AI model that will be downloaded on first use."""
    key = model_key or DEFAULT_MODEL_KEY
    return MODEL_SIZES_MB.get(key, MODEL_SIZES_MB[DEFAULT_MODEL_KEY])


def _install_size_summary_lines(model_key=None):
    """Return the estimated download/disk usage lines shown before installing."""
    key = model_key or DEFAULT_MODEL_KEY
    return [
        "CPU build (%s): %s download, %s installed"
        % (
            CPU_PKG,
            _format_size_mb(CPU_DOWNLOAD_MB),
            _format_size_mb(CPU_DISK_MB),
        ),
        "CUDA build (%s): %s download, %s installed"
        % (
            GPU_PKG,
            _format_size_mb(CUDA_DOWNLOAD_MB),
            _format_size_mb(CUDA_DISK_MB),
        ),
        "uv fallback (only if no usable Python): +%s download, +%s installed"
        % (
            _format_size_mb(UV_FALLBACK_DOWNLOAD_MB),
            _format_size_mb(UV_FALLBACK_DISK_MB),
        ),
        "AI model '%s' (first use): %s"
        % (key, _format_size_mb(_selected_model_size_mb(key))),
    ]


def _draw_install_estimates(layout, model_key=None, show_locations=True):
    """Draw estimated dependency sizes and where they are installed."""
    col = layout.column(align=True)
    col.label(text="Estimated sizes (Windows x64, Python 3.12):", icon="INFO")
    for line in _install_size_summary_lines(model_key):
        row = col.row()
        row.enabled = False
        row.label(text="  " + line)
    if show_locations:
        col.separator(factor=0.5)
        col.label(
            text="Install location: %s" % _default_env_dir(),
            icon="FILE_FOLDER",
        )
        col.label(
            text="AI models location: %s" % _resolve_models_dir(),
            icon="FILE_FOLDER",
        )


def _status_draw(header, context):
    """Custom status bar draw: progress bar/text plus a clickable Cancel button."""
    inst = _INSTALL_STATE
    st = _ACTIVE
    installing = _is_installing()
    if not installing and st is None:
        return
    try:
        row = header.layout.row(align=True)
        if installing:
            pct = max(0, min(100, int(getattr(inst, "progress", 0))))
            detail = getattr(inst, "detail", "") or "Installing ..."
            bar_row = row.row(align=True)
            bar_row.ui_units_x = 18
            _draw_progress_bar(
                bar_row,
                pct / 100.0,
                "Installing dependencies (%d%%): %s" % (pct, detail),
            )
            row.separator()
            row.operator(
                SEQUENCER_OT_cancel_install.bl_idname,
                text="Cancel",
                icon="CANCEL",
            )
        elif st is not None:
            done_frames = int(st.get("frames", 0))
            expected = max(1, int(st.get("expected", 1)))
            bar_row = row.row(align=True)
            bar_row.ui_units_x = 16
            _draw_progress_bar(
                bar_row,
                done_frames / float(expected),
                "Remove Background: %d / %d frames" % (done_frames, expected),
            )
            row.separator()
            row.operator(
                SEQUENCER_OT_cancel_remove_background.bl_idname,
                text="Cancel",
                icon="CANCEL",
            )
    except Exception:
        pass


def _status_refresh():
    """Install/refresh the status bar draw function (also triggers redraw)."""
    _status_text(_status_draw)


def _report_error(message):
    print("Remove Background:", message)
    _status_text(None)
    try:
        wm = bpy.context.window_manager

        def draw(self, context):
            col = self.layout.column(align=True)
            lines = _wrap_text_lines(message, width=80)
            if len(lines) > 10:
                lines = lines[:9] + ["..."]
            for line in lines:
                col.label(text=line)

        wm.popup_menu(draw, title="Remove Background failed", icon="ERROR")
    except Exception:
        pass


def _check_environment(python_path, use_cache=True):
    """Synchronous check (used only when starting a job if not yet cached)."""
    if not python_path or not os.path.isfile(python_path):
        return False

    key = _env_cache_key(python_path)
    if use_cache and key in _ENV_CACHE:
        return _ENV_CACHE[key]

    ok = _verify_worker_imports(python_path)
    _ENV_CACHE[key] = ok
    return ok


def _check_environment_async(python_path):
    """Non-blocking check for UI draw(): returns 'missing', 'checking', 'ok', or 'broken'."""
    if not python_path or not os.path.isfile(python_path):
        return "missing"

    key = _env_cache_key(python_path)
    if key in _ENV_CACHE:
        return "ok" if _ENV_CACHE[key] else "broken"

    if key not in _ENV_CHECKING:
        _ENV_CHECKING.add(key)

        def _worker():
            ok = _verify_worker_imports(python_path)
            _ENV_CACHE[key] = ok
            _ENV_CHECKING.discard(key)
            try:
                bpy.app.timers.register(
                    lambda: (_tag_redraw_all(), None)[1], first_interval=0.05
                )
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    return "checking"


def _on_python_path_update(self, context):
    _invalidate_env_cache()


# ---------------------------------------------------------------------------
# Preferences
# ---------------------------------------------------------------------------

class RemoveBackgroundPreferences(bpy.types.AddonPreferences):
    bl_idname = __package__

    model: bpy.props.EnumProperty(
        name="AI Model",
        items=MODEL_ITEMS,
        default="u2net_human_seg",
        description="Segmentation model used by rembg",
    )
    device: bpy.props.EnumProperty(
        name="Device",
        items=[
            (
                "AUTO",
                "Auto (GPU if available)",
                "Use the NVIDIA GPU (CUDA) when onnxruntime-gpu provides CUDAExecutionProvider, otherwise use the CPU",
            ),
            (
                "GPU",
                "GPU (NVIDIA CUDA)",
                "Force the GPU; requires a CUDA-capable NVIDIA GPU and onnxruntime-gpu in the worker environment",
            ),
            (
                "CPU",
                "CPU",
                "Always run on the CPU",
            ),
        ],
        default="AUTO",
        description="Processing device used by the onnxruntime inference session",
    )
    python_path: bpy.props.StringProperty(
        name="Python Executable",
        subtype="FILE_PATH",
        default=_default_python(),
        update=_on_python_path_update,
        description=(
            "Python interpreter of a virtual environment containing "
            "rembg, onnxruntime (or onnxruntime-gpu for CUDA), Pillow, numpy and PyAV. "
            "Click 'Install' below to create this automatically."
        ),
    )

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        col.prop(self, "model")
        col.prop(self, "device")

        py = bpy.path.abspath(self.python_path) if self.python_path.strip() else ""
        installing = _is_installing()

        row = col.row()
        row.enabled = not installing
        row.prop(self, "python_path")

        # ---------- Active installation progress UI ----------
        show_storage_estimates = True
        if installing:
            pct = max(0, min(100, int(getattr(_INSTALL_STATE, "progress", 0))))
            detail = getattr(_INSTALL_STATE, "detail", "") or "Starting installation ..."

            pbox = layout.box()
            pcol = pbox.column(align=True)
            pcol.label(text="Installing Dependencies", icon="SORTTIME")
            pcol.separator(factor=0.5)
            bar_split = pcol.split(factor=0.84, align=True)
            _draw_progress_bar(bar_split, pct / 100.0, "%d%% — %s" % (pct, detail))
            bar_split.operator(
                SEQUENCER_OT_cancel_install.bl_idname,
                text="Cancel",
                icon="CANCEL",
            )
        else:
            env_state = _check_environment_async(py)
            env_ok = env_state == "ok"

            if env_state == "checking":
                chk_box = layout.box()
                chk_row = chk_box.row(align=True)
                chk_row.label(
                    text="Verifying worker environment in background ...",
                    icon="SORTTIME",
                )
            elif env_ok:
                ok_box = layout.box()
                ok_row = ok_box.row(align=True)
                ok_row.label(text="Environment ready:", icon="CHECKMARK")
                sub = ok_row.row(align=True)
                sub.enabled = False
                sub.label(text=py)
                reinstall_row = ok_row.row(align=True)
                reinstall_row.ui_units_x = 9.0
                reinstall_row.operator(
                    SEQUENCER_OT_install_worker_env.bl_idname,
                    text="Reinstall / Update (CPU)",
                    icon="FILE_REFRESH",
                ).gpu_cuda = False
            else:
                show_storage_estimates = False
                box = layout.box()
                wcol = box.column(align=True)

                wrow = wcol.row(align=True)
                wrow.label(
                    text="Warning: Dependencies / worker environment not ready",
                    icon="STRIP_COLOR_02",
                )

                path_row = wcol.row(align=True)
                path_row.enabled = False
                path_row.label(text="Target: %s" % (py if py else "<no path set>"))

                msg = wcol.row(align=True)
                if not py:
                    msg.label(
                        text="Status: No Python executable path specified.",
                        icon="STRIP_COLOR_02",
                    )
                elif not os.path.isfile(py):
                    msg.label(
                        text="Status: Python environment not created yet (file not found).",
                        icon="STRIP_COLOR_02",
                    )
                else:
                    msg.label(
                        text="Status: Required packages (rembg, onnxruntime, Pillow, numpy, av) missing.",
                        icon="STRIP_COLOR_02",
                    )

                wcol.separator()
                btn_row = wcol.row(align=True)
                btn = btn_row.operator(
                    SEQUENCER_OT_install_worker_env.bl_idname,
                    text="Install / Update Worker Environment (CPU)",
                    icon="IMPORT",
                )
                btn.gpu_cuda = False
                wcol.separator()
                _draw_install_estimates(wcol, self.model, show_locations=False)

            if self.device != "CPU":
                info_box = layout.box()
                info_col = info_box.column(align=True)
                info_col.label(
                    text="For GPU acceleration, install the NVIDIA CUDA build (onnxruntime-gpu):",
                    icon="STATUS_INFO_FILLED",
                )
                info_col.separator(factor=0.5)
                cuda_row = info_col.row(align=True)
                cuda_row.operator(
                    SEQUENCER_OT_install_worker_env.bl_idname,
                    text="Install NVIDIA CUDA Build",
                    icon="PLAY",
                ).gpu_cuda = True

            if env_ok:
                layout.label(
                    text="Tip: first use may download the selected AI model.",
                    icon="INFO",
                )

        # ---------- Storage Locations ----------
        loc_box = layout.box()
        loc_col = loc_box.column(align=True)
        loc_col.label(text="Storage Locations", icon="DISK_DRIVE")
        env_folder = _resolve_env_root(py)
        if not os.path.isdir(env_folder) and os.path.isdir(_base_env_dir()):
            env_folder = _base_env_dir()
        _draw_folder_row(loc_col, "Dependencies (venv)", env_folder)
        if show_storage_estimates:
            size_row = loc_col.row()
            size_row.active = False
            size_row.label(
                text="    CPU: %s download / %s installed   •   CUDA: %s download / %s installed"
                % (
                    _format_size_mb(CPU_DOWNLOAD_MB),
                    _format_size_mb(CPU_DISK_MB),
                    _format_size_mb(CUDA_DOWNLOAD_MB),
                    _format_size_mb(CUDA_DISK_MB),
                ),
            )
        loc_col.separator(factor=0.4)
        _draw_folder_row(loc_col, "AI Models Cache", _resolve_models_dir())
        if show_storage_estimates:
            model_row = loc_col.row()
            model_row.active = False
            model_row.label(
                text="    Model (%s): %s, downloaded on first use"
                % (self.model, _format_size_mb(_selected_model_size_mb(self.model))),
            )


# ---------------------------------------------------------------------------
# Prompt: environment not ready when removing background
# ---------------------------------------------------------------------------

class SEQUENCER_OT_prompt_no_env(bpy.types.Operator):
    """Prompt the user to install the worker environment"""

    bl_idname = "vse.prompt_no_env"
    bl_label = "Environment Not Ready"

    message: bpy.props.StringProperty(default="")

    def invoke(self, context, event):
        wm = context.window_manager
        return wm.invoke_popup(self, width=460)

    def execute(self, context):
        return {"CANCELLED"}

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)

        if _is_installing():
            pct = max(0, min(100, int(getattr(_INSTALL_STATE, "progress", 0))))
            detail = getattr(_INSTALL_STATE, "detail", "") or "Installing ..."
            col.label(text="Installing Dependencies", icon="SORTTIME")
            col.separator(factor=0.5)
            _draw_progress_bar(col, pct / 100.0, "%d%% — %s" % (pct, detail))
            col.separator(factor=0.5)
            col.operator(
                SEQUENCER_OT_cancel_install.bl_idname,
                text="Cancel Installation",
                icon="CANCEL",
            )
            return

        col.label(
            text="Warning: Worker dependencies not installed.",
            icon="STRIP_COLOR_02",
        )
        for line in _wrap_text_lines(self.message, width=80):
            row = col.row(align=True)
            row.label(text=line, icon="STRIP_COLOR_02" if line.strip() else "NONE")
        prefs = _get_prefs(context)
        model_key = prefs.model if prefs is not None else DEFAULT_MODEL_KEY
        col.separator(factor=0.5)
        est_box = col.box()
        _draw_install_estimates(est_box, model_key)
        col.separator()
        row = col.row(align=True)
        op = row.operator("wm.url_open", text="README – Installation steps", icon="URL")
        op.url = "https://github.com/tin2tin/remove_background#requirements"
        row = col.row(align=True)
        row.operator(
            SEQUENCER_OT_install_worker_env.bl_idname,
            text="Install Dependencies (CPU)",
            icon="IMPORT",
        ).gpu_cuda = False
        row = col.row(align=True)
        row.operator(
            SEQUENCER_OT_install_worker_env.bl_idname,
            text="Install NVIDIA CUDA Build",
            icon="PLAY",
        ).gpu_cuda = True
        if prefs is not None:
            col.separator()
            row = col.row(align=True)
            row.label(text="Or browse manually:")
            row.prop(prefs, "python_path", text="")

    @classmethod
    def poll(cls, context):
        return True


# ---------------------------------------------------------------------------
# Operator: install worker environment (runs in background via timer)
# ---------------------------------------------------------------------------

class SEQUENCER_OT_install_worker_env(bpy.types.Operator):
    """Create a virtual environment and install the required packages"""

    bl_idname = "vse.install_worker_env"
    bl_label = "Install Worker Environment"
    bl_options = {"REGISTER"}

    gpu_cuda: bpy.props.BoolProperty(default=False)

    @classmethod
    def poll(cls, context):
        return not _is_installing()

    def execute(self, context):
        if _is_installing():
            self.report({"WARNING"}, "An installation is already running.")
            return {"CANCELLED"}
        if _INSTALL_STATE is not None:
            _finalize_install(_INSTALL_STATE, show_popup=False)

        self._start_install(context, bool(self.gpu_cuda))
        return {"FINISHED"}

    def _start_install(self, context, gpu_cuda):
        """Kick off the install asynchronously using a background thread."""
        global _INSTALL_STATE

        state = InstallerState()
        state.status = "checking"
        state.detail = "Preparing installation ..."
        state.progress = 2
        _INSTALL_STATE = state

        def _on_progress(txt, pct):
            if _INSTALL_STATE is state:
                state._last = (txt, pct)

        def _run():
            try:
                success, detail, py_path = install_worker_environment(
                    state,
                    output_callback=_on_progress,
                    cancel_check=lambda: _INSTALL_STATE is not state or state.cancelled,
                    gpu_cuda=gpu_cuda,
                )
                if _INSTALL_STATE is state:
                    state.success = success
                    state.detail = detail
                    state.result_python = py_path
                    if not success and state.status not in ("done", "error"):
                        state.status = "error"
            except Exception as exc:
                if _INSTALL_STATE is state:
                    state.detail = "Exception: %s" % exc
                    state.success = False
                    state.status = "error"

        t = threading.Thread(target=_run, daemon=True)
        t.start()

        _status_refresh()
        bpy.app.timers.register(_poll_install, first_interval=0.2, persistent=True)


class SEQUENCER_OT_cancel_install(bpy.types.Operator):
    """Cancel the running environment installation"""

    bl_idname = "vse.cancel_install"
    bl_label = "Cancel Installation"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return _is_installing()

    def execute(self, context):
        if _INSTALL_STATE is not None:
            _INSTALL_STATE.cancelled = True
            _INSTALL_STATE.detail = "Cancelling ..."
        _tag_redraw_all()
        self.report({"INFO"}, "Cancelling installation ...")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Poll timer for install
# ---------------------------------------------------------------------------

def _finalize_install(st, show_popup=True):
    """Apply finished installer state, clear _INSTALL_STATE, and optionally notify."""
    global _INSTALL_STATE
    if st.status == "done":
        py = st.result_python
        if py:
            try:
                prefs = _get_prefs(bpy.context)
                if prefs:
                    prefs.python_path = py
            except Exception:
                pass
        _invalidate_env_cache()
        if py:
            _mark_env_ready(py)
        detail_msg = st.detail
        if _INSTALL_STATE is st:
            _INSTALL_STATE = None
        if show_popup:
            _status_text("Worker environment installed!")
            try:
                wm = bpy.context.window_manager

                def draw(self, cx):
                    col = self.layout.column()
                    col.label(text="Worker environment installed!", icon="CHECKMARK")
                    col.label(text=detail_msg)
                    col.label(text=py or "(auto-detected)")

                wm.popup_menu(draw, title="Installation Complete", icon="CHECKMARK")
            except Exception:
                pass
            _schedule_status_clear(8.0)
        return

    if st.status == "error":
        _invalidate_env_cache()
        err_detail = str(st.detail)
        was_cancelled = st.cancelled
        if _INSTALL_STATE is st:
            _INSTALL_STATE = None
        if show_popup:
            _status_text("Installation cancelled." if was_cancelled else "Installation failed.")
            if not was_cancelled:
                try:
                    wm = bpy.context.window_manager

                    def draw(self, cx):
                        col = self.layout.column(align=True)
                        lines = _wrap_text_lines(err_detail, width=80)
                        if len(lines) > 10:
                            lines = lines[:9] + ["..."]
                        for line in lines:
                            col.label(text=line)

                    wm.popup_menu(draw, title="Installation Failed", icon="ERROR")
                except Exception:
                    pass
            _schedule_status_clear(6.0)


def _poll_install():
    """Poll the background install thread and update UI state."""
    st = _INSTALL_STATE
    if st is None:
        return None

    if st.status not in ("done", "error"):
        last = getattr(st, "_last", None)
        if last:
            st.detail = last[0]
            st.progress = max(0, min(int(last[1]), 100))
            st._last = None

    if st.status in ("done", "error"):
        _finalize_install(st, show_popup=True)
        return None

    _status_refresh()
    return _POLL_INTERVAL


# ---------------------------------------------------------------------------
# Existing remove-background operators (unchanged logic)
# ---------------------------------------------------------------------------

def _pick_strip(se):
    strips = list(se.strips)
    active = se.active_strip
    if (
        active is not None
        and active.type in {"MOVIE", "IMAGE"}
        and active.select
        and any(s.name == active.name for s in strips)
    ):
        return active
    sel = [s for s in strips if s.select and s.type in {"MOVIE", "IMAGE"}]
    if len(sel) == 1:
        return sel[0]
    if len(sel) > 1:
        raise ValueError("Please select only one Movie or Image strip.")
    if (
        active is not None
        and active.type in {"MOVIE", "IMAGE"}
        and any(s.name == active.name for s in strips)
    ):
        return active
    raise ValueError("Select a Movie or Image strip in the Video Sequencer.")


def _snapshot(strip):
    return {
        "scene": bpy.context.scene.name,
        "strip": strip.name,
        "type": strip.type,
        "channel": strip.channel,
        "start": strip.frame_final_start,
        "end": strip.frame_final_end,
        "duration": strip.frame_final_duration,
        "transform": {
            "scale_x": strip.transform.scale_x,
            "scale_y": strip.transform.scale_y,
            "offset_x": strip.transform.offset_x,
            "offset_y": strip.transform.offset_y,
            "rotation": strip.transform.rotation,
        },
        "crop": {
            "min_x": strip.crop.min_x,
            "max_x": strip.crop.max_x,
            "min_y": strip.crop.min_y,
            "max_y": strip.crop.max_y,
        },
        "blend_type": strip.blend_type,
        "color_multiply": strip.color_multiply,
        "color_saturation": strip.color_saturation,
        "use_flip_x": strip.use_flip_x,
        "use_flip_y": strip.use_flip_y,
        "colorspace": strip.colorspace_settings.name,
        "single_image": strip.type == "IMAGE" and len(strip.elements) == 1,
    }


def _prepare(context, strip, output_dir):
    """Validate settings, create the output folder and write the job file."""
    prefs = _get_prefs(context)
    model = prefs.model if prefs else "u2net_human_seg"
    device = (prefs.device if prefs else "AUTO").lower()
    py = (
        bpy.path.abspath(prefs.python_path)
        if prefs and prefs.python_path.strip()
        else _default_python()
    )
    if not os.path.isfile(py):
        raise RuntimeError(
            "Python environment not found:\n%s\n\n"
            "Create the environment and install rembg, onnxruntime, "
            "Pillow, numpy and PyAV, or set the path in the add-on "
            "preferences." % py
        )
    worker_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "worker.py")
    if not os.path.isfile(worker_src):
        raise RuntimeError("Add-on worker script missing: %s" % worker_src)

    if strip.type == "MOVIE":
        source = bpy.path.abspath(strip.filepath)
        if not os.path.isfile(source):
            raise RuntimeError("Source movie not found:\n%s" % source)
        stem = os.path.splitext(os.path.basename(source))[0]
        default_out = os.path.join(os.path.dirname(source), stem + "_nobg_frames")
        start = max(0, int(strip.frame_offset_start))
        count = int(strip.frame_final_duration)
        if count <= 0:
            count = int(strip.frame_duration)
        job = {"kind": "movie", "input": source, "start": start, "count": count}
        source_path = source
    else:  # IMAGE
        directory = bpy.path.abspath(strip.directory) if strip.directory else ""
        files = []
        for elem in strip.elements:
            name = elem.filename
            path = name if os.path.isabs(name) else os.path.join(directory, name)
            files.append(os.path.normpath(path))
        if not files:
            raise RuntimeError("The image strip has no frames.")
        missing = [p for p in files if not os.path.isfile(p)]
        if missing:
            raise RuntimeError("Source image not found:\n%s" % missing[0])
        stem = os.path.splitext(os.path.basename(files[0]))[0]
        default_out = os.path.join(os.path.dirname(files[0]), stem + "_nobg_frames")
        job = {"kind": "images", "images": files, "start": 0, "count": len(files)}
        source_path = files[0]

    if output_dir.strip():
        out_dir = bpy.path.abspath(output_dir.strip())
    else:
        out_dir = default_out
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(out_dir):
        if name.startswith("frame_") and name.endswith(".png"):
            try:
                os.remove(os.path.join(out_dir, name))
            except OSError:
                pass
    job.update({"out_dir": out_dir, "model": model, "device": device})
    job_path = os.path.join(out_dir, "_remove_background_job.json")
    with open(job_path, "w", encoding="utf-8") as fh:
        json.dump(job, fh, indent=2)

    worker = os.path.join(out_dir, "_remove_background_worker.py")
    try:
        shutil.copyfile(worker_src, worker)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError("Could not stage worker script: %s" % exc)

    return {
        "out_dir": out_dir,
        "job_path": job_path,
        "job": job,
        "expected": int(job["count"]),
        "py": py,
        "worker": worker,
        "source_path": source_path,
    }


def _cleanup(st, remove_partial=False):
    wm = st.get("wm")
    if wm is not None:
        try:
            wm.progress_end()
        except Exception:
            pass
    proc = st.get("proc")
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
        except Exception:
            pass
    if remove_partial:
        try:
            for name in os.listdir(st["out_dir"]):
                if name.startswith("frame_") and name.endswith(".png"):
                    os.remove(os.path.join(st["out_dir"], name))
        except Exception:
            pass
    _status_text(None)


def _finish_job(st):
    """Add the transparent image strip and mute the source strip."""
    snap = st["snap"]
    count = int(st["done"])
    out_dir = st["out_dir"]
    source_path = st["source_path"]

    sc = bpy.data.scenes.get(snap["scene"])
    if sc is None:
        raise RuntimeError("The scene was closed while the job was running.")
    se = sc.sequence_editor
    if se is None:
        raise RuntimeError("The Video Sequencer was removed while the job ran.")
    strips = se.strips
    old = next((s for s in strips if s.name == snap["strip"]), None)

    files = ["frame_%04d.png" % i for i in range(1, count + 1)]
    first = os.path.join(out_dir, files[0])

    used = {s.channel for s in strips if s.type != "SOUND" and not s.mute}
    channel = snap["channel"] + 1
    while channel in used and channel < 128:
        channel += 1

    new = strips.new_image("Removed_Background_" + snap["strip"], first, channel, snap["start"])
    for name in files[1:]:
        new.elements.append(name)

    if snap["single_image"]:
        try:
            new.frame_final_duration = snap["duration"]
        except Exception:
            pass
    else:
        new.frame_final_duration = count

    new.blend_type = snap["blend_type"]
    new.alpha_mode = "STRAIGHT"
    for key, value in snap["transform"].items():
        try:
            setattr(new.transform, key, value)
        except Exception:
            pass
    for key, value in snap["crop"].items():
        try:
            setattr(new.crop, key, value)
        except Exception:
            pass
    for key in ("color_multiply", "color_saturation", "use_flip_x", "use_flip_y"):
        try:
            setattr(new, key, snap[key])
        except Exception:
            pass
    try:
        new.colorspace_settings.name = snap["colorspace"]
    except Exception:
        pass
    try:
        new.frame_final_start = snap["start"]
        new.frame_final_end = snap["start"] + (
            snap["duration"] if snap["single_image"] else count
        )
    except Exception:
        pass

    if old is not None:
        old.mute = True

    if snap["type"] == "MOVIE":
        src_norm = os.path.normcase(os.path.abspath(source_path))
        has_audio = False
        for s in strips:
            if s.type == "SOUND" and not s.mute:
                try:
                    sp = os.path.normcase(
                        os.path.abspath(bpy.path.abspath(s.sound.filepath))
                    )
                    if sp == src_norm:
                        has_audio = True
                        break
                except Exception:
                    pass
        if not has_audio:
            all_used = {s.channel for s in strips}
            ch = 1
            while ch in all_used and ch < 128:
                ch += 1
            try:
                strips.new_sound(
                    "Removed_Background_%s_audio" % os.path.basename(source_path),
                    source_path,
                    ch,
                    snap["start"],
                )
            except Exception:
                pass

    try:
        for s in strips:
            s.select = s == new
        se.active_strip = new
    except Exception:
        pass
    try:
        bpy.ops.sequencer.refresh_all()
    except Exception:
        pass
    try:
        bpy.ops.ed.undo_push(message="Remove Background")
    except Exception:
        pass
    _status_text("Remove Background: done (%d frames)" % count)
    _schedule_status_clear(6.0)


def _abort(st, message):
    global _ACTIVE
    if st is not None:
        _cleanup(st, remove_partial=True)
    _ACTIVE = None
    _report_error(message)


def _poll():
    """Application timer: drains worker output and finishes the job."""
    global _ACTIVE
    st = _ACTIVE
    if st is None:
        return None

    q = st["queue"]
    while True:
        try:
            line = q.get_nowait()
        except queue.Empty:
            break
        if line is None:
            st["reader_done"] = True
            continue
        if not line:
            continue
        st["log"].append(line)
        if len(st["log"]) > 40:
            st["log"].pop(0)
        if line.startswith("PROGRESS "):
            try:
                parts = line.split()
                st["frames"] = int(parts[1])
                wm = st.get("wm")
                if wm is not None:
                    try:
                        wm.progress_update(st["frames"])
                    except Exception:
                        pass
                _status_refresh()
            except Exception:
                pass
        elif line.startswith("DONE "):
            try:
                st["done"] = int(line.split()[1])
            except Exception:
                st["error"] = "Invalid worker response: %s" % line
        elif line.startswith("ERROR "):
            st["error"] = line[6:].strip()

    if st.get("error"):
        msg = st["error"]
        _abort(st, "Background removal failed: %s" % msg)
        return None

    if st.get("done") is not None:
        proc = st.get("proc")
        if proc is not None and proc.poll() is None:
            try:
                proc.wait(timeout=2)
            except Exception:
                pass
        _cleanup(st)
        _ACTIVE = None
        try:
            _finish_job(st)
        except Exception as exc:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            _report_error("Could not add result strip: %s" % exc)
        return None

    if st.get("reader_done"):
        proc = st.get("proc")
        rc = proc.poll() if proc is not None else None
        if rc is None and proc is not None:
            try:
                rc = proc.wait(timeout=1)
            except Exception:
                pass
        log_tail = " | ".join(st["log"][-3:]) if st.get("log") else ""
        msg = "Worker stopped unexpectedly (exit code %s)." % rc
        if log_tail:
            msg += " " + log_tail
        _abort(st, msg)
        return None

    return _POLL_INTERVAL


class SEQUENCER_OT_remove_background(bpy.types.Operator):
    """Remove the background of the selected Movie or Image strip"""

    bl_idname = "vse.remove_background"
    bl_label = "Remove Background"
    bl_options = {"REGISTER", "UNDO"}
    bl_description = (
        "Run AI background removal on the selected Movie or Image strip and "
        "place the transparent cut-out above it"
    )

    output_dir: bpy.props.StringProperty(
        name="Output Folder",
        subtype="DIR_PATH",
        default="",
        description=(
            "Folder for the transparent PNG frames. Leave empty to save next "
            "to the source media as <name>_nobg_frames"
        ),
    )

    @classmethod
    def poll(cls, context):
        sc = context.scene
        se = sc.sequence_editor if sc else None
        if not se:
            return False
        if _is_installing():
            return False
        return any(s.select and s.type in {"MOVIE", "IMAGE"} for s in se.strips)

    def execute(self, context):
        global _ACTIVE
        if _ACTIVE is not None:
            self.report({"ERROR"}, "A Remove Background job is already running.")
            return {"CANCELLED"}
        if _INSTALL_STATE is not None and not _is_installing():
            _finalize_install(_INSTALL_STATE, show_popup=False)

        prefs = _get_prefs(context)
        py_path = (
            bpy.path.abspath(prefs.python_path)
            if prefs and prefs.python_path.strip()
            else _default_python()
        )

        if not os.path.isfile(py_path) or not _check_environment(py_path, use_cache=True):
            detail_lines = []
            if not py_path or (py_path == _default_python() and not os.path.isfile(py_path)):
                detail_lines.append(
                    "No worker Python environment is installed yet."
                )
                detail_lines.append(
                    "Click an install button below or in Add-on Preferences."
                )
            elif not os.path.isfile(py_path):
                detail_lines.append(
                    "Python executable not found: %s" % py_path
                )
            else:
                detail_lines.append(
                    "Required packages are missing in: %s" % py_path
                )
            msg = "\n".join(detail_lines)

            try:
                return bpy.ops.vse.prompt_no_env("INVOKE_DEFAULT", message=msg)
            except Exception:
                self.report({"WARNING"}, msg)
                return {"CANCELLED"}

        se = context.scene.sequence_editor
        try:
            strip = _pick_strip(se)
            snap = _snapshot(strip)
            prep = _prepare(context, strip, self.output_dir)
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        cmd = [prep["py"], "-u", prep["worker"], "--job", prep["job_path"]]
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                **kwargs,
            )
        except Exception as exc:  # noqa: BLE001
            self.report({"ERROR"}, "Could not start worker: %s" % exc)
            return {"CANCELLED"}

        q = queue.Queue()

        def _reader(p, out_queue):
            try:
                for line in p.stdout:
                    out_queue.put(line.rstrip("\r\n"))
            except Exception:
                pass
            finally:
                out_queue.put(None)

        threading.Thread(target=_reader, args=(proc, q), daemon=True).start()

        wm = context.window_manager
        try:
            wm.progress_begin(0, max(1, prep["expected"]))
        except Exception:
            wm = None

        _ACTIVE = {
            "snap": snap,
            "out_dir": prep["out_dir"],
            "job_path": prep["job_path"],
            "job": prep["job"],
            "expected": prep["expected"],
            "py": prep["py"],
            "worker": prep["worker"],
            "source_path": prep["source_path"],
            "proc": proc,
            "queue": q,
            "log": [],
            "frames": 0,
            "done": None,
            "error": None,
            "reader_done": False,
            "wm": wm,
            "t0": time.time(),
            "_type": "remove",
        }
        _status_refresh()
        bpy.app.timers.register(_poll, first_interval=0.2, persistent=True)
        return {"FINISHED"}


class SEQUENCER_OT_cancel_remove_background(bpy.types.Operator):
    """Cancel the running background removal job"""

    bl_idname = "vse.cancel_remove_background"
    bl_label = "Cancel Background Removal"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return _ACTIVE is not None and _ACTIVE.get("_type") == "remove"

    def execute(self, context):
        global _ACTIVE
        st = _ACTIVE
        _ACTIVE = None
        if st is not None:
            _cleanup(st, remove_partial=True)
        self.report({"INFO"}, "Background removal cancelled.")
        return {"FINISHED"}


def _menu_func(self, context):
    self.layout.separator()
    self.layout.operator(
        SEQUENCER_OT_remove_background.bl_idname, icon="IMAGE_DATA"
    )
    if _ACTIVE is not None:
        self.layout.operator(
            SEQUENCER_OT_cancel_remove_background.bl_idname,
            text="Cancel Background Removal",
            icon="CANCEL",
        )
    if _is_installing():
        self.layout.operator(
            SEQUENCER_OT_cancel_install.bl_idname,
            text="Cancel Installation",
            icon="CANCEL",
        )


_classes = (
    RemoveBackgroundPreferences,
    SEQUENCER_OT_remove_background,
    SEQUENCER_OT_cancel_remove_background,
    SEQUENCER_OT_install_worker_env,
    SEQUENCER_OT_cancel_install,
    SEQUENCER_OT_prompt_no_env,
)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.SEQUENCER_MT_strip.append(_menu_func)


def unregister():
    global _ACTIVE, _INSTALL_STATE
    try:
        bpy.types.SEQUENCER_MT_strip.remove(_menu_func)
    except Exception:
        pass
    if _ACTIVE is not None:
        try:
            _cleanup(_ACTIVE, remove_partial=True)
        except Exception:
            pass
        _ACTIVE = None
    _INSTALL_STATE = None
    _invalidate_env_cache()
    _status_text(None)
    try:
        bpy.app.timers.unregister(_poll)
    except Exception:
        pass
    try:
        bpy.app.timers.unregister(_poll_install)
    except Exception:
        pass
    for cls in reversed(_classes):
        bpy.utils.unregister_class(cls)