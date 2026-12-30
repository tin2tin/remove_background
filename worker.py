"""Worker process for the Remove Background Blender add-on.

Runs in a separate Python environment that has rembg / onnxruntime / Pillow /
PyAV installed, so the Blender application itself stays clean.

Protocol (stdout, one item per line):
    INFO <text>
    PROGRESS <done> <total>
    DONE <processed_frames>
    ERROR <message>
"""

import argparse
import json
import os
import sys
import time
import traceback


def log(line):
    print(line, flush=True)


def load_session(model_name, device="auto"):
    # Prefer the legacy model cache in ~/.u2net when it exists (rembg checks
    # both locations, this makes it deterministic).
    legacy = os.path.join(os.path.expanduser("~"), ".u2net")
    if os.path.isdir(legacy):
        os.environ.setdefault("U2NET_HOME", legacy)

    import onnxruntime as ort
    from rembg import new_session

    device = (device or "auto").strip().lower()
    if device not in ("auto", "cpu", "gpu"):
        device = "auto"

    available = list(ort.get_available_providers())
    has_cuda = "CUDAExecutionProvider" in available
    log("INFO onnxruntime providers: %s" % ", ".join(available))

    if device == "cpu":
        providers = ["CPUExecutionProvider"]
    elif device == "gpu":
        if not has_cuda:
            raise RuntimeError(
                "GPU (CUDA) was selected, but onnxruntime has no "
                "CUDAExecutionProvider. Install onnxruntime-gpu (matching "
                "your NVIDIA driver / CUDA / cuDNN) into the worker Python "
                "environment, or set Device to Auto/CPU."
            )
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:  # auto: use CUDA when available, otherwise CPU
        if has_cuda:
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

    opts = ort.SessionOptions()
    try:
        cpu = os.cpu_count() or 4
        opts.intra_op_num_threads = max(1, min(8, cpu // 2))
    except Exception:
        pass
    opts.inter_op_num_threads = 1

    if providers[0] == "CUDAExecutionProvider":
        try:
            log("INFO Device: GPU (CUDAExecutionProvider)")
            session = new_session(
                model_name, sess_opts=opts, providers=providers
            )
            log("INFO Device in use: GPU (CUDA)")
            return session
        except Exception as exc:  # noqa: BLE001
            log("WARNING CUDA session failed: %s" % exc)
            if device == "gpu":
                raise RuntimeError("Failed to start CUDA session: %s" % exc)
            log("INFO CUDA unavailable at runtime, falling back to CPU")
            providers = ["CPUExecutionProvider"]

    log("INFO Device: CPU (CPUExecutionProvider)")
    session = new_session(model_name, sess_opts=opts, providers=providers)
    log("INFO Device in use: CPU")
    return session


def iter_frames(job):
    """Yield (index, PIL RGB image) tuples for the job."""
    kind = job["kind"]
    start = max(0, int(job.get("start") or 0))
    count = int(job.get("count") or 0)

    if kind == "images":
        from PIL import Image

        paths = list(job.get("images") or [])
        if count > 0:
            paths = paths[start : start + count]
        else:
            paths = paths[start:]
        total = len(paths)
        for i, path in enumerate(paths):
            with Image.open(path) as im:
                yield i, total, im.convert("RGB")

    elif kind == "movie":
        import av

        path = job["input"]
        if count <= 0:
            raise ValueError("Frame count must be positive for a movie strip")
        container = av.open(path)
        try:
            stream = container.streams.video[0]
            got = 0
            for idx, frame in enumerate(container.decode(stream)):
                if idx < start:
                    continue
                if got >= count:
                    break
                yield got, count, frame.to_image().convert("RGB")
                got += 1
            if got == 0:
                raise RuntimeError(
                    "No video frames decoded (start=%d, count=%d, file=%s)"
                    % (start, count, path)
                )
        finally:
            container.close()
    else:
        raise ValueError("Unsupported job kind: %r" % (kind,))


def process_frame(img, session):
    """Return an RGBA PIL image with the background removed.

    Pipeline:
      1. AI person/object mask (rembg session).
      2. Smoothstep alpha tightening (removes the wide soft border).
      3. If the backdrop is uniform, recover foreground colour by
         un-mixing the old background colour out of semi-transparent edge
         pixels (removes the light halo).
    """
    import numpy as np

    rgb = np.asarray(img, dtype=np.uint8)
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=-1)
    if rgb.shape[2] == 4:
        rgb = rgb[:, :, :3]

    mask = session.predict(img)[0]
    if mask.size != img.size:
        from PIL import Image

        mask = mask.resize(img.size, Image.Resampling.LANCZOS)
    raw = np.asarray(mask.convert("L"), dtype=np.float32) / 255.0

    # Detect a (nearly) uniform backdrop from pixels the AI marked as
    # background. Only then is single-colour un-mixing valid.
    uniform_bg = False
    bg_colour = None
    sel = raw < 0.01
    if float(sel.mean()) > 0.02:
        bg = rgb[sel].astype(np.float32) / 255.0
        lo = np.percentile(bg, 5, axis=0)
        hi = np.percentile(bg, 95, axis=0)
        if float(np.max(hi - lo)) < 0.05:
            uniform_bg = True
            bg_colour = np.median(bg, axis=0)

    # Tighten the soft mask edge: smoothstep between 0.2 and 0.8.
    a0 = np.clip((raw - 0.01) / 0.98, 0.0, 1.0)
    t = np.clip((a0 - 0.2) / 0.6, 0.0, 1.0)
    alpha = t * t * (3.0 - 2.0 * t)
    a3 = alpha[..., None]

    cf = rgb.astype(np.float32) / 255.0
    if uniform_bg:
        fg = (cf - (1.0 - a3) * bg_colour[None, None, :]) / np.maximum(a3, 0.05)
        fg = np.clip(fg, 0.0, 1.0)
    else:
        fg = cf
    fg = np.where(a3 < 0.02, 0.0, fg)

    from PIL import Image

    out = np.empty((rgb.shape[0], rgb.shape[1], 4), dtype=np.uint8)
    out[..., :3] = np.round(fg * 255.0).astype(np.uint8)
    out[..., 3] = np.round(alpha * 255.0).astype(np.uint8)
    out[out[..., 3] == 0, :3] = 0
    return Image.fromarray(out, "RGBA")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", required=True)
    args = parser.parse_args()

    with open(args.job, "r", encoding="utf-8") as fh:
        job = json.load(fh)

    out_dir = job["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    for name in os.listdir(out_dir):
        if name.startswith("frame_") and name.endswith(".png"):
            try:
                os.remove(os.path.join(out_dir, name))
            except OSError:
                pass

    model = job.get("model") or "u2net_human_seg"
    device = job.get("device") or "auto"
    log("INFO Loading model %s (device=%s)" % (model, device))
    t0 = time.time()
    session = load_session(model, device)
    log("INFO Model loaded in %.1f s" % (time.time() - t0))

    processed = 0
    for i, total, img in iter_frames(job):
        rgba = process_frame(img, session)
        rgba.save(
            os.path.join(out_dir, "frame_%04d.png" % (processed + 1)),
            compress_level=3,
        )
        processed += 1
        log("PROGRESS %d %d" % (processed, total))

    log("DONE %d" % processed)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001 - report every failure to Blender
        traceback.print_exc()
        log("ERROR %s: %s" % (type(exc).__name__, exc))
        sys.exit(1)
