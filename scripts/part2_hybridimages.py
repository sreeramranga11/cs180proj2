
from pathlib import Path
import json
import math
import numpy as np
import imageio.v3 as iio
import matplotlib.pyplot as plt

# --- Use the starter code's alignment function ---
import sys
import importlib
import subprocess
import time

ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = ROOT / "images"
OUTPUT_DIR = ROOT / "output" / "part2" / "hybridimages"
CACHE_DIR = ROOT / "cache"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SIPS_TIMEOUT = 20
MAX_DIM = 900


def debug(msg: str) -> None:
    """Print timestamped status messages so the CLI stays chatty."""
    timestamp = time.strftime("%H:%M:%S")
    print(f"[part2.2 {timestamp}] {msg}")
    sys.stdout.flush()


def convert_to_tiff(source: Path, max_dim: int = MAX_DIM) -> Path:
    """Use macOS sips to downsample and convert to TIFF for imageio."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    suffix = f"_max{max_dim}" if max_dim else ""
    target = CACHE_DIR / f"{source.stem}{suffix}.tiff"
    if target.exists():
        try:
            if target.stat().st_mtime >= source.stat().st_mtime:
                return target
        except FileNotFoundError:
            pass

    cmd = ["sips"]
    if max_dim:
        cmd.extend(["-Z", str(max_dim)])
    cmd.extend(["-s", "format", "tiff", str(source), "--out", str(target)])
    debug(f"Running sips for {source.name}")
    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=SIPS_TIMEOUT,
        )
    except subprocess.TimeoutExpired as exc:  # pragma: no cover
        raise RuntimeError(f"sips timeout for {source}") from exc
    return target


def load_image_any(stem: str, max_dim: int = MAX_DIM):
    # Search common extensions, convert to TIFF once, and cache the result.
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"):
        candidate = IMAGES_DIR / f"{stem}{ext}"
        if candidate.exists():
            converted = convert_to_tiff(candidate, max_dim=max_dim)
            debug(f"Loading {candidate.name} → {converted.name}")
            arr = iio.imread(converted).astype(np.float32)
            arr = autocrop_channels(arr)
            if arr.max() > 1.0:
                arr = arr / 255.0
            return arr.astype(np.float32), candidate
    raise FileNotFoundError(f"Could not find image for stem '{stem}' in {IMAGES_DIR} with common extensions.")


def _fallback_align(img1, img2):
    h = min(img1.shape[0], img2.shape[0])
    w = min(img1.shape[1], img2.shape[1])

    def crop(img):
        top = (img.shape[0] - h) // 2
        left = (img.shape[1] - w) // 2
        return img[top : top + h, left : left + w]

    return crop(img1), crop(img2)


try:  # prefer the starter's alignment when available
    align_mod = importlib.import_module("align_image_code")
    if not hasattr(align_mod, "align_images"):
        raise ImportError
    align_images = getattr(align_mod, "align_images")
    debug("Using align_image_code.align_images")
except Exception:  # pragma: no cover
    debug("align_image_code not found. Falling back to center crop alignment.")

    def align_images(img1, img2):
        return _fallback_align(img1, img2)

def autocrop_channels(img):
    # Convert grayscale and RGBA into plain RGB so later math stays simple.
    if img.ndim == 2:
        return np.stack([img, img, img], axis=-1)
    if img.shape[2] == 4:
        return img[..., :3]
    return img

def imread_any(stem: str):
    return load_image_any(stem)

def to_gray(img):
    if img.ndim == 2:
        return img
    if img.shape[2] == 1:
        return img[..., 0]
    if img.shape[2] == 2:
        return np.mean(img, axis=2)
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return 0.2989 * r + 0.5870 * g + 0.1140 * b

def gaussian_freq_kernel(shape, sigma):
    h, w = shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    g = np.exp(-2.0 * (math.pi**2) * (sigma**2) * (fx*fx + fy*fy))
    return g.astype(np.float32)

def lpf_fft(img, sigma):
    if sigma <= 0:
        return img.copy()
    h, w = img.shape[:2]
    G = gaussian_freq_kernel((h, w), sigma)
    if img.ndim == 2:
        F = np.fft.fft2(img)
        out = np.real(np.fft.ifft2(F * G))
        return out
    else:
        out = np.empty_like(img)
        for c in range(img.shape[2]):
            F = np.fft.fft2(img[..., c])
            out[..., c] = np.real(np.fft.ifft2(F * G))
        return out

def hpf_fft(img, sigma):
    return img - lpf_fft(img, sigma)

def clip01(x):
    return np.clip(x, 0.0, 1.0)

def save_image(name, arr):
    out_path = OUTPUT_DIR / name
    arr = clip01(arr)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    u8 = (arr * 255.0).astype(np.uint8)
    iio.imwrite(out_path, u8)
    return out_path

def fft_log_mag(gray):
    F = np.fft.fft2(gray)
    Fshift = np.fft.fftshift(F)
    mag = np.log(1e-6 + np.abs(Fshift))
    mag = mag - mag.min()
    if mag.max() > 0:
        mag = mag / mag.max()
    return mag

def make_freq_analysis_figure(pair_name, imgA, imgB, lowA, highB, hybrid):
    # log-magnitude FFT grids. helper
    fig, axes = plt.subplots(2, 5, figsize=(18, 6))
    axes = axes.ravel()
    imgs = [
        ("A (far image)", imgA),
        ("B (near image)", imgB),
        ("Low(A)", lowA),
        ("High(B)", 0.5 + highB * 0.5),
        ("Hybrid", hybrid),
    ]
    for i, (title, im) in enumerate(imgs):
        axes[i].imshow(clip01(im))
        axes[i].set_title(title)
        axes[i].axis("off")
    grays = [to_gray(x) for _, x in imgs]
    ffts = [fft_log_mag(g) for g in grays]
    for i, mag in enumerate(ffts):
        axes[5+i].imshow(mag, cmap="gray")
        axes[5+i].set_title(imgs[i][0] + " FFT")
        axes[5+i].axis("off")
    fig.suptitle(f"Frequency analysis: {pair_name}", fontsize=14)
    fig.tight_layout()
    out = OUTPUT_DIR / f"{pair_name}_frequency_analysis.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out

PAIR_CONFIGS = [
    {
        "name": "derek_nutmeg",
        "far": "DerekPicture",
        "near": "nutmeg",
        "defaults": {"sigma_low": 6.0, "sigma_high": 3.0, "alpha": 1.0, "beta": 1.0},
        "freq": False,
    },
    {
        "name": "pair1",
        "far": "pair1a",
        "near": "pair1b",
        "defaults": {"sigma_low": 8.0, "sigma_high": 4.0, "alpha": 1.0, "beta": 1.0},
        "freq": True,
    },
    {
        "name": "pair2",
        "far": "pair2a",
        "near": "pair2b",
        "defaults": {"sigma_low": 10.0, "sigma_high": 5.0, "alpha": 1.0, "beta": 1.0},
        "freq": False,
    },
    {
        "name": "pair3",
        "far": "pair3a",
        "near": "pair3b",
        "defaults": {"sigma_low": 12.0, "sigma_high": 6.0, "alpha": 1.0, "beta": 1.0},
        "freq": False,
    },
]

DEFAULT_PARAMS = {cfg["name"]: dict(cfg["defaults"]) for cfg in PAIR_CONFIGS}


def build_one_pair(cfg: dict, params: dict, do_freq_fig: bool = False):
    far_stem = cfg.get("far", f"{cfg['name']}a")
    near_stem = cfg.get("near", f"{cfg['name']}b")

    # Load using our file stems; alignment is delegated to the starter's align_images
    A_color, _ = imread_any(far_stem)  # far (low-pass)
    B_color, _ = imread_any(near_stem)  # near (high-pass)

    # Align via starter function
    try:
        A_aligned, B_aligned = align_images(A_color, B_color)
    except Exception as exc:
        debug(f"Alignment failed for {cfg['name']}: {exc}. Falling back to center crop.")
        A_aligned, B_aligned = _fallback_align(A_color, B_color)
    else:
        if A_aligned.shape != B_aligned.shape:
            debug(f"Alignment returned mismatched shapes for {cfg['name']}, applying fallback crop.")
            A_aligned, B_aligned = _fallback_align(A_aligned, B_aligned)
    A_gray = to_gray(A_aligned)
    B_gray = to_gray(B_aligned)

    # Filter and combine
    lowA = lpf_fft(A_gray, params["sigma_low"])
    highB = hpf_fft(B_gray, params["sigma_high"])
    alpha = params.get("alpha", 1.0)
    beta  = params.get("beta", 1.0)
    hybrid = clip01(alpha * lowA + beta * highB)

    name = cfg["name"]
    outs = {}
    outs["aligned_A"] = str(save_image(f"{name}_alignedA.png", A_gray))
    outs["aligned_B"] = str(save_image(f"{name}_alignedB.png", B_gray))
    outs["lowA"] = str(save_image(f"{name}_lowA.png", lowA))
    outs["highB_view"] = str(save_image(f"{name}_highB_view.png", clip01(0.5 + 0.5 * highB)))
    np.save(OUTPUT_DIR / f"{name}_highB_raw.npy", highB)
    outs["hybrid"] = str(save_image(f"{name}_hybrid.png", hybrid))
    if do_freq_fig:
        figp = make_freq_analysis_figure(name, A_aligned, B_aligned, lowA, highB, hybrid)
        outs["frequency_analysis"] = str(figp)
    return outs

def main(param_overrides_path: str = None):
    params = {name: dict(values) for name, values in DEFAULT_PARAMS.items()}
    if param_overrides_path:
        pfile = Path(param_overrides_path)
        if pfile.exists():
            user_params = json.loads(pfile.read_text())
            for k, v in user_params.items():
                base = params.setdefault(k, {})
                base.update(v)
    report = {}
    for cfg in PAIR_CONFIGS:
        name = cfg["name"]
        do_fig = cfg.get("freq", False)
        current_params = params.get(name, dict(cfg["defaults"]))
        try:
            outs = build_one_pair(cfg, current_params, do_freq_fig=do_fig)
            report[name] = outs
        except Exception as e:
            report[name] = {"error": str(e)}
    rpt_path = OUTPUT_DIR / "report.json"
    rpt_path.write_text(json.dumps(report, indent=2))
    return report, str(rpt_path)

if __name__ == "__main__":
    import sys
    param_file = sys.argv[1] if len(sys.argv) > 1 else None
    report, rpt_path = main(param_file)
    print("Wrote report to:", rpt_path)
    print(json.dumps(report, indent=2))
