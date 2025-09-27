from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import imageio.v3 as iio
import numpy as np

# Results go to output/part2/prepared/<pair_name>/

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
IMAGES_DIR = ROOT / "images"
OUTROOT = ROOT / "output" / "part2" / "prepared"
OUTROOT.mkdir(parents=True, exist_ok=True)

#img stuff
def _read_img(p: Path) -> np.ndarray:
    arr = iio.imread(p).astype(np.float32)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], -1)
    if arr.shape[2] == 4:
        arr = arr[..., :3]
    if arr.max() > 1.5:
        arr /= 255.0
    return arr

def imread_any(stem: str) -> np.ndarray:
    """Load by stem or explicit path so the configs stay compact."""
    p = Path(stem).expanduser()
    if p.suffix:
        for cand in (p, ROOT / p):
            if cand.exists():
                return _read_img(cand)
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"):
        cand = IMAGES_DIR / f"{stem}{ext}"
        if cand.exists():
            return _read_img(cand)
    raise FileNotFoundError(f"images/{stem}.* not found")

def center_crop_to_match(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # After resizing crop to the shared field of view so shapes match exactly.
    h = min(A.shape[0], B.shape[0])
    w = min(A.shape[1], B.shape[1])
    def cc(X):
        y0 = (X.shape[0] - h) // 2
        x0 = (X.shape[1] - w) // 2
        return X[y0:y0+h, x0:x0+w, ...]
    return cc(A), cc(B)

def save_img(path: Path, arr: np.ndarray) -> Path:
    # Clamp to display range and save as PNG for the HTML gallery.
    path.parent.mkdir(parents=True, exist_ok=True)
    u8 = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    iio.imwrite(path, u8)
    return path

# Gaussian blur 
def soft_gauss(mask: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return np.clip(mask, 0.0, 1.0)
    h, w = mask.shape[:2]
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    G = np.exp(-2.0 * (np.pi**2) * (sigma**2) * (fx*fx + fy*fy)).astype(np.float32)
    F = np.fft.fft2(mask)
    return np.clip(np.real(np.fft.ifft2(F * G)), 0.0, 1.0)

#  Masks 
def auto_fish_mask(img: np.ndarray) -> np.ndarray:
    # works for white bg fish
    dist = np.linalg.norm(img - 1.0, axis=2)
    m = (dist > 0.25).astype(np.float32)
    return soft_gauss(m, 1.0)

def oval_mask(h: int, w: int,
              cx: float, cy: float,
              rx: float, ry: float,
              angle_deg: float = 0.0,
              feather: float = 10.0) -> np.ndarray:
    # cx,cy,rx,ry in pixels
    Y, X = np.mgrid[0:h, 0:w]
    Xc = X - cx
    Yc = Y - cy
    a = np.deg2rad(angle_deg)
    ca, sa = np.cos(a), np.sin(a)
    xr = ca * Xc + sa * Yc
    yr = -sa * Xc + ca * Yc
    inside = ((xr / (rx + 1e-6))**2 + (yr / (ry + 1e-6))**2) <= 1.0
    m = inside.astype(np.float32)
    return soft_gauss(m, feather)

#  Config 
@dataclass
class PairCfg:
    name: str
    left: str
    right: str
    mask_kind: str = "none"     # 'none' | 'irregular' | 'oval' | 'step'
    # step mask options
    mask_orientation: str = "vertical"
    mask_ratio: float = 0.5
    mask_feather: float = 40.0

PAIRS: List[PairCfg] = [
    # fish - bird: keep existing behavior + export fish silhouette mask
    PairCfg(
        name="fish_bird",
        left="fish",
        right="bird",
        mask_kind="irregular",
    ),
    # hand - goat. Produce a soft oval mask.
    PairCfg(
        name="hand_goat",
        left="hand",
        right="goat",
        mask_kind="oval",
    ),
    # oraple uses raw images directly. no prep
]

# Process one pair 
def process(cfg: PairCfg) -> Dict[str, str]:
    # Load both images, resize to a shared crop, build the requested mask.
    A = imread_any(cfg.left)
    B = imread_any(cfg.right)
    A, B = center_crop_to_match(A, B)

    outdir = OUTROOT / cfg.name
    outdir.mkdir(parents=True, exist_ok=True)
    a_path = outdir / f"{cfg.name}_A_prepared.png"
    b_path = outdir / f"{cfg.name}_B_prepared.png"
    save_img(a_path, A)
    save_img(b_path, B)

    mask_path: Optional[Path] = None
    if cfg.mask_kind == "irregular" and cfg.name == "fish_bird":
        m = auto_fish_mask(A)
        mask_path = outdir / f"{cfg.name}_mask_irregular.png"
        save_img(mask_path, np.stack([m, m, m], -1))

    elif cfg.mask_kind == "oval" and cfg.name == "hand_goat":
        h, w = A.shape[:2]
        # Heuristic oval centered near palm
        cx = 0.52 * w
        cy = 0.55 * h
        rx = 0.22 * min(h, w)
        ry = 0.16 * min(h, w)
        m = oval_mask(h, w, cx, cy, rx, ry, angle_deg=0.0, feather=12.0)
        mask_path = outdir / f"{cfg.name}_mask_oval.png"
        save_img(mask_path, np.stack([m, m, m], -1))

    elif cfg.mask_kind == "step":
        h, w = A.shape[:2]
        m = np.zeros((h, w), np.float32)
        if cfg.mask_orientation == "vertical":
            m[:, : int(w * cfg.mask_ratio)] = 1.0
        else:
            m[: int(h * cfg.mask_ratio), :] = 1.0
        m = soft_gauss(m, cfg.mask_feather)
        mask_path = outdir / f"{cfg.name}_mask_step.png"
        save_img(mask_path, np.stack([m, m, m], -1))

    rep = {
        "pair": cfg.name,
        "A": str(a_path),
        "B": str(b_path),
    }
    if mask_path:
        rep["mask"] = str(mask_path)
    print(rep)
    return rep



def main():
    report: Dict[str, Dict[str, str]] = {}
    for cfg in PAIRS:
        report[cfg.name] = process(cfg)
    (OUTROOT / "prepare_report.json").write_text(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
