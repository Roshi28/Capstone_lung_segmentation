"""
Compute real-vs-synthetic image attributes -> small CSV
==========================================================
Run this LOCALLY on your machine, on your actual triptych files. It
never needs to leave your machine -- only the output CSV (a few KB)
needs to be shared back, instead of gigabytes of images.

FILE FORMAT (per your screenshot)
-----------------------------------
Each file is ONE combined image, three panels side by side:
    [ lung mask | synthetic CXR | real CXR ]
This script splits each file into its three panels, keeps the mask
(in case you want to restrict metrics to the lung region -- see
LUNG_ONLY below), and compares the synthetic panel against the real
panel to compute the 7 attributes.

WHAT IT COMPUTES (per file)
------------------------------
Each of the 7 attributes is computed on BOTH the synthetic and real
panels, then turned into a similarity score in [0, 1] (1.0 =
identical), the same convention as your segmentation attributes
(S_dice, s_comp, ...). This is deliberate: these need to be genuine
real-vs-synthetic COMPARISONS, not standalone scores of the synthetic
image alone.

  Intensity     - histogram intersection of pixel intensity distributions
  Gradient      - similarity of mean Sobel gradient magnitude
  Texture       - similarity of local (patch-wise) standard deviation
  Noise         - similarity of estimated noise level (Immerkaer's method)
  Sharpness     - similarity of Laplacian-variance sharpness
  FFT high-freq - similarity of high-frequency energy fraction in the FFT
  Radial PSD    - correlation between radially-averaged power spectra

REQUIREMENTS
-------------
pip install numpy scipy pillow --break-system-packages

IF YOUR PANELS AREN'T EXACTLY 1/3 EACH
-----------------------------------------
If your saved files have a border or gap between panels (the navy
strip in your screenshot might just be a display artifact, or it might
be baked into the actual file -- check one file to be sure), adjust
BORDER_MARGIN below to crop it out before splitting.
"""

import csv
import numpy as np
from pathlib import Path
from scipy.ndimage import uniform_filter, laplace, sobel

try:
    from PIL import Image
except ImportError:
    raise SystemExit("pip install pillow --break-system-packages")


# ---------------------------------------------------------------------------
# Image loading
# ---------------------------------------------------------------------------
def _to_float(img: Image.Image, size) -> np.ndarray:
    return np.asarray(img.resize(size), dtype=np.float32) / 255.0


def split_triptych(path: Path, size=(512, 512), border_margin: int = 0):
    """
    Loads ONE combined file [ mask | synthetic | real ] and splits it into
    three equal-width panels, each resized to `size` for consistency across
    files. `border_margin` (pixels) is cropped off all four edges first, in
    case your saved files have a visible border/gap between panels.

    Returns: (mask, synth_img, real_img) as float32 arrays in [0, 1].
    """
    img = Image.open(path).convert("L")
    W, H = img.size
    if border_margin:
        img = img.crop((border_margin, border_margin, W - border_margin, H - border_margin))
        W, H = img.size

    third = W // 3
    mask_panel = img.crop((0, 0, third, H))
    synth_panel = img.crop((third, 0, 2 * third, H))
    real_panel = img.crop((2 * third, 0, W, H))

    return (_to_float(mask_panel, size), _to_float(synth_panel, size), _to_float(real_panel, size))


# ---------------------------------------------------------------------------
# Similarity helpers
# ---------------------------------------------------------------------------
def ratio_similarity(a: float, b: float, eps=1e-8) -> float:
    """Bounded [0,1] similarity for two positive scalars. 1.0 = equal."""
    a, b = abs(a), abs(b)
    return min(a, b) / (max(a, b) + eps)


def hist_intersection(img_a: np.ndarray, img_b: np.ndarray, bins=64) -> float:
    """Histogram intersection of pixel intensities -- a standard bounded
    [0,1] distribution-similarity measure (1.0 = identical distributions)."""
    ha, _ = np.histogram(img_a, bins=bins, range=(0, 1), density=True)
    hb, _ = np.histogram(img_b, bins=bins, range=(0, 1), density=True)
    ha, hb = ha / (ha.sum() + 1e-8), hb / (hb.sum() + 1e-8)
    return float(np.minimum(ha, hb).sum())


# ---------------------------------------------------------------------------
# Per-image scalar descriptors
# ---------------------------------------------------------------------------
def gradient_magnitude(img: np.ndarray) -> float:
    gx, gy = sobel(img, axis=0), sobel(img, axis=1)
    return float(np.mean(np.hypot(gx, gy)))


def local_texture(img: np.ndarray, patch: int = 7) -> float:
    """Mean local standard deviation -- a simple, dependency-light texture proxy."""
    mean = uniform_filter(img, size=patch)
    mean_sq = uniform_filter(img ** 2, size=patch)
    local_var = np.clip(mean_sq - mean ** 2, 0, None)
    return float(np.mean(np.sqrt(local_var)))


def noise_estimate(img: np.ndarray) -> float:
    """Immerkaer's fast noise-level estimator (Laplacian-mask based)."""
    H, W = img.shape
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    from scipy.signal import convolve2d
    conv = convolve2d(img, M, mode="same")
    sigma = np.sqrt(np.pi / 2) / (6 * (W - 2) * (H - 2)) * np.sum(np.abs(conv))
    return float(sigma)


def sharpness_laplacian_var(img: np.ndarray) -> float:
    return float(np.var(laplace(img)))


def fft_high_freq_fraction(img: np.ndarray, cutoff_frac: float = 0.25) -> float:
    """Fraction of FFT magnitude energy outside a central low-frequency disk."""
    F = np.fft.fftshift(np.fft.fft2(img))
    mag = np.abs(F)
    H, W = img.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    r = np.hypot(yy - cy, xx - cx)
    cutoff = cutoff_frac * min(cy, cx)
    high = mag[r > cutoff].sum()
    total = mag.sum() + 1e-8
    return float(high / total)


def radial_psd(img: np.ndarray, n_bins: int = 40) -> np.ndarray:
    """Radially-averaged power spectral density, log-scaled, as a fixed-length
    profile so two images can be compared bin-by-bin."""
    F = np.fft.fftshift(np.fft.fft2(img))
    psd = np.abs(F) ** 2
    H, W = img.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    r = np.hypot(yy - cy, xx - cx).astype(np.int32)
    r_max = r.max()
    bin_edges = np.linspace(0, r_max, n_bins + 1)
    profile = np.zeros(n_bins)
    for i in range(n_bins):
        mask = (r >= bin_edges[i]) & (r < bin_edges[i + 1])
        profile[i] = psd[mask].mean() if mask.any() else 0.0
    return np.log1p(profile)


def radial_psd_similarity(img_a: np.ndarray, img_b: np.ndarray) -> float:
    pa, pb = radial_psd(img_a), radial_psd(img_b)
    corr = np.corrcoef(pa, pb)[0, 1]
    corr = 0.0 if np.isnan(corr) else corr
    return float((corr + 1) / 2)  # map [-1,1] -> [0,1]


# ---------------------------------------------------------------------------
# Per-pair attribute computation
# ---------------------------------------------------------------------------
ATTRS_NEW = ["Radial_PSD", "Texture", "Gradient", "Intensity", "Noise", "FFT_highfreq", "Sharpness"]


def compute_pair_attributes(real_img: np.ndarray, synth_img: np.ndarray) -> dict:
    return {
        "Radial_PSD":   radial_psd_similarity(real_img, synth_img),
        "Texture":      ratio_similarity(local_texture(real_img), local_texture(synth_img)),
        "Gradient":     ratio_similarity(gradient_magnitude(real_img), gradient_magnitude(synth_img)),
        "Intensity":    hist_intersection(real_img, synth_img),
        "Noise":        ratio_similarity(noise_estimate(real_img), noise_estimate(synth_img)),
        "FFT_highfreq": ratio_similarity(fft_high_freq_fraction(real_img), fft_high_freq_fraction(synth_img)),
        "Sharpness":    ratio_similarity(sharpness_laplacian_var(real_img), sharpness_laplacian_var(synth_img)),
    }


def compute_pair_raw_values(real_img: np.ndarray, synth_img: np.ndarray) -> dict:
    """
    Raw (non-combined) scalar for EACH image separately -- this is what you
    plot as two distributions (Real vs Synthetic) per attribute, unlike
    compute_pair_attributes() above which collapses each pair into one
    similarity number for the loss function.

    Radial_PSD and Intensity are inherently joint/comparison metrics
    (correlation of two profiles; histogram intersection) and can't be
    split into a single real-image-only and synth-image-only scalar the
    same principled way as the other 5. For those two, we log a proxy
    summary scalar per image (mean log-PSD "spectral energy" and mean
    pixel intensity respectively) -- fine for a distribution plot, but
    NOT the same quantity used in the loss function, so don't treat them
    as interchangeable with the similarity-score columns.
    """
    return {
        "real_Sharpness":       sharpness_laplacian_var(real_img),
        "synth_Sharpness":      sharpness_laplacian_var(synth_img),
        "real_Gradient":        gradient_magnitude(real_img),
        "synth_Gradient":       gradient_magnitude(synth_img),
        "real_Texture":         local_texture(real_img),
        "synth_Texture":        local_texture(synth_img),
        "real_Noise":           noise_estimate(real_img),
        "synth_Noise":          noise_estimate(synth_img),
        "real_FFT_highfreq":    fft_high_freq_fraction(real_img),
        "synth_FFT_highfreq":   fft_high_freq_fraction(synth_img),
        "real_Intensity":       float(np.mean(real_img)),          # proxy scalar, see docstring
        "synth_Intensity":      float(np.mean(synth_img)),         # proxy scalar, see docstring
        "real_Radial_PSD":      float(np.mean(radial_psd(real_img))),   # proxy scalar, see docstring
        "synth_Radial_PSD":     float(np.mean(radial_psd(synth_img))),  # proxy scalar, see docstring
    }


# ---------------------------------------------------------------------------
# Batch run over the whole split/class folder tree
# ---------------------------------------------------------------------------
IMG_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def find_split_class_files(root: Path):
    """
    Walks a tree shaped like:
        root/<split>/<class>/*.png
    e.g. root/train/covid-19/*.png, root/val/tb/*.png, root/test/normal/*.png
    Yields (split, class_name, file_path) for every image file found.
    """
    for split_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        split = split_dir.name
        for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            class_name = class_dir.name
            for f in sorted(class_dir.glob("*")):
                if f.suffix.lower() in IMG_EXTENSIONS:
                    yield split, class_name, f


def main(root_dir: str, out_csv: str,
         border_margin: int = 0, lung_only: bool = False, mask_threshold: float = 0.5,
         raw_out_csv: str = None):
    """
    root_dir     : the results_inverse folder, containing test/, train/, val/,
                   each containing class subfolders (covid19, normal, tb, ...),
                   each containing your [mask | synthetic | real] triptych files.
    border_margin: pixels to crop off each edge before splitting into thirds
                   (only needed if your files have a visible border/gap)
    lung_only    : if True, restricts all 7 attributes to pixels inside the
                   lung mask (uses the mask panel) instead of the whole image.
    raw_out_csv  : if given, ALSO writes a second CSV with the raw per-image
                   real_X / synth_X scalar values (for distribution plots),
                   in addition to the usual similarity-score CSV.
    """
    root = Path(root_dir)
    entries = list(find_split_class_files(root))
    if not entries:
        raise SystemExit(f"No image files found under {root} (expected root/<split>/<class>/*.png)")

    print(f"Found {len(entries)} triptych files across "
          f"{len(set(s for s, _, _ in entries))} splits and "
          f"{len(set(c for _, c, _ in entries))} classes")

    rows = []
    raw_rows = []
    for split, class_name, path in entries:
        try:
            mask, synth_img, real_img = split_triptych(path, border_margin=border_margin)
        except Exception as e:
            print(f"  SKIPPED {path} ({e})")
            continue

        if lung_only:
            lung = mask > mask_threshold
            synth_use = np.where(lung, synth_img, 0.0)
            real_use = np.where(lung, real_img, 0.0)
        else:
            synth_use, real_use = synth_img, real_img

        attrs = compute_pair_attributes(real_use, synth_use)
        attrs["filename"] = path.name
        attrs["split"] = split
        attrs["class"] = class_name
        rows.append(attrs)
        print(f"  [{split}/{class_name}] {path.name}: " +
              ", ".join(f"{k}={v:.3f}" for k, v in attrs.items() if k in ATTRS_NEW))

        if raw_out_csv:
            raw = compute_pair_raw_values(real_use, synth_use)
            raw["filename"] = path.name
            raw["split"] = split
            raw["class"] = class_name
            raw_rows.append(raw)

    fieldnames = ["split", "class", "filename"] + ATTRS_NEW
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} rows to {out_csv}")

    if raw_out_csv:
        raw_fieldnames = ["split", "class", "filename"] + [
            c for a in ATTRS_NEW for c in (f"real_{a}", f"synth_{a}")
        ]
        with open(raw_out_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=raw_fieldnames)
            writer.writeheader()
            writer.writerows(raw_rows)
        print(f"Saved {len(raw_rows)} rows to {raw_out_csv} (raw values, for distribution plots)")

    print("Share the CSV(s) back -- that's all that's needed.")


if __name__ == "__main__":
    # ---- HARD-CODED PATHS FOR YOUR TREE ----
    # D:\Standard_Data\generated_results\results_inverse\{test,train,val}\{class}\*.png
    ROOT_DIR = r"D:\Standard_Data\generated_results\results_inverse"
    OUT_CSV = r"D:\Standard_Data\generated_results\realism_attributes.csv"
    RAW_OUT_CSV = r"D:\Standard_Data\generated_results\realism_attributes_raw.csv"

    # If your saved files have a visible border/gap around the three panels,
    # set BORDER_MARGIN to the pixel width of that border. Leave 0 if not.
    BORDER_MARGIN = 0

    # Set True to restrict metrics to inside the lung mask only.
    LUNG_ONLY = False

    main(ROOT_DIR, OUT_CSV, border_margin=BORDER_MARGIN, lung_only=LUNG_ONLY, raw_out_csv=RAW_OUT_CSV)
