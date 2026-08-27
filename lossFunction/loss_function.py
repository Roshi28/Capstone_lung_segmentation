"""
Combined synthetic-CXR loss: segmentation quality + image realism
=====================================================================
WHY THIS ISN'T ONE 14-WAY JOINT FIT
--------------------------------------
The 7 segmentation attributes (S_dice, s_comp, ...) live at METHOD level:
14 rows total, one per (person, method) pair, with an existing HSS target
to fit against.

The 7 realism attributes (Radial_PSD, Texture, ...) live at IMAGE level:
1596 rows, one per synthetic/real image pair, with NO existing target.

These two tables don't share rows, so there's no way to regress a single
14-weight combination against one target -- there isn't one shared
target that spans both granularities. Forcing them into one regression
would mean either fabricating a fake shared label or averaging away most
of what makes each table useful. Instead this script:

  1. Fits the 7 segmentation weights via gradient descent against the
     existing HSS column (exactly as before -- unchanged).
  2. Fits the 7 realism weights via Shannon entropy weighting (unsupervised
     -- no target needed, weights driven by how much each attribute
     actually varies across your 1596 images).
  3. Combines them as a top-level weighted sum:

        L_total = alpha * L_segmentation + (1 - alpha) * L_realism

     This keeps "did the segmentation get the right shape" and "does the
     synthetic image look realistic" as separable, interpretable
     quantities, rather than one number that could improve for either
     reason with no way to tell which.

If you later get PER-IMAGE segmentation attributes (S_dice etc. computed
for each of the same 1596 images, not just 14 method-aggregates) and a
genuine per-image quality label, a true single joint fit becomes
possible -- see the JOINT FIT section at the bottom for that case.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import openpyxl
except ImportError:
    raise SystemExit("pip install openpyxl --break-system-packages")

SEG_ATTRS = ["S_dice", "s_comp", "s_area", "s_balance", "s_height", "s_smooth", "S_anat"]
REALISM_ATTRS = ["Radial_PSD", "Texture", "Gradient", "Intensity", "Noise", "FFT_highfreq", "Sharpness"]


# ---------------------------------------------------------------------------
# Segmentation data loading (unchanged from before)
# ---------------------------------------------------------------------------
def load_gt_model_comparison(path: str):
    wb = openpyxl.load_workbook(path, data_only=True)
    ws = wb["GT Model Comparison"]
    rows = list(ws.iter_rows(values_only=True))[4:]
    people, methods, X, hss = [], [], [], []
    person = None
    for r in rows:
        if r[2] is None:
            continue
        if r[0]:
            person = r[0]
        feats = r[4:11]
        if any(f is None for f in feats) or r[11] is None:
            continue
        people.append(person)
        methods.append(r[2])
        X.append(feats)
        hss.append(r[11])
    return np.array(people), np.array(methods), np.array(X, dtype=float), np.array(hss, dtype=float)


def load_realism_csv(path: str):
    df = pd.read_csv(path)
    X = df[REALISM_ATTRS].to_numpy(dtype=float)
    return df, X


# ---------------------------------------------------------------------------
# 1. Segmentation weights: gradient descent against existing HSS (unchanged)
# ---------------------------------------------------------------------------
def softmax(theta: np.ndarray) -> np.ndarray:
    z = theta - theta.max()
    e = np.exp(z)
    return e / e.sum()


def train_weights(X, y, epochs=20000, lr=1.0, seed=0, verbose_every=0):
    rng = np.random.default_rng(seed)
    theta = rng.normal(scale=0.1, size=X.shape[1])
    history = []
    n = len(y)
    for epoch in range(epochs):
        w = softmax(theta)
        pred = X @ w
        err = pred - y
        loss = np.mean(err ** 2)
        history.append(loss)
        d_loss_d_w = (2.0 / n) * (X.T @ err)
        s = np.dot(d_loss_d_w, w)
        d_loss_d_theta = w * (d_loss_d_w - s)
        theta -= lr * d_loss_d_theta
        if verbose_every and epoch % verbose_every == 0:
            print(f"  epoch {epoch:5d}   loss={loss:.6f}")
    return softmax(theta), history


# ---------------------------------------------------------------------------
# 2. Realism weights: entropy weighting (unsupervised -- no target available)
# ---------------------------------------------------------------------------
def entropy_weights(X: np.ndarray) -> np.ndarray:
    """
    Standard Shannon-entropy weighting. An attribute that's nearly constant
    across your 1596 images tells you little about what separates a good
    synthetic image from a bad one, and gets down-weighted automatically;
    an attribute with a lot of spread gets up-weighted.
    """
    eps = 1e-12
    X = np.clip(X, eps, None)                              # entropy weighting needs positive values
    P = X / (X.sum(axis=0, keepdims=True) + eps)
    n = X.shape[0]
    E = -(P * np.log(P + eps)).sum(axis=0) / np.log(n)
    d = 1 - E
    return d / d.sum()


# ---------------------------------------------------------------------------
# Combined two-term loss
# ---------------------------------------------------------------------------
def segmentation_loss(seg_scores: np.ndarray, seg_weights: np.ndarray) -> float:
    return 1.0 - float(np.dot(seg_scores, seg_weights))


def realism_loss(realism_scores: np.ndarray, realism_weights: np.ndarray) -> float:
    return 1.0 - float(np.dot(realism_scores, realism_weights))


def combined_loss(seg_scores, realism_scores, seg_weights, realism_weights, alpha=0.5):
    """
    alpha: how much weight to give segmentation quality vs. image realism.
    alpha=1.0 -> segmentation only (ignores realism attributes entirely)
    alpha=0.0 -> realism only (ignores segmentation attributes entirely)
    alpha=0.5 -> equal say to both (the default -- change this if one
                 objective matters more for what you're using the loss for)
    """
    L_seg = segmentation_loss(seg_scores, seg_weights)
    L_real = realism_loss(realism_scores, realism_weights)
    return alpha * L_seg + (1 - alpha) * L_real


if __name__ == "__main__":
    SEG_PATH = r"D:\Capstone_lung_segmentation\Capstone_lung_segmentation\LP_03_Lung_Segmentation_Metrics_Normalised_Data.xlsx"
    REALISM_PATH = r"D:\Standard_Data\generated_results\realism_attributes.csv"

    # ---- 1. Segmentation weights (unchanged) ----
    print("=== Segmentation weights: gradient descent vs existing HSS ===")
    people, methods, X_seg, hss = load_gt_model_comparison(SEG_PATH)
    w_seg, history = train_weights(X_seg, hss, epochs=20000, lr=1.0, verbose_every=2000)
    print("\nLearned segmentation weights:")
    for a, w in zip(SEG_ATTRS, w_seg):
        print(f"  {a:10s} {w:.4f}")
    print(f"final training MSE: {history[-1]:.8f}")

    plt.figure(figsize=(6, 4))
    plt.plot(history)
    plt.xlabel("epoch")
    plt.ylabel("MSE loss (vs HSS)")
    plt.title("Segmentation weight training convergence")
    plt.tight_layout()
    plt.savefig("segmentation_training_curve.png", dpi=150)

    # ---- 2. Realism weights (entropy, unsupervised) ----
    print("\n=== Realism weights: entropy weighting on 1596 images ===")
    df_real, X_real = load_realism_csv(REALISM_PATH)
    w_real = entropy_weights(X_real)
    print("\nLearned realism weights:")
    for a, w in zip(REALISM_ATTRS, w_real):
        print(f"  {a:10s} {w:.4f}")

    # ---- 3. Final combined loss function ----
    ALPHA = 0.5  # <-- adjust: how much to weight segmentation vs realism
    print(f"\n=== Final combined loss (alpha={ALPHA}) ===")
    print("L_total = alpha * (1 - sum(w_seg * seg_attrs)) "
          "+ (1 - alpha) * (1 - sum(w_real * realism_attrs))")
    print("\nSegmentation weights:", dict(zip(SEG_ATTRS, np.round(w_seg, 4))))
    print("Realism weights:     ", dict(zip(REALISM_ATTRS, np.round(w_real, 4))))

    # Example: compute realism loss for every image, so you can see spread
    df_real["realism_loss"] = 1 - (X_real @ w_real)
    df_real.to_csv("realism_attributes_with_loss.csv", index=False)
    print(f"\nMean realism loss across all {len(df_real)} images: {df_real['realism_loss'].mean():.4f}")
    print("Worst 5 images (highest realism loss):")
    print(df_real.nlargest(5, "realism_loss")[["split", "class", "filename", "realism_loss"]])

    # -----------------------------------------------------------------------
    # JOINT FIT (only meaningful once you have per-image segmentation
    # attributes + a genuine per-image target). Uncomment and adapt once
    # that data exists:
    #
    # X_joint = np.hstack([X_seg_per_image, X_real_per_image])   # (n, 14)
    # w_joint, hist_joint = train_weights(X_joint, y_per_image_target,
    #                                      epochs=20000, lr=1.0)
    # -----------------------------------------------------------------------