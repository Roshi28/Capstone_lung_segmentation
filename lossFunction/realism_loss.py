"""
Synthetic CXR realism loss (entropy-weighted)
=================================================
Weights are computed via Shannon entropy weighting on your
realism_attributes.csv (1596 images) -- a closed-form calculation with
NO randomness, so re-running this on the same CSV always reproduces
the exact same weights. Only regenerating the CSV itself (different or
more images) would change them.
"""

import numpy as np
import pandas as pd

REALISM_ATTRS = ["Radial_PSD", "Texture", "Gradient", "Intensity", "Noise", "FFT_highfreq", "Sharpness"]


def entropy_weights(X: np.ndarray) -> np.ndarray:
    """
    Standard Shannon-entropy weighting. An attribute that's nearly constant
    across your images carries little information about what separates a
    good synthetic image from a bad one, and gets down-weighted
    automatically; an attribute with a lot of spread gets up-weighted.
    """
    eps = 1e-12
    X = np.clip(X, eps, None)
    P = X / (X.sum(axis=0, keepdims=True) + eps)
    n = X.shape[0]
    E = -(P * np.log(P + eps)).sum(axis=0) / np.log(n)
    d = 1 - E
    return d / d.sum()


def realism_loss(scores: np.ndarray, weights: np.ndarray) -> float:
    """scores: (7,) attribute values for ONE image, in REALISM_ATTRS order.
    Returns a scalar in [0,1]: 0 = perfect match to the real reference, 1 = worst."""
    return 1.0 - float(np.dot(scores, weights))


def batch_realism_loss(X: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Vectorised version for many images at once."""
    return 1.0 - X @ weights


if __name__ == "__main__":
    CSV_PATH = r"D:\Standard_Data\generated_results\realism_attributes.csv"

    df = pd.read_csv(CSV_PATH)
    X = df[REALISM_ATTRS].to_numpy(dtype=float)

    weights = entropy_weights(X)
    print("Realism weights:")
    for a, w in zip(REALISM_ATTRS, weights):
        print(f"  {a:14s} {w:.4f}")

    df["realism_loss"] = batch_realism_loss(X, weights)
    df.to_csv("realism_attributes_with_loss.csv", index=False)

    print(f"\nMean realism loss across {len(df)} images: {df['realism_loss'].mean():.4f}")
    print("Worst 5 images (highest realism loss):")
    print(df.nlargest(5, "realism_loss")[["split", "class", "filename", "realism_loss"]])