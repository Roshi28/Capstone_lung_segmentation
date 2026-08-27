"""
Real vs. Synthetic distribution plots -- all 7 attributes
=============================================================
Run this AFTER compute_realism_attributes.py has produced
realism_attributes_raw.csv (needs the raw_out_csv columns, not just the
similarity CSV -- see that script's RAW_OUT_CSV setting).

WHY VIOLIN PLOTS
------------------
For ~1600 samples per group, a violin plot is generally the best choice:
  - Shows the full distribution shape (like a KDE), so you catch
    bimodality or skew that a box plot would hide.
  - Also shows median/IQR (like a box plot), so you don't lose the
    quick-comparison summary stats either.
  - Doesn't suffer from overplotting the way a scatter plot does at
    this sample size (see how dense your glcm.png scatter already is).

If you specifically want to match the box-plot style of your existing
brightness.png for a consistent report figure, swap `violinplot` for
`boxplot` below -- one-line change, marked where to do it.

REQUIREMENTS
-------------
pip install pandas matplotlib
"""

import pandas as pd
import matplotlib.pyplot as plt

ATTRS = ["Radial_PSD", "Texture", "Gradient", "Intensity", "Noise", "FFT_highfreq", "Sharpness"]


def plot_real_vs_synthetic(raw_csv_path: str, out_path: str = "real_vs_synthetic_attributes.png"):
    df = pd.read_csv(raw_csv_path)

    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()

    for i, attr in enumerate(ATTRS):
        ax = axes[i]
        real_vals = df[f"real_{attr}"].dropna()
        synth_vals = df[f"synth_{attr}"].dropna()

        # ---- violin plot (swap to ax.boxplot([...]) for box-plot style) ----
        parts = ax.violinplot([real_vals, synth_vals], showmedians=True)
        for pc, color in zip(parts["bodies"], ["#4C72B0", "#DD8452"]):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)

        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Real", "Synthetic"])
        ax.set_title(attr)

    # hide the unused 8th subplot slot
    axes[-1].axis("off")

    fig.suptitle("Real vs Synthetic CXR: per-attribute distributions", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    RAW_CSV = r"D:\Standard_Data\generated_results\realism_attributes_raw.csv"
    OUT_PNG = r"D:\Standard_Data\generated_results\real_vs_synthetic_attributes.png"
    plot_real_vs_synthetic(RAW_CSV, OUT_PNG)