from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent

FIT_PATH = (
    ROOT
    / "correlation"
    / "results"
    / "combined_eta"
    / "eta_fit_L256_combined.npz"
)

CNN_PATH = (
    ROOT
    / "ml"
    / "results"
    / "eta_regressor"
    / "combined_dataset5_ensemble_seedwise"
    / "eta_combined_dataset5_seedwise.npz"
)

OUT_DIR = (
    ROOT
    / "ml"
    / "results"
    / "final_combined_eta"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

FIG_PATH = (
    OUT_DIR
    / "final_combined_eta_BKT.png"
)

SUMMARY_PATH = (
    OUT_DIR
    / "summary.txt"
)


fit = np.load(FIT_PATH)
cnn = np.load(CNN_PATH)


# ============================================================
# Load
# ============================================================

T_fit = fit["temperatures"].astype(float)
eta_fit = fit["eta"].astype(float)
eta_fit_err = fit["eta_err"].astype(float)
redchi2 = fit["redchi2"].astype(float)

T_cnn = cnn["temperatures"].astype(float)
eta_cnn = cnn["ensemble_mean"].astype(float)
eta_cnn_std = cnn["ensemble_std"].astype(float)

seed_crossings = cnn[
    "seed_crossings"
].astype(float)

T_fit_cross = float(
    fit["T_cross"]
)

T_cnn_cross = float(
    cnn["T_cross_ensemble"]
)

delta_T = (
    T_cnn_cross
    - T_fit_cross
)

seed_mean = np.mean(
    seed_crossings
)

seed_std = np.std(
    seed_crossings,
    ddof=1,
)


# ============================================================
# Restrict plot to physically relevant eta region
# ============================================================

fit_mask = (
    (T_fit >= 0.84)
    & (T_fit <= 0.95)
    & np.isfinite(eta_fit)
)

cnn_mask = (
    (T_cnn >= 0.84)
    & (T_cnn <= 0.95)
    & np.isfinite(eta_cnn)
)


# ============================================================
# Plot
# ============================================================

fig, ax = plt.subplots(
    figsize=(10.5, 6.8)
)


ax.errorbar(
    T_fit[fit_mask],
    eta_fit[fit_mask],
    yerr=eta_fit_err[fit_mask],
    fmt="o-",
    linewidth=2.2,
    markersize=5,
    capsize=3,
    label="Direct correlation fitting",
)


ax.plot(
    T_cnn[cnn_mask],
    eta_cnn[cnn_mask],
    "o-",
    linewidth=2.5,
    markersize=5,
    label="CNN ensemble",
)


ax.fill_between(
    T_cnn[cnn_mask],
    eta_cnn[cnn_mask]
    - eta_cnn_std[cnn_mask],
    eta_cnn[cnn_mask]
    + eta_cnn_std[cnn_mask],
    alpha=0.18,
    label="CNN seed variation",
)


ax.axhline(
    0.25,
    linestyle="--",
    linewidth=1.7,
    label=r"BKT criterion: $\eta=1/4$",
)


ax.axvline(
    T_fit_cross,
    linestyle=":",
    linewidth=2.0,
    label=(
        rf"$T_{{BKT}}^{{fit}}="
        f"{T_fit_cross:.4f}$"
    ),
)


ax.axvline(
    T_cnn_cross,
    linestyle="-.",
    linewidth=2.0,
    label=(
        rf"$T_{{BKT}}^{{CNN}}="
        f"{T_cnn_cross:.4f}$"
    ),
)


ax.set_xlabel(
    "Temperature T",
    fontsize=13,
)

ax.set_ylabel(
    r"Correlation exponent $\eta$",
    fontsize=13,
)

ax.set_title(
    "BKT transition from direct fitting and CNN-predicted eta",
    fontsize=14,
)

ax.grid(
    alpha=0.25
)

ax.legend(
    fontsize=9.5,
    loc="upper left",
)


text = (
    f"Direct fit:  {T_fit_cross:.4f}\n"
    f"CNN:         {T_cnn_cross:.4f}\n"
    f"Difference:  {delta_T:+.4f}\n"
    f"Seed std:    {seed_std:.4f}"
)

ax.text(
    0.975,
    0.05,
    text,
    transform=ax.transAxes,
    ha="right",
    va="bottom",
    fontsize=11,
    bbox=dict(
        boxstyle="round",
        alpha=0.12,
    ),
)


plt.tight_layout()

plt.savefig(
    FIG_PATH,
    dpi=300,
)

plt.close()


# ============================================================
# Summary
# ============================================================

lines = []

lines.append(
    "FINAL COMBINED ETA RESULT"
)

lines.append(
    "=" * 72
)

lines.append(
    f"T_BKT_fit_combined = "
    f"{T_fit_cross:.6f}"
)

lines.append(
    f"T_BKT_CNN_combined = "
    f"{T_cnn_cross:.6f}"
)

lines.append(
    f"Difference CNN-fit = "
    f"{delta_T:+.6f}"
)

lines.append("")

for i, tc in enumerate(
    seed_crossings
):
    lines.append(
        f"seed crossing {i+1} = "
        f"{tc:.6f}"
    )

lines.append("")

lines.append(
    f"Mean seed crossing = "
    f"{seed_mean:.6f}"
)

lines.append(
    f"Seed crossing std = "
    f"{seed_std:.6f}"
)

summary = "\n".join(lines)

print(summary)

SUMMARY_PATH.write_text(
    summary + "\n"
)

print()
print("Saved:")
print(FIG_PATH)
print(SUMMARY_PATH)
