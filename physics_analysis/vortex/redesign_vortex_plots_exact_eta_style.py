from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# EXACT STYLE FROM eta full-range plot
# ============================================================

plt.rcParams["font.family"] = "Liberation Serif"
plt.rcParams["mathtext.fontset"] = "stix"

plt.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 30,
    "axes.labelsize": 26,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "legend.fontsize": 22,
})

BLUE = "#0047FF"
RED = "#FF1E1E"
GRAY = "#444444"
SHADE_ALPHA = 0.20

T_BKT = 0.9134

ROOT = Path(__file__).resolve().parents[2]
RESULT_DIR = ROOT / "correlation" / "results"

OUT_DIR = RESULT_DIR / "poster_eta_exact_style"
OUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# Helper
# ============================================================

def add_bkt_line(ax):
    ax.axvline(
        T_BKT,
        color=BLUE,
        linestyle=":",
        linewidth=2.8,
        label=rf"$T_{{BKT}}^{{fit}}={T_BKT:.4f}$",
    )


def finish_plot(
    ax,
    xlabel,
    ylabel,
    title,
    legend_loc="best",
    xlim=None,
):
    ax.set_xlabel(
        xlabel,
        fontsize=26,
        labelpad=12,
    )

    ax.set_ylabel(
        ylabel,
        fontsize=26,
        labelpad=12,
    )

    ax.set_title(
        title,
        fontsize=30,
        pad=18,
    )

    if xlim is not None:
        ax.set_xlim(*xlim)

    ax.grid(
        alpha=SHADE_ALPHA
    )

    ax.legend(
        fontsize=19,
        loc=legend_loc,
    )

    ax.figure.subplots_adjust(
        left=0.10,
        right=0.97,
        bottom=0.13,
        top=0.88,
    )


def save(fig, filename):
    path = OUT_DIR / filename

    fig.savefig(
        path,
        dpi=600,
        bbox_inches="tight",
    )

    plt.close(fig)
    print("saved:", path)


# ============================================================
# 1. Free vortex density
# ============================================================

def plot_free_vortex_density():
    path = (
        RESULT_DIR
        / "free_vortex_density"
        / "free_vortex_results.npz"
    )

    d = np.load(path)

    T = d["temperature_grid"].astype(float)

    # try known possible key names
    keys = list(d.files)

    print("Free vortex keys:", keys)

    def get_density(rc):
        candidates = [
            f"free_density_r{rc}",
            f"rho_free_rc{rc}",
            f"rho_rc{rc}",
            f"density_rc{rc}",
            f"free_density_rc{rc}",
        ]

        for k in candidates:
            if k in d:
                return d[k].astype(float)

        for k in keys:
            kl = k.lower()
            if (
                "rho" in kl
                and str(rc) in kl
                and "sem" not in kl
            ):
                return d[k].astype(float)

        raise KeyError(f"Cannot find density for rc={rc}")

    def get_sem(rc):
        candidates = [
            f"rho_free_rc{rc}_sem",
            f"rho_rc{rc}_sem",
            f"density_rc{rc}_sem",
            f"free_density_rc{rc}_sem",
        ]

        for k in candidates:
            if k in d:
                return d[k].astype(float)

        for k in keys:
            kl = k.lower()
            if (
                "rho" in kl
                and str(rc) in kl
                and "sem" in kl
            ):
                return d[k].astype(float)

        return None

    colors = {
        1: "#0047FF",
        2: "#FF1E1E",
        4: "#444444",
    }

    fig, ax = plt.subplots(
        figsize=(14, 8)
    )

    for rc in [1, 2, 4]:
        y = get_density(rc)
        sem = get_sem(rc)

        if sem is not None:
            ax.errorbar(
                T,
                y,
                yerr=sem,
                fmt="o-",
                color=colors[rc],
                ecolor=colors[rc],
                linewidth=2.8,
                markersize=6,
                capsize=3,
                label=rf"$r_c={rc}$",
            )
        else:
            ax.plot(
                T,
                y,
                "o-",
                color=colors[rc],
                linewidth=2.8,
                markersize=6,
                label=rf"$r_c={rc}$",
            )


    finish_plot(
        ax,
        xlabel="Temperature T",
        ylabel=r"Free vortex density $\rho_{\mathrm{free}}$",
        title="Free Vortex Density",
        legend_loc="upper left",
        xlim=(0.30, 1.80),
    )

    save(
        fig,
        "free_vortex_density_eta_style.png"
    )


# ============================================================
# 2. Optimal pairing ratio
# ============================================================

def plot_optimal_pairing():
    path = (
        RESULT_DIR
        / "vortex_optimal_pairing"
        / "optimal_pairing_results.npz"
    )

    d = np.load(path)

    print("Optimal pairing keys:", d.files)

    T = d["temperature_grid"].astype(float)

    if "ratio" in d:
        ratio = d["ratio"].astype(float)
    else:
        ratio = None
        for k in d.files:
            if "ratio" in k.lower():
                ratio = d[k].astype(float)
                break

        if ratio is None:
            raise KeyError("pairing ratio key not found")

    # remove meaningless low-statistics points if pair count exists
    mask = np.isfinite(ratio)

    if "mean_pair_count" in d:
        count = d["mean_pair_count"].astype(float)
        mask &= count >= 10

    fig, ax = plt.subplots(
        figsize=(14, 8)
    )

    ax.plot(
        T[mask],
        ratio[mask],
        "o-",
        color=BLUE,
        linewidth=2.8,
        markersize=6,
        label=r"$R_{\mathrm{pair}}$",
    )


    finish_plot(
        ax,
        xlabel="Temperature T",
        ylabel=r"Normalized pairing ratio $R_{\mathrm{pair}}$",
        title="Normalized Vortex-Antivortex Pairing",
        legend_loc="upper left",
        xlim=(0.65, 1.80),
    )

    save(
        fig,
        "optimal_pairing_ratio_eta_style.png"
    )


# ============================================================
# 3. Vorticity nearest correlation
# ============================================================

def plot_vorticity():
    path = (
        RESULT_DIR
        / "vorticity_correlation"
        / "vorticity_correlation_results.npz"
    )

    d = np.load(path)

    T = d["temperature_grid"].astype(float)
    y = -d["C_r1"].astype(float)
    sem = d["C_r1_sem"].astype(float)

    fig, ax = plt.subplots(
        figsize=(14, 8)
    )

    ax.errorbar(
        T,
        y,
        yerr=sem,
        fmt="o-",
        color=BLUE,
        ecolor=BLUE,
        linewidth=2.8,
        markersize=6,
        capsize=3,
        label=r"$-C_v(1)$",
    )


    finish_plot(
        ax,
        xlabel="Temperature T",
        ylabel=r"Nearest-range vorticity correlation $-C_v(1)$",
        title="Nearest-Range Vortex-Antivortex Correlation",
        legend_loc="upper right",
        xlim=(0.70, 1.10),
    )

    save(
        fig,
        "vorticity_nearest_eta_style.png"
    )


# ============================================================
# 4. Normalized charge correlation r=1
# ============================================================

def plot_charge_correlation():
    path = (
        RESULT_DIR
        / "normalized_charge_correlation"
        / "normalized_charge_correlation_results.npz"
    )

    d = np.load(path)

    T = d["temperature_grid"].astype(float)
    y = -d["Cq_r1"].astype(float)
    sem = d["Cq_r1_sem"].astype(float)

    fig, ax = plt.subplots(
        figsize=(14, 8)
    )

    ax.errorbar(
        T,
        y,
        yerr=sem,
        fmt="o-",
        color=BLUE,
        ecolor=BLUE,
        linewidth=2.8,
        markersize=6,
        capsize=3,
        label=r"$-C_q(1)$",
    )


    finish_plot(
        ax,
        xlabel="Temperature T",
        ylabel=r"Opposite-charge preference $-C_q(1)$",
        title="Nearest-Range Opposite-Charge Preference",
        legend_loc="upper right",
        xlim=(0.40, 1.80),
    )

    save(
        fig,
        "normalized_charge_r1_eta_style.png"
    )


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 72)
    print("EXACT ETA-STYLE VORTEX PLOTS")
    print("=" * 72)

    plot_free_vortex_density()
    plot_optimal_pairing()
    plot_vorticity()
    plot_charge_correlation()

    print("=" * 72)
    print("done")
    print("output:", OUT_DIR)
    print("=" * 72)


if __name__ == "__main__":
    main()
