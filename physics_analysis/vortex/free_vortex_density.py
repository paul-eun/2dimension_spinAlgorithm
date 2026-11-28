from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT
    / "data"
    / "vortex_maps_combined.npz"
)

OUT_DIR = (
    ROOT
    / "correlation"
    / "results"
    / "free_vortex_density"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Settings
# ============================================================

L = 256

T_MIN = 0.30
T_MAX = 1.80

R_CUTS = [
    1.0,
    2.0,
    4.0,
]

BKT_REFERENCE = 0.9134


# ============================================================
# Load
# ============================================================

d = np.load(
    DATA_PATH
)

maps = d[
    "vortex_maps"
]

temperatures = d[
    "temperatures"
].astype(float)

source = d[
    "source"
]

FINE_T_MIN = 0.860
FINE_T_MAX = 0.960

use_mask = (
    (
        (
            temperatures < FINE_T_MIN
        )
        |
        (
            temperatures > FINE_T_MAX
        )
    )
    &
    (
        source == "coarse"
    )
) | (
    (
        temperatures >= FINE_T_MIN
    )
    &
    (
        temperatures <= FINE_T_MAX
    )
    &
    (
        source == "fine"
    )
)

maps = maps[
    use_mask
]

temperatures = temperatures[
    use_mask
]

print()
print("=" * 72)
print("FREE VORTEX ANALYSIS")
print("=" * 72)

print(
    "maps:",
    maps.shape
)

print(
    "temperatures:",
    temperatures.shape
)


# ============================================================
# Helper
# ============================================================

def nearest_opposite_distances(
    plus,
    minus,
    L,
):

    plus = np.asarray(
        plus,
        dtype=float
    )

    minus = np.asarray(
        minus,
        dtype=float
    )

    # If one species is missing,
    # all defects of the other species
    # are effectively free.
    if len(plus) == 0:
        d_plus = np.empty(
            0,
            dtype=float
        )

        d_minus = np.full(
            len(minus),
            np.inf,
            dtype=float
        )

        return (
            d_plus,
            d_minus
        )

    if len(minus) == 0:
        d_plus = np.full(
            len(plus),
            np.inf,
            dtype=float
        )

        d_minus = np.empty(
            0,
            dtype=float
        )

        return (
            d_plus,
            d_minus
        )

    minus_tree = cKDTree(
        minus,
        boxsize=L
    )

    plus_tree = cKDTree(
        plus,
        boxsize=L
    )

    d_plus, _ = minus_tree.query(
        plus,
        k=1
    )

    d_minus, _ = plus_tree.query(
        minus,
        k=1
    )

    return (
        d_plus,
        d_minus
    )


# ============================================================
# Temperature selection
# ============================================================

unique_T = np.array(
    sorted(
        np.unique(
            temperatures
        )
    )
)

T_grid = unique_T[
    (
        unique_T >= T_MIN
    )
    &
    (
        unique_T <= T_MAX
    )
]


# ============================================================
# Containers
# ============================================================

mean_fraction = {
    r: []
    for r in R_CUTS
}

sem_fraction = {
    r: []
    for r in R_CUTS
}

mean_density = {
    r: []
    for r in R_CUTS
}

sem_density = {
    r: []
    for r in R_CUTS
}

mean_total_density = []

mean_defect_count = []


# ============================================================
# Analysis
# ============================================================

for T in T_grid:

    indices = np.where(
        np.isclose(
            temperatures,
            T
        )
    )[0]

    fractions_by_r = {
        r: []
        for r in R_CUTS
    }

    densities_by_r = {
        r: []
        for r in R_CUTS
    }

    total_density_values = []
    defect_count_values = []

    for idx in indices:

        vm = maps[
            idx
        ]

        plus = np.argwhere(
            vm == 1
        )

        minus = np.argwhere(
            vm == -1
        )

        n_total = (
            len(plus)
            + len(minus)
        )

        defect_count_values.append(
            n_total
        )

        total_density_values.append(
            n_total
            / float(L * L)
        )

        if n_total == 0:

            for r_cut in R_CUTS:

                fractions_by_r[
                    r_cut
                ].append(
                    0.0
                )

                densities_by_r[
                    r_cut
                ].append(
                    0.0
                )

            continue

        d_plus, d_minus = (
            nearest_opposite_distances(
                plus,
                minus,
                L
            )
        )

        all_distances = np.concatenate(
            [
                d_plus,
                d_minus
            ]
        )

        for r_cut in R_CUTS:

            n_free = int(
                np.sum(
                    all_distances
                    > r_cut
                )
            )

            free_fraction = (
                n_free
                / n_total
            )

            free_density = (
                n_free
                / float(L * L)
            )

            fractions_by_r[
                r_cut
            ].append(
                free_fraction
            )

            densities_by_r[
                r_cut
            ].append(
                free_density
            )

    # --------------------------------------------------------
    # Aggregate
    # --------------------------------------------------------

    mean_total_density.append(
        np.mean(
            total_density_values
        )
    )

    mean_defect_count.append(
        np.mean(
            defect_count_values
        )
    )

    print()
    print(
        f"T={T:.3f} | "
        f"maps={len(indices):3d} | "
        f"<Ndef>={np.mean(defect_count_values):8.2f}"
    )

    for r_cut in R_CUTS:

        f = np.asarray(
            fractions_by_r[
                r_cut
            ],
            dtype=float
        )

        rho = np.asarray(
            densities_by_r[
                r_cut
            ],
            dtype=float
        )

        mf = np.mean(
            f
        )

        sf = (
            np.std(
                f,
                ddof=1
            )
            / np.sqrt(
                len(f)
            )
            if len(f) > 1
            else np.nan
        )

        mrho = np.mean(
            rho
        )

        srho = (
            np.std(
                rho,
                ddof=1
            )
            / np.sqrt(
                len(rho)
            )
            if len(rho) > 1
            else np.nan
        )

        mean_fraction[
            r_cut
        ].append(
            mf
        )

        sem_fraction[
            r_cut
        ].append(
            sf
        )

        mean_density[
            r_cut
        ].append(
            mrho
        )

        sem_density[
            r_cut
        ].append(
            srho
        )

        print(
            f"   r_c={r_cut:.0f} | "
            f"f_free={mf:.6f} | "
            f"rho_free={mrho:.8f}"
        )


# ============================================================
# Convert
# ============================================================

mean_total_density = np.asarray(
    mean_total_density
)

mean_defect_count = np.asarray(
    mean_defect_count
)

for r_cut in R_CUTS:

    mean_fraction[
        r_cut
    ] = np.asarray(
        mean_fraction[
            r_cut
        ]
    )

    sem_fraction[
        r_cut
    ] = np.asarray(
        sem_fraction[
            r_cut
        ]
    )

    mean_density[
        r_cut
    ] = np.asarray(
        mean_density[
            r_cut
        ]
    )

    sem_density[
        r_cut
    ] = np.asarray(
        sem_density[
            r_cut
        ]
    )


# ============================================================
# Save numbers
# ============================================================

RESULT_PATH = (
    OUT_DIR
    / "free_vortex_results.npz"
)

np.savez(
    RESULT_PATH,

    temperature_grid=
        T_grid,

    total_defect_density=
        mean_total_density,

    mean_defect_count=
        mean_defect_count,

    free_fraction_r1=
        mean_fraction[1.0],

    free_fraction_r1_sem=
        sem_fraction[1.0],

    free_fraction_r2=
        mean_fraction[2.0],

    free_fraction_r2_sem=
        sem_fraction[2.0],

    free_fraction_r4=
        mean_fraction[4.0],

    free_fraction_r4_sem=
        sem_fraction[4.0],

    free_density_r1=
        mean_density[1.0],

    free_density_r2=
        mean_density[2.0],

    free_density_r4=
        mean_density[4.0],
)


# ============================================================
# Plot 1: free fraction
# ============================================================

fig, ax = plt.subplots(
    figsize=(8.5, 5.8)
)

for r_cut in R_CUTS:

    ax.errorbar(
        T_grid,
        mean_fraction[
            r_cut
        ],
        yerr=sem_fraction[
            r_cut
        ],
        marker="o",
        capsize=3,
        linewidth=2,
        label=(
            f"r_c = {r_cut:.0f}"
        )
    )

ax.axvline(
    BKT_REFERENCE,
    linestyle="--",
    linewidth=2,
    label=r"$T_{\rm BKT}^{fit}\approx0.913$"
)

ax.set_xlabel(
    "Temperature T"
)

ax.set_ylabel(
    "Free-vortex fraction"
)

ax.set_title(
    "Free Vortex Fraction"
)

ax.set_ylim(
    0,
    1
)

ax.grid(
    alpha=0.25
)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUT_DIR
    / "free_vortex_fraction_vs_T.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# Plot 2: free density
# ============================================================

fig, ax = plt.subplots(
    figsize=(8.5, 5.8)
)

for r_cut in R_CUTS:

    ax.errorbar(
        T_grid,
        mean_density[
            r_cut
        ],
        yerr=sem_density[
            r_cut
        ],
        marker="o",
        capsize=3,
        linewidth=2,
        label=(
            f"r_c = {r_cut:.0f}"
        )
    )

ax.axvline(
    BKT_REFERENCE,
    linestyle="--",
    linewidth=2,
    label=r"$T_{\rm BKT}^{fit}\approx0.913$"
)

ax.set_xlabel(
    "Temperature T"
)

ax.set_ylabel(
    r"$\rho_{\rm free}$"
)

ax.set_title(
    "Free Vortex Density"
)

ax.grid(
    alpha=0.25
)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUT_DIR
    / "free_vortex_density_vs_T.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


print()
print("=" * 72)
print(
    "saved:",
    RESULT_PATH
)

print(
    "plots:",
    OUT_DIR
)
