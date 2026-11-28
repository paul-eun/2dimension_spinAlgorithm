from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from scipy.optimize import linear_sum_assignment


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
    / "vortex_optimal_pairing"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Settings
# ============================================================

L = 256

# 먼저 BKT 주변만 본다.
T_MIN = 0.30
T_MAX = 1.80

# 각 real snapshot에 대해
# charge-label randomization을 몇 번 할지
N_RANDOM = 3

RNG_SEED = 42

BKT_REFERENCE = 0.9134


# ============================================================
# Load data robustly
# ============================================================

d = np.load(
    DATA_PATH
)

print()
print("=" * 72)
print("DATASET")
print("=" * 72)

print(
    "keys:",
    d.files
)


# ------------------------------------------------------------
# Find vortex map array automatically
# ------------------------------------------------------------

maps = None
maps_key = None

preferred_map_keys = [
    "vortex_maps",
    "maps",
    "vorticity",
    "vortex_map",
]

for key in preferred_map_keys:

    if key in d.files:

        arr = d[key]

        if (
            arr.ndim == 3
            and arr.shape[-2:] == (L, L)
        ):

            maps = arr
            maps_key = key
            break


if maps is None:

    for key in d.files:

        arr = d[key]

        if (
            arr.ndim == 3
            and arr.shape[-2:] == (L, L)
        ):

            maps = arr
            maps_key = key
            break


if maps is None:

    raise RuntimeError(
        "Could not find vortex-map array."
    )


N_MAPS = maps.shape[0]

print(
    "map key:",
    maps_key
)

print(
    "map shape:",
    maps.shape
)


# ------------------------------------------------------------
# Find temperatures
# ------------------------------------------------------------

temperatures = None

preferred_temperature_keys = [
    "temperatures",
    "temperature",
    "T",
    "temperature_labels",
]

for key in preferred_temperature_keys:

    if key in d.files:

        arr = np.asarray(
            d[key]
        )

        if (
            arr.ndim == 1
            and len(arr) == N_MAPS
        ):

            temperatures = arr.astype(
                float
            )

            print(
                "temperature sample key:",
                key
            )

            break


# ------------------------------------------------------------
# Maybe only temperature grid was saved
# ------------------------------------------------------------

if temperatures is None:

    preferred_grid_keys = [
        "temperature_grid",
        "T_grid",
        "unique_temperatures",
        "temperature_values",
    ]

    T_grid_saved = None

    for key in preferred_grid_keys:

        if key in d.files:

            arr = np.asarray(
                d[key]
            )

            if (
                arr.ndim == 1
                and len(arr) < N_MAPS
            ):

                T_grid_saved = arr.astype(
                    float
                )

                print(
                    "temperature grid key:",
                    key
                )

                break

    if T_grid_saved is not None:

        if (
            N_MAPS
            % len(T_grid_saved)
            != 0
        ):

            raise RuntimeError(
                "Number of maps is not divisible "
                "by temperature-grid size."
            )

        samples_per_T = (
            N_MAPS
            // len(T_grid_saved)
        )

        temperatures = np.repeat(
            T_grid_saved,
            samples_per_T
        )

        print(
            "inferred samples / T:",
            samples_per_T
        )


if temperatures is None:

    raise RuntimeError(
        "Could not determine temperature labels."
    )


# ============================================================
# Coarse + fine selection
#
# Outside 0.860--0.960:
#   use coarse data
#
# Inside 0.860--0.960:
#   use fine data only
# ============================================================

if "source" not in d.files:

    raise RuntimeError(
        "Combined dataset must contain 'source'."
    )

source = np.asarray(
    d["source"]
)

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

source = source[
    use_mask
]

N_MAPS = maps.shape[0]

print(
    "maps after coarse/fine selection:",
    maps.shape
)


# ============================================================
# PBC cost matrix
# ============================================================

def pbc_squared_distance_matrix(
    plus,
    minus,
    L,
):

    plus = np.asarray(
        plus,
        dtype=np.float32
    )

    minus = np.asarray(
        minus,
        dtype=np.float32
    )

    dx = np.abs(
        plus[:, None, 0]
        - minus[None, :, 0]
    )

    dy = np.abs(
        plus[:, None, 1]
        - minus[None, :, 1]
    )

    dx = np.minimum(
        dx,
        L - dx
    )

    dy = np.minimum(
        dy,
        L - dy
    )

    return (
        dx * dx
        + dy * dy
    )


# ============================================================
# Optimal pairing
# ============================================================

def optimal_pairing_D2(
    plus,
    minus,
    L,
):

    n_plus = len(
        plus
    )

    n_minus = len(
        minus
    )

    if (
        n_plus == 0
        or n_minus == 0
    ):

        return np.nan, 0

    cost = pbc_squared_distance_matrix(
        plus,
        minus,
        L,
    )

    row_ind, col_ind = (
        linear_sum_assignment(
            cost
        )
    )

    matched_cost = cost[
        row_ind,
        col_ind
    ]

    D2 = float(
        np.mean(
            matched_cost
        )
    )

    return (
        D2,
        len(row_ind)
    )


# ============================================================
# Random-charge baseline
#
# Keep ALL defect positions fixed.
# Shuffle which positions are + and -.
# Therefore:
#   - same defect density
#   - same spatial occupancy
#   - charge pairing destroyed
# ============================================================

def randomized_charge_D2(
    plus,
    minus,
    L,
    rng,
):

    n_plus = len(
        plus
    )

    n_minus = len(
        minus
    )

    if (
        n_plus == 0
        or n_minus == 0
    ):

        return np.nan

    all_positions = np.concatenate(
        [
            plus,
            minus
        ],
        axis=0
    )

    permutation = rng.permutation(
        len(all_positions)
    )

    random_plus = all_positions[
        permutation[:n_plus]
    ]

    random_minus = all_positions[
        permutation[
            n_plus:
            n_plus + n_minus
        ]
    ]

    D2, _ = optimal_pairing_D2(
        random_plus,
        random_minus,
        L
    )

    return D2


# ============================================================
# Select temperatures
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


print()
print(
    "selected T:",
    T_grid
)

print(
    "number of selected temperatures:",
    len(T_grid)
)


# ============================================================
# Analysis
# ============================================================

rng = np.random.default_rng(
    RNG_SEED
)

mean_real = []
sem_real = []

mean_random = []
sem_random = []

ratio = []

mean_pair_count = []

all_real_by_T = []
all_random_by_T = []


# ============================================================
# Checkpoint / resume
# ============================================================

CHECKPOINT_PATH = (
    OUT_DIR
    / "optimal_pairing_checkpoint.npz"
)

CHECKPOINT_TMP_PATH = (
    OUT_DIR
    / "optimal_pairing_checkpoint_tmp.npz"
)

completed_T = []

if CHECKPOINT_PATH.exists():

    print()
    print("=" * 72)
    print("RESUMING FROM CHECKPOINT")
    print("=" * 72)

    ckpt = np.load(
        CHECKPOINT_PATH,
        allow_pickle=True
    )

    completed_T = list(
        ckpt["completed_T"].astype(float)
    )

    mean_real = list(
        ckpt["mean_real"].astype(float)
    )

    sem_real = list(
        ckpt["sem_real"].astype(float)
    )

    mean_random = list(
        ckpt["mean_random"].astype(float)
    )

    sem_random = list(
        ckpt["sem_random"].astype(float)
    )

    ratio = list(
        ckpt["ratio"].astype(float)
    )

    mean_pair_count = list(
        ckpt["mean_pair_count"].astype(float)
    )

    if "rng_state" in ckpt.files:

        rng.bit_generator.state = (
            ckpt["rng_state"][0]
        )

    print(
        "completed temperatures:",
        len(completed_T)
    )

    if completed_T:

        print(
            "last completed T:",
            f"{completed_T[-1]:.3f}"
        )


print()
print("=" * 72)
print("OPTIMAL VORTEX-ANTIVORTEX PAIRING")
print("=" * 72)


for T in T_grid:

    if any(
        np.isclose(
            T,
            T_done
        )
        for T_done in completed_T
    ):

        print(
            f"T={T:.3f} | checkpoint: skip"
        )

        continue

    indices = np.where(
        np.isclose(
            temperatures,
            T
        )
    )[0]

    real_values = []
    random_values = []
    pair_counts = []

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

        D2_real, n_pair = (
            optimal_pairing_D2(
                plus,
                minus,
                L
            )
        )

        if np.isfinite(
            D2_real
        ):

            real_values.append(
                D2_real
            )

            pair_counts.append(
                n_pair
            )

        # --------------------------------------------
        # Random-charge baseline
        # --------------------------------------------

        for _ in range(
            N_RANDOM
        ):

            D2_random = (
                randomized_charge_D2(
                    plus,
                    minus,
                    L,
                    rng,
                )
            )

            if np.isfinite(
                D2_random
            ):

                random_values.append(
                    D2_random
                )

    real_values = np.asarray(
        real_values,
        dtype=float
    )

    random_values = np.asarray(
        random_values,
        dtype=float
    )

    pair_counts = np.asarray(
        pair_counts,
        dtype=float
    )

    # --------------------------------------------
    # Statistics
    # --------------------------------------------

    mr = np.mean(
        real_values
    )

    sr = (
        np.std(
            real_values,
            ddof=1
        )
        / np.sqrt(
            len(real_values)
        )
        if len(real_values) > 1
        else np.nan
    )

    mrand = np.mean(
        random_values
    )

    srand = (
        np.std(
            random_values,
            ddof=1
        )
        / np.sqrt(
            len(random_values)
        )
        if len(random_values) > 1
        else np.nan
    )

    R = (
        mr / mrand
    )

    mean_real.append(
        mr
    )

    sem_real.append(
        sr
    )

    mean_random.append(
        mrand
    )

    sem_random.append(
        srand
    )

    ratio.append(
        R
    )

    mean_pair_count.append(
        np.mean(
            pair_counts
        )
    )

    all_real_by_T.append(
        real_values
    )

    all_random_by_T.append(
        random_values
    )

    print(
        f"T={T:.3f} | "
        f"maps={len(indices):3d} | "
        f"<Npair>={np.mean(pair_counts):8.2f} | "
        f"D2_real={mr:9.4f} | "
        f"D2_random={mrand:9.4f} | "
        f"ratio={R:7.4f}"
    )

    # --------------------------------------------------------
    # Save checkpoint after every completed temperature.
    # Write temporary file first, then replace atomically.
    # --------------------------------------------------------

    completed_T.append(
        float(T)
    )

    np.savez(
        CHECKPOINT_TMP_PATH,

        completed_T=
            np.asarray(
                completed_T,
                dtype=float
            ),

        mean_real=
            np.asarray(
                mean_real,
                dtype=float
            ),

        sem_real=
            np.asarray(
                sem_real,
                dtype=float
            ),

        mean_random=
            np.asarray(
                mean_random,
                dtype=float
            ),

        sem_random=
            np.asarray(
                sem_random,
                dtype=float
            ),

        ratio=
            np.asarray(
                ratio,
                dtype=float
            ),

        mean_pair_count=
            np.asarray(
                mean_pair_count,
                dtype=float
            ),

        rng_state=
            np.asarray(
                [rng.bit_generator.state],
                dtype=object
            ),
    )

    CHECKPOINT_TMP_PATH.replace(
        CHECKPOINT_PATH
    )

    print(
        f"         checkpoint saved "
        f"(T={T:.3f})",
        flush=True
    )


mean_real = np.asarray(
    mean_real
)

sem_real = np.asarray(
    sem_real
)

mean_random = np.asarray(
    mean_random
)

sem_random = np.asarray(
    sem_random
)

ratio = np.asarray(
    ratio
)

mean_pair_count = np.asarray(
    mean_pair_count
)


# ============================================================
# Save results
# ============================================================

RESULT_PATH = (
    OUT_DIR
    / "optimal_pairing_results.npz"
)

np.savez(
    RESULT_PATH,

    temperature_grid=
        T_grid,

    D2_real=
        mean_real,

    D2_real_sem=
        sem_real,

    D2_random=
        mean_random,

    D2_random_sem=
        sem_random,

    ratio=
        ratio,

    mean_pair_count=
        mean_pair_count,

    n_random=
        np.array(
            N_RANDOM
        ),
)


# ============================================================
# Plot 1: D_opt^2
# ============================================================

fig, ax = plt.subplots(
    figsize=(8.5, 5.8)
)

ax.errorbar(
    T_grid,
    mean_real,
    yerr=sem_real,
    marker="o",
    capsize=3,
    linewidth=2,
    label="XY vortex configuration"
)

ax.errorbar(
    T_grid,
    mean_random,
    yerr=sem_random,
    marker="s",
    capsize=3,
    linewidth=2,
    label="Randomized charge baseline"
)

ax.axvline(
    BKT_REFERENCE,
    linestyle="--",
    linewidth=2,
    label=(
        r"$T_{\rm BKT}^{fit}"
        r"\approx0.913$"
    )
)

ax.set_xlabel(
    "Temperature T"
)

ax.set_ylabel(
    r"$\langle D_{\rm opt}^2\rangle$"
)

ax.set_title(
    "Optimal Vortex-Antivortex Pairing"
)

ax.grid(
    alpha=0.25
)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUT_DIR
    / "optimal_pairing_D2_vs_T.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)


# ============================================================
# Plot 2: normalized pairing ratio
# ============================================================

fig, ax = plt.subplots(
    figsize=(8.5, 5.8)
)

ax.plot(
    T_grid,
    ratio,
    marker="o",
    linewidth=2,
)

ax.axhline(
    1.0,
    linestyle=":",
    linewidth=2,
    label="Random-like pairing"
)

ax.axvline(
    BKT_REFERENCE,
    linestyle="--",
    linewidth=2,
    label=(
        r"$T_{\rm BKT}^{fit}"
        r"\approx0.913$"
    )
)

ax.set_xlabel(
    "Temperature T"
)

ax.set_ylabel(
    r"$R_{\rm pair}"
    r"=\langle D_{\rm opt}^2\rangle_{\rm real}"
    r"/\langle D_{\rm opt}^2\rangle_{\rm random}$"
)

ax.set_title(
    "Normalized Vortex-Antivortex Pairing"
)

ax.grid(
    alpha=0.25
)

ax.legend()

fig.tight_layout()

fig.savefig(
    OUT_DIR
    / "optimal_pairing_ratio_vs_T.png",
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
