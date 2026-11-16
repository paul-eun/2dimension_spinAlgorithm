from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parent.parent

COARSE_PATH = (
    ROOT
    / "ml"
    / "results"
    / "eta_regressor"
    / "dataset5_ensemble"
    / "eta_dataset5_ensemble.npz"
)

FINE_PATH = (
    ROOT
    / "ml"
    / "results"
    / "eta_regressor"
    / "fine_dataset5_ensemble"
    / "eta_fine_dataset5_ensemble.npz"
)

OUT_DIR = (
    ROOT
    / "ml"
    / "results"
    / "eta_regressor"
    / "combined_dataset5_ensemble_seedwise"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUT_PATH = (
    OUT_DIR
    / "eta_combined_dataset5_seedwise.npz"
)

TARGET_ETA = 0.25
SEEDS = [42, 43, 44]


def key(T):
    return int(
        np.rint(float(T) * 1000)
    )


def find_crossing(T, eta, target=0.25):

    for i in range(len(T) - 1):

        e1 = eta[i]
        e2 = eta[i + 1]

        if not (
            np.isfinite(e1)
            and np.isfinite(e2)
        ):
            continue

        if (
            (e1 - target)
            * (e2 - target)
            <= 0
        ):

            T1 = T[i]
            T2 = T[i + 1]

            if e2 == e1:
                return 0.5 * (T1 + T2)

            return (
                T1
                + (target - e1)
                * (T2 - T1)
                / (e2 - e1)
            )

    return np.nan


coarse = np.load(COARSE_PATH)
fine = np.load(FINE_PATH)

T_coarse = coarse["unique_T"].astype(float)
T_fine = fine["temperatures"].astype(float)

seed_curves_coarse = coarse[
    "seed_curves"
].astype(float)

seed_curves_fine = fine[
    "seed_curves"
].astype(float)


if seed_curves_coarse.shape[0] != 3:
    raise RuntimeError(
        "Expected 3 coarse seed curves."
    )

if seed_curves_fine.shape[0] != 3:
    raise RuntimeError(
        "Expected 3 fine seed curves."
    )


coarse_index = {
    key(T): i
    for i, T in enumerate(T_coarse)
}

fine_index = {
    key(T): i
    for i, T in enumerate(T_fine)
}

all_keys = sorted(
    set(coarse_index.keys())
    | set(fine_index.keys())
)

T_combined = np.asarray(
    [k / 1000.0 for k in all_keys],
    dtype=float,
)

seed_curves_combined = np.zeros(
    (
        len(SEEDS),
        len(all_keys),
    ),
    dtype=float,
)

counts = np.zeros(
    len(all_keys),
    dtype=int,
)

sources = []


print("=" * 80)
print("SEED-WISE COMBINATION OF COARSE + FINE CNN CURVES")
print("=" * 80)


for j, k in enumerate(all_keys):

    in_c = k in coarse_index
    in_f = k in fine_index

    if in_c and in_f:

        ic = coarse_index[k]
        iF = fine_index[k]

        # coarse D5 60 snapshots + fine D5 60 snapshots
        # 같은 seed의 temperature mean끼리 sample-count weighted mean
        # 두 집단 모두 N=60이므로 단순 평균과 동일
        seed_curves_combined[:, j] = (
            seed_curves_coarse[:, ic]
            + seed_curves_fine[:, iF]
        ) / 2.0

        counts[j] = 120
        sources.append("coarse+fine")

        vals = seed_curves_combined[:, j]

        print(
            f"T={k/1000:.3f} | "
            f"N=120 | "
            f"seed42={vals[0]:.6f} | "
            f"seed43={vals[1]:.6f} | "
            f"seed44={vals[2]:.6f}"
        )

    elif in_c:

        ic = coarse_index[k]

        seed_curves_combined[:, j] = (
            seed_curves_coarse[:, ic]
        )

        counts[j] = 60
        sources.append("coarse")

    else:

        iF = fine_index[k]

        seed_curves_combined[:, j] = (
            seed_curves_fine[:, iF]
        )

        counts[j] = 60
        sources.append("fine")


sources = np.asarray(sources)

ensemble_mean = np.mean(
    seed_curves_combined,
    axis=0,
)

ensemble_std = np.std(
    seed_curves_combined,
    axis=0,
    ddof=1,
)


seed_crossings = np.asarray(
    [
        find_crossing(
            T_combined,
            seed_curves_combined[i],
            TARGET_ETA,
        )
        for i in range(len(SEEDS))
    ],
    dtype=float,
)

T_cross_ensemble = find_crossing(
    T_combined,
    ensemble_mean,
    TARGET_ETA,
)


print()
print("=" * 80)
print("SEED-WISE COMBINED CROSSINGS")
print("=" * 80)

for seed, tc in zip(
    SEEDS,
    seed_crossings,
):
    print(
        f"seed {seed}: "
        f"T_cross = {tc:.6f}"
    )

print()
print(
    "Mean seed crossing = "
    f"{seed_crossings.mean():.6f}"
)

print(
    "Seed crossing std  = "
    f"{seed_crossings.std(ddof=1):.6f}"
)

print(
    "Ensemble crossing  = "
    f"{T_cross_ensemble:.6f}"
)


print()
print("=" * 80)
print("CROSSING REGION")
print("=" * 80)

for i in range(
    len(T_combined) - 1
):

    if (
        (ensemble_mean[i] - TARGET_ETA)
        * (
            ensemble_mean[i + 1]
            - TARGET_ETA
        )
        <= 0
    ):

        print(
            f"T1={T_combined[i]:.3f}, "
            f"eta1={ensemble_mean[i]:.6f}, "
            f"N={counts[i]}, "
            f"{sources[i]}"
        )

        print(
            f"T2={T_combined[i+1]:.3f}, "
            f"eta2={ensemble_mean[i+1]:.6f}, "
            f"N={counts[i+1]}, "
            f"{sources[i+1]}"
        )

        break


np.savez_compressed(
    OUT_PATH,
    temperatures=T_combined,
    seed_curves=seed_curves_combined,
    ensemble_mean=ensemble_mean,
    ensemble_std=ensemble_std,
    seed_crossings=seed_crossings,
    T_cross_ensemble=np.array(
        T_cross_ensemble,
        dtype=float,
    ),
    counts=counts,
    source_type=sources,
    seeds=np.asarray(SEEDS),
)


print()
print(
    "Saved:",
    OUT_PATH,
)
