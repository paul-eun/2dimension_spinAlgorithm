from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit


ROOT = Path(__file__).resolve().parent.parent

COARSE_PATH = (
    ROOT
    / "correlation"
    / "results"
    / "correlation"
    / "correlation_L256.npz"
)

FINE_PATH = (
    ROOT
    / "correlation"
    / "results"
    / "fine_eta"
    / "correlation_L256_fine_eta.npz"
)

OUT_DIR = (
    ROOT
    / "correlation"
    / "results"
    / "combined_eta"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

CORR_OUT = (
    OUT_DIR
    / "correlation_L256_combined.npz"
)

FIT_OUT = (
    OUT_DIR
    / "eta_fit_L256_combined.npz"
)


R_MIN = 4
R_MAX = 64

TARGET_ETA = 0.25

# eta=1/4 crossing은 power-law가 의미 있는
# 전이 부근에서만 찾는다.
CROSS_MAX_T = 0.96


def power_model(r, A, eta):
    return A * r ** (-eta)


def temperature_key(T):
    """
    float 비교 문제 방지를 위해
    temperature를 milli-temperature integer로 변환.
    """
    return int(
        np.rint(float(T) * 1000)
    )


def load_correlation(path):

    d = np.load(path)

    T = np.asarray(
        d["temperatures"],
        dtype=float,
    )

    if "r" in d.files:
        r = np.asarray(
            d["r"],
            dtype=int,
        )
    else:
        r = np.arange(
            1,
            d["G_mean"].shape[1] + 1,
            dtype=int,
        )

    G_mean = np.asarray(
        d["G_mean"],
        dtype=float,
    )

    G_sem = np.asarray(
        d["G_sem"],
        dtype=float,
    )

    counts = np.asarray(
        d["counts"],
        dtype=int,
    )

    return {
        temperature_key(t): {
            "T": float(t),
            "mean": G_mean[i],
            "sem": G_sem[i],
            "n": int(counts[i]),
        }
        for i, t in enumerate(T)
    }, r


def pool_two_groups(g1, g2):
    """
    두 독립 sample group의 mean, SEM, N을 이용해
    pooled mean / pooled SEM 계산.

    각 r마다 독립적으로 수행된다.
    """

    n1 = g1["n"]
    n2 = g2["n"]

    m1 = g1["mean"]
    m2 = g2["mean"]

    sem1 = g1["sem"]
    sem2 = g2["sem"]

    # SEM -> sample standard deviation
    s1 = sem1 * np.sqrt(n1)
    s2 = sem2 * np.sqrt(n2)

    n = n1 + n2

    mean = (
        n1 * m1
        + n2 * m2
    ) / n

    # pooled sum of squares:
    # within-group + between-group
    ss = (
        (n1 - 1) * s1**2
        + (n2 - 1) * s2**2
        + n1 * (m1 - mean)**2
        + n2 * (m2 - mean)**2
    )

    variance = (
        ss / (n - 1)
    )

    sem = np.sqrt(
        variance / n
    )

    return {
        "T": g1["T"],
        "mean": mean,
        "sem": sem,
        "n": n,
    }


def main():

    coarse, r_coarse = load_correlation(
        COARSE_PATH
    )

    fine, r_fine = load_correlation(
        FINE_PATH
    )

    if not np.array_equal(
        r_coarse,
        r_fine,
    ):
        raise RuntimeError(
            "coarse/fine r grids do not match."
        )

    r = r_coarse

    all_keys = sorted(
        set(coarse.keys())
        | set(fine.keys())
    )

    combined = {}

    overlap_keys = []

    print("=" * 80)
    print("COMBINING COARSE + FINE CORRELATION DATA")
    print("=" * 80)

    for key in all_keys:

        in_coarse = key in coarse
        in_fine = key in fine

        if in_coarse and in_fine:

            merged = pool_two_groups(
                coarse[key],
                fine[key],
            )

            combined[key] = merged
            overlap_keys.append(key)

            print(
                f"T={key / 1000:.3f} | "
                f"coarse+fine | "
                f"N={coarse[key]['n']}+"
                f"{fine[key]['n']}="
                f"{merged['n']}"
            )

        elif in_coarse:

            combined[key] = coarse[key]

        else:

            combined[key] = fine[key]

    temperatures = np.asarray(
        [
            combined[k]["T"]
            for k in all_keys
        ],
        dtype=float,
    )

    G_mean = np.stack(
        [
            combined[k]["mean"]
            for k in all_keys
        ],
        axis=0,
    )

    G_sem = np.stack(
        [
            combined[k]["sem"]
            for k in all_keys
        ],
        axis=0,
    )

    counts = np.asarray(
        [
            combined[k]["n"]
            for k in all_keys
        ],
        dtype=int,
    )

    source_type = np.asarray(
        [
            (
                "coarse+fine"
                if (
                    k in coarse
                    and k in fine
                )
                else (
                    "coarse"
                    if k in coarse
                    else "fine"
                )
            )
            for k in all_keys
        ]
    )

    np.savez_compressed(
        CORR_OUT,
        temperatures=temperatures,
        r=r,
        G_mean=G_mean,
        G_sem=G_sem,
        counts=counts,
        source_type=source_type,
    )

    print()
    print(
        "Combined temperatures:",
        len(temperatures),
    )

    print(
        "Temperature range:",
        temperatures.min(),
        temperatures.max(),
    )

    print(
        "Overlap temperatures:",
        [
            k / 1000
            for k in overlap_keys
        ],
    )

    print(
        "Saved combined correlation:",
        CORR_OUT,
    )


    # ========================================================
    # eta fitting
    # ========================================================

    print()
    print("=" * 80)
    print("ETA FITTING ON COMBINED CORRELATION DATA")
    print("=" * 80)

    eta_list = []
    eta_err_list = []
    A_list = []
    redchi2_list = []
    n_points_list = []

    for i, T in enumerate(
        temperatures
    ):

        G = G_mean[i]
        sem = G_sem[i]

        mask = (
            (r >= R_MIN)
            & (r <= R_MAX)
            & np.isfinite(G)
            & np.isfinite(sem)
            & (G > 0)
            & (sem > 0)
            & (G > 3.0 * sem)
        )

        rr = r[mask].astype(float)
        yy = G[mask].astype(float)
        ss = sem[mask].astype(float)

        n_points = len(rr)

        if n_points < 5:

            eta_list.append(np.nan)
            eta_err_list.append(np.nan)
            A_list.append(np.nan)
            redchi2_list.append(np.nan)
            n_points_list.append(n_points)

            print(
                f"T={T:.3f} | INVALID | "
                f"N={n_points}"
            )

            continue

        try:

            popt, pcov = curve_fit(
                power_model,
                rr,
                yy,
                sigma=ss,
                absolute_sigma=True,
                p0=(1.0, 0.25),
                maxfev=20000,
            )

            A, eta = popt

            errors = np.sqrt(
                np.diag(pcov)
            )

            eta_err = errors[1]

            pred = power_model(
                rr,
                A,
                eta,
            )

            chi2 = np.sum(
                (
                    (yy - pred)
                    / ss
                ) ** 2
            )

            dof = n_points - 2

            redchi2 = (
                chi2 / dof
                if dof > 0
                else np.nan
            )

        except Exception as exc:

            print(
                f"T={T:.3f} | "
                f"FIT FAILED: {exc}"
            )

            A = np.nan
            eta = np.nan
            eta_err = np.nan
            redchi2 = np.nan

        eta_list.append(eta)
        eta_err_list.append(
            eta_err
        )
        A_list.append(A)
        redchi2_list.append(
            redchi2
        )
        n_points_list.append(
            n_points
        )

        # 전이 부근은 자세히 출력
        if (
            0.84 <= T <= 0.98
        ):

            print(
                f"T={T:.3f} | "
                f"eta={eta:.6f} "
                f"+/- {eta_err:.6f} | "
                f"redchi2={redchi2:.3f} | "
                f"Ncorr={n_points} | "
                f"Nsamples={counts[i]} | "
                f"{source_type[i]}"
            )

    eta = np.asarray(
        eta_list,
        dtype=float,
    )

    eta_err = np.asarray(
        eta_err_list,
        dtype=float,
    )

    A = np.asarray(
        A_list,
        dtype=float,
    )

    redchi2 = np.asarray(
        redchi2_list,
        dtype=float,
    )

    n_points = np.asarray(
        n_points_list,
        dtype=int,
    )


    # ========================================================
    # eta = 1/4 crossing
    # ========================================================

    crossing = np.nan

    crossing_index = -1

    for i in range(
        len(temperatures) - 1
    ):

        T1 = temperatures[i]
        T2 = temperatures[i + 1]

        if (
            T1 > CROSS_MAX_T
            or T2 > CROSS_MAX_T
        ):
            continue

        e1 = eta[i]
        e2 = eta[i + 1]

        if not (
            np.isfinite(e1)
            and np.isfinite(e2)
        ):
            continue

        if (
            (e1 - TARGET_ETA)
            * (e2 - TARGET_ETA)
            <= 0
        ):

            crossing = (
                T1
                + (
                    TARGET_ETA - e1
                )
                * (T2 - T1)
                / (e2 - e1)
            )

            crossing_index = i

            break

    print()
    print("=" * 80)
    print("COMBINED eta = 1/4 CROSSING")
    print("=" * 80)

    if crossing_index >= 0:

        i = crossing_index

        print(
            f"T1={temperatures[i]:.3f}, "
            f"eta1={eta[i]:.6f}, "
            f"N={counts[i]}"
        )

        print(
            f"T2={temperatures[i+1]:.3f}, "
            f"eta2={eta[i+1]:.6f}, "
            f"N={counts[i+1]}"
        )

        print(
            f"T_BKT_fit_combined = "
            f"{crossing:.6f}"
        )

    else:

        print(
            "No eta=1/4 crossing found."
        )


    np.savez_compressed(
        FIT_OUT,
        temperatures=temperatures,
        eta=eta,
        eta_err=eta_err,
        A=A,
        redchi2=redchi2,
        n_points=n_points,
        counts=counts,
        source_type=source_type,
        T_cross=np.array(
            crossing,
            dtype=float,
        ),
        r_min=np.array(
            R_MIN,
            dtype=int,
        ),
        r_max=np.array(
            R_MAX,
            dtype=int,
        ),
    )

    print()
    print(
        "Saved combined fit:",
        FIT_OUT,
    )


if __name__ == "__main__":
    main()
