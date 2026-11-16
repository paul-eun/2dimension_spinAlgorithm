from pathlib import Path
import numpy as np
from scipy.optimize import curve_fit


ROOT = Path(__file__).resolve().parent.parent

INPUT = (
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
    / "fine_eta"
)

OUT_PATH = (
    OUT_DIR
    / "eta_fit_L256_fine_eta.npz"
)


R_MIN = 4
R_MAX = 64


def power_model(r, A, eta):
    return A * r ** (-eta)


def main():

    d = np.load(INPUT)

    temperatures = d["temperatures"]
    r = d["r"]
    G_mean = d["G_mean"]
    G_sem = d["G_sem"]

    eta_list = []
    eta_err_list = []
    A_list = []
    redchi2_list = []
    n_points_list = []

    print("=" * 76)
    print("Fine-grid eta fitting")
    print("=" * 76)

    for i, T in enumerate(temperatures):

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
                f"T={T:.3f} | "
                f"N={n_points:2d} | INVALID"
            )
            continue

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

        perr = np.sqrt(
            np.diag(pcov)
        )

        eta_err = perr[1]

        pred = power_model(
            rr,
            A,
            eta,
        )

        chi2 = np.sum(
            ((yy - pred) / ss) ** 2
        )

        dof = n_points - 2

        redchi2 = (
            chi2 / dof
            if dof > 0
            else np.nan
        )

        eta_list.append(eta)
        eta_err_list.append(eta_err)
        A_list.append(A)
        redchi2_list.append(redchi2)
        n_points_list.append(n_points)

        print(
            f"T={T:.3f} | "
            f"eta={eta:.6f} +/- {eta_err:.6f} | "
            f"redchi2={redchi2:.3f} | "
            f"N={n_points}"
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


    # --------------------------------------------------
    # eta = 1/4 crossing
    # --------------------------------------------------

    target = 0.25

    crossing = np.nan

    for i in range(
        len(temperatures) - 1
    ):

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

            T1 = temperatures[i]
            T2 = temperatures[i + 1]

            crossing = (
                T1
                + (target - e1)
                * (T2 - T1)
                / (e2 - e1)
            )

            print()
            print("=" * 76)
            print("eta = 1/4 crossing")
            print("=" * 76)

            print(
                f"T1={T1:.3f}, eta1={e1:.6f}"
            )

            print(
                f"T2={T2:.3f}, eta2={e2:.6f}"
            )

            print(
                f"T_BKT_fit_fine = "
                f"{crossing:.6f}"
            )

            break


    np.savez_compressed(
        OUT_PATH,
        temperatures=temperatures,
        eta=eta,
        eta_err=eta_err,
        A=A,
        redchi2=redchi2,
        n_points=n_points,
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
    print("Saved:")
    print(OUT_PATH)


if __name__ == "__main__":
    main()
