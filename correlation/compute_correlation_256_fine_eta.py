from pathlib import Path
import numpy as np


ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = (
    ROOT
    / "data"
    / "L256_fine_eta"
)

OUT_DIR = (
    ROOT
    / "correlation"
    / "results"
    / "fine_eta"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

OUT_PATH = (
    OUT_DIR
    / "correlation_L256_fine_eta.npz"
)


DATASETS = [1, 2, 3, 4]

L = 256
R_MAX = L // 2


def correlation_fft(spins):
    """
    spins shape:
        (N, 2, L, L)

    channel 0 = cos(theta)
    channel 1 = sin(theta)

    periodic correlation을 FFT로 계산하고,
    x/y 방향 correlation을 평균한다.

    return:
        shape (N, R_MAX)
        r = 1 ... R_MAX
    """

    n_samples = spins.shape[0]

    result = np.empty(
        (n_samples, R_MAX),
        dtype=np.float32,
    )

    for i in range(n_samples):

        sx = spins[i, 0].astype(
            np.float64,
            copy=False,
        )

        sy = spins[i, 1].astype(
            np.float64,
            copy=False,
        )

        fx = np.fft.fft2(sx)
        fy = np.fft.fft2(sy)

        corr = np.fft.ifft2(
            np.abs(fx) ** 2
            + np.abs(fy) ** 2
        ).real

        corr /= (L * L)

        # periodic x/y directional correlation
        gx = corr[0, 1:R_MAX + 1]
        gy = corr[1:R_MAX + 1, 0]

        result[i] = (
            0.5 * (gx + gy)
        ).astype(np.float32)

    return result


def main():

    all_G = []
    all_T = []

    print("=" * 70)
    print("Fine-grid L256 correlation calculation")
    print("=" * 70)

    for dataset_idx in DATASETS:

        path = (
            DATA_DIR
            / f"xy_dataset_{dataset_idx}.npz"
        )

        print()
        print(
            f"Loading dataset {dataset_idx}:"
        )
        print(path)

        with np.load(path) as d:

            spins = d["spin_configs"]
            temperatures = d["temperatures"]

        print(
            "spin shape:",
            spins.shape,
        )

        print(
            "temperature range:",
            temperatures.min(),
            temperatures.max(),
        )

        G = correlation_fft(
            spins
        )

        print(
            "G shape:",
            G.shape,
        )

        all_G.append(G)

        all_T.append(
            temperatures.astype(
                np.float64
            )
        )

    G_all = np.concatenate(
        all_G,
        axis=0,
    )

    T_all = np.concatenate(
        all_T,
        axis=0,
    )

    unique_T = np.unique(
        np.round(T_all, 6)
    )

    r = np.arange(
        1,
        R_MAX + 1,
        dtype=np.int64,
    )

    G_mean = []
    G_sem = []
    counts = []

    print()
    print("=" * 70)
    print("Temperature averaging")
    print("=" * 70)

    for T in unique_T:

        mask = np.isclose(
            T_all,
            T,
            atol=1e-8,
        )

        G_T = G_all[mask]

        mean = np.mean(
            G_T,
            axis=0,
        )

        sem = np.std(
            G_T,
            axis=0,
            ddof=1,
        ) / np.sqrt(
            G_T.shape[0]
        )

        G_mean.append(mean)
        G_sem.append(sem)
        counts.append(
            G_T.shape[0]
        )

        print(
            f"T={T:.3f} | "
            f"N={G_T.shape[0]} | "
            f"G(1)={mean[0]:.6f} | "
            f"G({R_MAX})={mean[-1]:.6f}"
        )

    G_mean = np.asarray(
        G_mean,
        dtype=np.float64,
    )

    G_sem = np.asarray(
        G_sem,
        dtype=np.float64,
    )

    counts = np.asarray(
        counts,
        dtype=np.int64,
    )

    np.savez_compressed(
        OUT_PATH,
        temperatures=unique_T,
        r=r,
        G_mean=G_mean,
        G_sem=G_sem,
        G_per_sample=G_all,
        sample_temperatures=T_all,
        counts=counts,
        lattice_size=np.array(
            L,
            dtype=np.int64,
        ),
        datasets=np.asarray(
            DATASETS,
            dtype=np.int64,
        ),
    )

    print()
    print("=" * 70)
    print("DONE")
    print("=" * 70)

    print(
        "temperatures:",
        unique_T
    )

    print(
        "G_mean shape:",
        G_mean.shape,
    )

    print(
        "G_per_sample shape:",
        G_all.shape,
    )

    print(
        "counts:",
        counts,
    )

    print(
        "saved:",
        OUT_PATH,
    )


if __name__ == "__main__":
    main()
