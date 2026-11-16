from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.train_eta_regressor import EtaCNN


# ============================================================
# Paths / settings
# ============================================================

DATA_PATH = (
    ROOT
    / "data"
    / "L256_fine_eta"
    / "xy_dataset_5.npz"
)

MODEL_ROOT = (
    ROOT
    / "ml"
    / "results"
    / "eta_regressor"
)

FIT_PATH = (
    ROOT
    / "correlation"
    / "results"
    / "fine_eta"
    / "eta_fit_L256_fine_eta.npz"
)

OUT_DIR = (
    ROOT
    / "ml"
    / "results"
    / "eta_regressor"
    / "fine_dataset5_ensemble"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

SEEDS = [42, 43, 44]

BATCH_SIZE = 16

TARGET_ETA = 0.25


# ============================================================
# Dataset
# ============================================================

class FineDataset5(Dataset):

    def __init__(self, path):

        d = np.load(path)

        self.spins = d["spin_configs"]
        self.temperatures = d["temperatures"].astype(
            np.float64
        )

        print(
            "Loaded:",
            path,
        )

        print(
            "spin shape:",
            self.spins.shape,
        )

        print(
            "T range:",
            self.temperatures.min(),
            self.temperatures.max(),
        )

        print(
            "unique T:",
            len(np.unique(self.temperatures)),
        )

    def __len__(self):

        return len(self.temperatures)

    def __getitem__(self, idx):

        x = torch.from_numpy(
            self.spins[idx]
        ).float()

        T = self.temperatures[idx]

        return x, T


# ============================================================
# Crossing
# ============================================================

def find_crossing(
    temperatures,
    eta_values,
    target=0.25,
):

    temperatures = np.asarray(
        temperatures,
        dtype=float,
    )

    eta_values = np.asarray(
        eta_values,
        dtype=float,
    )

    for i in range(
        len(temperatures) - 1
    ):

        e1 = eta_values[i]
        e2 = eta_values[i + 1]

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

            if e2 == e1:
                return 0.5 * (
                    T1 + T2
                )

            return (
                T1
                + (target - e1)
                * (T2 - T1)
                / (e2 - e1)
            )

    return np.nan


# ============================================================
# Prediction
# ============================================================

@torch.no_grad()
def predict_model(
    model,
    loader,
    device,
):

    model.eval()

    predictions = []
    temperatures = []

    for x, T in loader:

        x = x.to(
            device,
            non_blocking=True,
        )

        pred = model(x)

        pred = pred.reshape(-1)

        predictions.append(
            pred.cpu().numpy()
        )

        temperatures.append(
            np.asarray(T)
        )

    return (
        np.concatenate(predictions),
        np.concatenate(temperatures),
    )


def average_by_temperature(
    predictions,
    temperatures,
):

    # milli-temperature key를 사용해서
    # float 비교 문제 방지
    T_keys = np.rint(
        temperatures * 1000
    ).astype(int)

    unique_keys = np.unique(
        T_keys
    )

    unique_T = (
        unique_keys.astype(float)
        / 1000.0
    )

    means = []
    stds = []
    sems = []
    counts = []

    for key in unique_keys:

        mask = (
            T_keys == key
        )

        values = predictions[mask]

        means.append(
            np.mean(values)
        )

        stds.append(
            np.std(
                values,
                ddof=1,
            )
        )

        sems.append(
            np.std(
                values,
                ddof=1,
            )
            / np.sqrt(len(values))
        )

        counts.append(
            len(values)
        )

    return (
        unique_T,
        np.asarray(means),
        np.asarray(stds),
        np.asarray(sems),
        np.asarray(counts),
    )


# ============================================================
# Main
# ============================================================

def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    dataset = FineDataset5(
        DATA_PATH
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(
            device.type == "cuda"
        ),
    )

    seed_curves = []
    seed_crossings = []

    unique_T_reference = None

    # --------------------------------------------------------
    # Each seed
    # --------------------------------------------------------

    for seed in SEEDS:

        print()
        print("=" * 72)
        print(
            f"Seed {seed}"
        )
        print("=" * 72)

        model = EtaCNN().to(
            device
        )

        model_path = (
            MODEL_ROOT
            / f"seed_{seed}"
            / "best_model.pt"
        )

        checkpoint = torch.load(
            model_path,
            map_location=device,
        )

        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ]
        )

        pred, T = predict_model(
            model,
            loader,
            device,
        )

        (
            unique_T,
            eta_mean,
            eta_snapshot_std,
            eta_snapshot_sem,
            counts,
        ) = average_by_temperature(
            pred,
            T,
        )

        if unique_T_reference is None:

            unique_T_reference = (
                unique_T.copy()
            )

        else:

            if not np.allclose(
                unique_T_reference,
                unique_T,
            ):
                raise RuntimeError(
                    "Temperature grids differ "
                    "between seeds."
                )

        T_cross = find_crossing(
            unique_T,
            eta_mean,
            TARGET_ETA,
        )

        seed_curves.append(
            eta_mean
        )

        seed_crossings.append(
            T_cross
        )

        print(
            f"crossing = "
            f"{T_cross:.6f}"
        )

    # --------------------------------------------------------
    # Ensemble
    # --------------------------------------------------------

    seed_curves = np.stack(
        seed_curves,
        axis=0,
    )

    seed_crossings = np.asarray(
        seed_crossings,
        dtype=float,
    )

    ensemble_mean = np.mean(
        seed_curves,
        axis=0,
    )

    ensemble_std = np.std(
        seed_curves,
        axis=0,
        ddof=1,
    )

    T_cross_ensemble = find_crossing(
        unique_T_reference,
        ensemble_mean,
        TARGET_ETA,
    )

    # --------------------------------------------------------
    # Fine fitting reference
    # --------------------------------------------------------

    fit = np.load(
        FIT_PATH
    )

    T_cross_fit = float(
        fit["T_cross"]
    )

    # --------------------------------------------------------
    # Print result
    # --------------------------------------------------------

    print()
    print("=" * 80)
    print("FINE-GRID ETA CNN ENSEMBLE RESULT")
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

    print(
        "Fine fitting cross = "
        f"{T_cross_fit:.6f}"
    )

    print(
        "Difference CNN-fit = "
        f"{T_cross_ensemble - T_cross_fit:+.6f}"
    )

    print()
    print(
        "T       eta_CNN     model_std"
    )

    for T, mean, std in zip(
        unique_T_reference,
        ensemble_mean,
        ensemble_std,
    ):

        print(
            f"{T:.3f}   "
            f"{mean:.6f}   "
            f"{std:.6f}"
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    out_path = (
        OUT_DIR
        / "eta_fine_dataset5_ensemble.npz"
    )

    np.savez_compressed(
        out_path,
        temperatures=unique_T_reference,
        seed_curves=seed_curves,
        ensemble_mean=ensemble_mean,
        ensemble_std=ensemble_std,
        seed_crossings=seed_crossings,
        T_cross_ensemble=np.array(
            T_cross_ensemble
        ),
        T_cross_fit=np.array(
            T_cross_fit
        ),
        difference=np.array(
            T_cross_ensemble
            - T_cross_fit
        ),
        seeds=np.asarray(
            SEEDS
        ),
    )

    print()
    print(
        "Saved:",
        out_path,
    )


if __name__ == "__main__":
    main()
