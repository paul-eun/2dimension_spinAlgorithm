from pathlib import Path
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "L256"

FIT_PATH = (
    ROOT
    / "correlation"
    / "results"
    / "fitting_L256"
    / "fit_results_L256.npz"
)

OUT_ROOT = (
    ROOT
    / "ml"
    / "results"
    / "eta_regressor"
)

T_MAX_TRAIN = 0.95


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SpinEtaDataset(Dataset):

    def __init__(
        self,
        dataset_ids,
        eta_map,
        train=True,
        t_max=None,
    ):

        xs = []
        ys = []
        ts = []

        for dataset_id in dataset_ids:

            path = (
                DATA_DIR
                / f"xy_dataset_{dataset_id}.npz"
            )

            print("Loading:", path)

            with np.load(path) as d:

                spins = np.asarray(
                    d["spin_configs"],
                    dtype=np.float32,
                )

                temperatures = np.asarray(
                    d["temperatures"],
                    dtype=np.float32,
                )

            if t_max is not None:

                mask = (
                    temperatures
                    <= t_max + 1e-6
                )

                spins = spins[mask]
                temperatures = temperatures[mask]

            targets = np.array(
                [
                    eta_map[
                        round(float(T), 3)
                    ]
                    for T in temperatures
                ],
                dtype=np.float32,
            )

            xs.append(spins)
            ys.append(targets)
            ts.append(temperatures)

        self.x = np.concatenate(
            xs,
            axis=0,
        )

        self.y = np.concatenate(
            ys,
            axis=0,
        )

        self.t = np.concatenate(
            ts,
            axis=0,
        )

        self.train = train

        print(
            "Dataset shape:",
            self.x.shape,
        )

        print(
            "Temperature range:",
            self.t.min(),
            self.t.max(),
        )

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):

        x = self.x[idx].copy()
        y = self.y[idx]

        if self.train:

            # Global U(1) rotation
            phi = np.random.uniform(
                0,
                2 * np.pi,
            )

            c = np.cos(phi)
            s = np.sin(phi)

            sx = x[0].copy()
            sy = x[1].copy()

            x[0] = (
                c * sx
                - s * sy
            )

            x[1] = (
                s * sx
                + c * sy
            )

            # Periodic translation
            dy = np.random.randint(
                0,
                x.shape[1],
            )

            dx = np.random.randint(
                0,
                x.shape[2],
            )

            x = np.roll(
                x,
                shift=(dy, dx),
                axis=(1, 2),
            )

        return (
            torch.from_numpy(x).float(),
            torch.tensor(
                y,
                dtype=torch.float32,
            ),
        )


class EtaCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(
                2,
                16,
                kernel_size=3,
                padding=1,
                padding_mode="circular",
            ),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                16,
                32,
                kernel_size=3,
                padding=1,
                padding_mode="circular",
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                32,
                64,
                kernel_size=3,
                padding=1,
                padding_mode="circular",
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(
                64,
                128,
                kernel_size=3,
                padding=1,
                padding_mode="circular",
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d(1),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )

    def forward(self, x):

        x = self.features(x)
        x = self.head(x)

        return x[:, 0]


def evaluate(
    model,
    loader,
    device,
):

    model.eval()

    mse_sum = 0.0
    mae_sum = 0.0
    n = 0

    with torch.no_grad():

        for x, y in loader:

            x = x.to(device)
            y = y.to(device)

            pred = model(x)

            mse_sum += (
                torch.sum(
                    (pred - y) ** 2
                ).item()
            )

            mae_sum += (
                torch.sum(
                    torch.abs(
                        pred - y
                    )
                ).item()
            )

            n += len(y)

    return (
        mse_sum / n,
        mae_sum / n,
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    set_seed(args.seed)

    out_dir = (
        OUT_ROOT
        / f"seed_{args.seed}"
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------
    # eta(T) lookup table
    # --------------------------------------------------

    fit = np.load(FIT_PATH)

    fit_T = np.asarray(
        fit["temperatures"],
        dtype=float,
    )

    fit_eta = np.asarray(
        fit["eta"],
        dtype=float,
    )

    eta_map = {
        round(float(T), 3):
        float(e)

        for T, e in zip(
            fit_T,
            fit_eta,
        )

        if (
            T
            <= T_MAX_TRAIN + 1e-6
            and np.isfinite(e)
        )
    }

    print("=" * 80)
    print("eta regression")
    print("=" * 80)

    print(
        "Training T <=",
        T_MAX_TRAIN,
    )

    print(
        "Number of eta targets:",
        len(eta_map),
    )

    # --------------------------------------------------
    # datasets
    # --------------------------------------------------

    train_set = SpinEtaDataset(
        [1, 2, 3],
        eta_map,
        train=True,
        t_max=T_MAX_TRAIN,
    )

    val_set = SpinEtaDataset(
        [4],
        eta_map,
        train=False,
        t_max=T_MAX_TRAIN,
    )

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    model = EtaCNN().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-5,
    )

    criterion = nn.MSELoss()

    best_val = np.inf
    patience_count = 0

    history = {
        "train_loss": [],
        "val_mse": [],
        "val_mae": [],
    }

    best_path = (
        out_dir
        / "best_model.pt"
    )

    for epoch in range(
        1,
        args.epochs + 1,
    ):

        model.train()

        running_loss = 0.0
        n_train = 0

        for x, y in train_loader:

            x = x.to(
                device,
                non_blocking=True,
            )

            y = y.to(
                device,
                non_blocking=True,
            )

            optimizer.zero_grad()

            pred = model(x)

            loss = criterion(
                pred,
                y,
            )

            loss.backward()

            optimizer.step()

            running_loss += (
                loss.item()
                * len(y)
            )

            n_train += len(y)

        train_loss = (
            running_loss
            / n_train
        )

        val_mse, val_mae = evaluate(
            model,
            val_loader,
            device,
        )

        history[
            "train_loss"
        ].append(train_loss)

        history[
            "val_mse"
        ].append(val_mse)

        history[
            "val_mae"
        ].append(val_mae)

        print(
            f"Epoch {epoch:03d} | "
            f"train MSE={train_loss:.6e} | "
            f"val MSE={val_mse:.6e} | "
            f"val MAE={val_mae:.6f}"
        )

        if val_mse < best_val:

            best_val = val_mse
            patience_count = 0

            torch.save(
                {
                    "model_state_dict":
                        model.state_dict(),

                    "seed":
                        args.seed,

                    "T_max_train":
                        T_MAX_TRAIN,

                    "best_val_mse":
                        best_val,
                },
                best_path,
            )

        else:

            patience_count += 1

            if (
                patience_count
                >= args.patience
            ):

                print(
                    "Early stopping."
                )

                break

    np.savez_compressed(
        out_dir
        / "training_history.npz",

        train_loss=np.asarray(
            history["train_loss"]
        ),

        val_mse=np.asarray(
            history["val_mse"]
        ),

        val_mae=np.asarray(
            history["val_mae"]
        ),
    )

    print()
    print(
        "Best validation MSE:",
        best_val,
    )

    print(
        "Saved:",
        best_path,
    )


if __name__ == "__main__":
    main()
