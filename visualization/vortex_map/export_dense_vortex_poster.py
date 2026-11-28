from pathlib import Path
import argparse
import numpy as np
import matplotlib.pyplot as plt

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


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def vortex_map(theta):
    t01 = np.roll(theta, -1, axis=1)
    t11 = np.roll(t01, -1, axis=0)
    t10 = np.roll(theta, -1, axis=0)

    w = (
        wrap_angle(t01 - theta)
        + wrap_angle(t11 - t01)
        + wrap_angle(t10 - t11)
        + wrap_angle(theta - t10)
    ) / (2 * np.pi)

    return np.rint(w).astype(np.int8)


def crop_indices(center, width, L):
    half = width // 2
    start = center - half
    return np.mod(np.arange(start, start + width), L)


def count_defects_in_window(vm, center_i, center_j, width):
    L = vm.shape[0]

    rows = crop_indices(center_i, width, L)
    cols = crop_indices(center_j, width, L)

    sub = vm[np.ix_(rows, cols)]

    n_plus = int(np.sum(sub == 1))
    n_minus = int(np.sum(sub == -1))

    return n_plus, n_minus


def plot_dense_crop(
    theta,
    vm,
    center_i,
    center_j,
    width,
    outfile,
    title,
    dpi=600,
):
    L = theta.shape[0]

    rows = crop_indices(center_i, width, L)
    cols = crop_indices(center_j, width, L)

    sub_theta = theta[np.ix_(rows, cols)]
    sub_vm = vm[np.ix_(rows, cols)]

    x, y = np.meshgrid(
        np.arange(width),
        np.arange(width),
    )

    u = np.cos(sub_theta)
    v = np.sin(sub_theta)

    theta_mod = np.mod(sub_theta, 2 * np.pi)

    fig, ax = plt.subplots(
        figsize=(10.5, 9.0)
    )

    im = ax.imshow(
        theta_mod,
        origin="upper",
        cmap="hsv",
        vmin=0.0,
        vmax=2 * np.pi,
        interpolation="nearest",
        extent=(-0.5, width - 0.5, width - 0.5, -0.5),
        alpha=0.34,
    )

    ax.quiver(
        x,
        y,
        u,
        v,
        color="#202020",
        pivot="middle",
        angles="xy",
        scale_units="xy",
        scale=1.35,
        width=0.0045,
        headwidth=4.2,
        headlength=5.0,
        headaxislength=4.6,
        zorder=3,
    )

    defects = np.argwhere(sub_vm != 0)

    for rr, cc in defects:
        q = int(sub_vm[rr, cc])

        px = cc + 0.5
        py = rr + 0.5

        if q == 1:
            face = "#D83A34"
            symbol = "+"
        else:
            face = "#2565CC"
            symbol = "−"

        ax.scatter(
            px,
            py,
            s=300,
            c=face,
            edgecolors="white",
            linewidths=2.2,
            zorder=5,
        )

        ax.annotate(
            symbol,
            xy=(px, py),
            xytext=(0, -0.6),
            textcoords="offset points",
            color="white",
            fontsize=18,
            fontweight="bold",
            ha="center",
            va="center",
            fontfamily="DejaVu Sans",
            zorder=6,
        )

    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(width - 0.5, -0.5)

    ax.set_aspect("equal")

    ax.set_xlabel("x", fontsize=30)
    ax.set_ylabel("y", fontsize=30)

    ax.tick_params(labelsize=22)

    ax.set_title(
        title,
        fontsize=23,
        pad=14,
    )

    ax.grid(
        color="white",
        linewidth=0.6,
        alpha=0.28,
    )

    cbar = fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.025,
    )

    cbar.set_label(
        r"spin angle $\theta$ (arrow direction)",
        fontsize=26,
    )

    cbar.set_ticks(
        [
            0,
            np.pi / 2,
            np.pi,
            3 * np.pi / 2,
            2 * np.pi,
        ]
    )

    cbar.set_ticklabels(
        [
            "0",
            r"$\pi/2$",
            r"$\pi$",
            r"$3\pi/2$",
            r"$2\pi$",
        ]
    )

    cbar.ax.tick_params(
        labelsize=22,
        pad=8,
    )

    fig.tight_layout()


    # turn off axis grid on top of the spin map
    ax.grid(False, which="both")
    ax.xaxis.grid(False)
    ax.yaxis.grid(False)

    fig.savefig(
        outfile,
        dpi=dpi,
        bbox_inches="tight",
    )

    pdf_outfile = Path(outfile).with_suffix(".pdf")

    fig.savefig(
        pdf_outfile,
        bbox_inches="tight",
    )


    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "npz",
        help="XY dataset npz",
    )

    parser.add_argument(
        "--T",
        type=float,
        default=0.900,
    )

    parser.add_argument(
        "--width",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--top",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
    )

    parser.add_argument(
        "--min-plus",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--min-minus",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--out",
        default="correlation/results/vortex_dense_candidates",
    )

    args = parser.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(
        parents=True,
        exist_ok=True,
    )

    d = np.load(
        args.npz,
        mmap_mode="r",
    )

    temps = np.asarray(
        d["temperatures"]
    )

    configs = d["spin_configs"]

    unique_T = np.unique(temps)

    Tsel = unique_T[
        np.argmin(
            np.abs(unique_T - args.T)
        )
    ]

    inds = np.where(
        np.isclose(
            temps,
            Tsel,
        )
    )[0]

    print(
        f"Target T={args.T:.4f} "
        f"-> using T={Tsel:.4f}"
    )

    print(
        f"{len(inds)} snapshots found"
    )

    candidates = []

    for n, idx in enumerate(inds):

        s = np.asarray(
            configs[idx]
        )

        theta = np.arctan2(
            s[1],
            s[0],
        )

        vm = vortex_map(theta)

        defect_sites = np.argwhere(
            vm != 0
        )

        for i, j in defect_sites:

            i = int(i)
            j = int(j)

            n_plus, n_minus = (
                count_defects_in_window(
                    vm,
                    i,
                    j,
                    args.width,
                )
            )

            if (
                n_plus < args.min_plus
                or n_minus < args.min_minus
            ):
                continue

            n_total = (
                n_plus
                + n_minus
            )

            balance = min(
                n_plus,
                n_minus,
            )

            score = (
                n_total
                + 1.5 * balance
            )

            candidates.append(
                {
                    "snapshot": int(idx),
                    "center_i": i,
                    "center_j": j,
                    "n_plus": n_plus,
                    "n_minus": n_minus,
                    "n_total": n_total,
                    "score": float(score),
                }
            )

        print(
            f"\rsearched {n+1}/{len(inds)}",
            end="",
            flush=True,
        )

    print()

    print(
        f"qualified candidates: "
        f"{len(candidates)}"
    )

    candidates.sort(
        key=lambda z: (
            z["score"],
            z["n_total"],
        ),
        reverse=True,
    )

    selected = []

    def too_close(a, b, dist=4):
        if (
            a["snapshot"]
            != b["snapshot"]
        ):
            return False

        return (
            abs(
                a["center_i"]
                - b["center_i"]
            ) <= dist
            and
            abs(
                a["center_j"]
                - b["center_j"]
            ) <= dist
        )

    for cand in candidates:

        if any(
            too_close(
                cand,
                prev,
            )
            for prev in selected
        ):
            continue

        selected.append(cand)

        if len(selected) >= args.top:
            break

    print()
    print(
        "Top dense mixed "
        "vortex-antivortex candidates"
    )

    for rank, cand in enumerate(
        selected,
        start=1,
    ):

        print(
            f"{rank}: "
            f"snapshot={cand['snapshot']}, "
            f"center=({cand['center_i']},"
            f"{cand['center_j']}), "
            f"N+={cand['n_plus']}, "
            f"N-={cand['n_minus']}, "
            f"Ntot={cand['n_total']}, "
            f"score={cand['score']:.2f}"
        )

        s = np.asarray(
            configs[
                cand["snapshot"]
            ]
        )

        theta = np.arctan2(
            s[1],
            s[0],
        )

        vm = vortex_map(theta)

        outfile = (
            outdir
            / (
                f"T{Tsel:.3f}_"
                f"dense_rank{rank}_"
                f"snap{cand['snapshot']}_"
                f"i{cand['center_i']}_"
                f"j{cand['center_j']}.png"
            )
        )

        title = f"Vortex–Antivortex Configuration (T = {Tsel:.3f})"

        plot_dense_crop(
            theta=theta,
            vm=vm,
            center_i=cand["center_i"],
            center_j=cand["center_j"],
            width=args.width,
            outfile=outfile,
            title=title,
            dpi=args.dpi,
        )

        print(
            "  saved:",
            outfile,
        )


if __name__ == "__main__":
    main()
