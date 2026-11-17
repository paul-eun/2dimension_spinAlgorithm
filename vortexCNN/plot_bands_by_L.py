"""
포스터용 그림 (2x2):
  (a) helicity modulus Υ(T), L=32~256, 2T/π 와의 교차 = T_c(L)   [학습 띠와 무관한 기준값]
  (b)(c)(d) 학습 띠 3개 각각: vortex 지도 CNN의 P(고온상) 곡선 (test 파일), L=32~256
            회색 띠 = Υ 교차 온도 범위 (L=32~256), 점선 = 무한 격자 T_BKT
    python3 vortexCNN/plot_bands_by_L.py   ->  results/phase_curves_by_L.png / .pdf
    python3 vortexCNN/plot_bands_by_L.py --bands 0.7/1.1   ->  results/phase_curves_by_L_0.7-1.1.png / .pdf  (Υ + 띠 하나, 1x2)
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "data"))
from helicity_modulus import crossing, helicity_per_T  # noqa: E402

RES = os.path.join(HERE, "results")
HEL = os.path.join(HERE, "data", "helicity")
T_BKT = 0.893
LS = [32, 64, 128, 256]
ALL_BANDS = ["0.7/1.1", "0.6/1.2", "0.5/1.3"]
ap = argparse.ArgumentParser()
ap.add_argument("--bands", nargs="+", default=ALL_BANDS)
ap.add_argument("--split", action="store_true", help="패널마다 따로 저장 (helicity / CNN 띠별)")
ap.add_argument("--colors", choices=["blues", "kpbr"], default="blues",
                help="blues: L이 클수록 진한 파랑 / kpbr: L=32,64,128,256 = 검정, 보라, 파랑, 빨강")
args = ap.parse_args()
BANDS = [tuple(float(x) for x in b.split("/")) for b in args.bands]
SUFFIX = "" if args.bands == ALL_BANDS else "_" + "_".join(b.replace("/", "-") for b in args.bands)
COLORS = {32: "#86b6ef", 64: "#3987e5", 128: "#1c5cab", 256: "#0d366b"}   # 작은 L -> 연한 파랑
if args.colors == "kpbr":
    COLORS = {32: "#111111", 64: "#7b3fb5", 128: "#2a6fd6", 256: "#d1382f"}
    SUFFIX += "_kpbr"
MARKERS = {32: "o", 64: "s", 128: "^", 256: "D"}
XMIN, XMAX = 0.80, 1.20
INK, MUTED, GRID, YBAND = "#1f2328", "#5b6470", "#e3e6ea", "#d9dcd6"

plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})

# ---------- helicity modulus ----------
hel = {}
for L in LS:
    per = [helicity_per_T(os.path.join(HEL, f"L{L}", f"helicity_{k}.npz")) for k in range(1, 6)]
    ts = per[0][0]
    U = np.array([u for _, u, _ in per])
    tcs = np.array([crossing(ts, u) for u in U])
    hel[L] = dict(T=ts, u=U.mean(0), err=U.std(0, ddof=1) / np.sqrt(len(U)), tc=tcs.mean(),
                  tc_err=tcs.std(ddof=1) / np.sqrt(len(tcs)))
yband = (min(h["tc"] for h in hel.values()), max(h["tc"] for h in hel.values()))


def decorate(ax):
    ax.axvspan(*yband, color=YBAND, alpha=0.7, lw=0, zorder=0)
    ax.axvline(T_BKT, color=MUTED, lw=1.2, ls="--", zorder=1)
    ax.set_xlim(XMIN, XMAX)
    ax.set_xlabel("T  [J]")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)


npanel = 1 + len(BANDS)
if args.split:
    figs = [plt.subplots(figsize=(7, 5.2)) for _ in range(npanel)]
    axes = [a for _, a in figs]
elif npanel == 4:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5))
else:
    fig, axes = plt.subplots(1, npanel, figsize=(6.5 * npanel, 5.2))
if not args.split:
    axes = np.atleast_1d(axes).ravel()
LETTER = (lambda k: "") if args.split else (lambda k: f"({'abcd'[k]})  ")

# (a) Υ(T)
ax = axes[0]
decorate(ax)
tt = np.linspace(XMIN, XMAX, 50)
ax.plot(tt, 2 * tt / np.pi, color=MUTED, lw=1.5, ls=":", label="2T/π")
for L in LS:
    h = hel[L]
    m = (h["T"] >= XMIN - 1e-9) & (h["T"] <= XMAX + 1e-9)
    ax.errorbar(h["T"][m], h["u"][m], yerr=h["err"][m], color=COLORS[L], lw=2, marker=MARKERS[L],
                ms=4.5, mec="white", mew=0.6, capsize=0,
                label=f"L = {L}  {h['tc']:.3f}±{h['tc_err']:.3f}")
ax.text(T_BKT - 0.005, 0.30, f"$T_{{BKT}}$ = {T_BKT}\n(Υ, L→∞:\n0.894 ± 0.004)", fontsize=9.5,
        color=INK, ha="right", va="top")
ax.text(yband[1] + 0.004, 0.83, "gray band:\nΥ = 2T/π crossings", ha="left", va="top", fontsize=8.5, color=MUTED)
ax.set_ylim(0, 0.85)
ax.set_ylabel("helicity modulus  Υ")
ax.set_title(LETTER(0) + "Helicity modulus:  $T_c(L)$ from Υ = 2T/π", fontsize=12, color=INK, loc="left")
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.47), fontsize=9.5, frameon=False,
          title="$T_c(L)$ [Υ = 2T/π]", title_fontsize=9.5)

# (b)(c)(d) CNN
for k, (ax, (lo, hi)) in enumerate(zip(axes[1:], BANDS), start=1):
    decorate(ax)
    ax.axhline(0.5, color=MUTED, lw=1, ls=":", zorder=1)
    ax.text(XMIN + 0.006, 0.515, "P = 0.5", fontsize=9, color=MUTED, va="bottom")
    ax.text(T_BKT - 0.005, 0.97, f"$T_{{BKT}}$ = {T_BKT}  (dashed)", fontsize=9.5, color=INK,
            va="top", ha="right")
    ax.text(T_BKT - 0.005, 0.88, "Υ crossings, L=32–256\n(gray band)", fontsize=8.5, color=MUTED,
            va="top", ha="right")
    for L in LS:
        d = np.load(os.path.join(RES, f"L{L}", f"curves_tlow{lo}_thigh{hi}_seed0.npz"))
        ax.plot(d["test_T"], d["test_cnn"], color=COLORS[L], lw=2, marker=MARKERS[L], ms=4.5,
                mec="white", mew=0.6, label=f"L = {L}   $T_c$ = {float(d['test_tc_cnn']):.3f}")
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("CNN output  P(high-T phase)")
    ax.set_title(LETTER(k) + f"CNN, label 0: T ≤ {lo},  label 1: T ≥ {hi}", fontsize=12, color=INK, loc="left")
    ax.legend(loc="lower right", fontsize=9.5, frameon=False)

if args.split:
    names = ["helicity_by_L"] + [f"cnn_by_L_{lo}-{hi}" for lo, hi in BANDS]
    tail = "_kpbr" if args.colors == "kpbr" else ""
    for (f, _), name in zip(figs, names):
        f.tight_layout()
        for ext in ("png", "pdf", "svg"):
            out = os.path.join(RES, f"{name}{tail}.{ext}")
            f.savefig(out, dpi=800)
            print("저장:", out)
else:
    fig.suptitle("Helicity modulus vs vortex-map CNN, L = 32–256  (CNN: test set, seed 0)",
                 fontsize=14, color=INK)
    fig.tight_layout()
    for ext in ("png", "pdf", "svg"):
        out = os.path.join(RES, f"phase_curves_by_L{SUFFIX}.{ext}")
        fig.savefig(out, dpi=800)
        print("저장:", out)
print("Υ T_c(L):", {L: round(h["tc"], 4) for L, h in hel.items()})
