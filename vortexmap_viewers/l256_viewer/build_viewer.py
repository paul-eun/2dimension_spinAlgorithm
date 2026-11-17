"""
XY 스핀 데이터(npz) 하나로 온도 바가 있는 vortex 뷰어 HTML을 만듦.

입력 npz (generate_256_parallel.py / generate_parallel.py 가 만든 형식):
    spin_configs (N, 2, L, L) float64  [cos θ, sin θ]
    temperatures (N,), energies (N,), magnetizations (N,)
    온도가 높은 쪽부터 같은 온도끼리 묶여 있음 (온도당 60장)

하는 일:
    1) spin_configs 를 압축을 풀면서 한 장씩 읽음 (수 GB 파일도 메모리에 다 올리지 않음)
    2) 모든 사진에서 vortex 지도(plaquette winding number)와 helicity modulus 재료(E_x, E_y, I_x, I_y)를 계산
    3) 온도마다 처음 --per-T 장의 스핀 각도(256단계로 양자화)와 vortex 지도를 압축해서 HTML에 넣음
       (온도당 1장, L=256 이면 약 5.4 MB. 페이지는 16 MB 이하여야 해서 L=256 은 2장까지)
    4) 온도별 vortex 밀도 평균, Υ(T), Υ = 2T/π 교차 온도도 함께 넣음

필요: numpy 만 (템플릿 template.html 이 같은 폴더에 있어야 함)

실행 (저장소 루트에서):
    python3 vortexmap_viewers/l256_viewer/build_viewer.py data/L256/xy_dataset_5.npz
    python3 vortexmap_viewers/l256_viewer/build_viewer.py data/L256/xy_dataset_5.npz --out viewer.html --per-T 2
결과 HTML은 인터넷 없이 브라우저에서 바로 열림 (글꼴만 Google Fonts, 없으면 기본 글꼴).
"""

import argparse
import base64
import json
import os
import sys
import zipfile
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def wrap_angle(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def vortex_map(theta):
    """theta (L, L) -> winding number (L, L) int8.  plaquette (i,j) = 스핀 (i,j),(i,j+1),(i+1,j+1),(i+1,j)."""
    t01 = np.roll(theta, -1, axis=1)
    t11 = np.roll(t01, -1, axis=0)
    t10 = np.roll(theta, -1, axis=0)
    w = (wrap_angle(t01 - theta) + wrap_angle(t11 - t01) + wrap_angle(t10 - t11) + wrap_angle(theta - t10)) / (2 * np.pi)
    return np.rint(w).astype(np.int8)


def helicity_parts(theta):
    """E_x = Σ cos(θ_{i,j+1} - θ_ij), I_x = Σ sin(...), y 방향도 같음."""
    dx = np.roll(theta, -1, axis=1) - theta
    dy = np.roll(theta, -1, axis=0) - theta
    return np.cos(dx).sum(), np.cos(dy).sum(), np.sin(dx).sum(), np.sin(dy).sum()


def crossing(ts, ups):
    """Υ(T) - 2T/π 가 + 에서 - 로 바뀌는 온도 (선형 보간). ts 오름차순."""
    g = ups - 2 * ts / np.pi
    for k in range(len(ts) - 1):
        if g[k] > 0 >= g[k + 1]:
            return float(ts[k] + (ts[k + 1] - ts[k]) * g[k] / (g[k] - g[k + 1]))
    return float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", help="스핀 데이터 npz (예: data/L256/xy_dataset_5.npz)")
    p.add_argument("--out", default=None, help="기본: <src 이름>_viewer.html (src 와 같은 폴더)")
    p.add_argument("--per-T", type=int, default=1, help="온도마다 넣을 사진 수 (페이지 크기 때문에 L=256 은 1~2)")
    args = p.parse_args()

    out = args.out or os.path.splitext(args.src)[0] + "_viewer.html"
    with np.load(args.src) as d:
        temps = d["temperatures"]
        energies = d["energies"]
        mags = d["magnetizations"]
        seed = int(d["seed"]) if "seed" in d.files else None
    N = len(temps)

    uniq = []
    for t in temps:
        if not uniq or abs(uniq[-1] - t) > 1e-9:
            uniq.append(float(t))
    first = {t: int(np.argmax(np.isclose(temps, t))) for t in uniq}
    keep = {first[t] + s for t in uniq for s in range(args.per_T)}

    n_vortex = np.zeros(N, np.int64)
    parts = np.zeros((N, 4))
    stored = {}
    with zipfile.ZipFile(args.src) as z, z.open("spin_configs.npy") as f:
        version = np.lib.format.read_magic(f)
        shape, fortran, dtype = np.lib.format._read_array_header(f, version)
        assert shape[0] == N and shape[1] == 2 and not fortran, shape
        L = shape[2]
        per = 2 * L * L * dtype.itemsize
        for i in range(N):
            a = np.frombuffer(f.read(per), dtype=dtype).reshape(2, L, L)
            theta = np.arctan2(a[1], a[0])
            vm = vortex_map(theta)
            n_vortex[i] = int((vm == 1).sum())
            parts[i] = helicity_parts(theta)
            if i in keep:
                q = (np.round(theta / (2 * np.pi) * 256).astype(np.int64) % 256).astype(np.uint8)
                code = np.zeros((L, L), np.uint8)
                code[vm == 1] = 1
                code[vm == -1] = 2
                stored[i] = dict(b=base64.b64encode(zlib.compress(q.tobytes() + code.tobytes(), 9)).decode(),
                                 e=float(energies[i]) / (L * L), m=float(mags[i]),
                                 nv=int((vm == 1).sum()), na=int((vm == -1).sum()))
            if (i + 1) % 300 == 0 or i + 1 == N:
                print(f"  {i + 1}/{N} 장 읽음", flush=True)

    frames, dens = [], []
    for t in uniq:
        frames.append(dict(T=t, s=[stored[first[t] + s] for s in range(args.per_T)]))
        dens.append(float(n_vortex[np.isclose(temps, t)].mean() / (L * L)))

    # Υ(T) = ½[(⟨E_x⟩ - ⟨I_x²⟩/T) + (⟨E_y⟩ - ⟨I_y²⟩/T)] / L²   (J = 1)
    ts = np.array(sorted(uniq))
    hel, hel_err = [], []
    for t in ts:
        m = np.isclose(temps, t)
        ex, ey, ix, iy = parts[m].T
        per_sample = 0.5 * ((ex - ix ** 2 / t) + (ey - iy ** 2 / t)) / (L * L)
        hel.append(float(per_sample.mean()))
        hel_err.append(float(per_sample.std(ddof=1) / np.sqrt(m.sum())))
    count = int(np.isclose(temps, ts[0]).sum())

    name = os.path.basename(args.src) + (f" (seed {seed})" if seed is not None else "")
    data = dict(L=int(L), file=name, frames=frames, dens=dens,
                helT=[float(t) for t in ts], hel=hel, helErr=hel_err,
                tcL=crossing(ts, np.array(hel)), helCount=count,
                helNote=f"이 파일에서 같은 온도의 사진 {count}장")
    with open(os.path.join(HERE, "template.html"), encoding="utf-8") as f:
        html = f.read().replace("__DATA__", json.dumps(data, separators=(",", ":")))
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    mb = os.path.getsize(out) / 1e6
    print(f"저장: {out}  ({mb:.1f} MB)   L={L}, 온도 {len(uniq)}개, 온도당 {args.per_T}장, "
          f"Υ = 2T/π 교차 T_c(L) = {data['tcL']:.4f}")
    if mb > 16:
        print("주의: 16 MB가 넘어서 claude.ai 게시는 안 됨 (브라우저에서 직접 여는 것은 가능). --per-T 를 줄이세요.",
              file=sys.stderr)


if __name__ == "__main__":
    main()
