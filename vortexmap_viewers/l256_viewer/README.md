# XY vortex 뷰어 (HTML)

스핀 데이터 npz 하나로, 온도 바를 움직이며 스핀 배치와 vortex / antivortex를 볼 수 있는 HTML 한 장을 만든다.

```bash
# 저장소 루트에서 (numpy만 필요)
python3 vortexmap_viewers/l256_viewer/build_viewer.py data/L256/xy_dataset_5.npz
# -> data/L256/xy_dataset_5_viewer.html  (L=256, 온도당 1장이면 약 5.4 MB, 몇 분 걸림)
```

옵션
- `--out 파일.html` : 저장 위치
- `--per-T 2` : 온도마다 넣을 사진 수 (L=256 은 2장까지 16 MB 이하)

다른 L 파일(`data/L64/xy_dataset_1.npz` 등)도 그대로 된다.

화면
- 왼쪽: 스핀 각도 θ(색) + vortex(빨강) / antivortex(파랑). 배경은 각도 / 흐리게 / 없음 선택
- 온도 바: 슬라이더, 재생, T_BKT 근처로 이동
- 측정값: vortex 수, 밀도, 평균 간격, 에너지, |자화|, Υ 와 2T/π
- 확대: 지도를 누르면 20×20 칸의 스핀 화살표
- 아래 그래프: 온도별 vortex 밀도, Υ(T) 와 2T/π

계산
- vortex: plaquette (i,j) = 스핀 (i,j),(i,j+1),(i+1,j+1),(i+1,j) 를 돌며 각도 차이(−π~π로 감음)의 합 / 2π
- Υ = ½[(⟨E_x⟩ − ⟨I_x²⟩/T) + (⟨E_y⟩ − ⟨I_y²⟩/T)] / L²,  E = Σ cos(θ_i − θ_j),  I = Σ sin(θ_i − θ_j)  (넣은 파일 하나의 사진들로 평균)
- 화면용 스핀 각도는 256단계로 줄여서 저장 (vortex 위치는 원래 각도로 계산한 값)

파일
- `build_viewer.py` : 데이터 읽기 + 계산 + HTML 생성
- `template.html` : 화면 (build_viewer.py 가 `__DATA__` 자리에 데이터를 넣음)
