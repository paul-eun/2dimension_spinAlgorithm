# Eta fitting 및 BKT 전이 온도 추정

이 문서는 2차원 XY 모델에서 상관함수의 지수 eta를 이용하여
BKT 전이 온도를 추정한 과정을 정리한 것이다.

## 1. 상관함수

2D XY 모델에서 스핀 상관함수는

G(r) = < cos(theta_i - theta_{i+r}) >

로 정의한다.

저온의 BKT 영역에서는 상관함수가 대략 power law

G(r) = A r^(-eta)

형태를 따른다.

BKT 전이점에서는 이론적으로

eta(T_BKT) = 1/4

조건을 만족한다.

## 2. Fine temperature dataset 생성

BKT 전이점 부근의 eta를 더 세밀하게 구하기 위해
fine temperature grid 데이터를 생성하였다.

실행 파일:

data/generate_256_fine_eta_parallel.py

온도 범위:

T = 0.860 ~ 0.960

온도 간격:

Delta T = 0.005

## 3. Correlation function 계산

Fine-grid spin configuration으로부터 correlation function G(r)를 계산한다.

실행 파일:

correlation/compute_correlation_256_fine_eta.py

## 4. Direct eta fitting

각 온도에서 correlation function을

G(r) = A r^(-eta)

형태로 fitting하여 eta(T)를 구한다.

Fine-grid fitting:

correlation/fit_eta_fine_L256.py

Coarse 데이터와 fine 데이터를 결합한 fitting:

correlation/combine_and_fit_eta_L256.py

이후

eta(T_BKT) = 1/4

조건을 이용하여 BKT 전이 온도를 추정한다.

L = 256 데이터에서 얻은 direct fitting 결과:

T_BKT^fit = 0.9134

이 값은 finite lattice에서 얻은 finite-size estimate이다.

## 5. CNN을 이용한 eta 예측

CNN은 spin configuration을 입력으로 받아 eta를 회귀하도록 학습하였다.

학습:

ml/train_eta_regressor.py

Fine-grid ensemble 평가:

ml/test_eta_regressor_fine_dataset5_ensemble.py

Coarse와 fine CNN 결과를 seed별로 결합:

ml/combine_eta_cnn_coarse_fine_by_seed.py

CNN으로 얻은 eta = 1/4 crossing:

T_BKT^CNN = 0.9015

## 6. 최종 비교 plot

Direct correlation fitting과 CNN 결과를 비교하는 최종 plot은

ml/plot_final_combined_eta_result.py

에서 생성한다.

최종 그림에는 다음 결과가 포함된다.

- CNN ensemble eta
- CNN seed variation
- Direct correlation fitting eta
- BKT criterion eta = 1/4
- Direct fitting BKT estimate
- CNN BKT estimate

주요 결과:

T_BKT^fit = 0.9134
T_BKT^CNN = 0.9015

## 주요 파일

data/generate_256_fine_eta_parallel.py

correlation/compute_correlation_256_fine_eta.py
correlation/fit_eta_fine_L256.py
correlation/combine_and_fit_eta_L256.py

ml/train_eta_regressor.py
ml/test_eta_regressor_fine_dataset5_ensemble.py
ml/combine_eta_cnn_coarse_fine_by_seed.py
ml/plot_final_combined_eta_result.py
