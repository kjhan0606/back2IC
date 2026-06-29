# CIRCLE 프로젝트 준비 계획 (Preparation Plan)

> 제안서: *CIRCLE — Scale-Dependent Posterior Reconstruction of Cosmological Initial Conditions for a Closed-Loop Inference Engine*
> PI: Juhan Kim, Donghui Jeong, Ho-Seong Hwang (KIAS) · 기간 60개월 · 7개 WP
> 본 문서는 `overleaf_project/main.tex`(제안서 본문)를 실제 착수 가능한 상태로 만들기 위한 준비 계획.

---

## 0. 핵심 한 줄 요약
초기 Gaussian 장 → 현재 우주거대구조의 **역문제**를, "유일 복원"이 아니라 **보정된(calibrated) scale-dependent posterior**로 풀고, 물리적 불확실성 / cosmic variance / 수치적 카오스를 분리한다. 백본은 미분가능 PM forward model(adjoint, reverse-time) + amortized(NPE/diffusion) ⊕ explicit(HMC/VI) 하이브리드 추론.

---

## 1. 제안서(문서) 측 준비 — 단기 (착수 전)
제안서 자체를 제출/리뷰 가능 상태로 완성하기 위한 항목.

- [ ] **컴파일 검증**: `main.tex`가 pdfLaTeX로 깨끗이 빌드되는지 확인 (tikz, pgfplots, pgfgantt, tcolorbox 의존성).
- [ ] **참고문헌 정리**: 현재 `\section*{Selected References}`가 수동 목록으로 추정 → BibTeX/biblatex로 전환 검토 (pmwd, FlowPM, BORG, Quijote, GOTPM, SBC/TARP, DPS 등 핵심 인용 확정).
- [ ] **수치/예산 구체화**: 예산표가 % 비율만 있음 → 펀딩 기관(예: KIAS 내부, NRF, 국가 HPC 과제) 양식에 맞춰 절대금액·인력 FTE·GPU node-hour 환산.
- [ ] **타임라인 검증**: Gantt(WP4가 WP5/WP6를 게이트)의 마일스톤 일관성 재확인.
- [ ] **성공기준 사전등록**: §Validation의 정량 목표(r>0.9, SBC p>0.05, TARP ±0.03 등)를 falsifiable하게 고정.

## 2. 빌드 환경 준비
- [ ] LaTeX 빌드: 로컬에 TeXLive 또는 Overleaf 동기화 유지 (`git.overleaf.com/6a1d0b985d69efdf3338230c` 연동 완료).
- [ ] 그림 재현성: tikz/pgfgantt 다이어그램은 소스 내 생성이므로 외부 의존 없음 — OK.
- [ ] (선택) 한글 발표/요약본 필요 시 별도 deck (전역 PPT 디자인 규약 적용).

## 3. 연구 인프라 준비 (WP 착수 기반)

### 3.1 소프트웨어 스택 — 환경 점검 결과 (2026-06-01)

**점검 환경**: `base` conda, Python 3.13.11, **GPU 없음**(CPU 전용 개발 노드), PyPI 접근 가능.

| 구성요소 (WP) | 기반 | 가용 상태 |
|---|---|---|
| numpy/scipy/h5py | — | ✅ 설치됨 (2.3.5 / 1.17 / 3.15) |
| astropy, camb (우주론 기초) | — | ✅ 설치됨 (7.2.0 / 1.6.5) |
| Amortized 추론 + Calibration (WP2/WP4) | `sbi` + `torch` | ✅ 설치됨 (sbi 0.25.0, torch 2.11) — NPE·SBC/TARP 즉시 착수 가능 |
| 미분가능 PM (WP1) | `pmwd` (JAX, adjoint reverse-time) | 🟡 PyPI 부재, GitHub 소스 설치 가능(`git+https://github.com/eelregit/pmwd.git`, 메타빌드 확인) |
| JAX 생태계 | jax/optax/equinox/flax/diffrax/lampe | 🟡 미설치, PyPI 설치 가능 (jax 0.10.1) |
| Forward 연산자 $\mathcal{F}=\mathcal{R}\circ\mathcal{B}\circ\mathcal{G}$ | bias/RSD/mask 미분가능 모듈 | ⬜ 구현 필요 (D1.3, M24) |
| Explicit refinement (WP2) | HMC / VI | ⬜ 미분가능 $\mathcal{F}$ 위 구현 |
| HPC (WP7) | 분산 adjoint, mixed precision | ⬜ GPU 클러스터 필요 (D7.1, M24) |

**리스크/결정사항**
- **GPU 부재**: 본 노드는 CPU 전용. WP1/WP7 본 작업은 국가 HPC GPU 필수. 단 소규모 mesh PoC·adjoint gradient check(D1.1)는 CPU JAX로 검증 가능.
- **Python 3.13 호환성**: pmwd/flowpm/nbodykit는 3.13 이전 세대 → `base` 오염 회피 위해 **전용 env(Python 3.11) 분리** 권장.
- **즉시 착수 가능 경로**: WP2/WP4는 기존 `sbi`+`torch`로 PoC 시작 가능. WP1은 `circle`(py3.11) env에 JAX+pmwd 설치 후 adjoint check.

### 3.2 컴퓨팅 자원
- [ ] **국가 HPC GPU 할당 확보**: 훈련 $10^3$–$10^4$ realization + shadow ensemble + 소수 고정밀 reference run.
- [ ] simulation-on-the-fly 파이프라인으로 스토리지 병목 회피 (reverse-time integration로 메모리 절감).
- [ ] reference run: TreePM/GOTPM-class 고정밀 박스 (WP1 error budget·chaos baseline anchor).

### 3.3 데이터/시뮬레이션 계획
| 용도 | 종류 | 규모 | 목적 |
|---|---|---|---|
| Reference | TreePM/tree | 소수 고해상 박스 | WP1 오차예산·chaos 기준 |
| Training | 미분가능 PM | $10^3$–$10^4$ | amortized posterior/score net |
| Shadow | perturbed PM 쌍 | 설정당 $\mathcal{O}(10^2)$ | $\sigma_{\rm num}$, $\tau_L(k)$ (WP3/WP5) |
| Test/cal | held-out PM + TreePM | 전용 split | SBC/TARP, ablation (WP4) |

- [ ] 공개 suite(Quijote-class, latin-hypercube) 확보·전처리.
- [ ] 관측 데이터 연동 설계: galaxy redshift survey, weak-lensing, (SKA급) 21cm intensity map.

## 4. 인력/조직 준비
- [ ] 채용: postdoc 2–3 (ML+cosmology, HPC), PhD 2–3.
- [ ] 역할 매핑: WP별 책임자 지정 (WP1·WP7 HPC, WP2 추론, WP3 likelihood, WP4 calibration 게이트키퍼).
- [ ] R5(인력 유지) 완화: 교육·오픈소스 가시성·외부 협력.

## 5. 위험 사전대응 (제안서 risk register)
- **R1 Miscalibration (High impact)**: 하이브리드 refinement + WP4 게이팅 + analytic prior. fallback = explicit-only 축소 문제.
- **R2 Model accuracy**: accuracy ladder를 chaos floor 아래로 선택.
- **R3 Adjoint scaling**: reverse-time + 조기 scaling 마일스톤(D7.1).
- **R4 Bias/RSD mis-spec**: factorized likelihood로 $\mathcal{B},\mathcal{R}$ 독립검증, sim 검증 후 실데이터.

## 6. 마일스톤 게이트 (착수 후 추적)
- M9: D1.1 PM core + adjoint 검증 — ✅ **PoC 검증 완료 (2026-06-01)**, §6.1 참조
- M24: D1.3 full $\mathcal{F}$ 오픈소스 / D7.1 HPC scaling
- M36: D2.3 추론엔진 / WP3 완료
- M42: D4.2 calibration
- M48: D5.2 물리 vs 수치 분리 맵
- M57: WP6 closed-loop / foundation-model

### 6.1 D1.1 adjoint gradient check — PoC 검증 기록 (2026-06-01)

**결과: PASS.** 미분가능 PM forward model의 adjoint(reverse-mode AD) 기울기가 central finite-difference와 일치 → 제안서 D1.1("differentiable PM core with verified adjoint")의 최소 검증 충족.

- **환경**: `circle` conda env (Python 3.11), JAX 0.10.1 (CUDA12), `pmwd` 0.1.dev131 (GitHub 소스). GPU 클러스터 `syntax`, Slurm `a10` 파티션에서 A10 GPU 1장 (`srun -p a10 --gres=gpu:1`).
- **스크립트**: `poc/adjoint_check.py`.
- **설정**: 32³ 입자 그리드, 64 nbody 스텝, full chain `white_noise → linear_modes → lpt → nbody → scatter`. scalar loss = ½∑(density²)의 기울기를 `jax.grad`로 계산 (= 초기 white-noise 장 $s$에 대한 $\partial\mathcal{G}/\partial s$).
- **검증**: 4개 무작위 방향에서 adjoint 방향미분 vs central FD(eps=1e-4) 비교 → **상대오차 1.2e-5 ~ 5.2e-4** (PASS, tol=1e-3).
- **컴파일+실행**: 약 106s (64스텝 reverse-time adjoint XLA 컴파일 비용; 본 작업은 jit 캐시/AOT로 상쇄).

**확보한 수치 정밀도 교훈 (WP1/WP3에 반영)**
1. `pmwd.white_noise`는 기본이 복소(푸리에) 모드 → 실수 기울기 검증엔 `real=True` 실공간 입력 사용 (`linear_modes`가 `isrealobj`로 자동 FFT).
2. `Configuration.float_dtype` 기본값이 **float32** → FD 차분이 반올림에 묻힘. **float64 필수** (cosmo_dtype만 float64여도 장/입자는 float32). WP1 accuracy ladder·chaos floor 정의 시 중요.

**다음 단계 후보**: 그리드 스케일업(64³/128³) 및 다중 GPU 스케일링(WP7 D7.1 방향) / `sbi`로 WP2·WP4 amortized+calibration PoC.

### 6.2 그리드 스케일업 & 다중 GPU 스케일링 — PoC 기록 (2026-06-01)

**전제**: pmwd PM 코어는 공간 분할(distributed FFT) 미내장 → 단일 시뮬레이션은 **단일 GPU 바운드**. 따라서 (a) 단일 GPU 용량 한계와 (b) 학습용 $10^3$–$10^4$개 독립 realization의 앙상블(데이터 병렬) 스케일링을 분리 측정.

**(a) 단일 GPU 그리드 스케일업** (`poc/grid_scaleup.py`, A10 24GB, float32 장, 64 nbody 스텝, reverse-time adjoint)

| grid | 입자 수 | fwd (s) | fwd+grad (s) | peak mem |
|---|---|---|---|---|
| 32³ | 32K | 0.046 | 0.054 | 80 MB |
| 64³ | 262K | 0.045 | 0.124 | 114 MB |
| 128³ | 2.1M | 0.234 | 0.797 | 917 MB |
| 256³ | 16.8M | 1.799 | 6.452 | 7.2 GB |

- adjoint 오버헤드 ≈ forward의 3.5× (256³ 기준), 메모리는 입자 수에 ~선형 (reverse-time 덕에 시간이력 미저장).
- **단일 A10(24GB) 용량 한계 ≈ 256³.** 외삽 시 512³(134M 입자)은 ~57GB → A10 초과. 단일 박스 대형화는 **대용량 GPU(A100 80GB / H200 141GB)** 또는 **공간 분할 PM(=pmwd 미지원, 자체 개발 필요)** 필요. (제안서 R3 "distributed adjoint scalability"와 직결.)

**(b) 다중 GPU 앙상블 스케일링** (`poc/multigpu_scaling.py`, `jax.pmap` over 독립 seed, A10×4)

| 워크로드 | 2 GPU | 4 GPU |
|---|---|---|
| 64³·5스텝 (dispatch-bound, **아티팩트**) | 84.6% | 54.7% |
| 128³·8스텝 (compute-bound) | **97.4%** | **91.1%** |

- 학습 realization 생성은 embarrassingly parallel → **compute-bound 영역에서 거의 선형 스케일(4 GPU 91%)**. 처리량 목표는 GPU 추가로 직접 달성 가능.
- **방법론 교훈**: per-device 작업이 작으면(64³·소수 스텝) dispatch/동기화 오버헤드 바운드가 되어 효율이 가짜로 낮게 나옴 → 스케일링 측정은 반드시 compute-bound 영역에서 할 것.

**D7.1 방향 요약**: 학습 데이터 생성 = 앙상블 데이터 병렬로 노드 추가 시 선형 확장. 대형 단일 박스(≥512³) reconstruction은 분산 adjoint PM 자체 구현이 필요한 별도 과제(R3 조기 de-risk 대상).

### 6.3 WP2/WP4 amortized posterior + calibration — PoC 기록 (2026-06-01)

**파이프라인**: pmwd forward(WP1) → `sbi` NPE posterior(WP2) → SBC/TARP 진단(WP4). 환경은 `circle` env(+`sbi` 0.26.1, CPU torch 2.12), 시뮬레이션 생성 GPU(A10)·NPE 학습 CPU. 스크립트 `poc/wp24_calibration.py`, 그림 `poc/wp24_calibration.png`.

**문제 설정**: 초기 white-noise 장을 저-k 직교기저 P=8개(파라미터 θ, prior N(0,I) = 제안서의 Gaussian white-noise prior) + 직교여공간(nuisance=소규모/카오스, sim마다 새로 추출)으로 구성. 최종 비선형 밀도장을 같은 기저에 투영해 데이터 x(8-dim). 학습 8000 sim, 검증 1000 sim. 데이터 조건화: heavy-tail 완화 위해 robust **asinh 변환**, SBC는 **Bonferroni 보정**(thr=0.05/8).

**결과 (확정, MAF 밀도추정기)**

| 진단 | good 모델 | undertrained 모델 |
|---|---|---|
| TARP (전역 커버리지) | **PASS** (ATC −0.009, 대각선 일치) | **FLAG** (ATC +0.020, KS p=0) |
| SBC (per-marginal) | FLAG (min KS p=0.001) | FLAG (min KS p=0) |

- **Scale-dependent posterior 재현 ✅** (제안서 핵심 주장): 모드별 posterior std `[0.09 0.08 0.09 0.99 0.96 0.24 0.21 1.02]` — 대규모 모드는 prior(1.0) 대비 강하게 제약(0.08–0.09), 소규모 모드는 prior에 묻힘(~1.0).
- **TARP 게이팅 작동 ✅**: good 통과 / undertrained 차단 (R1 mitigation "WP4가 downstream 전에 miscalibration 검출" 실증).
- **SBC가 잔차 miscalibration 검출 (핵심 발견)**: good 모델은 TARP 통과에도 SBC가 잘 제약된 모드의 미세한 **과신**을 잡아냄. test sim 500→1000 증량 시 min p가 0.004→0.001로 **더 유의** → 유한표본 잡음 아닌 실재 잔차.

**해석 (제안서 직접 뒷받침)**: 전역 지표(TARP)만으로는 "정상"이라 믿었을 posterior를, 더 sharp한 per-marginal 진단(SBC)이 잔차 과신을 검출. → 단일 라운드 amortized NPE를 그대로 신뢰하면 안 되며, 제안서가 (i) calibration을 1급 산출물(WP4)로, (ii) bounded explicit refinement 하이브리드(WP2, analytic prior score 주입)를 두는 이유의 실증.

**튜닝 교훈**: NSF 밀도추정기는 역효과(제약 약화 + undertrained의 TARP까지 통과시켜 대비 붕괴) → MAF가 우수. 지표 green을 위한 추정기 roulette은 중단; 잔차 SBC FLAG는 고칠 버그가 아니라 의미 있는 결과로 기록.

**다음 단계 후보**: ① analytic Gaussian prior score 주입(비제약 모드에서 posterior=prior 강제) → SBC 통과 여부 확인 (WP2 하이브리드의 최소 버전). ② explicit refinement(HMC/VI) 한두 스텝으로 amortized 과신 보정 PoC.

### 6.4 WP2 explicit/하이브리드 — analytic prior score + verified adjoint (2026-06-01)

**목적**: §6.3에서 amortized NPE가 잘 제약된 모드에서 보인 잔차 **과신**을, 제안서의 explicit refinement 축으로 직접 교정. log P(s|d) = −1/(2σ²)‖F(s)−d_obs‖² − ½‖s‖² 의 gradient = (verified WP1 adjoint likelihood) + (**analytic** Gaussian prior score −s, 학습 아님·정확 주입). 스크립트 `poc/wp2_explicit.py`, 그림 `poc/wp2_explicit.png`. 환경 `circle`, A10 GPU, **x64 필수**(MAP 최적화·Hessian 정확도).

**설정**: 16³ 단일 ground-truth, s_true~N(0,I), σ=0.2·std(F(s_true)) (SNR~5), P=8 저-k 직교기저(§6.3과 동일).

**결과 (확정)**
- **(1) gradient check PASS** (max rel err 1.2e-07): analytic prior score가 adjoint likelihood와 정확히 결합됨을 유한차분으로 검증.
- **(2) MAP 복원**: Adam 500스텝, data misfit ‖F(s_map)−d_obs‖/σ/√N = **1.05** (χ²/dof≈1, 적정 적합). 초기장 cross-correlation **r(k): 저-k=1.00 → 고-k≈0** 의 깨끗한 단조 감쇠 — 제안서의 scale-dependent 복원 충실도 실증.
- **(3) Laplace posterior (Gauss-Newton Hessian H=JᵀJ/σ²+I, SPD)**: 모드별 std `[0.01 0.01 0.02 0.91 0.92 0.04 0.03 0.85]` — 잘 관측되는 모드는 prior(1.0) 대비 강제약, 약하게 관측되는 모드는 ~prior로 자동 복귀(데이터 주도 폭). 표준화 잔차 z=(truth−MAP)/std 가 **전부 |z|≤1.8, |z| 평균 0.66** — **calibrated O(1)**.
- **핵심 대비**: §6.3 amortized는 과신(SBC FLAG)인데, explicit 축은 동일 forward에서 **잘 보정된 z-score**를 산출 → 제안서 WP2 하이브리드(amortized 제안 + bounded explicit refinement)의 교정 효과 실증.

**기술 교훈 (R3·구현 관련, 중요)**: Laplace 폭 계산에 forward-over-reverse HVP(`jvp(grad)`)와 vjp 선형사상 transpose를 모두 시도했으나 **pmwd `nbody`/`lpt`의 custom_vjp가 (a) 이중미분 시 int16 입자상태에서 깨지고 (b) forward-mode jvp 미지원·(c) transpose rule 부재**로 모두 실패. → pmwd forward는 **reverse-mode(vjp/jacrev)만** 안전. 해결: `jax.jacrev`로 J를 명시적으로 물질화(16³에서 4096² 행렬, PoC엔 저렴) 후 폐형 선형대수. **함의**: 대규모에서 곡률(posterior 폭/HMC mass matrix)이 필요하면 HVP는 reverse-over-reverse 또는 stochastic Lanczos/매트릭스-프리 J만으로 설계해야 함 — WP2 explicit 솔버 설계 제약으로 기록.

**다음 단계 후보**: ① HMC/NUTS 한두 체인으로 full posterior 샘플 ↔ Laplace 폭 일치 확인(가우시안성 점검). ② amortized(NPE) 초기값 → explicit refinement 워밍스타트 결합(진짜 하이브리드 1회전). ③ reverse-over-reverse HVP 경로 확보(위 제약 해소).

### 6.5 WP2 — HMC full-posterior 검증 (§6.4 Laplace 주장 확인, 2026-06-01)

**목적**: §6.4의 "calibrated" 주장은 Laplace(가우시안) 근사 폭에만 의존 → 4096-dim full posterior를 HMC로 직접 샘플링해 폭이 실제와 일치하는지 검증. 스크립트 `poc/wp2_hmc.py`, 그림 `poc/wp2_hmc.png`, 샘플 `poc/wp2_hmc_samples.npy`. gradient는 §6.4와 동일(verified adjoint + analytic prior score), 동일 ground-truth(PRNGKey(0)).

**구현**: blackjax 부재 → HMC 직접 구현. 모드별 곡률이 ~10⁴배 차이(stiff)라 vanilla HMC는 불안정 → **Gauss-Newton Hessian H를 mass matrix로 preconditioning**(가우시안이면 whitened 좌표에서 등방→잘 섞임). step size는 Hoffman–Gelman heuristic로 자동 탐색(`find_eps`). init=MAP, warmup 80, 300 samples, eps≈0.087, L≈34, **accept 0.68**(목표 0.6–0.9).

**결과 (확정)**
- **Laplace 폭 검증 ✅**: 모드별 std HMC vs Laplace 최대 차이 **19%** (대부분 <10%) → AGREE. §6.4의 데이터 주도 scale-dependent 폭이 **근사가 아닌 실제 posterior로 확인**됨.
- **Calibration 재확인 ✅**: HMC 평균 기준 표준화 잔차 전부 |z|≤1.8, **|z| 평균 0.63** (calibrated O(1)). 1D marginal은 Laplace 폭 가우시안과 잘 맞음(모양도 ~가우시안).
- **새 발견 — joint-MAP ≠ marginal typical set**: 가장 stiff한 모드에서 posterior 평균이 MAP과 **~5σ(절대 0.07, std 0.014)** 어긋남. 그림 중앙 패널에서 MAP선(주황)이 HMC 분포 bulk 밖. 고차원에서 joint MAP은 주변(marginal) 분포의 전형집합과 체계적으로 어긋나는 알려진 현상 → **점추정(MAP)보다 sampling/posterior-mean이 우월**, 제안서 WP2의 explicit *sampling* refinement(단순 MAP+Laplace 아님) 논거를 직접 뒷받침.

**함의**: WP2 하이브리드의 explicit 축은 (i) 폭이 calibrated이고(§6.4·§6.5 일치), (ii) full sampling이 MAP 편향을 교정. amortized 과신(§6.3) + MAP 편향 모두를 sampling 기반 refinement가 해소 → 제안서 설계 일관성 실증. **유의**: 단일 짧은 체인이므로 stiff-모드 자기상관 잔존 가능; 본격 단계에선 다중 체인·R̂·ESS로 수렴 정량화 필요.

### 6.6 WP2 — 하이브리드 1회전 (amortized → explicit warm-start), 정직한 결과 (2026-06-01)

**목적**: §6.3 amortized NPE 사후평균을 §6.4 explicit refinement 초기값으로 워밍스타트해, "빠른 amortized 제안 → 정밀 explicit 보정"의 한 회전을 한 파이프라인에서 실증. 스크립트 `poc/wp2_hybrid.py`, 그림 `poc/wp2_hybrid.png`. 동일 forward·동일 노이즈(σ=0.2·std)·동일 ground-truth(PRNGKey(0)). NPE는 **손실 압축 P-dim summary x=E·d_obs**만, explicit은 **full d_obs**를 봄. N_TRAIN=6000, MAF, 121 epoch 수렴.

**결과 (정직하게 — 미리 가정한 "교정" 서사는 성립하지 않음)**
- **Warm-start 가속 거의 없음**: NPE init misfit 5.09 vs cold 5.11, misfit<1.5 도달 52 vs 55 step. **이유**: NPE는 4096 DOF 중 저-k P=8개만 예측 → 총 misfit을 지배하는 고-k DOF는 cold와 똑같이 0에서 출발. 그림 좌측 두 수렴곡선이 거의 겹침.
- **Explicit MAP 점추정의 stiff-모드 편향**: mode 0 z_exp=(truth−MAP)/std = **−6.76** (NPE z=−2.6보다 나쁨). §6.5의 joint-MAP≠marginal typical set 편향을 점추정으로 MAP을 쓴 결과. **§6.5 HMC posterior 평균을 쓰면 mode 0 z≈−1.8, |z| 평균 0.63 (calibrated)** → 점추정은 반드시 sampling 평균이어야 함.
- **std 차이(NPE 0.09 vs explicit 0.013)는 주로 정보량 차이**(lossy P-dim summary vs full data)이지 단순 miscalibration 아님 → "explicit이 NPE 과신을 교정"이라는 단순 서사로 환원 불가.

**제안서 설계에 주는 (오히려 날카로워진) 함의**
1. **amortized 축은 저차원 summary 회귀가 아니라 full-field 생성모형이어야 함** — P개 진폭만 amortize하면 reconstruction warm-start 이득이 없음. 제안서 WP2의 diffusion/score 기반 *field-level* 생성 제안 선택이 정당화됨(이 PoC가 그 필요성을 실증).
2. **explicit 축은 optimizer(MAP)가 아니라 sampler여야 함** — 고차원 MAP은 stiff 모드에서 편향(§6.5·§6.6 일관). refinement 산출물은 posterior 평균/샘플.
3. amortized↔explicit를 잇는 인터페이스는 동일 표현(full field)·동일 관측모형이어야 손실 없는 워밍스타트가 가능.

**교훈(작업 방식)**: §6.3과 동일하게, 미리 정한 긍정 서사를 위해 지표를 손보지 않고 정직한 결과를 기록. 이 "부정적" 결과가 제안서의 두 핵심 설계결정(생성형 amortized + sampling explicit)을 직접 뒷받침하므로 더 가치 있음.

**다음 단계 후보**: ① full-field amortized 제안(저해상도 생성모형/score) → explicit refinement 워밍스타트 재시도(이번 한계 1 해소). ② explicit refinement 산출물을 HMC 평균/샘플로 정의해 하이브리드 z-score 재평가(한계 2 해소). ③ 다중 체인·R̂·ESS로 §6.5 수렴 정량화.

### 6.7 WP2 — full-field amortized 제안(3D CNN) → warm-start 재시도, 정직한 결과 (2026-06-01)

**목적**: §6.6 한계 1(저-k P=8개만 amortize → warm-start 이득 없음) 해소 시도. pmwd forward는 결정론적·미분가능 → 고-k 초기모드도 데이터로 제약됨 → **full-field** 예측기 g(d)→s를 쓰면 진짜 warm-start 이득 기대. 스크립트 `poc/wp2_fullfield.py`, 그림 `poc/wp2_fullfield.png`. NN 프레임워크 부재(flax/optax/torch-GPU 없음) → **JAX 원시함수로 3D CNN + Adam 직접 구현**(주기경계 dilated conv 1·2·4·1로 비국소 receptive field 확보, C=24, float32 학습 후 s_pred만 f64 캐스팅, 2000쌍, 4000 step, 학습 239s).

**결과 (정직하게 — 또 한 번 "가속" 가정 불성립)**
- **CNN은 대규모 모드만 학습**: MSE 8.2→0.91 plateau(분산의 ~9%만 설명; "0 예측" 기준 1.0 대비 미미). r(k) 저-k=0.97 → k≈7에서 0. 저-k NPE(§6.3)와 사실상 동일 영역.
- **Warm-start: 초기 misfit↓ but 수렴속도 정체**: 초기 misfit 5.11(cold)→2.98(warm)로 개선되나, misfit<1.5 도달 step은 **55 vs 52 (1.1x)**. 비싼 작업은 amortized가 못 준 **고-k 복원**이라 Adam step 수가 거의 안 줄어듦.
- **explicit refinement는 실제 추가 가치**: 중간-k에서 amortized 단독(r(k=6)=0.27)보다 refine 후(0.57)가 우월 → hybrid > amortized alone.

**제안서 함의 (scale-dependent 분업으로 수렴)**
1. **amortized=대규모, explicit=소규모의 분업이 자연스러움**: amortized 모형은 학습 가능한 대규모를 담당, 고-k는 amortize가 어렵지만 미분가능 adjoint로 per-instance 저렴하게 복원. 제안서의 scale-dependent 하이브리드 구조를 실증적으로 지지.
2. **amortization의 가치는 optimizer 가속이 아님** — §6.6·§6.7 두 번 "가속" 가정이 깨짐. 진짜 가치는 (i) 빠른 대규모 posterior, (ii) 다중 관측에 걸친 분할상환(이 PoC는 단일 관측이라 미측정), (iii) calibrated 제안 분포.

**유의(과대주장 금지)**: CNN이 소형·과소학습(2000쌍, MSE plateau)이라 대용량 score/diffusion + 더 많은 데이터는 고-k를 더 학습할 여지 있음. 또 "가속 미미"는 Adam 한정 — 곡률 인지 optimizer(Gauss-Newton/LBFGS)는 좋은 init을 더 활용할 수 있음. 본격 WP2에서 정량화할 열린 질문.

**다음 단계 후보**: ① 다중 관측 N개에서 amortized 분할상환 이득 측정(단일 관측 아님). ② 곡률 인지 refinement(GN/LBFGS)로 warm-start 이득 재평가. ③ explicit 산출물을 HMC 평균으로(§6.6 한계 2). ④ 대용량 생성형(score) amortized로 고-k 학습 한계 탐색.

### 6.8 WP2 — 곡률 인지 옵티마이저에서 warm-start 이득 재평가 (§6.7 후보 ②, 2026-06-02)

**목적**: §6.6·§6.7 모두 full-field warm-start의 "수렴 가속 미미"를 보고했으나, 두 번 다 "이는 **Adam(1차) 한정**이며 곡률 인지 옵티마이저(L-BFGS/Gauss-Newton)는 좋은 init을 더 활용할 수 있다"는 caveat을 명시했음. 이 열린 질문을 직접 검증. 동일 ground-truth(PRNGKey(0))·동일 forward(verified adjoint)·동일 analytic prior score(−s)·동일 full-field CNN warm-start(§6.7과 동일 코드, `wp2_warm_spred.npy` 캐시). 스크립트 `poc/wp2_warmstart_opt.py`, 그림 `poc/wp2_warmstart_opt.png`. 비용 지표는 **forward-model 평가 횟수**(forward 1회, adjoint≈1회, jacrev≈NCELL adjoints)로 misfit<1.5 도달 비용을 cold(s=0) vs warm(s_pred) 비교.

**결과 (확정 — caveat 검증됨, 정직하게 긍정)**

| 옵티마이저 | cold (iter / fev) | warm (iter / fev) | speedup (fev) |
|---|---|---|---|
| Adam (1차 기준) | 55 / 55 | 51 / 51 | **1.08×** (사실상 없음) |
| L-BFGS (준-뉴턴) | 40 / 94 | 13 / 28 | **3.36×** |
| Gauss-Newton/LM (명시적 GN Hessian) | 6 / 24594 | 2 / 8196 | **3.0×** |

- **핵심 발견 — "가속 없음"은 Adam 한정이었음**: 1차 Adam은 warm/cold 거의 동일(1.08×, §6.6·§6.7 재현)이나, **곡률 인지 옵티마이저는 full-field warm-start로 3배 이상 비용 절감**. L-BFGS는 cold 40 iter(94 fev) → warm 13 iter(28 fev)로 **3.4× forward-eval 절감**. 즉, amortized warm-start의 가치는 옵티마이저가 곡률을 쓸 때 비로소 발현됨 → 제안서의 "amortized 제안 + explicit refinement" 하이브리드가 (적절한 옵티마이저와 결합 시) 실제 비용 이득을 줌을 실증.
- **floor는 동일**(cold ~0.97, warm ~0.94): warm-start는 **더 빨리** 같은 해에 도달할 뿐 더 나은 해로 가지 않음(동일 posterior). 기대대로.
- **GN의 fev 비용 주의**: GN은 iteration 수는 최소(warm 2회)지만, full Jacobian을 jacrev로 물질화(≈NCELL adjoints/iter)하므로 fev가 큼(8196). **대규모에서는 full-J 대신 matrix-free CG(HVP) 또는 L-BFGS를 써야 함** → 실전 곡률 인지 선택은 **gradient만 쓰는 L-BFGS**(fev 28, 최저 비용). §6.4의 "곡률 필요 시 reverse-over-reverse/Lanczos/matrix-free" 제약과 일관.

**제안서 함의**: §6.6·§6.7의 "warm-start 가속 미미"는 결함이 아니라 **옵티마이저 선택 문제**였음. WP2 explicit 솔버를 **L-BFGS 등 곡률 인지** 방식으로 설계하면 amortized warm-start가 3×+ 비용 절감 → 하이브리드의 정량적 정당화. (단, explicit 산출물은 §6.5·§6.6대로 점추정 MAP이 아니라 sampling 평균이어야 함은 별개 — 비용은 L-BFGS로, 불확실성은 HMC로.)

**유의**: 16³ 단일 관측·소형 CNN(MSE plateau) 한정. 더 나은 warm-start(대용량 score) + 더 큰 박스에서 곡률 이득이 더 커질 수 있음(L-BFGS history length, GN matrix-free 효율은 본격 WP2에서 정량화).

### 6.9 WP2 — 다중 관측 amortization 분할상환 이득 (§6.7 후보 ①, 2026-06-02)

**목적**: §6.7이 "단일 관측이라 미측정"으로 남긴, amortization의 핵심 가치(학습 1회 → 다수 관측 재사용)를 정량화. full-field CNN을 **1회** 학습(비용 = N_TRAIN=2000 forward 시뮬)한 뒤, **신규·독립 관측 20개**(PRNGKey(2), prior 동일)에 대해 관측당 (i) amortized 단독 g(d), (ii) explicit cold(L-BFGS, s=0), (iii) hybrid warm(L-BFGS, g(d) 초기값)을 비교. explicit 옵티마이저는 §6.8에서 검증된 L-BFGS. 비용 = forward-model 평가 횟수(misfit<1.5 도달). 스크립트 `poc/wp2_amortization_gain.py`, 그림 `poc/wp2_amortization_gain.png`.

**결과 (확정 — 정직하게 긍정)**
- **관측당 warm-start 이득 재확인**: 평균 forward-eval cold **87.1** vs warm **37.5** (관측당 **49.6 절감, 2.32×**). §6.8의 per-instance 곡률 인지 이득이 다수 관측 평균에서도 유지(단, 분산 있음 — 일부 쉬운 관측은 cold도 빨라 warm이 더 들기도; 평균은 명확히 warm 우위).
- **분할상환 손익분기 M≈40**: 누적 비용 cold = 87.1·M vs hybrid = 2000(1회 학습) + 37.5·M. **관측 40개를 넘으면** train-once + warm-refine이 매 관측 cold-refine보다 총 forward-model 비용이 낮아짐. survey-scale(수천 부분영역/관측)에선 amortization이 명확히 우위.
- **amortized 단독은 불충분, hybrid가 full explicit 품질에 도달**: 평균 r(k)에서 hybrid(warm+L-BFGS)가 amortized 단독보다 전 스케일 우월(k=4: 0.92 vs 0.68, k=6: 0.54 vs 0.20). amortized 단독은 대규모만(저-k~0.95, 고-k≈0), hybrid는 잘 제약된 대역을 full로 복원하고 고-k는 prior로 회귀(§6.4 three-regime와 일관). → amortized는 싸지만 품질 미달, explicit refinement가 품질을 채움.

**제안서 함의 (하이브리드 정량 정당화 완성)**: §6.6→§6.9의 흐름이 제안서 설계를 단계적으로 실증 — (a) 저차원 amortize는 무익(§6.6) → **field-level 생성 제안** 필요, (b) 1차 옵티마이저론 warm-start 무익(§6.6·§6.7) → **곡률 인지(L-BFGS)** 솔버 필요(§6.8, 관측당 2.3–3.4×), (c) 다수 관측에서 학습비용 분할상환으로 **M≳40에서 총비용 우위**(§6.9) + amortized 단독은 품질 미달이라 **explicit refinement 필수**. 즉 "field-level amortized 제안 + 곡률 인지 explicit refinement(+ §6.5 sampling 불확실성)" 하이브리드가 비용·품질 양면에서 정당화됨.

**유의**: 16³·소형 CNN·SNR~5 한정. 손익분기 M은 학습 데이터량/CNN 용량/warm-start 품질에 의존(더 좋은 amortizer면 관측당 절감↑·M↓, 더 비싼 학습이면 M↑). 본격 WP2에서 박스 크기·관측 수 스케일로 정량화.

### 6.10 WP2 — 완전 하이브리드 (amortized warm-start → HMC posterior 평균), §6.6 한계 2 해소 (2026-06-02)

**목적**: §6.6 한계 2("explicit 산출물은 MAP 점추정이 아니라 sampling 평균/샘플이어야 함")를 한 파이프라인에서 직접 검증. amortized full-field warm-start(§6.7/§6.8 캐시 `wp2_warm_spred.npy`)에서 출발해 (a) L-BFGS로 MAP 점추정, (b) MAP에서 GN-Hessian으로 전처리한 preconditioned HMC를 돌려 posterior 평균을 얻고, 동일 P=8 저-k 기저에서 표준화 잔차 z=(truth−estimate)/std를 두 산출물 정의로 비교. 추가로 amortized warm-start가 HMC burn-in을 단축하는지(좋은 seed가 typical set에 더 빨리 도달?) 점검. 동일 ground-truth(PRNGKey(0))·verified adjoint·analytic prior score(−s)·GN-Hessian mass matrix. 스크립트 `poc/wp2_hybrid_hmc.py`, 그림 `poc/wp2_hybrid_hmc.png`. HMC 250 samples/80 warmup, ε=0.087, L=34, accept 0.66, 674s.

**결과 (정직하게 — 미리 가정한 "MAP 편향 → 평균이 교정" 서사는 이번 셋업에선 약하게만 성립)**
- **핵심 긍정 — amortized warm-start가 explicit sampler 혼합에 *필수***: MAP에서 튜닝한 step size(ε=0.087, L=34)로 **cold seed(s=0) 체인은 완전히 정지**(U가 40 step 내내 53495로 고정 = 모든 proposal 기각). 같은 step size로 **warm seed는 U 21322 → 4059로 하강하며 혼합**(전체 accept 0.66). 즉 좋은 초기값 없이는 (typical set 근처에 맞춘) HMC가 cold start에서 출발조차 못 함 → amortized 제안의 가치가 "옵티마이저 가속"(§6.8)을 넘어 "sampler 초기화/burn-in"으로도 실증됨. (그림 panel 3.)
- **정직한 caveat — 이 셋업에선 MAP도 이미 calibrated**: MAP 산출물 |z| 평균 0.73/최대 1.48(mode 7), HMC 평균 산출물 |z| 평균 0.59/최대 1.73. **둘 다 |z|~O(1)로 calibrated**이며, §6.6의 극적 MAP 편향(mode 0 z=−6.76)은 **재현되지 않음**. 이유: §6.6의 큰 편향은 상당 부분 *최적화 품질* 아티팩트(cold Adam이 나쁜 국소해에 정착)였고, **warm-start + L-BFGS로 얻은 MAP은 16³·P=8 저-k 기저에서 이미 잘 calibrated**(misfit 0.94). joint-MAP≠marginal typical set 편향은 더 높은 차원/해상도에서 본격화되는 효과이지, 이 소규모 PoC에서 점추정을 무효화할 만큼 크지 않음.
- **HMC가 주는 확정적 가치는 점추정 자체가 아니라 *교정된 모드별 불확실성***: stiff 모드(mode 0, lap_std≈0.013)에서 MAP·HMC평균 모두 truth에서 ~1–1.7σ 떨어진 같은 영역에 위치(그림 panel 2 히스토그램 안). HMC는 그 분포 폭(불확실성)을 직접 제공 → §6.5 Laplace 폭 주장과 일관되게 calibrated posterior를 산출.

**제안서 설계에 주는 함의 (정직하게 — 과대주장 금지)**
1. **explicit refinement는 sampler여야 한다는 주장은 "MAP이 항상 크게 편향"이 아니라 두 갈래로 정당화**: (i) *불확실성* — 점추정만으론 calibrated 오차막대를 못 줌(§6.5·§6.10 HMC 필요), (ii) *초기화/혼합* — typical set에 맞춘 HMC는 좋은 warm-start 없이는 cold start에서 정지(§6.10 panel 3) → amortized 제안이 sampler를 실효화. MAP 점추정 자체의 편향은 **차원/해상도에 의존**하며 본격 WP2(고해상도)에서 재평가 대상.
2. §6.6의 "MAP z=−6.76"은 **최적화 품질 의존적**이었음을 명시 — 좋은 warm-start + 곡률 인지 솔버는 점추정 품질도 끌어올림(§6.8과 일관). 따라서 제안서의 sampling 근거는 "MAP이 못 쓸 정도"가 아니라 "calibrated 불확실성 + 고차원 typical-set 보장"으로 정확히 기술해야 함.

**유의**: 16³·P=8 저-k·SNR~5·단일 ground-truth 한정. joint-MAP 편향의 본격 검증은 고해상도/고차원에서 marginal 통계를 다중 ground-truth로 봐야 함(본격 WP2). burn-in 정지 현상은 step size를 typical set에 맞춘 결과이며, dual-averaging로 ε를 적응시키면 cold도 (느리게) 진입 가능 — 그래도 warm-start의 burn-in 단축 이득은 유지될 전망.

## 7. 즉시 다음 액션 (우선순위)
1. `main.tex` 컴파일 확인 + 참고문헌 BibTeX 전환 여부 결정.
2. 예산·인력·GPU node-hour 절대수치화 (타깃 펀딩 양식 확정).
3. ~~WP1 `pmwd` 프로토타입 환경 구축 → adjoint gradient check PoC.~~ ✅ **완료 (2026-06-01, §6.1)**
4. 국가 HPC GPU 할당 신청 준비 (compute justification 근거 첨부 — §6.2 스케일링 수치 활용 가능).
5. ~~그리드 스케일업 + 다중 GPU 스케일링 PoC.~~ ✅ **완료 (2026-06-01, §6.2)**
6. ~~`sbi` 기반 WP2/WP4 amortized+calibration PoC.~~ ✅ **완료 (2026-06-01, §6.3)**
7. ~~WP2 하이브리드 최소 버전 — analytic prior score 주입 / explicit refinement로 amortized 과신 보정.~~ ✅ **완료 (2026-06-01, §6.4)**
8. ~~HMC full-posterior로 §6.4 Laplace 폭/calibration 검증.~~ ✅ **완료 (2026-06-01, §6.5)**
9. ~~진짜 하이브리드 1회전 — amortized NPE 사후평균을 explicit refinement 초기값으로 워밍스타트.~~ ✅ **완료 (2026-06-01, §6.6)** — 정직한 결과: 저-k-only amortize는 warm-start 이득 없음 + MAP 편향 → 제안서의 full-field 생성형 amortized + sampling explicit 설계를 오히려 뒷받침.
10. ~~full-field amortized(3D CNN)으로 §6.6 한계 1 재시도.~~ ✅ **완료 (2026-06-01, §6.7)** — 정직한 결과: 소형 CNN은 대규모만 학습, warm-start 가속 미미(1.1x) → amortized=대규모·explicit=소규모 분업 구조 지지.
11. 곡률 인지(GN/LBFGS) refinement로 warm-start 재평가 + 다중 관측 amortization 분할상환 이득. ✅ **완료 (2026-06-02, §6.8·§6.9)** — L-BFGS에서 full-field warm-start 관측당 2.3–3.4× 절감(Adam은 1.08×), 다수 관측에서 손익분기 M≈40 → "가속 없음"은 Adam 한정 + amortization은 다관측에서 비용 우위, amortized 단독은 품질 미달이라 explicit refinement 필수.
12. ~~explicit refinement 산출물을 HMC 평균/샘플로 정의(§6.6 한계 2 해소).~~ ✅ **완료 (2026-06-02, §6.10)** — 정직한 결과: amortized warm-start가 HMC 혼합에 필수(cold seed 정지, warm seed U 21322→4059)이나, 이 16³·P=8 셋업에선 warm-start+L-BFGS MAP도 이미 calibrated(|z|~O(1))이라 §6.6의 극적 MAP 편향은 최적화 품질 아티팩트였음 → sampling 근거는 "MAP이 못 쓸 정도"가 아니라 calibrated 불확실성 + 초기화/혼합 + 고차원 typical-set 보장으로 정확히 기술.
13. (신규) 분산 adjoint PM 타당성 조사 — 대형 단일 박스(≥512³) reconstruction용 (R3 조기 de-risk).
