# ×4 초해상화 개선 실험 — ESPCN 약점 진단과 개선 효과 입증

> 상명대학교 영상처리 기말 프로젝트 · 1조 (고용민, 차가원)<br>
> 베이스라인 ESPCN(RGB 입력, L1 손실)의 약점을 진단하고 **같은 조건·시드 3회·Ablation**으로 개선 효과를 입증합니다.

**내 역할 (고용민)** 공통 실험 파이프라인(색 변환·bicubic 규칙, 데이터 준비·샘플러, 실행, 평가, 집계)과 공정 비교 조건 관리, +A 에지 손실 실험·분석, 동결 스냅샷 검증을 맡았습니다.

📄 [최종 보고서 (PDF)](<report/out/영상처리 1조_고용민_차가원_영상처리_최종보고서.pdf>) ·
🎞️ [발표 자료 (PDF)](<presentation/영상처리_발표자료.pdf>) ·
📋 [요구사항 명세서](docs/SPEC.md)

---

## 1. 한눈에 보기

<p align="center">
  <img src="results/aggregated/figures/comparison_Set5_bird_median.png" alt="Set5 bird 구성별 ×4 복원 결과 비교" width="100%">
</p>

<p align="center"><sub>Set5 <i>bird</i> (×4). 위: 전체, 아래: 확대 영역(ROI). 각 제목의 dB는 해당 영상의 PSNR(Y). 이 예시에서 B′ 결과는 거의 흑백으로 보입니다.</sub></p>

| | 내용 |
| --- | --- |
| **제안 구성** | **+B (Y 채널 처리)**: 밝기(Y)만 모델로 복원하고 색차(Cb·Cr)는 bicubic으로 확대 |
| **효과** | 베이스라인 대비 PSNR(Y) **+0.059 ~ +0.154 dB** (BSD100 ~ Set5). 네 데이터셋 모두 시드 흔들림보다 큼 |
| **효과의 출처** | Ablation 결과, 이득은 **목표·지표를 Y로 맞춘 데서** 왔고 Y 입력·용량 감소는 오히려 소폭 낮춤 |
| **채택하지 않은 개선** | +A 에지 손실 (Y 모델 위에서 네 데이터셋 모두 소폭 하락), +C 전역 잔차 (PSNR(Y) 평균은 가장 높지만 30분 조건은 충족했으나 12/2까지 핵심 Ablation 완료 근거를 확인하지 못해 탐색 결과로 보고) |
| **신뢰성** | 19개 실행(학습 구성 6개 × 시드 0·1·2 = 18개 + Bicubic 하한 1개) 전부 동일한 공정 비교 조건, 모든 수치는 실행 기록에서 스크립트로 생성 |

> 시드가 3개라서 통계적 유의성은 주장하지 않습니다. 같은 시드끼리 짝지은 Δ가 시드 간 Δ 표준편차보다 큰지로 판단합니다. (Bicubic 하한은 학습이 없어 시드 0 한 번만 실행했으므로 예외입니다.)

---

## 2. 무엇을 했나

**진단 → 개선(스위치) → 공정 비교**의 순서입니다. 모든 개선은 켜고 끌 수 있는 스위치이며 스위치가 모두 꺼진 구성이 곧 베이스라인입니다.

| 구성 | 켜는 스위치 | 강의 개념 근거 | 역할 |
| --- | --- | --- | --- |
| 베이스라인 | 없음 | 합성곱 3층 + PixelShuffle (ESPCN) | 모든 Δ의 기준 |
| **+A** 에지 손실 | Sobel 에지 L1을 손실에 추가 (λ=0.03) | 에지 검출(Sobel)·공간 필터 | 핵심 개선 |
| **+B** Y 채널 처리 | YCbCr 변환, Y만 복원 (용량 약 33% 감소) | 색 공간 변환 | 핵심 개선 → **제안 구성** |
| **+C** 전역 잔차 | bicubic 확대 + 모델 예측 잔차 | 보간·주파수 대역 분리 | 탐색 개선 |
| **B′** Y 손실 통제 | RGB 입출력 그대로, 손실만 Y에서 계산 | — | B의 이득을 분해하기 위한 통제 (개선 아님) |

**공정 비교 조건** (모든 구성 동일, 단일 진실 소스 [`configs/fair_comparison.yaml`](configs/fair_comparison.yaml)):
×4 bicubic 열화(MATLAB imresize 방식) · DIV2K 패치 풀 10,000개(96×96) · 250 에폭 · batch 16 · Adam, lr 0.001 · 시드 0/1/2 · 마지막 에폭 체크포인트로 평가 · 평가는 BT.601 Y 채널, 가장자리 4화소 제외 · 평가셋 Set5, Set14, BSD100, Urban100

---

## 3. 실험 결과

> **읽는 법.** Δ는 같은 시드끼리 짝지은 <b>베이스라인 대비 차이(dB)</b>이고 양수가 개선입니다. 수치는 시드 3개 평균입니다. 단 **Bicubic 하한**은 시드 0 한 번의 값이고 그 Δ는 이 값에서 베이스라인 3개 시드 평균을 뺀 것이라 시드끼리 짝지은 Δ가 아닙니다(시드 흔들림 표시 †도 없음).
> **†** = Δ의 크기(절댓값)가 시드별 Δ의 표준편차 이내라서 시드 흔들림과 구별되지 않음 (표시 없음 = 시드 흔들림보다 큼, 부호는 †와 무관).

### 3.1 PSNR(Y) — 구성 × 데이터셋

| 구성 | Set5 | Set14 | BSD100 | Urban100 |
| --- | ---: | ---: | ---: | ---: |
| Bicubic 하한 | 28.43 (−1.454) | 26.09 (−1.000) | 25.96 (−0.652) | 23.14 (−0.872) |
| 베이스라인 | 29.89 | 27.09 | 26.62 | 24.01 |
| +A 에지 손실 | 29.97 (+0.084†) | 27.16 (+0.063†) | 26.65 (+0.037) | 24.05 (+0.039) |
| **+B Y 채널 처리 (제안)** | 30.04 (+0.154) | 27.21 (+0.121) | 26.67 (+0.059) | 24.09 (+0.074) |
| +A+B | 29.97 (+0.084) | 27.18 (+0.088) | 26.65 (+0.034) | 24.07 (+0.054) |
| +C 전역 잔차 (탐색) | 30.17 (+0.286) | 27.27 (+0.174) | 26.73 (+0.118) | 24.14 (+0.127) |
| B′ Y 손실 통제 | 30.12 (+0.230) | 27.26 (+0.163) | 26.72 (+0.100) | 24.14 (+0.121) |

<sub>출처: `results/aggregated/tables/results.csv`</sub>

학습한 모든 구성이 네 데이터셋 모두에서 베이스라인보다 높습니다. +C는 네 데이터셋 모두 PSNR(Y) 평균 Δ가 시드별 Δ 표준편차보다 크고 평균도 가장 높습니다. 하지만 ADR-0004의 승격 조건 중 30분 조건은 충족했으나 12/2까지 핵심 Ablation 완료 근거를 확인하지 못해, 승격하지 않고 탐색 결과로 보고합니다.

### 3.2 Ablation — 효과를 요인별로 나누기

| 비교 | Set5 | Set14 | BSD100 | Urban100 |
| --- | ---: | ---: | ---: | ---: |
| **B 전체 효과** (+B − 베이스라인) | +0.154 | +0.121 | +0.059 | +0.074 |
| ↳ B 정렬 효과: 손실을 Y로 맞춤 (B′ − 베이스라인) | +0.230 | +0.163 | +0.100 | +0.121 |
| ↳ B 입력·용량 효과: Y만 입력, 용량 감소 (+B − B′) | −0.075 | −0.042 | −0.041 | −0.047 |
| A 효과, RGB 모델 위 (+A − 베이스라인) | +0.084† | +0.063† | +0.037 | +0.039 |
| A 효과, Y 모델 위 (+A+B − +B) | −0.070 | −0.033 | −0.025 | −0.020 |
| 핵심 조합 (+A+B − 베이스라인) | +0.084 | +0.088 | +0.034 | +0.054 |
| 탐색 개선 (+C − 베이스라인) | +0.286 | +0.174 | +0.118 | +0.127 |

<sub>출처: `results/aggregated/tables/ablation.csv` · PSNR(Y)의 Δ(dB)</sub>

- **B 전체 효과 = 정렬 효과 + 입력·용량 효과.** 정렬(손실을 Y로 맞춤)이 이득을 만들고 Y만 입력하고 용량을 줄인 변화는 PSNR(Y)를 조금 낮춥니다. 정렬 효과가 B 전체보다 큽니다.
- **A는 RGB 모델 위에서는 소폭 오르지만(Set5·Set14는 시드마다 부호가 갈림), Y 모델 위(+A+B vs +B)에서는 네 데이터셋 모두 3개 시드의 부호가 일치하게 내려가** 채택하지 않았습니다. 하락 폭(0.020~0.070 dB)은 작지만 시드별 Δ 표준편차의 약 1.5~2.8배라서 시드 흔들림만으로 보기는 어렵습니다. 시드가 3개뿐이어서 유의성은 주장하지 않습니다.
- 입력·용량 효과의 음수도 3개 시드의 부호가 일치하고 크기가 시드별 Δ 표준편차보다 크지만 폭(0.041~0.075 dB)이 작아 <b>"이득을 더하지 않았다"</b> 정도로 읽어야 합니다. "크게 해롭다"는 해석은 지나칩니다.
- 이 분해는 **PSNR(Y)에서만 유효**합니다. B′는 색차를 감독하지 않아 PSNR(RGB)가 크게 떨어집니다(아래 3.4).

### 3.3 학습 곡선과 영상별 Δ 분포

<table>
<tr>
<td width="50%" align="center"><b>학습 손실 곡선</b> (시드 평균, 250 에폭)<br><img src="results/aggregated/figures/learning_curves.png" alt="학습 손실 곡선"></td>
<td width="50%" align="center"><b>영상별 PSNR(Y) Δ 분포</b> (Urban100, 베이스라인 대비)<br><img src="results/aggregated/figures/per_image_delta_distribution_Urban100.png" alt="Urban100 영상별 Δ 분포"></td>
</tr>
</table>

- 손실 곡선은 모두 수렴했습니다. 손실 정의가 구성마다 달라(A: 에지 항 추가, B·B′: Y 채널 손실) **곡선의 높낮이를 구성 간 성능 비교에 쓰지 않습니다.**
- 영상별 Δ 분포(점 하나가 영상 하나)에서 대부분의 영상이 0 위에 놓입니다. 평균 개선은 **여러 영상의 작은 이득**에서 옵니다. 소수 영상의 큰 이득에 기댄 결과가 아닙니다. BSD100 분포는 [여기](results/aggregated/figures/per_image_delta_distribution_BSD100.png).

### 3.4 다른 지표로 보기 (Urban100)

| 구성 | PSNR(Y) ↑ | SSIM(Y) ↑ | PSNR(RGB) ↑ | 에지 PSNR ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bicubic 하한 | 23.14 | 0.6582 | 21.71 | 18.44 | 0.4752 |
| 베이스라인 | 24.01 | 0.7023 | 22.54 | 19.33 | 0.3678 |
| +A 에지 손실 | 24.05 | 0.7032 | 22.57 | 19.35 | 0.3686 |
| **+B Y 채널 처리 (제안)** | 24.09 | 0.7045 | 22.60 | 19.38 | 0.3696 |
| +A+B | 24.07 | 0.7038 | 22.58 | 19.37 | 0.3706 |
| +C 전역 잔차 (탐색) | 24.14 | 0.7072 | 22.68 | 19.41 | 0.3685 |
| B′ Y 손실 통제 | 24.14 | 0.7076 | 19.01 | 19.42 | 0.4764 |

<sub>출처: `results/aggregated/tables/results.csv` · 다른 데이터셋의 지표는 [`results.md`](results/aggregated/tables/results.md)</sub>

- **PSNR이 올라도 지각 품질(LPIPS)은 그대로이거나 나빠질 수 있습니다.** 특히 B′는 PSNR(Y)는 오르지만 PSNR(RGB)와 LPIPS가 크게 나빠집니다(색차 미감독). 그래서 제안 구성은 B′가 아니라 +B입니다.

### 3.5 정성 비교 — 성공·실패 사례와 대표 영상

<table>
<tr>
<td width="50%" align="center"><b>+B 성공 사례</b> · Urban100 img_081<br><img src="results/aggregated/figures/case_study_comparison_B_Urban100_img_081_success.png" alt="+B 성공 사례"></td>
<td width="50%" align="center"><b>오차 지도</b> (|Y_SR − Y_HR|, 어두울수록 오차 작음)<br><img src="results/aggregated/figures/case_study_error_maps_B_Urban100_img_081_success.png" alt="+B 오차 지도"></td>
</tr>
<tr>
<td width="50%" align="center"><b>+B 실패 사례</b> · Urban100 img_073<br><img src="results/aggregated/figures/case_study_comparison_B_Urban100_img_073_failure.png" alt="+B 실패 사례"></td>
<td width="50%" align="center"><b>+A 실패 사례</b> · BSD100 167062<br><img src="results/aggregated/figures/case_study_comparison_A_BSD100_167062_failure.png" alt="+A 실패 사례"></td>
</tr>
</table>

성공·실패 사례는 영상별 Δ 상·하위에서 **자동 선정**한 것입니다(고른 것이 아님). 전체 목록은 [`case_studies.md`](results/aggregated/tables/case_studies.md)와 [`figures/`](results/aggregated/figures/)에 있습니다.

**구성별 대표 영상.** 중앙값·최하위 영상을 데이터셋마다 하나씩 고정해 모든 구성을 나란히 비교한 그림입니다 (예: [Urban100 img_031](results/aggregated/figures/comparison_Urban100_img_031_median.png), [Set5 butterfly](results/aggregated/figures/comparison_Set5_butterfly_worst.png), [Set14 comic](results/aggregated/figures/comparison_Set14_comic_worst.png)).

### 3.6 비용 — 파라미터·학습·추론

| 구성 | 파라미터 수 | 학습 시간(분) | 전체 추론 시간(ms) |
| --- | ---: | ---: | ---: |
| 베이스라인 | 37,200 | 14.1 | 1.75 |
| +A 에지 손실 | 37,200 | 19.5 | 1.75 |
| **+B Y 채널 처리 (제안)** | 24,752 | 16.6 | 2.32 |
| +A+B | 24,752 | 21.3 | 2.33 |
| +C 전역 잔차 (탐색) | 37,200 | 14.7 | 2.19 |
| B′ Y 손실 통제 | 37,200 | 14.9 | 1.74 |

<sub>출처: `results/aggregated/tables/training_times.csv` · 학습·추론은 Colab T4, 추론은 LR 320×180 → SR 1280×720, batch 1, FP32, 시드 3개 평균</sub>

+B는 파라미터가 줄었지만 색 변환과 Cb·Cr bicubic 확대가 더해져 **전체 추론 시간은 오히려 늘었습니다.**

---

## 4. 결론과 한계

**결론.** 제안 구성은 <b>+B(Y 채널 처리)</b>입니다. 네 데이터셋 모두에서 시드 흔들림보다 큰 PSNR(Y) 이득을 보였고 B′ 통제 실험으로 그 이득이 **학습 목표와 평가 지표를 같은 Y 채널로 맞춘 데서 왔음**을 분해해 보였습니다.

**한계 (해석 시 주의).**
- B에는 색 공간 변경, 용량 감소(약 33%), 목표·지표 정렬이 **함께 들어 있습니다.** B′로 나눴지만 PSNR(Y) 기준에서만 유효합니다.
- A와 C는 둘 다 고주파 복원을 유도해 효과가 겹칠 수 있으나, 조합(+A+C 등)은 실행하지 못했습니다.
- 시드 3개, 에폭 250(3시간 제한 안에서 정함)이라 통계적 유의성은 주장하지 않습니다.
- PSNR이 오른 구성이 LPIPS까지 좋아진 것은 아닙니다.

---

## 5. 결과 확인·재현

보고서·발표·데모는 동결 태그 `freeze-2026-12-05`가 가리키는 `results/aggregated/`만 씁니다(ADR-0006). 모든 표의 수치 행은 실행 ID를 통해 `results/runs/`의 실행 기록까지 추적됩니다.

```bash
pip install -r requirements.txt
pytest                                            # 로컬 CPU 단위·경계 테스트
git checkout main && git pull --ff-only origin main && git fetch origin --tags   # 로컬 main·태그를 origin과 맞춤
python scripts/verify_snapshot.py --freeze-tag freeze-2026-12-05                # 추적성 + 태그 일치
python scripts/verify_snapshot.py --freeze-tag freeze-2026-12-05 --regenerate   # + 실행 기록으로 표 재생성 대조(약 1분)
```

**데모 (Bicubic · 베이스라인 · 제안 구성 3분할 비교).** 체크포인트(`weights.pt`)는 용량 때문에 Drive에 있습니다.

```bash
python scripts/run_demo.py --baseline-ckpt <베이스라인 실행ID>/weights.pt \
    --proposed-ckpt <+B 실행ID>/weights.pt --proposed-config-id B \
    --sample-dir <LR 영상 폴더> --device cpu
```

<details>
<summary>검증이 확인하는 것</summary>

- 추적성: 모든 표의 수치 행에 실행 ID가 있고 그 ID가 `manifest.json`과 `results/runs/`의 실행 기록에 있으며 실행 기록의 구성·시드·패치 풀이 행과 맞습니다. Δ가 있는 행에는 대상·기준 실행 ID가 모두 있어야 합니다.
- 태그 일치: 태그가 주석 태그이고 `main`에 병합된 커밋을 가리키며 `results/aggregated/`·`results/runs/`·`configs/`가 태그의 트리와 같습니다.
- 재생성 대조: 임시 폴더에 표만 다시 만들어 `.md` 표는 바이트 단위, CSV는 부동소수점 허용 오차로 비교합니다(그림은 글꼴 렌더링 차이로 비교하지 않음).
- 데모는 `manifest.json`의 `run_ids`에 있는 실행의 체크포인트만 씁니다.

</details>

---

## 6. 문서와 저장소

- [요구사항 명세서 (`docs/SPEC.md`)](docs/SPEC.md) · [도메인 용어집 (`docs/GLOSSARY.md`)](docs/GLOSSARY.md) · [구현 계획·작업 분해도 (`docs/03-plan.md`)](docs/03-plan.md)
- 아키텍처 결정 기록 (`docs/adr/`)
  - [ADR-0001: 공정 비교 조건과 에폭 기반 학습 길이](docs/adr/0001-fair-comparison-conditions.md)
  - [ADR-0002: 베이스라인 ESPCN (RGB 입력, L1 손실)](docs/adr/0002-baseline-espcn-rgb-l1.md)
  - [ADR-0003: 평가 프로토콜 (BT.601 Y 기준 및 자기 베이스라인 대비 Δ)](docs/adr/0003-evaluation-protocol.md)
  - [ADR-0004: 개선 범위 (핵심 A·B, 탐색 C, 통제 B′)](docs/adr/0004-improvement-scope-core-and-exploratory.md)
  - [ADR-0005: 실행 환경(VS Code Colab T4) 및 결과 저장 규칙](docs/adr/0005-execution-environment-and-result-storage.md)
  - [ADR-0006: 보고서·발표의 모든 수치는 실행 기록에서 스크립트로 생성](docs/adr/0006-report-numbers-from-logs-only.md)
  - [ADR-0007: Skills 원본은 `.agents/skills/` 하나, `.claude/skills/`는 동기화 사본](docs/adr/0007-skills-single-source-with-claude-copy.md)

```text
.
├── configs/                  # 공정 비교 조건(단일 진실 소스) 및 실험 구성 스위치 정의
├── data/                     # 런타임 로컬 데이터 경로 안내 (실제 데이터는 Git 미추적)
├── docs/                     # 요구사항 명세서, 용어집, ADR
├── notebooks/                # Colab T4 / Kaggle 얇은 실행 창구 노트북 (로직 미포함)
├── presentation/             # 발표 자료와 스크립트
├── report/                   # 최종 보고서 생성 스크립트와 산출물
├── results/
│   ├── aggregated/           # 실행 기록 기반 자동 집계 표·그림 (이 문서의 수치·그림 출처)
│   ├── pilot/                # 진단 및 파일럿 실행 결과 (본 결과 표 제외)
│   └── runs/                 # 본 실행 기록 (summary, per_image, 대표 이미지)
├── scripts/                  # CLI 실행 진입점
├── src/sr_pipeline/          # 공용 규칙·데이터·모델·손실·평가·진단·집계·데모 모듈
└── tests/                    # 로컬 CPU 단위·경계 테스트
```

**작업 흐름:** 로컬에서 이름 브랜치로 개발·`pytest` → `notebooks/`의 얇은 노트북으로 Colab T4에서 학습·평가 → 실행 기록(`results/runs/`)을 PR 리뷰 후 `main`에 병합 → `scripts/aggregate_results.py`로 `results/aggregated/` 자동 생성.

<details>
<summary>Agent Skills (개발 보조 도구)</summary>

원본은 `.agents/skills/`, Claude Code용 사본은 `python scripts/sync_skills.py`로 만든 `.claude/skills/`입니다(사본 직접 수정 금지). 업데이트는 원본 저장소의 diff를 검토한 뒤에만 반영합니다.

| 스킬 | 원본 저장소 | 고정 커밋 | 라이선스 | 용도 |
| --- | --- | --- | --- | --- |
| `setup-matt-pocock-skills` | mattpocock/skills | `4ae2317` | MIT | 이슈 트래커·문서 위치 설정 (레포당 1회) |
| `to-tickets` | mattpocock/skills | `4ae2317` | MIT | SPEC → 작업 티켓 분해 |
| `implement` | mattpocock/skills | `4ae2317` | MIT | 티켓 기반 구현 |
| `tdd` | mattpocock/skills | `4ae2317` | MIT | 테스트 우선 구현 |
| `codebase-design` | mattpocock/skills | `4ae2317` | MIT | `tdd`가 참조하는 모듈·seam 용어 |
| `code-review` | mattpocock/skills | `4ae2317` | MIT | 표준·spec 두 축 리뷰 |
| `diagnosing-bugs` | mattpocock/skills | `4ae2317` | MIT | 버그 진단 루프 |
| `writing-for-agents` | mattpocock/skills | `4ae2317` | MIT | AGENTS.md·CLAUDE.md·스킬 작성 원칙 (참고용) |
| `verification-before-completion` | obra/superpowers | `22f0b46` | MIT | 완료 주장 전 검증 실행 |
| `finishing-a-development-branch` | obra/superpowers | `22f0b46` | MIT | 브랜치 마무리(병합·PR) |
| `pptx` | anthropics/skills | `2c5958e` | Apache-2.0 | 발표 자료 |

</details>
