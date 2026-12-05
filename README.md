# VideoProcessing-Project — x4 초해상화 개선 실험 파이프라인

> 상명대학교 영상처리 기말 프로젝트 (2인 팀).  
> 강의 개념에 근거해 ESPCN 베이스라인(RGB 입력, L1 손실)의 약점을 진단하고, 개선의 기여를 동일 공정 비교 조건·Ablation·시드 3회 반복으로 입증합니다.

## 문서 안내

- [요구사항 명세서 (`docs/SPEC.md`)](docs/SPEC.md)
- [도메인 용어집 (`docs/GLOSSARY.md`)](docs/GLOSSARY.md)
- [구현 계획·작업 분해도 (`docs/03-plan.md`)](docs/03-plan.md)
- 아키텍처 결정 기록 (`docs/adr/`)
  - [ADR-0001: 공정 비교 조건과 에폭 기반 학습 길이](docs/adr/0001-fair-comparison-conditions.md)
  - [ADR-0002: 베이스라인 ESPCN (RGB 입력, L1 손실)](docs/adr/0002-baseline-espcn-rgb-l1.md)
  - [ADR-0003: 평가 프로토콜 (BT.601 Y 기준 및 자기 베이스라인 대비 Δ)](docs/adr/0003-evaluation-protocol.md)
  - [ADR-0004: 개선 범위 (핵심 A·B, 탐색 C, 통제 B′)](docs/adr/0004-improvement-scope-core-and-exploratory.md)
  - [ADR-0005: 실행 환경(VS Code Colab T4) 및 결과 저장 규칙](docs/adr/0005-execution-environment-and-result-storage.md)
  - [ADR-0006: 보고서·발표의 모든 수치는 실행 기록에서 스크립트로 생성](docs/adr/0006-report-numbers-from-logs-only.md)
  - [ADR-0007: Skills 원본은 `.agents/skills/` 하나, `.claude/skills/`는 동기화 사본](docs/adr/0007-skills-single-source-with-claude-copy.md)

## 저장소 구조

```text
.
├── configs/                  # 공정 비교 조건(단일 진실 소스) 및 실험 구성 스위치 정의
├── data/                     # 런타임 로컬 데이터 경로 안내 (실제 데이터는 Git 미추적)
├── docs/                     # 요구사항 명세서, 용어집, ADR
│   └── adr/
├── notebooks/                # Colab T4 / Kaggle 얇은 실행 창구 노트북 (로직 미포함)
├── results/
│   ├── aggregated/           # main 병합 기록 기반 자동 집계 표·그림
│   ├── pilot/                # 1주차 진단 및 파일럿 실행 결과 (본 결과 표 제외)
│   └── runs/                 # 본 실행 기록 (summary, per_image, 대표 이미지)
├── scripts/                  # CLI 실행 진입점
├── src/sr_pipeline/          # 공용 규칙·데이터·모델·손실·평가·진단·집계·데모 모듈
└── tests/                    # 로컬 CPU 단위·경계 테스트
```

## 작업 흐름

1. 로컬에서 각자 이름 브랜치를 생성·체크아웃해 개발 및 로컬 CPU 테스트(`pytest`)를 실행합니다.
2. `notebooks/`의 얇은 실행 노트북으로 Colab T4 런타임에서 브랜치를 가져와 학습·평가를 실행합니다.
3. 실행 기록(`results/runs/`)은 실행자 브랜치에 커밋하고 PR 리뷰를 거쳐 `main`에 병합합니다.
4. 보고서·발표의 모든 수치와 그림은 `main`에 병합된 실행 기록을 `scripts/aggregate_results.py`로 자동 생성한 산출물만 사용합니다.

## 동결 스냅샷 (12/5)

보고서·발표·데모는 동결 태그 `freeze-2026-12-05`가 가리키는 `results/aggregated/`만 씁니다(ADR-0006: 동결 후 표를 다시 생성하지 않음). 수치나 그림을 가져오기 전에 작업 트리가 동결 스냅샷과 같은지 확인합니다.

```bash
git fetch origin --tags main:main   # 로컬 main·태그를 origin과 맞춤(태그 검사와 재생성 대조가 로컬 main 기준)
python scripts/verify_snapshot.py --freeze-tag freeze-2026-12-05            # 추적성 + 태그 일치
python scripts/verify_snapshot.py --freeze-tag freeze-2026-12-05 --regenerate  # + 실행 기록으로 표 재생성 대조(약 1분)
```

- 추적성: 모든 표의 수치 행에 실행 ID가 있고, 그 ID가 `manifest.json`과 `results/runs/`의 실행 기록에 있으며, 실행 기록의 구성·시드·패치 풀이 행과 맞습니다. Δ가 있는 행에는 대상·기준 실행 ID가 모두 있어야 합니다. 사례 그림 항목의 `mean_delta`·`seed_delta`도 `case_studies.csv`·`per_image_seed_deltas.csv`와 맞춰 봅니다.
- 태그 일치: 태그가 주석 태그이고 `main`에 병합된 커밋을 가리키며, `results/aggregated/`·`results/runs/`·`configs/`가 태그의 트리와 같습니다.
- 재생성 대조: 임시 폴더에 표만 다시 만들어 비교합니다. `.md` 표는 바이트 단위, CSV는 부동소수점 허용 오차로 비교하고, 그림은 비교하지 않습니다(글꼴 렌더링 차이, 사례 그림은 데이터·체크포인트 필요). 태그를 만들 때 한 번 통과시키면, 이후에는 태그 일치만으로 같은 스냅샷임을 확인할 수 있습니다.
- 데모는 `manifest.json`의 `run_ids`에 있는 실행의 체크포인트만 씁니다.

## Agent Skills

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

## 로컬 환경 확인

```bash
pip install -r requirements.txt
pytest
```
