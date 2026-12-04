"""저장된 베이스라인 체크포인트에서 진단용 SR 결과 PNG를 만드는 CLI 진입점 (Task T6.3 항목 ②).

테스트셋 LR 영상(`<data-dir>/testsets/<데이터셋>/LR/<image_id>.png`)을 `--checkpoint-path`의 베이스라인 가중치로
x4 변환해 `--sr-dir/<데이터셋>/<image_id>.png`에 저장한다. 저장 전에는 `quantize_and_shave(border=0)`로
[0, 1] 자르기와 8비트 양자화만 하고, 가장자리 잘라내기는 진단 쪽(`shave_border`)이 한다.
데이터셋 이름은 공정 비교 조건 파일의 `fixed_rules.datasets`에서만 읽는다.

체크포인트는 모든 스위치가 꺼진 구성(베이스라인)의 `weights.pt`여야 한다. 모델이 `ESPCN()`이라 B 계열(B·AB·BC)의
가중치는 크기가 달라 거부되지만, A·B′·C는 파라미터 구조가 베이스라인과 같아 막지 못한다. 어느 실행의
체크포인트인지는 호출자가 책임지고 출력 폴더 이름·기록에 남기며, Colab 노트북이 실행 기록과 영상별로 대조한다.

SR 생성 코드 커밋은 SR 폴더의 `sr_generation_settings.json`에 남는다.
이어서 `scripts/run_pilot_diagnosis.py --sr-dir <sr-dir> --hr-dir <data-dir>/testsets --output-dir <결과 폴더> --require-sr-provenance`로
진단 4종을 돌린다. 입력·저장 경로는 출력하지 않는다(Public 저장소).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from sr_pipeline.diagnosis.provenance import resolve_code_commit
from sr_pipeline.engine.pilot import generate_sr_results, resolve_testset_names
from sr_pipeline.models.espcn import SCALE

REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate x4 SR results from a baseline checkpoint and testset LR images for diagnosis."
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="Prepared data root (contains testsets/).")
    parser.add_argument(
        "--checkpoint-path", type=Path, required=True, help="Baseline weights.pt (state_dict of ESPCN())."
    )
    parser.add_argument(
        "--sr-dir",
        type=Path,
        required=True,
        help="Where to write SR results (<dataset>/<image_id>.png); must not exist yet.",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Inference device."
    )
    parser.add_argument(
        "--fair-comparison-config",
        type=Path,
        default=REPO_ROOT / "configs" / "fair_comparison.yaml",
        help="Fair comparison conditions file (source of testset names and scale).",
    )
    parser.add_argument("--allow-dirty", action="store_true", help="Record a -dirty suffix on the generation commit.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    with args.fair_comparison_config.open(encoding="utf-8") as file:
        fair_comparison = yaml.safe_load(file)
    dataset_names = resolve_testset_names(fair_comparison)
    scale = fair_comparison["fixed_rules"].get("scale")
    if type(scale) is not int or scale != SCALE:
        raise ValueError(f"fixed_rules.scale은 이 경로의 배율 {SCALE}과 같아야 합니다: {scale!r}")
    if not args.checkpoint_path.is_file():
        raise FileNotFoundError("--checkpoint-path에 체크포인트 파일이 없습니다.")
    try:
        commit = resolve_code_commit(REPO_ROOT, allow_dirty=args.allow_dirty)
    except RuntimeError as error:
        raise SystemExit(f"SR 생성을 시작하지 않았습니다: {error}") from error
    counts = generate_sr_results(
        args.checkpoint_path,
        args.data_dir / "testsets",
        args.sr_dir,
        dataset_names,
        device=args.device,
        generation_commit=commit,
    )
    print(f"sr_image_counts: {counts}")
    print(
        "next: scripts/run_pilot_diagnosis.py "
        "(--sr-dir: SR 결과 폴더, --hr-dir: <data-dir>/testsets, --output-dir: 결과 폴더, --require-sr-provenance)"
    )


if __name__ == "__main__":
    main()
