"""에폭 파일럿 실행 기록에서 에폭 수를 역산하는 CLI (SPEC.md US17, Task T4.1).

    python scripts/estimate_epochs.py --runs-dir results/pilot/epoch_pilot/runs \
        --fair-config results/pilot/epoch_pilot/fair_for_epoch_pilot.yaml \
        --out results/pilot/epoch_pilot/epoch_estimate.json

`--fair-config`는 에폭 파일럿에 쓴 점검용 공정 비교 조건 사본이다. 거기서 에폭당 시간에 영향을 주는
`patch_size_hr`·`patches_per_epoch`·`batch_size`를 읽어 결과에 남긴다. 결과는 T4.2에서 `epochs`를
정하는 근거이고, 공정 비교 조건 자체를 바꾸지는 않는다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from sr_pipeline.engine.epoch_pilot import DEFAULT_TARGET_MINUTES, TIMING_SETTINGS, estimate_epochs, load_train_logs


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate the epoch count from epoch-pilot train logs.")
    parser.add_argument("--runs-dir", type=Path, required=True, help="Folder with <run_id>/train_log.json.")
    parser.add_argument("--fair-config", type=Path, required=True, help="Fair-comparison copy used for the pilot.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    parser.add_argument("--target-minutes", type=float, default=DEFAULT_TARGET_MINUTES)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    fair = yaml.safe_load(Path(args.fair_config).read_text(encoding="utf-8"))
    pilot = fair["pilot_determined"]
    timing_settings = {key: pilot.get(key) for key in TIMING_SETTINGS}
    result = estimate_epochs(load_train_logs(args.runs_dir), timing_settings, args.target_minutes)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{'config_id':<10}{'초/에폭':>10}{'예상 학습 분':>14}")
    for config_id, row in result["configs"].items():
        print(f"{config_id:<10}{row['seconds_per_epoch']:>10.2f}{row['expected_train_minutes']:>14.1f}")
    print(f"가장 무거운 구성: {result['heaviest_config_id']}")
    print(f"역산 에폭 수: {result['recommended_epochs']} (목표 {result['target_minutes']:g}분, {result['timing_settings']})")
    return result


if __name__ == "__main__":
    main()
