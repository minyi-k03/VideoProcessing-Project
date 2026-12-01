"""파일럿 베이스라인 진단에서 대표 영상 목록을 규칙대로 뽑는 CLI (SPEC.md US50, Task T4.2).

    python scripts/select_representative_images.py \
        --per-image results/pilot/per_image_diagnosis.csv \
        --datasets Set5 Set14 BSD100 Urban100 \
        --out results/pilot/representative_images.json

결과 JSON의 `representative_images`가 `configs/fair_comparison.yaml`의 같은 이름 항목에 들어간다.
같은 입력이면 출력이 바이트까지 같다. 이 스크립트는 공정 비교 조건 파일을 고치지 않는다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sr_pipeline.diagnosis.representatives import RULE, load_per_image_psnr, select_representative_images


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select representative images by the fixed median/worst rule.")
    parser.add_argument("--per-image", type=Path, required=True, help="Pilot baseline per-image diagnosis CSV.")
    parser.add_argument("--datasets", nargs="+", required=True, help="Test set names (fixed_rules.datasets).")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    selected = select_representative_images(load_per_image_psnr(args.per_image), list(args.datasets))
    result = {
        "rule": RULE,
        "source": args.per_image.name,  # 입력 경로는 기록하지 않는다(Public 저장소)
        "representative_images": selected,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for dataset, row in selected.items():
        print(f"{dataset:<10} median={row['median']:<10} worst={row['worst']}")
    return result


if __name__ == "__main__":
    main()
