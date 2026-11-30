"""λ 파일럿 실행 기록에서 에지 손실 λ를 규칙대로 고르는 CLI (ADR-0004, Task T4.2).

    python scripts/select_lambda.py --root results/pilot/lambda_pilot --seeds 0 1 \
        --lambdas 0.01 0.03 0.1 0.3 1.0 --out results/pilot/lambda_pilot/lambda_pilot.json

`--root` 아래에 `baseline/`과 후보마다 하나의 폴더가 있어야 한다(구조는 `engine/lambda_pilot.py` 참고).
실행마다 남긴 설정 해시(`<폴더>/run_settings/<구성>-s<시드>.json`)가 그 폴더 `fair.yaml`의 해시와 다르면 고르지 않고 멈춘다.
결과는 `configs/fair_comparison.yaml`의 `edge_loss_lambda`를 정하는 근거이고, 이 스크립트가 그 파일을 고치지는 않는다.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sr_pipeline.engine.lambda_pilot import load_lambda_pilot, select_lambda


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select the edge-loss lambda from lambda-pilot run records.")
    parser.add_argument("--root", type=Path, required=True, help="Folder with baseline/ and one folder per lambda candidate.")
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="Seeds that every folder must contain.")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path.")
    parser.add_argument(
        "--lambdas", type=float, nargs="+", default=None,
        help="Expected lambda candidates. If given, candidate folders must match exactly (no leftover folders).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict:
    args = parse_args(argv)
    lambdas = list(args.lambdas) if args.lambdas is not None else None
    baseline, candidates, datasets = load_lambda_pilot(args.root, list(args.seeds), lambdas)
    result = select_lambda(baseline, candidates, datasets=datasets, seeds=list(args.seeds))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{'λ':<8}{'ΔPSNR(Y)':>10}{'시드 편차':>10}{'Δ에지PSNR':>11}  적격")
    for edge_lambda, row in result["candidates"].items():
        print(f"{edge_lambda:<8}{row['delta_psnr_y']:>10.4f}{row['seed_spread']:>10.4f}{row['delta_edge_psnr']:>11.4f}  {row['eligible']}")
    print(result["reason"])
    print(f"선택한 λ: {result['selected_lambda']}")
    return result


if __name__ == "__main__":
    main()
