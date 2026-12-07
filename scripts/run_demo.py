"""공식 동결 스냅샷의 체크포인트를 사용하는 발표용 데모 CLI."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from sr_pipeline.demo.app import launch_demo, resolve_device, write_backup_video
from sr_pipeline.reporting.snapshot import check_freeze_tag

REPO_ROOT = Path(__file__).resolve().parents[1]
FREEZE_TAG = "freeze-2026-12-05"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch 3-way live demo (Bicubic / Baseline / Proposed)."
    )
    parser.add_argument(
        "--baseline-ckpt", type=Path, required=True, help="<baseline run_id>/weights.pt"
    )
    parser.add_argument(
        "--proposed-ckpt", type=Path, required=True, help="<proposed run_id>/weights.pt"
    )
    parser.add_argument(
        "--proposed-config-id", required=True, help="Proposed config ID."
    )
    parser.add_argument(
        "--sample-dir", type=Path, required=True, help="An LR image file or directory."
    )
    parser.add_argument(
        "--upload",
        type=Path,
        action="append",
        default=[],
        help="Additional LR photo. Repeatable.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("results/demo"))
    parser.add_argument(
        "--backup-video",
        action="store_true",
        help="Write a backup MP4 of the comparisons.",
    )
    parser.add_argument(
        "--ffmpeg", default="ffmpeg", help="FFmpeg executable for --backup-video."
    )
    return parser.parse_args(argv)


def _check_checkpoint(
    checkpoint: Path, config_id: str, manifest_runs: set[str], runs_dir: Path
) -> tuple[str, tuple[str, str]]:
    run_id = checkpoint.parent.name
    if checkpoint.name != "weights.pt" or run_id not in manifest_runs:
        raise ValueError(
            f"동결 manifest에 등록된 <run_id>/weights.pt가 아닙니다: {checkpoint}"
        )
    if not checkpoint.is_file():
        raise FileNotFoundError(f"체크포인트가 없습니다: {checkpoint}")
    with (runs_dir / run_id / "summary.csv").open(
        encoding="utf-8", newline=""
    ) as source:
        rows = list(csv.DictReader(source))
    if not rows or any(
        (row["run_id"], row["config_id"], row["status"])
        != (run_id, config_id, "complete")
        for row in rows
    ):
        raise ValueError(f"{run_id}는 완료된 {config_id} 실행이 아닙니다.")
    identities = {(row["patch_pool_id"], row["seed"]) for row in rows}
    if len(identities) != 1:
        raise ValueError(
            f"{run_id}의 패치 풀 또는 시드가 실행 기록에서 일치하지 않습니다."
        )
    return run_id, identities.pop()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    aggregated = REPO_ROOT / "results" / "aggregated"
    runs = REPO_ROOT / "results" / "runs"
    configs = REPO_ROOT / "configs"
    try:
        output_dir = args.output_dir.resolve()
        protected = (aggregated, runs, configs)
        if any(
            output_dir.is_relative_to(path.resolve())
            for path in (*protected, REPO_ROOT / ".git")
        ):
            raise ValueError(
                "데모 산출물은 동결 스냅샷 및 Git 내부 경로 밖에 저장하세요."
            )
        if args.proposed_config_id in {"bicubic", "baseline"}:
            raise ValueError(
                "제안 구성은 Bicubic 하한과 베이스라인 이외의 학습 구성을 지정하세요."
            )
        problems = check_freeze_tag(FREEZE_TAG, protected, REPO_ROOT)
        if problems:
            raise ValueError("\n".join(problems))
        manifest = json.loads(
            (aggregated / "manifest.json").read_text(encoding="utf-8")
        )
        run_ids = set(manifest["run_ids"])
        baseline_id, baseline_identity = _check_checkpoint(
            args.baseline_ckpt, "baseline", run_ids, runs
        )
        proposed_id, proposed_identity = _check_checkpoint(
            args.proposed_ckpt, args.proposed_config_id, run_ids, runs
        )
        if baseline_identity != proposed_identity:
            raise ValueError("베이스라인과 제안 구성은 패치 풀과 시드가 같아야 합니다.")

        selected = resolve_device(args.device)
        device = str(selected)
        record_path = output_dir / "demo_record.json"
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".sr-demo-", dir=output_dir.parent) as temp:
            staging_dir = Path(temp)
            comparisons = launch_demo(
                args.baseline_ckpt,
                args.proposed_ckpt,
                args.proposed_config_id,
                args.sample_dir,
                staging_dir,
                device=device,
                config_dir=configs,
                uploads=tuple(args.upload),
            )
            record = {
                "freeze_tag": FREEZE_TAG,
                "baseline_run_id": baseline_id,
                "proposed_run_id": proposed_id,
                "proposed_config_id": args.proposed_config_id,
                "device": device,
                "comparisons": [path.name for path in comparisons],
            }
            if selected.type == "cuda":
                record["cuda_device_name"] = torch.cuda.get_device_name(selected)
            artifacts = list(comparisons)
            if args.backup_video:
                video = staging_dir / "demo_backup.mp4"
                write_backup_video(comparisons, video, args.ffmpeg)
                record["backup_video"] = video.name
                artifacts.append(video)
            staged_record = staging_dir / record_path.name
            staged_record.write_text(
                json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            # 렌더링·인코딩·기록이 모두 성공한 뒤 기록을 마지막에 반영한다.
            output_dir.mkdir(exist_ok=True)
            for artifact in (*artifacts, staged_record):
                artifact.replace(output_dir / artifact.name)
    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"FAIL {error}")
        return 1
    print(f"PASS device={device} | comparisons={len(comparisons)} | {record_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
