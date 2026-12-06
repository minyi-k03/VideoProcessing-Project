"""Bicubic 하한, 베이스라인, 제안 구성의 데모 비교와 확대 표시."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps

from sr_pipeline.common.bicubic import bicubic_resize
from sr_pipeline.config.schema import load_experiment_config, load_fair_comparison
from sr_pipeline.evaluation.evaluator import (
    ROI_SIZE_HR,
    ROI_ZOOM,
    _display_u8,
    _roi_origin,
)
from sr_pipeline.models.espcn import ESPCN

_CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs"
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def resolve_device(device: str) -> torch.device:
    """GPU가 없으면 자동 선택에서 CPU를 사용한다."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(
            "CUDA를 사용할 수 없습니다. --device cpu 또는 auto로 실행하세요."
        )
    return selected


def _load_model(
    checkpoint: Path, config_id: str, config_dir: Path, device: torch.device, scale: int
) -> ESPCN:
    trainable, switches = load_experiment_config(
        config_dir / "experiments.yaml", config_id
    )
    if not trainable:
        raise ValueError(f"학습 체크포인트가 없는 구성입니다: {config_id}")
    model = ESPCN(scale=scale, use_y_channel=switches.B, use_global_residual=switches.C)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def _render_comparison(
    image_path: Path,
    output_path: Path,
    baseline: ESPCN,
    proposed: ESPCN,
    proposed_config_id: str,
    device: torch.device,
) -> Path:
    with Image.open(image_path) as source:
        rgb = np.array(ImageOps.exif_transpose(source).convert("RGB"), dtype=np.uint8)
    lr = (
        torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device, torch.float32)
        / 255
    )
    with torch.inference_mode():
        bicubic = bicubic_resize(lr, float(baseline.scale))
        outputs = bicubic, baseline(lr), proposed(lr)
        size = min(ROI_SIZE_HR, *bicubic.shape[-2:])
        # 모든 구성에서 같은 위치를 비교하도록 Bicubic 하한의 Y 에지로 관심 영역을 고른다.
        top, left = _roi_origin(bicubic, size)
        panels = [_display_u8(output) for output in outputs]

    figure = Figure(figsize=(14.4, 9), dpi=100, facecolor="#111827")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3, gridspec_kw={"height_ratios": [3, 2]})
    figure.subplots_adjust(
        left=0.025, right=0.975, top=0.85, bottom=0.04, wspace=0.08, hspace=0.18
    )
    figure.suptitle(
        f"x{baseline.scale} Super-Resolution  |  {image_path.stem}",
        color="white",
        fontsize=22,
        y=0.96,
    )
    labels = ("Bicubic", "Baseline", f"Proposed ({proposed_config_id})")
    for column, (label, panel) in enumerate(zip(labels, panels)):
        overview, detail = axes[:, column]
        overview.imshow(panel, interpolation="nearest")
        overview.set_title(label, color="white", fontsize=16, pad=8)
        overview.add_patch(
            Rectangle(
                (left - 0.5, top - 0.5),
                size,
                size,
                fill=False,
                edgecolor="#facc15",
                linewidth=2,
            )
        )
        crop = panel[top : top + size, left : left + size]
        zoom = crop.repeat(ROI_ZOOM, axis=0).repeat(ROI_ZOOM, axis=1)
        detail.imshow(zoom, interpolation="nearest")
        detail.set_title(
            f"Same region · {ROI_ZOOM}x zoom", color="#facc15", fontsize=12
        )
        overview.axis("off")
        detail.axis("off")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, facecolor=figure.get_facecolor())
    return output_path


def build_three_way_comparison(
    lr_image_path: Path,
    baseline_ckpt: Path,
    proposed_ckpt: Path,
    proposed_config_id: str,
    device: str = "auto",
    *,
    output_path: Path | None = None,
    config_dir: Path = _CONFIG_DIR,
) -> Path:
    """LR 영상 한 장의 비교 PNG를 생성한다."""
    selected = resolve_device(device)
    scale = load_fair_comparison(config_dir / "fair_comparison.yaml")["fixed_rules"][
        "scale"
    ]
    baseline = _load_model(baseline_ckpt, "baseline", config_dir, selected, scale)
    proposed = _load_model(
        proposed_ckpt, proposed_config_id, config_dir, selected, scale
    )
    if output_path is None:
        output_path = lr_image_path.with_name(f"{lr_image_path.stem}_comparison.png")
    return _render_comparison(
        lr_image_path, output_path, baseline, proposed, proposed_config_id, selected
    )


def launch_demo(
    baseline_ckpt: Path,
    proposed_ckpt: Path,
    proposed_config_id: str,
    sample_dir: Path,
    output_dir: Path,
    *,
    device: str = "auto",
    config_dir: Path = _CONFIG_DIR,
    uploads: tuple[Path, ...] = (),
) -> list[Path]:
    """대표 LR 영상과 추가 업로드를 한 번 로드한 모델 쌍으로 비교한다."""
    samples = [sample_dir] if sample_dir.is_file() else sorted(sample_dir.iterdir())
    images = [
        path
        for path in samples
        if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
    ]
    for upload in uploads:
        if not upload.is_file() or upload.suffix.lower() not in _IMAGE_SUFFIXES:
            raise ValueError(
                f"지원하는 업로드 영상(PNG/JPEG/WebP)이 아닙니다: {upload}"
            )
        images.append(upload)
    if not images:
        raise ValueError(f"지원하는 입력 영상이 없습니다: {sample_dir}")

    selected = resolve_device(device)
    scale = load_fair_comparison(config_dir / "fair_comparison.yaml")["fixed_rules"][
        "scale"
    ]
    baseline = _load_model(baseline_ckpt, "baseline", config_dir, selected, scale)
    proposed = _load_model(
        proposed_ckpt, proposed_config_id, config_dir, selected, scale
    )
    return [
        _render_comparison(
            path,
            output_dir / f"{index:02d}_{path.stem}_comparison.png",
            baseline,
            proposed,
            proposed_config_id,
            selected,
        )
        for index, path in enumerate(images, start=1)
    ]


def write_backup_video(
    comparisons: list[Path], output_path: Path, ffmpeg: str = "ffmpeg"
) -> None:
    """생성한 비교 화면을 입력 순서대로 5초씩 보여 주는 MP4를 만든다."""
    executable = shutil.which(ffmpeg)
    if executable is None:
        raise ValueError(
            "MP4를 만들려면 FFmpeg를 설치하거나 --ffmpeg 경로를 지정하세요."
        )
    with TemporaryDirectory(prefix="sr-demo-video-", dir=output_path.parent) as temp:
        directory = Path(temp)
        for index, comparison in enumerate(comparisons):
            shutil.copyfile(comparison, directory / f"{index:04d}.png")
        video = directory / "backup.mp4"
        subprocess.run(
            [
                executable,
                "-hide_banner",
                "-loglevel",
                "error",
                "-framerate",
                "1/5",
                "-i",
                str(directory / "%04d.png"),
                "-vf",
                "fps=24",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(video),
            ],
            check=True,
        )
        video.replace(output_path)
