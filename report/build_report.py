"""최종 보고서(docx) 생성기 (T10.1).

수치·표는 동결 태그 freeze-2026-12-05 의 results/aggregated/ CSV, configs/*.yaml,
본 실행 베이스라인 진단(results/pilot/main_baseline_s0/)에서만 읽는다(ADR-0006).
본문에 문장으로 쓰는 주장은 아래 assert 로 데이터와 맞는지 확인한 뒤에만 쓴다.
집계는 다시 만들지 않는다. 그래프 3(구성별 PSNR(Y) Δ)만 이 스크립트가 results.csv 에서 그린다.

사용 (저장소 루트에서): python report/build_report.py . report/out
목차·쪽 번호 갱신과 PDF 내보내기 (Windows + Word): powershell -ExecutionPolicy Bypass -File report/export_pdf.ps1 -DocxPath report/out/<파일>.docx
의존성: python-docx (보고서 전용, requirements.txt 에 넣지 않음) — pip install python-docx
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from docx import Document  # noqa: E402
from docx.enum.section import WD_SECTION  # noqa: E402
from docx.enum.table import WD_TABLE_ALIGNMENT  # noqa: E402
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK  # noqa: E402
from docx.oxml import OxmlElement  # noqa: E402
from docx.oxml.ns import qn  # noqa: E402
from docx.shared import Cm, Pt, RGBColor  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
AGG = REPO / "results/aggregated"
TAB = AGG / "tables"
FIG = AGG / "figures"
DIAG = REPO / "results/pilot/main_baseline_s0"
ASSETS = OUT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

TEAM = "영상처리 1조"
MEMBERS = ["고용민", "차가원"]
DOCX_NAME = f"{TEAM}_{'_'.join(MEMBERS)}_영상처리_최종보고서.docx"
FREEZE = "freeze-2026-12-05"

DATASETS = ["Set5", "Set14", "BSD100", "Urban100"]
CFG_ORDER = ["bicubic", "baseline", "A", "B", "AB", "C", "Bp"]
TRAINED = ["A", "B", "AB", "C", "Bp"]
CFG = {"bicubic": "Bicubic 하한", "baseline": "베이스라인", "A": "+A", "B": "+B", "AB": "+A+B", "C": "+C", "Bp": "B′ (통제)"}
CFG_SHORT = {"A": "+A", "B": "+B", "AB": "+A+B", "C": "+C", "Bp": "B′"}
CFG_LONG = {"A": "에지 손실", "B": "Y 채널 처리", "AB": "핵심 조합", "C": "전역 잔차", "Bp": "Y 손실 통제"}
METRICS = ["psnr_y", "ssim_y", "psnr_rgb", "edge_psnr", "lpips"]
MET = {"psnr_y": "PSNR(Y)", "ssim_y": "SSIM(Y)", "psnr_rgb": "PSNR(RGB)", "edge_psnr": "에지 PSNR", "lpips": "LPIPS"}
PROPOSED = "B"  # 팀 결정(2026-12-08): 제안 구성은 +B

# ---------------------------------------------------------------- 데이터
res = pd.read_csv(TAB / "results.csv")
abl = pd.read_csv(TAB / "ablation.csv")
tt = pd.read_csv(TAB / "training_times.csv")
prog = pd.read_csv(TAB / "progress.csv")
bdiag = pd.read_csv(TAB / "b_pre_rgb_diagnostics.csv")
cases = pd.read_csv(TAB / "case_studies.csv", dtype={"image_id": str})
sdel = pd.read_csv(TAB / "seed_deltas.csv")
manifest = json.loads((AGG / "manifest.json").read_text(encoding="utf-8"))
fair = yaml.safe_load((REPO / "configs/fair_comparison.yaml").read_text(encoding="utf-8"))
exps = yaml.safe_load((REPO / "configs/experiments.yaml").read_text(encoding="utf-8"))["configs"]
pdet, fixed, bench = fair["pilot_determined"], fair["fixed_rules"], fair["infer_benchmark"]
diag = pd.read_csv(DIAG / "summary_diagnosis.csv").set_index("dataset")
dvb = pd.read_csv(DIAG / "main_baseline_vs_bicubic.csv").set_index("dataset")
N_RUNS = int(prog["complete_count"].sum())
LAM = pdet["edge_loss_lambda"]
Q = pdet["edge_top_q"]


def r(dataset: str, cfg: str, metric: str) -> pd.Series:
    row = res[(res.dataset == dataset) & (res.config_id == cfg) & (res.metric == metric)]
    assert len(row) == 1, (dataset, cfg, metric)
    return row.iloc[0]


def a(dataset: str, contrast: str, metric: str) -> pd.Series:
    row = abl[(abl.dataset == dataset) & (abl.contrast == contrast) & (abl.metric == metric)]
    assert len(row) == 1, (dataset, contrast, metric)
    return row.iloc[0]


def robust(row: pd.Series) -> bool:
    """세 시드 부호 일치 + (LPIPS 제외) 평균 Δ > 시드별 Δ 표준편차."""
    if pd.isna(row.delta_sign_consistent) or not bool(row.delta_sign_consistent):
        return False
    if row.metric == "lpips":
        return True
    return bool(row.delta_exceeds_seed_delta_std)


def improves(metric: str, delta: float) -> bool:
    return delta < 0 if metric == "lpips" else delta > 0


def fd(v: float, metric: str = "psnr_y") -> str:
    return f"{v:+.3f}" if metric in ("psnr_y", "psnr_rgb", "edge_psnr") else f"{v:+.4f}"


def fm(v: float, metric: str = "psnr_y") -> str:
    return f"{v:.2f}" if metric in ("psnr_y", "psnr_rgb", "edge_psnr") else f"{v:.4f}"


def rng(values, fmt=".3f", signed=True) -> str:
    lo, hi = min(values), max(values)
    s = "+" if signed else ""
    return f"{lo:{s}{fmt}}~{hi:{s}{fmt}}"


def case(cfg: str, dataset: str, kind: str) -> pd.Series:
    row = cases[(cases.config_id == cfg) & (cases.dataset == dataset) & (cases.case_type == kind)]
    assert len(row) == 1, (cfg, dataset, kind)
    return row.iloc[0]


def seed_vals(dataset: str, cfg: str, metric: str) -> list[float]:
    g = sdel[(sdel.dataset == dataset) & (sdel.config_id == cfg) & (sdel.metric == metric)].sort_values("seed")
    assert list(g.seed) == list(fixed["seeds"]), (dataset, cfg, metric)
    return list(g.delta)


# ---------------------------------------------------------------- 주장 확인
# 실행 수와 완료 상태
assert N_RUNS == len(manifest["run_ids"]) == 19
assert set(prog[prog.promoted_only].status) == {"보류(미승격)"}
# 베이스라인은 네 테스트셋 모두 Bicubic 하한보다 높다
assert all(r(d, "bicubic", "psnr_y").delta < 0 for d in DATASETS)
# 학습한 모든 구성이 베이스라인보다 PSNR(Y) 평균이 높다
assert all(r(d, c, "psnr_y").delta > 0 for d in DATASETS for c in TRAINED)
# +C가 네 테스트셋 모두에서 PSNR(Y) 평균이 가장 높다 (통제 포함)
assert all(max(TRAINED, key=lambda c: r(d, c, "psnr_y")["mean"]) == "C" for d in DATASETS)
# 제안 구성 선정: +B가 +A+B보다 네 테스트셋 모두 PSNR(Y) 평균이 높다
assert all(r(d, "B", "psnr_y")["mean"] > r(d, "AB", "psnr_y")["mean"] for d in DATASETS)
# +B는 네 테스트셋 모두 PSNR(Y) Δ가 안정(부호 일치 + 표준편차 초과)
assert all(robust(r(d, "B", "psnr_y")) for d in DATASETS)
# 학습한 모든 구성(B′ 포함)은 PSNR(Y)·SSIM(Y)·에지 PSNR Δ가 모두 양수, B′를 뺀 구성은 PSNR(RGB) Δ도 양수
assert all(r(d, c, m).delta > 0 for d in DATASETS for c in TRAINED for m in ["psnr_y", "ssim_y", "edge_psnr"])
assert all(r(d, c, "psnr_rgb").delta > 0 for d in DATASETS for c in ["A", "B", "AB", "C"])
# LPIPS는 모든 학습 구성에서 나빠졌다(평균 Δ 양수)
assert all(r(d, c, "lpips").delta > 0 for d in DATASETS for c in TRAINED)
# A: RGB 맥락 평균 Δ 양수, Y 맥락(+A+B − +B) 네 테스트셋 모두 음수이며 부호 일치
assert all(a(d, "A_rgb_context", "psnr_y").delta > 0 for d in DATASETS)
assert all(a(d, "A_y_context", "psnr_y").delta < 0 and a(d, "A_y_context", "psnr_y").delta_sign_consistent for d in DATASETS)
A_RGB_SPLIT = [d for d in DATASETS if not a(d, "A_rgb_context", "psnr_y").delta_sign_consistent]
assert A_RGB_SPLIT == ["Set5", "Set14"], A_RGB_SPLIT
# B 분해: 정렬 효과 양수, 입력·용량 효과 음수 (PSNR(Y)), 합이 전체 효과
assert all(a(d, "B_alignment", "psnr_y").delta > 0 for d in DATASETS)
assert all(a(d, "B_input_capacity", "psnr_y").delta < 0 for d in DATASETS)
assert all(abs(a(d, "B_alignment", "psnr_y").delta + a(d, "B_input_capacity", "psnr_y").delta
               - a(d, "B_total", "psnr_y").delta) < 1e-6 for d in DATASETS)
# B′는 PSNR(RGB)가 크게 떨어진다
assert all(r(d, "Bp", "psnr_rgb").delta < -1.0 for d in DATASETS)
# C: 모든 시드에서 PSNR(Y)·PSNR(RGB)·에지 PSNR·SSIM(Y) Δ 양수, LPIPS는 시드 0만 개선
assert all(v > 0 for d in DATASETS for m in ["psnr_y", "psnr_rgb", "edge_psnr", "ssim_y"] for v in seed_vals(d, "C", m))
assert all(seed_vals(d, "C", "lpips")[0] < 0 and all(v > 0 for v in seed_vals(d, "C", "lpips")[1:]) for d in DATASETS)
# 파라미터·추론 시간
params = tt.groupby("config_id")["params"].unique()
assert all(len(params[c]) == 1 for c in params.index)
NP = {c: int(params[c][0]) for c in params.index}
assert NP["baseline"] == NP["A"] == NP["C"] == NP["Bp"] and NP["B"] == NP["AB"] < NP["baseline"]
P_CUT = round((1 - NP["B"] / NP["baseline"]) * 100)
inf = tt.groupby("config_id")["infer_ms_total"].agg(["min", "max"])
assert inf.loc["B", "min"] > inf.loc["baseline", "max"]
assert bool(tt["within_max_hours"].astype(str).isin(["True", "예"]).all()) and set(tt["status"]) == {"complete"}
slowest = tt.loc[tt.train_minutes.idxmax()]
# C 승격의 시간 조건(가장 느린 실행 30분 이하)은 충족했다 (ADR-0004)
assert slowest.train_minutes <= 30
# B 계열 RGB 복원 전후 차이는 작다
PRE_RGB_MAX = bdiag["diff_pre_minus_post"].abs().max()
assert PRE_RGB_MAX < 0.01
# 진단(본 실행 베이스라인 시드 0)
assert all(diag.loc[d, "edge_psnr_y"] < diag.loc[d, "flat_psnr_y"] for d in DATASETS)
assert all(dvb.loc[d, "model_edge_error_share"] > 0.5 for d in DATASETS)
assert all(dvb.loc[d, "model_edge_error_share"] < dvb.loc[d, "reference_edge_error_share"] for d in DATASETS)
assert all(diag.loc[d, "share_y"] > 0.8 for d in DATASETS)
assert all(diag.loc[d, "band_ratio_high"] < 0.3 for d in DATASETS)
assert all(diag.loc[d, "band_ratio_low"] > 1.0 for d in DATASETS)
assert all(dvb.loc[d, "delta_flat_psnr_y"] > 0 for d in DATASETS)  # 파일럿의 평탄 영역 근거는 본 실행에서 성립하지 않음
# 약점 2 색차 근거: 영상 수 기준으로는 절반 안팎 이하, 테스트셋 평균 MSE로는 일부 테스트셋에서 줄어듦 (ADR-0004 본 실행 재확인)
CHROMA_MEAN_DOWN = [d for d in DATASETS if dvb.loc[d, "delta_mse_cb"] < 0 and dvb.loc[d, "delta_mse_cr"] < 0]
CHROMA_MEAN_UP = [d for d in DATASETS if dvb.loc[d, "delta_mse_cb"] > 0 and dvb.loc[d, "delta_mse_cr"] > 0]
assert CHROMA_MEAN_DOWN == ["Set5", "Set14", "Urban100"] and CHROMA_MEAN_UP == ["BSD100"], (CHROMA_MEAN_DOWN, CHROMA_MEAN_UP)
assert all(dvb.loc[d, "win_rate_mse_cr"] <= 0.5 for d in DATASETS) and max(dvb.loc[d, "win_rate_mse_cb"] for d in DATASETS) < 0.6
# 사례
CASE_B_S = case("B", "Urban100", "success")
CASE_B_F = case("B", "Urban100", "failure")
CASE_A_S = case("A", "Set14", "success")
CASE_A_F = case("A", "BSD100", "failure")
CASE_C_S = case("C", "BSD100", "success")
assert CASE_B_S.mean_delta > 0 and CASE_A_F.mean_delta < 0 and CASE_B_F.mean_delta < 0
# 6.3: 영상별 Δ(시드 평균)가 음수인 영상이 있는 테스트셋 (하위 사례 = 테스트셋 안 최솟값)
_fail = cases[cases.case_type == "failure"]
NEG_DATASETS = [d for d in DATASETS if (_fail[_fail.dataset == d].mean_delta < 0).any()]
assert NEG_DATASETS == ["Set14", "BSD100", "Urban100"], NEG_DATASETS
REP = pdet["representative_images"]
# 7.2: B′는 PSNR(Y)가 +B보다 높고 LPIPS가 가장 많이 나빠짐, +B는 PSNR(RGB)도 개선
assert all(r(d, "Bp", "psnr_y")["mean"] > r(d, "B", "psnr_y")["mean"] for d in DATASETS)
assert all(max(TRAINED, key=lambda c: r(d, c, "lpips").delta) == "Bp" for d in DATASETS)
assert all(r(d, "B", "psnr_rgb").delta > 0 for d in DATASETS)
# 6.3: +B·+C·B′는 네 테스트셋 모두 안정, +A는 Set5·Set14에서 시드 부호가 갈림
assert all(robust(r(d, c, "psnr_y")) for d in DATASETS for c in ["B", "C", "Bp"])
assert [d for d in DATASETS if not r(d, "A", "psnr_y").delta_sign_consistent] == ["Set5", "Set14"]
# 5.1: 테스트셋 평균에서 Bicubic→베이스라인 상승이 베이스라인→개선 구성 상승보다 크다
MAX_TRAINED_DELTA = max(r(d, c, "psnr_y").delta for d in DATASETS for c in TRAINED)
assert min(-r(d, "bicubic", "psnr_y").delta for d in DATASETS) > MAX_TRAINED_DELTA
# 7.3: RGB 맥락 에지 PSNR Δ < PSNR(Y) Δ, Y 맥락 에지 PSNR Δ는 음수이며 부호 일치
assert all(a(d, "A_rgb_context", "edge_psnr").delta < a(d, "A_rgb_context", "psnr_y").delta for d in DATASETS)
assert all(a(d, "A_y_context", "edge_psnr").delta < 0 and a(d, "A_y_context", "edge_psnr").delta_sign_consistent for d in DATASETS)

# ---------------------------------------------------------------- 그림 준비
FONT = "Malgun Gothic"
plt.rcParams["font.family"] = FONT
plt.rcParams["axes.unicode_minus"] = False
CFG_COLOR = {"A": "#1f77b4", "B": "#ff7f0e", "AB": "#2ca02c", "C": "#d62728", "Bp": "#9467bd"}  # 집계 그림과 같은 색


def trim_white(src: Path, dst: Path, pad: int = 10) -> Path:
    """matplotlib 그림 바깥 흰 여백만 잘라낸다(내용은 바꾸지 않음)."""
    im = Image.open(src).convert("RGB")
    arr = np.asarray(im)
    ys, xs = np.where((arr != 255).any(axis=2))
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad + 1, im.width), min(ys.max() + pad + 1, im.height))
    im.crop(box).save(dst)
    return dst


def asset(src: Path, name: str | None = None) -> Path:
    assert src.exists(), src
    return trim_white(src, ASSETS / (name or src.name))


def crop_roi_panels(path: Path) -> list[Image.Image]:
    """사례 비교 그림 아래 줄(확대 영역 4칸)을 칸별로 잘라낸다.

    배경은 matplotlib 그림 바탕인 순백(255)만으로 판정한다. 흰색에 가까운 기준을 쓰면 영상 안의 밝은 영역까지
    배경으로 잘려 패널마다 크기가 달라진다. 네 칸은 같은 크기의 imshow 축이므로 크기가 같아야 한다.
    """
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im)
    h = arr.shape[0]
    band = arr[int(h * 0.62):]
    nonwhite = (band != 255).any(axis=2)
    rows = np.where(nonwhite.mean(axis=1) > 0.5)[0]
    assert (np.diff(rows) == 1).all(), "확대 영역 줄이 끊겨 있다"
    y0, y1 = rows.min(), rows.max() + 1
    cols = nonwhite[y0:y1].mean(axis=0) > 0.5
    panels, start = [], None
    for x, on in enumerate(list(cols) + [False]):
        if on and start is None:
            start = x
        elif not on and start is not None:
            if x - start > 40:
                panels.append((start, x))
            start = None
    off = int(h * 0.62)
    widths = {x1 - x0 for x0, x1 in panels}
    assert max(widths) - min(widths) <= 1, f"확대 영역 칸 폭이 다르다: {sorted(widths)}"
    return [im.crop((x0, off + y0, x1, off + y1)) for x0, x1 in panels]


def fig_title_rois() -> Path:
    src = FIG / f"case_study_comparison_B_Urban100_{CASE_B_S.image_id}_success.png"
    rois = crop_roi_panels(src)
    assert len(rois) == 4, len(rois)
    labels = ["Bicubic 하한", "베이스라인", "+B (제안 구성)", "HR 영상"]
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.9))
    assert len({im.size for im in rois}) == 1, [im.size for im in rois]
    for ax, im, lab in zip(axes, rois, labels):
        ax.imshow(im, interpolation="nearest")
        ax.set_title(lab, fontsize=11)
        ax.axis("off")
    out = ASSETS / "fig_title_rois.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_delta_bars() -> Path:
    """그래프 3: 테스트셋 × 학습 구성 PSNR(Y) Δ (results.csv delta, 오차 막대는 seed_delta_std)."""
    fig, ax = plt.subplots(figsize=(10, 4.6))
    n = len(TRAINED)
    width = 0.15
    x = np.arange(len(DATASETS))
    for i, c in enumerate(TRAINED):
        rows = [r(d, c, "psnr_y") for d in DATASETS]
        vals = [row.delta for row in rows]
        errs = [row.seed_delta_std for row in rows]
        pos = x + (i - (n - 1) / 2) * width
        for p, v, e, row in zip(pos, vals, errs, rows):
            rb = robust(row)
            ax.bar(p, v, width * 0.92, color=CFG_COLOR[c] if rb else "white", edgecolor=CFG_COLOR[c],
                   hatch=None if rb else "///", linewidth=1.2)
            ax.errorbar(p, v, yerr=e, color="#333333", capsize=3, linewidth=1)
        ax.bar(np.nan, np.nan, color=CFG_COLOR[c], label=f"{CFG_SHORT[c]} ({CFG_LONG[c]})")
    ax.axhline(0, color="#666666", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(DATASETS, fontsize=11)
    ax.set_ylabel("PSNR(Y) Δ vs 베이스라인 (dB)", fontsize=10)
    ax.set_title("구성별 PSNR(Y) Δ (시드 3개 평균, 오차 막대 = 시드별 Δ 표준편차)", fontsize=11)
    ax.bar(np.nan, np.nan, color="white", edgecolor="#555555", hatch="///", label="빗금: 시드 부호 갈림 또는 Δ ≤ 시드별 Δ 표준편차")
    ax.legend(fontsize=8.5, ncol=3, loc="upper left", frameon=False)
    ax.set_ylim(0, max(r(d, c, "psnr_y").delta + r(d, c, "psnr_y").seed_delta_std for d in DATASETS for c in TRAINED) * 1.35)
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    out = ASSETS / "fig_delta_bars.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def _box(ax, x, y, w, h, text, sub="", dashed=False, fc="#f4f6f8", ec="#44546a", tag=None, fs=9.5, sfs=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec,
                                lw=1.3, ls=(0, (4, 3)) if dashed else "-"))
    n_sub = sub.count("\n") + 1 if sub else 0
    ax.text(x + w / 2, y + h / 2 + (0.08 + 0.07 * n_sub if sub else 0), text, ha="center", va="center", fontsize=fs,
            weight="bold", linespacing=1.15)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 0.1 - 0.02 * n_sub, sub, ha="center", va="center", fontsize=sfs, color="#333333",
                linespacing=1.15)
    if tag:
        ax.text(x + 0.06, y + h - 0.03, tag, ha="left", va="top", fontsize=8, weight="bold", color="white",
                bbox=dict(boxstyle="round,pad=0.15", fc="#c0504d", ec="none"))


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#44546a", lw=1.3))


def _line(ax, xs, ys):
    ax.plot(xs, ys, color="#44546a", lw=1.3, solid_capstyle="round")


def fig_pipeline() -> Path:
    """그림 2: 열화 → 복원 → 손실/평가 파이프라인 블록도(수치 없는 개념도)."""
    fig, ax = plt.subplots(figsize=(12, 6.0))
    ax.set_xlim(0, 12.4)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    h = 0.95
    lanes = {"deg": 5.0, "net": 3.4, "loss": 1.9, "eval": 0.4}
    for key, name in [("deg", "열화 모델"), ("net", "복원 (모델)"), ("loss", "학습 손실"), ("eval", "평가")]:
        ax.text(0.05, lanes[key] + h / 2, name, fontsize=10.5, weight="bold", va="center", color="#1f3864")
    # 열화
    y = lanes["deg"]
    _box(ax, 1.4, y, 2.0, h, "HR 영상", f"패치 {pdet['patch_size_hr']}×{pdet['patch_size_hr']}")
    _box(ax, 4.0, y, 2.6, h, "bicubic 축소 ×1/4", "안티에일리어싱\n(MATLAB imresize 호환)")
    _box(ax, 7.2, y, 2.0, h, "LR 영상", "RGB")
    _arrow(ax, 3.4, y + h / 2, 4.0, y + h / 2)
    _arrow(ax, 6.6, y + h / 2, 7.2, y + h / 2)
    # 복원
    y = lanes["net"]
    _box(ax, 1.4, y, 2.0, h, "Y 추출", "RGB→YCbCr (BT.601)", dashed=True, tag="B")
    _box(ax, 3.8, y, 2.9, h, "ESPCN", "Conv 5×5·64 → Conv 3×3·32\n→ Conv 3×3 → PixelShuffle ×4")
    _box(ax, 7.1, y, 2.0, h, "bicubic 확대 더하기", "전역 잔차", dashed=True, tag="C", fs=9)
    _box(ax, 9.5, y, 2.0, h, "Cb·Cr 합치기", "Cb·Cr bicubic ×4\n→ RGB", dashed=True, tag="B")
    _line(ax, [8.2, 8.2, 2.4], [lanes["deg"], 4.75, 4.75])
    _arrow(ax, 2.4, 4.75, 2.4, y + h)
    _arrow(ax, 3.4, y + h / 2, 3.8, y + h / 2)
    _arrow(ax, 6.7, y + h / 2, 7.1, y + h / 2)
    _arrow(ax, 9.1, y + h / 2, 9.5, y + h / 2)
    _arrow(ax, 11.5, y + h / 2, 11.75, y + h / 2)
    ax.text(11.8, y + h / 2, "SR 결과\nRGB\n(자르기 전)", fontsize=8.5, va="center", ha="left", weight="bold")
    # 손실
    y = lanes["loss"]
    _box(ax, 1.4, y, 3.4, h, "L1 (SR 결과 vs HR 영상)", "B·B′가 켜지면 정규화된 Y 채널에서 계산")
    ax.text(5.15, y + h / 2, "+", fontsize=18, ha="center", va="center")
    _box(ax, 5.5, y, 3.2, h, "λ · Sobel 에지 L1", f"수평·수직 성분 차이, λ = {LAM}", dashed=True, tag="A")
    # 평가
    y = lanes["eval"]
    _box(ax, 1.4, y, 2.0, h, "[0, 1] 자르기", "8비트 양자화")
    _box(ax, 3.8, y, 2.2, h, "BT.601 Y 변환", f"가장자리 {fixed['shave_border']}화소 제거")
    _box(ax, 6.4, y, 2.7, h, "지표 5개", "PSNR(Y)·SSIM(Y)·PSNR(RGB)\n에지 PSNR·LPIPS")
    _box(ax, 9.5, y, 2.0, h, "Δ vs 베이스라인", "같은 시드끼리 짝지음")
    _arrow(ax, 3.4, y + h / 2, 3.8, y + h / 2)
    _arrow(ax, 6.0, y + h / 2, 6.4, y + h / 2)
    _arrow(ax, 9.1, y + h / 2, 9.5, y + h / 2)
    ax.text(6.2, 6.12, "점선 상자 = 해당 스위치(A·B·C)가 켜질 때만 지나는 단계", fontsize=9, ha="center", color="#555555")
    out = ASSETS / "fig_pipeline.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_configs() -> Path:
    """그림 7: 구성별 처리 흐름(무엇이 베이스라인과 다른가)."""
    rows = [
        ("베이스라인", [("LR 영상\n(RGB 3채널)", False), ("ESPCN", False), ("SR 결과 (RGB)", False)], ("L1(RGB)", False)),
        ("+A 에지 손실", [("LR 영상\n(RGB 3채널)", False), ("ESPCN", False), ("SR 결과 (RGB)", False)],
         (f"L1(RGB)\n+ {LAM}·Sobel L1(RGB)", True)),
        ("+B Y 채널 처리", [("LR → Y\n(1채널)", True), ("ESPCN (1채널)", False), ("Y + Cb·Cr(bicubic)\n→ RGB", True)], ("L1(Y)", True)),
        ("B′ 통제 구성", [("LR 영상\n(RGB 3채널)", False), ("ESPCN", False), ("SR 결과 (RGB)", False)], ("L1(Y)\n(손실만 Y로)", True)),
        ("+C 전역 잔차", [("LR 영상\n(RGB 3채널)", False), ("ESPCN\n→ 차이 예측", True), ("bicubic ×4\n+ 차이", True)], ("L1(RGB)", False)),
    ]
    step, bh = 1.0, 0.72
    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(0, len(rows) * step + 0.35)
    ax.axis("off")
    xs, bw = [1.9, 4.3, 6.7], 2.0
    for i, (name, blocks, (loss, loss_changed)) in enumerate(rows):
        y = (len(rows) - 1 - i) * step + 0.1
        ax.text(0.05, y + bh / 2, name, fontsize=9.5, weight="bold", va="center", color="#1f3864")
        for (txt, changed), x in zip(blocks, xs):
            _box(ax, x, y, bw, bh, txt, dashed=changed, fc="#fde9d9" if changed else "#f4f6f8", fs=8.5)
        _arrow(ax, xs[0] + bw, y + bh / 2, xs[1], y + bh / 2)
        _arrow(ax, xs[1] + bw, y + bh / 2, xs[2], y + bh / 2)
        _box(ax, 9.2, y, 2.2, bh, loss, dashed=loss_changed, fc="#fde9d9" if loss_changed else "#f4f6f8", fs=8.5)
    top = len(rows) * step + 0.2
    ax.text(10.3, top, "학습 손실", ha="center", fontsize=9.5, weight="bold")
    ax.text(5.3, top, "주홍 점선 상자 = 베이스라인과 다른 단계", ha="center", fontsize=9, color="#555555")
    out = ASSETS / "fig_configs.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def fig_spectrum_grid() -> Path:
    ims = [Image.open(trim_white(DIAG / f"spectrum_{d}.png", ASSETS / f"spectrum_{d}.png")) for d in DATASETS]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    for ax, im in zip(axes.flat, ims):
        ax.imshow(im)
        ax.axis("off")
    fig.tight_layout(pad=0.3)
    out = ASSETS / "fig_spectrum_grid.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------- docx 도우미
doc = Document()
BODY_FONT = "맑은 고딕"


def _set_font(run_or_style, name=BODY_FONT, size=None, bold=None, color=None):
    f = run_or_style.font
    f.name = name
    rpr = run_or_style.element.get_or_add_rPr() if hasattr(run_or_style.element, "get_or_add_rPr") else run_or_style.element.rPr
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    for k in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rfonts.set(qn(k), name)
    if size is not None:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if color is not None:
        f.color.rgb = RGBColor.from_string(color)


def setup_document():
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.top_margin = sec.bottom_margin = Cm(2.2)
    sec.left_margin = sec.right_margin = Cm(2.3)
    st = doc.styles["Normal"]
    _set_font(st, size=10.5)
    st.paragraph_format.space_after = Pt(5)
    st.paragraph_format.line_spacing = 1.35
    for name, size, before, after in [("Title", 24, 0, 6), ("Heading 1", 15, 18, 8), ("Heading 2", 12.5, 12, 5), ("Heading 3", 11, 8, 4)]:
        s = doc.styles[name]
        _set_font(s, size=size, bold=True, color="1F3864")
        s.paragraph_format.space_before = Pt(before)
        s.paragraph_format.space_after = Pt(after)
        s.paragraph_format.keep_with_next = True
    for name in ("List Bullet", "List Number"):
        _set_font(doc.styles[name], size=10.5)
        doc.styles[name].paragraph_format.space_after = Pt(3)
    # 바닥글 쪽 번호
    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _field(fp, "PAGE")


def _field(paragraph, instr: str):
    run = paragraph.add_run()
    for tag, text in (("begin", None), (None, instr), ("separate", None), (None, "1"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar")
            el.set(qn("w:fldCharType"), tag)
            if tag == "begin":
                el.set(qn("w:dirty"), "true")
            run._r.append(el)
        elif text == instr:
            el = OxmlElement("w:instrText")
            el.set(qn("xml:space"), "preserve")
            el.text = f" {instr} "
            run._r.append(el)
        else:
            el = OxmlElement("w:t")
            el.text = text
            run._r.append(el)
    _set_font(run, size=9)


_TOKEN = re.compile(r"(\*\*.+?\*\*|`.+?`)")


def P(text: str, *, align=None, size=None, italic=False, color=None, style=None, space_after=None, indent=None):
    p = doc.add_paragraph(style=style)
    for part in _TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**"):
            run = p.add_run(part[2:-2])
            _set_font(run, size=size, bold=True)
        elif part.startswith("`"):
            run = p.add_run(part[1:-1])
            _set_font(run, name="Consolas", size=(size or 10.5) - 1)
        else:
            run = p.add_run(part)
            _set_font(run, size=size)
        if italic:
            run.italic = True
        if color:
            run.font.color.rgb = RGBColor.from_string(color)
    if align is not None:
        p.alignment = align
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    if indent is not None:
        p.paragraph_format.left_indent = Cm(indent)
    return p


def B(text: str):
    return P(text, style="List Bullet")


def H(text: str, level: int):
    return doc.add_heading(text, level=level)


def EQ(text: str):
    p = P(text, align=WD_ALIGN_PARAGRAPH.CENTER, italic=True, size=10.5)
    p.paragraph_format.space_before = Pt(3)
    return p


_counter = {"그림": 0, "표": 0, "그래프": 0}


def _caption(kind: str, text: str, source: str):
    _counter[kind] += 1
    p = P(f"**{kind} {_counter[kind]}.** {text}", align=WD_ALIGN_PARAGRAPH.CENTER, size=9, space_after=1)
    p.paragraph_format.keep_with_next = kind == "표"
    if source:
        s = P(f"출처: {source}", align=WD_ALIGN_PARAGRAPH.CENTER, size=8, color="666666", space_after=8)
        s.paragraph_format.keep_with_next = kind == "표"
    return _counter[kind]


def FIGURE(path: Path, width_cm: float, caption: str, source: str, kind: str = "그림"):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    return _caption(kind, caption, source)


def _shade(cell, hex_fill: str):
    tcpr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcpr.append(shd)


def TABLE(caption: str, source: str, header: list[str], rows: list[list[str]], widths: list[float],
          bold: set[tuple[int, int]] | None = None, fill: dict[tuple[int, int], str] | None = None,
          size: float = 8.5, first_col_left: bool = True, note: str = ""):
    num = _caption("표", caption, source)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    bold = bold or set()
    fill = fill or {}
    for j, txt in enumerate(header):
        c = t.cell(0, j)
        c.text = ""
        run = c.paragraphs[0].add_run(txt)
        _set_font(run, size=size, bold=True)
        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        _shade(c, "DCE3EC")
    for i, row in enumerate(rows, start=1):
        for j, txt in enumerate(row):
            c = t.cell(i, j)
            c.text = ""
            run = c.paragraphs[0].add_run(str(txt))
            _set_font(run, size=size, bold=(i - 1, j) in bold)
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and first_col_left) else WD_ALIGN_PARAGRAPH.CENTER
            if (i - 1, j) in fill:
                _shade(c, fill[(i - 1, j)])
    for row in t.rows:
        # 표 행이 쪽 경계에서 갈라지지 않게 한다.
        trpr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        trpr.append(cs)
        for j, w in enumerate(widths):
            row.cells[j].width = Cm(w)
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.0
    if len(rows) <= 20:
        for row in t.rows[:-1]:
            for c in row.cells:
                for p in c.paragraphs:
                    p.paragraph_format.keep_with_next = True
    hdr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader")
    hdr.append(th)
    after = P(note, size=8, color="555555", space_after=8) if note else P("", space_after=4)
    after.paragraph_format.space_before = Pt(3)
    return num


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


IMPROVE_FILL, WORSE_FILL = "E2EFDA", "FBE2D5"


def delta_cell(row: pd.Series, metric: str) -> tuple[str, bool, str | None]:
    """Δ 문자열, 굵게(안정적 개선) 여부, 배경색."""
    up = improves(metric, row.delta)
    consistent = not pd.isna(row.delta_sign_consistent) and bool(row.delta_sign_consistent)
    rb = robust(row) if up else consistent
    return fd(row.delta, metric), (up and rb), (IMPROVE_FILL if up and rb else (WORSE_FILL if (not up and rb) else None))


LEGEND = ("초록 칸·굵은 글씨: 개선이며 세 시드의 Δ 부호가 같고 평균 Δ가 시드별 Δ 표준편차보다 큼(LPIPS는 부호 일치만 확인). "
          "주황 칸: 악화이며 세 시드 부호가 같음. 색 없음: 시드 사이에서 부호가 갈리거나 시드 흔들림 범위 안.")

# ================================================================ 본문
setup_document()

# ---------- 표지
for _ in range(5):
    P("")
P("영상처리 기말 프로젝트 최종 보고서", align=WD_ALIGN_PARAGRAPH.CENTER, size=13, color="44546A")
t = doc.add_paragraph(style="Title")
t.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = t.add_run("×4 초해상화: ESPCN의 약점을 진단하고,\n개선 효과를 공정 비교로 입증하다")
_set_font(run, size=22, bold=True, color="1F3864")
P("")
FIGURE(fig_title_rois(), 15.5, f"같은 영역의 확대 비교 (Urban100 {CASE_B_S.image_id}, 시드 0)",
       f"results/aggregated/figures/case_study_comparison_B_Urban100_{CASE_B_S.image_id}_success.png의 확대 영역")
for _ in range(3):
    P("")
P(f"**{TEAM}**", align=WD_ALIGN_PARAGRAPH.CENTER, size=13)
P(" · ".join(MEMBERS), align=WD_ALIGN_PARAGRAPH.CENTER, size=12)
P("상명대학교 영상처리 · 2026년 12월", align=WD_ALIGN_PARAGRAPH.CENTER, size=10.5, color="555555")
P(f"모든 수치·표·그림의 출처: 동결 태그 `{FREEZE}`의 실행 기록 {N_RUNS}개", align=WD_ALIGN_PARAGRAPH.CENTER, size=9, color="777777")
page_break()

# ---------- 요약
H("요약", 1)
b_rng = rng([r(d, "B", "psnr_y").delta for d in DATASETS])
P(f"LR 영상 한 장에서 4배 큰 HR 영상을 추정하는 ×4 초해상화 문제에서, 베이스라인(ESPCN)의 약점을 진단하고 "
  f"강의에서 다룬 영상처리 개념으로 개선 3개(A 에지 손실, B Y 채널 처리, C 전역 잔차)와 통제 구성 1개(B′)를 만들었다. "
  f"모든 구성은 하나의 파이프라인과 같은 공정 비교 조건으로 시드 3개씩 학습했고({N_RUNS}개 실행), 결과는 테스트셋 4개에서 "
  f"지표 5개로 평가했다.")
P(f"학습한 모든 구성이 네 테스트셋에서 베이스라인보다 PSNR(Y)가 높았다. **제안 구성은 +B(Y 채널 처리)**이며, "
  f"베이스라인 대비 PSNR(Y) Δ는 {b_rng} dB로 네 테스트셋 모두 세 시드의 부호가 같고 시드 흔들림보다 컸다. "
  f"통제 구성 B′로 B의 효과를 나눠 보니, 이득은 학습 목표를 평가 지표(Y 채널)에 맞춘 데서 왔고 Y 입력과 용량 감소"
  f"(파라미터 {P_CUT}% 감소)는 오히려 PSNR(Y)를 조금 낮췄다. 에지 손실(A)은 RGB 모델에서는 PSNR(Y)를 올렸지만 "
  f"Y 채널 모델 위에서는 낮춰 채택하지 않았다. 전역 잔차(+C)는 PSNR(Y)가 가장 높았지만 승격 조건을 확인하지 못해 "
  f"조합은 검증하지 않았다. 한편 PSNR이 오른 구성에서도 LPIPS는 모두 나빠졌다(B′를 뺀 구성은 조금, B′는 크게).")
P("이 보고서의 모든 수치는 실행 기록에서 스크립트로 생성했고, 각 수치는 실행 ID(커밋·구성·시드)까지 추적된다.", color="444444")

page_break()
P("**목차**", size=15, color="1F3864", space_after=10)
toc_p = doc.add_paragraph()
_field(toc_p, 'TOC \\o "1-2" \\h \\z \\u')

# ---------- 1. 목표와 문제 정의
# 목차 길이와 관계없이 빈 쪽이 생기지 않도록 쪽 나누기 문단 대신 제목에 '앞에서 쪽 나누기'를 건다.
H("1. 프로젝트 목표와 문제 정의", 1).paragraph_format.page_break_before = True
H("1.1 ×4 초해상화 문제", 2)
P("초해상화는 저해상도 영상(LR 영상)에서 고해상도 영상(HR 영상)을 추정하는 문제다. 이 프로젝트는 배율 4를 다룬다. "
  "LR 영상은 HR 영상에 열화 모델을 적용해 만든다. 열화 모델은 MATLAB `imresize`와 같은 bicubic 축소(화소 중심 정렬, "
  "축소 시 안티에일리어싱)이며, 프로젝트 전체가 이 구현 하나만 쓴다.")
P("표본화 정리에 따르면 표본화 간격이 넓어질 때 나이퀴스트 주파수보다 높은 성분은 저주파로 접혀 에일리어싱을 만든다. "
  "안티에일리어싱 축소는 이 성분을 미리 제거하므로, LR 영상에는 HR 영상의 고주파 정보가 남아 있지 않다. 따라서 ×4 "
  "초해상화는 사라진 고주파를 영상의 통계로부터 '추정'해야 하는 불량 조건 문제이며, 같은 LR 영상에 대응하는 HR 영상이 "
  "여러 개일 수 있다.")
H("1.2 프로젝트 목표: 성능이 아니라 입증", 2)
P("과제의 요구는 강의 개념으로 딥러닝 모델의 약점을 찾아 고치고, 그 효과를 실험으로 입증하는 것이다. 그래서 목표를 "
  "'성능을 많이 올리는 것'이 아니라 다음 네 가지를 지키는 것으로 정했다.")
B("베이스라인과 모든 구성이 같은 공정 비교 조건에서 학습되었다.")
B("각 개선의 기여를 Ablation으로 분리했다.")
B(f"시드 {len(fixed['seeds'])}개 반복으로 결과의 신뢰도를 보였다.")
B("보고서의 모든 수치를 실제 실행 기록까지 추적할 수 있다.")
P("이를 위해 실행 파이프라인을 하나만 만들고, 구성마다 다른 것은 개선 스위치(A·B·C, 통제 구성 B′)와 시드뿐이게 했다. "
  "모든 스위치가 꺼진 구성이 곧 베이스라인이다.")
H("1.3 데이터와 평가 지표", 2)
n_img = {d: int(dvb.loc[d, "n_images"]) for d in DATASETS}
P(f"학습에는 DIV2K 학습셋 HR 영상에서 만든 패치 풀({pdet['patch_pool_size']:,}개, HR 패치 {pdet['patch_size_hr']}×"
  f"{pdet['patch_size_hr']})을 쓴다. 평가는 테스트셋 4개(" + ", ".join(f"{d} {n_img[d]}장" for d in DATASETS) + ")에서 한다.")
P("SR 결과는 [0, 1] 자르기 → 8비트 양자화 → 가장자리 "
  f"{fixed['shave_border']}화소 제거 순으로 처리한 뒤 다음 지표를 계산한다. Y 채널은 ITU-R BT.601(MATLAB `rgb2ycbcr` 계수) 정의를 쓴다.")
B("**PSNR(Y), SSIM(Y)** (주 지표): Y 채널에서 계산한 PSNR과 SSIM. 높을수록 좋다.")
B("**PSNR(RGB)**: RGB 3채널 PSNR. Y만 보면 가려지는 색 복원 차이를 드러낸다.")
B(f"**에지 PSNR**: HR 영상 Y 채널의 Sobel 에지 크기 상위 {Q}% 화소(에지 영역)에서만 계산한 PSNR(Y).")
B(f"**LPIPS** ({fixed['lpips_backbone'].capitalize()}Net): 딥러닝 특징으로 잰 지각 거리. 낮을수록 좋다.")
P("Δ는 같은 시드의 베이스라인과 짝지어 계산한 차이(구성 − 베이스라인)의 시드 평균이다. 시드별 Δ의 부호가 세 시드 모두 "
  "같고 평균 Δ가 시드별 Δ의 표준편차보다 크면 '안정적인 차이'로 본다.")

fair_rows = [
    ["배율 / 열화 모델", f"×{fixed['scale']} / bicubic (MATLAB imresize, 안티에일리어싱)"],
    ["색 변환", "ITU-R BT.601 (MATLAB rgb2ycbcr 계수)"],
    ["패치 풀", f"{pdet['patch_pool_size']:,}개, HR 패치 {pdet['patch_size_hr']}×{pdet['patch_size_hr']}"],
    ["에폭 / 에폭당 패치 / 배치", f"{pdet['epochs']} / {pdet['patches_per_epoch']:,} / {pdet['batch_size']}"],
    ["최적화", f"{pdet['optimizer'].capitalize()}, 학습률 {pdet['learning_rate']}, 스케줄러 없음"],
    ["증강", "90° 회전 4종 × 좌우 반전"],
    ["에지 손실 λ (A 계열)", f"{LAM}"],
    ["시드", ", ".join(map(str, fixed["seeds"]))],
    ["평가 체크포인트", "마지막 에폭"],
    ["실행 시간 상한", f"{fixed['max_hours']:.0f}시간"],
    ["테스트셋", ", ".join(fixed["datasets"])],
    ["가장자리 제거 / 에지 영역 q", f"{fixed['shave_border']}화소 / 상위 {Q}%"],
]
TABLE("공정 비교 조건 (모든 구성에 같은 값 적용)", "configs/fair_comparison.yaml", ["항목", "값"], fair_rows, [5.0, 10.4],
      note="파일럿 실행 후 Task T4.2(11/30)에서 한 번 고정했고, 이후 본 실행이 끝날 때까지 바꾸지 않았다.")

# ---------- 2. 베이스라인과 진단
H("2. 베이스라인과 진단: 약점은 어디에 있는가", 1)
H("2.1 베이스라인 ESPCN", 2)
P(f"베이스라인은 ESPCN이다. LR 영상 해상도에서 합성곱 3층(5×5·64 → 3×3·32 → 3×3·{fixed['scale']**2}C, C는 입출력 채널 수, 은닉층 tanh)을 "
  f"거친 뒤 PixelShuffle(sub-pixel 합성곱)로 화소를 재배열해 ×{fixed['scale']} 해상도를 만든다. RGB 3채널을 입출력으로 하고 "
  f"L1 손실로 학습하며, 파라미터는 {NP['baseline']:,}개다. 그림 2는 전체 파이프라인과 각 개선이 끼어드는 위치를 보여 준다.")
FIGURE(fig_pipeline(), 16.0, "실행 파이프라인과 개선 스위치의 위치",
       "src/sr_pipeline/models/espcn.py, src/sr_pipeline/losses/sr_loss.py, configs/fair_comparison.yaml (보고서 생성 스크립트로 작성한 개념도)")
H("2.2 진단 결과", 2)
P(f"본 실행 베이스라인(시드 0) 체크포인트로 SR 결과를 만들고, 같은 경로로 만든 Bicubic 하한과 영상 단위로 비교했다. "
  f"진단은 오차 지도, 에지·평탄 영역 분리, 주파수 스펙트럼, YCbCr 채널별 오차 분해 네 가지로 했다. 이 절의 수치는 "
  f"결과 표가 아니라 개선의 근거로만 쓴다.")
diag_rows = []
for d in DATASETS:
    diag_rows.append([d, f"{diag.loc[d, 'edge_psnr_y']:.2f}", f"{diag.loc[d, 'flat_psnr_y']:.2f}",
                      f"{dvb.loc[d, 'model_edge_error_share'] * 100:.1f}%", f"{dvb.loc[d, 'reference_edge_error_share'] * 100:.1f}%",
                      f"{diag.loc[d, 'share_y'] * 100:.1f}%", f"{diag.loc[d, 'band_ratio_high']:.3f}", f"{diag.loc[d, 'band_ratio_low']:.3f}"])
TABLE("베이스라인 진단 요약 (본 실행 베이스라인 시드 0)",
      "results/pilot/main_baseline_s0/summary_diagnosis.csv, main_baseline_vs_bicubic.csv",
      ["테스트셋", "에지 PSNR(Y)", "평탄 PSNR(Y)", "에지 오차 비중", "Bicubic 에지 오차 비중", "Y 오차 비중", "고주파 에너지 비", "저주파 에너지 비"],
      diag_rows, [2.0, 1.8, 1.8, 1.9, 2.3, 1.7, 2.0, 2.0],
      note=f"에지 오차 비중: 에지 영역(상위 {Q}%)이 Y 채널 제곱 오차에서 차지하는 비율. 에너지 비: SR 결과 / HR 영상의 대역별 스펙트럼 에너지(1이면 같음).")
H("약점 1 — 에지 영역의 오차 (→ A 에지 손실)", 3)
edge_gap = [diag.loc[d, "flat_psnr_y"] - diag.loc[d, "edge_psnr_y"] for d in DATASETS]
P(f"네 테스트셋 모두 에지 영역 PSNR(Y)이 평탄 영역보다 {rng(edge_gap, '.1f', False)} dB 낮다. 화소의 {Q}%에 불과한 에지 영역이 "
  f"Y 오차의 {rng([dvb.loc[d, 'model_edge_error_share'] * 100 for d in DATASETS], '.0f', False)}%를 차지한다. 베이스라인은 "
  f"Bicubic 하한보다 에지 PSNR(Y)이 높지만, 에지 오차 비중은 Bicubic 하한보다 조금 줄었을 뿐이다. L1 손실만으로는 에지 오차가 "
  f"남는다는 뜻이고, 에지를 직접 겨냥하는 손실 항의 근거가 된다.")
FIGURE(asset(DIAG / "edge_flat_psnr.png", "diag_edge_flat.png"), 12.0, "테스트셋별 에지 영역과 평탄 영역의 PSNR(Y)",
       "results/pilot/main_baseline_s0/edge_flat_psnr.png")
H("약점 2 — 오차 대부분이 Y 채널에 있음 (→ B Y 채널 처리)", 3)
cb_win = [dvb.loc[d, "win_rate_mse_cb"] * 100 for d in DATASETS]
P(f"YCbCr로 나눠 보면 네 테스트셋 모두 오차의 {rng([diag.loc[d, 'share_y'] * 100 for d in DATASETS], '.0f', False)}%가 Y 채널에 있다. "
  f"RGB 베이스라인이 Bicubic 하한보다 Cb 오차를 줄인 영상은 테스트셋별로 {rng(cb_win, '.0f', False)}%, Cr 오차를 줄인 영상은 "
  f"{rng([dvb.loc[d, 'win_rate_mse_cr'] * 100 for d in DATASETS], '.0f', False)}%에 그쳤다. 테스트셋 평균 MSE로 보면 "
  f"{'·'.join(CHROMA_MEAN_DOWN)}에서는 두 색차 채널 오차가 Bicubic 하한보다 조금 줄었고 {'·'.join(CHROMA_MEAN_UP)}에서는 늘었다. "
  f"즉 영상 수 기준으로는 RGB로 학습해도 색차 채널이 사실상 bicubic 수준이므로, 모델 용량을 Y에 모으고 Cb·Cr를 bicubic에 "
  f"맡겨도 잃을 것이 적다.")
FIGURE(asset(DIAG / "ycbcr_error_share.png", "diag_ycbcr.png"), 12.0, "테스트셋별 YCbCr 채널 오차 비중",
       "results/pilot/main_baseline_s0/ycbcr_error_share.png")
H("약점 3 — 고주파 대역의 에너지 부족 (→ C 전역 잔차)", 3)
P(f"방사 스펙트럼에서 SR 결과의 고주파 대역 에너지는 HR 영상의 {rng([diag.loc[d, 'band_ratio_high'] for d in DATASETS], '.3f', False)}배에 "
  f"그친다(그림 {_counter['그림'] + 1}). 반대로 저주파 대역 에너지 비는 네 테스트셋 모두 1을 조금 넘는다. 고주파를 복원하지 못하면서 저주파는 "
  f"이미 충분하므로, 저주파는 bicubic 경로에 맡기고 네트워크는 그 차이(고주파 잔차)만 예측하게 하는 것이 C의 동기다.")
P("단, 파일럿 실행에서는 베이스라인의 평탄 영역 PSNR(Y)이 Bicubic 하한보다 낮다는 근거도 있었지만, 본 실행 베이스라인에서는 "
  "네 테스트셋 모두 평탄 영역 PSNR(Y)이 Bicubic 하한보다 높아 이 근거는 성립하지 않았다. 그래서 C의 근거로는 고주파·저주파 "
  "에너지 비만 쓴다.", color="444444")
FIGURE(fig_spectrum_grid(), 15.0, "테스트셋별 방사 스펙트럼 (파랑: HR 영상, 주황: 베이스라인 SR 결과, 점선: 대역 경계)",
       "results/pilot/main_baseline_s0/spectrum_{Set5,Set14,BSD100,Urban100}.png")
worst_u = REP["Urban100"]["worst"]
FIGURE(asset(DIAG / "error_maps" / f"Urban100_{worst_u}.png", "diag_err_urban.png"), 7.5,
       f"베이스라인 Y 오차 지도 (Urban100 {worst_u}, 밝을수록 오차가 큼)",
       f"results/pilot/main_baseline_s0/error_maps/Urban100_{worst_u}.png")
P(f"오차 지도(그림 {_counter['그림']})에서도 오차는 건물의 촘촘한 줄무늬와 경계에 몰려 있고, 평탄한 벽면에서는 작다.")

# ---------- 3. 개념과 개선
H("3. 적용한 영상처리 개념과 개선의 동작 원리", 1)
P("진단에서 찾은 약점마다 강의 개념 하나를 골라, 켜고 끌 수 있는 개선 스위치로 만들었다. 바깥 인터페이스는 구성과 관계없이 "
  "'RGB LR 영상 → RGB SR 결과(자르기 전)'이고, 스위치별 분기는 모델·손실 모듈 안에 있다.")
H("3.1 A — 에지 손실 (공간 필터링, 미분)", 2)
P("Sobel 연산자는 영상의 1차 미분을 근사하는 3×3 공간 필터다. 수평 성분 S_x와 수직 성분 S_y를 SR 결과와 HR 영상에 각각 "
  "적용해, 두 미분 영상의 차이에 L1을 건 항을 기본 L1 손실에 더한다. 크기(√)를 쓰지 않고 성분별 차이를 쓰므로 에지의 방향까지 맞추도록 "
  "유도한다. 가장자리에는 복제 패딩을 써서 가짜 에지를 만들지 않는다.")
EQ("S_x = [[−1, 0, 1], [−2, 0, 2], [−1, 0, 1]],   S_y = S_xᵀ")
EQ("L_A = ‖SR − HR‖₁ + λ ( ‖S_x∗SR − S_x∗HR‖₁ + ‖S_y∗SR − S_y∗HR‖₁ ),   λ = " + f"{LAM}")
P(f"λ는 λ 파일럿 실행의 사전 고정 규칙으로 정했다(`results/pilot/lambda_pilot/`). 모든 항은 화소·채널 평균이다.")
H("3.2 B — Y 채널 처리 (색 공간 변환)", 2)
P("RGB LR 영상을 BT.601 YCbCr로 바꾼 뒤, 네트워크는 정규화된 Y 채널 1개만 입력받아 Y만 복원한다. Cb·Cr는 bicubic으로 4배 "
  "확대하고, 복원한 Y와 합쳐 RGB로 되돌린다. 손실도 정규화된 Y에서 계산한다. 진단에서 오차 대부분이 Y에 있었으므로 모델 용량을 "
  f"Y에 집중시키려는 개선이다. 입출력 채널이 3에서 1로 줄어 파라미터는 {NP['baseline']:,}개에서 {NP['B']:,}개로 {P_CUT}% 줄어든다.")
EQ("Y = 16 + (65.481·R + 128.553·G + 24.966·B),   R,G,B ∈ [0, 1]  (BT.601, MATLAB rgb2ycbcr)")
H("3.3 B′ — 통제 구성 (Y 손실 통제)", 2)
P("B를 켜면 세 가지가 동시에 바뀐다: ① 손실을 평가 지표와 같은 Y 채널에서 계산(목표-지표 정렬), ② 입력이 Y 1채널로 줄어듦, "
  "③ 파라미터 감소. 이 효과를 나누기 위해 RGB 입출력과 파라미터 수는 베이스라인과 같게 두고 손실만 Y에서 계산하는 통제 구성 B′를 "
  "두었다. B′는 개선이 아니라 비교용 구성이다.")
B("목표-지표 정렬 효과 = B′ − 베이스라인")
B("입력 정보·용량 변화 효과 = +B − B′  (두 효과의 합이 B 전체 효과)")
H("3.4 C — 전역 잔차 (보간 + 주파수 대역 분리)", 2)
P("bicubic 보간으로 LR 영상을 4배 확대한 영상은 저주파(밝기, 큰 구조)를 이미 잘 담고 있다. C는 네트워크 출력에 이 bicubic "
  "확대 결과를 더해, 네트워크가 저주파를 다시 만들 필요 없이 HR 영상과 bicubic 확대의 차이(주로 고주파)만 예측하게 한다. "
  "보간이 저주파 대역을, 네트워크가 고주파 대역을 맡는 대역 분리다.")
EQ("SR = bicubic↑4(LR) + f_θ(LR)")
sw_rows = []
for c in ["baseline", "A", "B", "AB", "Bp", "C"]:
    s = exps[c]["switches"]
    io = "Y 1채널 + Cb·Cr bicubic" if s["B"] else "RGB 3채널"
    loss_ch = "Y" if (s["B"] or s["Bp"]) else "RGB"
    loss = f"L1({loss_ch})" + (f" + λ·Sobel L1({loss_ch})" if s["A"] else "")
    sw_rows.append([CFG[c], *["✓" if s[k] else "" for k in ("A", "B", "C", "Bp")], io, loss, f"{NP[c]:,}"])
TABLE("구성별 스위치, 입출력, 손실, 파라미터 수", "configs/experiments.yaml, results/aggregated/tables/training_times.csv (params)",
      ["구성", "A", "B", "C", "B′", "네트워크 입출력", "학습 손실", "파라미터"], sw_rows,
      [2.2, 0.65, 0.65, 0.65, 0.65, 3.6, 5.0, 1.6], size=8)
FIGURE(fig_configs(), 16.0, "구성별 처리 흐름 — 베이스라인과 다른 단계", "configs/experiments.yaml, src/sr_pipeline/models/espcn.py (보고서 생성 스크립트로 작성한 개념도)")

# ---------- 4. 실험 설정
H("4. 실험 설정", 1)
P(f"Bicubic 하한(학습 없음, 1회)과 학습 구성 6개(베이스라인, +A, +B, +A+B, +C, B′) × 시드 {len(fixed['seeds'])}개로 모두 "
  f"{N_RUNS}개 실행을 Colab T4에서 완료했다. 같은 시드면 구성과 관계없이 패치의 순서와 증강이 같도록 시드에서 파생한 데이터 전용 "
  f"난수를 쓴다. 모든 실행이 {fixed['max_hours']:.0f}시간 상한 안에 끝났고, 가장 오래 걸린 실행은 {CFG[slowest.config_id]} "
  f"시드 {int(slowest.seed)}의 {slowest.train_minutes:.1f}분이다.")
P("탐색 개선 C는 12/2까지 핵심 Ablation이 끝나고 가장 느린 실행이 30분 이하이면 승격해 +A+C, +B+C, +A+B+C를 추가로 실행하기로 "
  f"했다(ADR-0004). 시간 조건은 충족했지만(가장 느린 실행 {slowest.train_minutes:.1f}분) 12/2까지 핵심 Ablation 완료 근거를 "
  "확인하지 못해 승격하지 않았고, C는 단독 결과와 원인 분석만 보고한다.")
cost_rows = []
for c in ["baseline", "A", "B", "AB", "C", "Bp"]:
    g = tt[tt.config_id == c]
    cost_rows.append([CFG[c], f"{NP[c]:,}", f"{g.train_minutes.min():.1f}–{g.train_minutes.max():.1f}",
                      f"{g.infer_ms_net.min():.2f}–{g.infer_ms_net.max():.2f}", f"{g.infer_ms_total.min():.2f}–{g.infer_ms_total.max():.2f}",
                      f"{int(g.epochs_done.min())}/{int(g.epochs_total.max())}"])
TABLE("구성별 파라미터 수, 학습 시간, 추론 시간 (시드 3개의 최소–최대)", "results/aggregated/tables/training_times.csv",
      ["구성", "파라미터", "학습 시간(분)", "추론-네트워크(ms)", "추론-전체(ms)", "완료 에폭"], cost_rows,
      [3.0, 2.0, 2.6, 3.0, 2.8, 2.0],
      note=f"추론 시간: LR {bench['lr_width']}×{bench['lr_height']} → SR {bench['sr_width']}×{bench['sr_height']}, 배치 {bench['batch_size']}, "
           f"{bench['precision'].upper()}, 워밍업 {bench['warmup_runs']}회 후 {bench['repeat_runs']}회 평균. +B는 파라미터가 적지만 색 변환과 "
           f"Cb·Cr 확대 때문에 전체 추론 시간은 베이스라인보다 길다.")
FIGURE(asset(FIG / "learning_curves.png"), 13.0, "구성별 학습 손실 곡선 (시드 평균, 음영은 시드 최소–최대)",
       "results/aggregated/figures/learning_curves.png", kind="그래프")
P("A 계열의 학습 손실이 높은 것은 에지 항이 더해졌기 때문이고, B 계열·B′는 Y 채널 한 개의 L1이라 RGB 손실과 크기를 직접 "
  "비교할 수 없다. +C는 같은 RGB L1 손실을 쓰는 베이스라인보다 첫 에폭부터 손실이 낮았고 끝까지 그 차이가 남았다. bicubic "
  "경로가 저주파를 먼저 제공한다는 C의 설계와 맞는 방향이다.")

# ---------- 5. 단계별 처리 결과
H("5. 단계별 처리 결과 비교", 1)
P("이 장은 입력에서 최종 결과까지의 단계를 영상으로 비교한다. 각 비교 그림은 왼쪽부터 Bicubic 하한(LR 영상을 bicubic으로 4배 "
  "확대한 결과, 즉 학습 없는 입력 수준), 베이스라인, 개선 구성, HR 영상 순서이며, 아래 줄은 같은 위치의 확대 영역(ROI)이다. "
  "오차 지도는 |Y_SR − Y_HR|(8비트)이며 밝을수록 오차가 크다. 모든 그림의 SR 결과는 시드 0 체크포인트로 만들었다.")
H("5.1 대표 영상: 모든 구성의 단계별 비교", 2)
P("대표 영상은 본 실행 전에 정한 규칙(테스트셋별 파일럿 베이스라인 PSNR(Y) 중앙값 영상)으로 고정한 영상이다. 패널 제목의 "
  "dB 값은 해당 영상의 PSNR(Y)이다.")
for d in ["Set5", "Set14", "BSD100"]:
    img = REP[d]["median"]
    FIGURE(asset(FIG / f"comparison_{d}_{img}_median.png"), 16.0, f"{d} {img} (중앙값 대표 영상) — 구성별 SR 결과와 확대 영역",
           f"results/aggregated/figures/comparison_{d}_{img}_median.png")
    FIGURE(asset(FIG / f"error_maps_{d}_{img}_median.png"), 16.0, f"{d} {img} — 구성별 Y 오차 지도",
           f"results/aggregated/figures/error_maps_{d}_{img}_median.png")
P(f"세 영상 모두 Bicubic 하한 → 베이스라인 단계에서 PSNR(Y)과 선명도가 가장 크게 오르고, 개선 구성 사이의 차이는 그보다 "
  f"훨씬 작다. 테스트셋 평균으로도 Bicubic 하한 → 베이스라인 상승({rng([-r(d, 'bicubic', 'psnr_y').delta for d in DATASETS])} dB)이 "
  f"베이스라인 → 개선 구성 상승(최대 {MAX_TRAINED_DELTA:+.3f} dB)보다 크다. B′의 SR 결과는 거의 흑백으로 보이는데, 손실이 Y에만 걸려 색차 채널이 감독되지 않기 때문으로 보인다"
  "(6.2절의 PSNR(RGB) 하락과 같은 방향). 오차 지도에서 오차는 에지와 질감 영역에 집중되어 있고, 개선 구성도 그 분포를 바꾸지는 못했다.")
H("5.2 성공 사례: 개선 효과가 가장 크게 나타난 영상", 2)
P("사례 영상은 결과가 나온 뒤 영상별 Δ(PSNR(Y), 시드 3개 평균) 상위·하위 영상으로 집계 스크립트가 자동 선정했다. 사람이 고르지 "
  "않았다. 그림 제목의 '시드 0 Δ'와 '시드 평균 Δ'를 구분해 읽어야 한다.")
for cfg, cs, with_err in [("B", CASE_B_S, True), ("C", CASE_C_S, True), ("A", CASE_A_S, False)]:
    stem = f"{cfg}_{cs.dataset}_{cs.image_id}_success"
    FIGURE(asset(FIG / f"case_study_comparison_{stem}.png"), 13.5 if not with_err else 13.0,
           f"{CFG[cfg]} 성공 사례 — {cs.dataset} {cs.image_id} (영상별 Δ 시드 평균 {cs.mean_delta:+.3f} dB)",
           f"results/aggregated/figures/case_study_comparison_{stem}.png")
    if with_err:
        FIGURE(asset(FIG / f"case_study_error_maps_{stem}.png"), 11.5, f"{CFG[cfg]} 성공 사례 — {cs.dataset} {cs.image_id}의 Y 오차 지도",
               f"results/aggregated/figures/case_study_error_maps_{stem}.png")
P(f"제안 구성 +B의 Urban100 {CASE_B_S.image_id}에서는 대각선 경계의 계단 모양이 베이스라인보다 줄었다. "
  f"+C는 BSD100에서 영상별 Δ가 가장 큰 {CASE_C_S.image_id}(비행기 윤곽)에서 시드 평균 {CASE_C_S.mean_delta:+.3f} dB 올랐다. "
  f"다만 오차 지도에서 베이스라인과 개선 구성의 차이는 눈으로 구분하기 어려울 만큼 작다. 개선 폭이 수십분의 1 dB 수준이기 때문이다.")
H("5.3 실패 사례: 개선이 효과를 내지 못한 영상", 2)
worst_u = REP["Urban100"]["worst"]
FIGURE(asset(FIG / f"comparison_Urban100_{worst_u}_worst.png"), 16.0, f"Urban100 {worst_u} (최하위 대표 영상) — 구성별 SR 결과와 확대 영역",
       f"results/aggregated/figures/comparison_Urban100_{worst_u}_worst.png")
P(f"가장 어려운 영상(Urban100 {worst_u})의 촘촘한 줄무늬는 어떤 구성도 복원하지 못했고, 확대 영역은 모두 회색으로 뭉개졌다. "
  "줄무늬 간격이 LR 영상의 표본화 간격보다 촘촘하면 안티에일리어싱 축소 단계에서 그 정보가 이미 사라진다(1.1절, 표본화 정리). "
  "손실이나 구조를 바꾸는 개선으로는 되살릴 수 없는 정보다.")
stem = f"A_BSD100_{CASE_A_F.image_id}_failure"
FIGURE(asset(FIG / f"case_study_comparison_{stem}.png"), 13.0,
       f"+A 실패 사례 — BSD100 {CASE_A_F.image_id} (영상별 Δ 시드 평균 {CASE_A_F.mean_delta:+.3f} dB)",
       f"results/aggregated/figures/case_study_comparison_{stem}.png")
FIGURE(asset(FIG / f"case_study_error_maps_{stem}.png"), 11.5, f"+A 실패 사례 — BSD100 {CASE_A_F.image_id}의 Y 오차 지도",
       f"results/aggregated/figures/case_study_error_maps_{stem}.png")
stem = f"B_Urban100_{CASE_B_F.image_id}_failure"
FIGURE(asset(FIG / f"case_study_comparison_{stem}.png"), 13.0,
       f"+B 실패 사례 — Urban100 {CASE_B_F.image_id} (영상별 Δ 시드 평균 {CASE_B_F.mean_delta:+.3f} dB)",
       f"results/aggregated/figures/case_study_comparison_{stem}.png")
P(f"+A는 BSD100 {CASE_A_F.image_id}에서 시드 평균 {CASE_A_F.mean_delta:+.3f} dB로 오히려 PSNR(Y)를 낮췄다. 제안 구성 +B도 "
  f"Urban100 {CASE_B_F.image_id}에서는 {CASE_B_F.mean_delta:+.3f} dB로 베이스라인보다 조금 낮았다. 하위 사례 중에는 평균 Δ가 "
  f"양수인 경우도 있다(그 구성이 테스트셋의 모든 영상을 개선한 경우). 그래서 하위 사례는 '나빠진 영상'이라기보다 '개선 폭이 가장 "
  f"작은 영상'으로 읽어야 한다.")

# ---------- 6. 정량 평가
H("6. 정량 평가", 1)
H("6.1 전체 결과", 2)
rows, bold, fill = [], set(), {}
for i, c in enumerate(CFG_ORDER):
    row_cells = [CFG[c] + (" ★제안" if c == PROPOSED else "")]
    for j, d in enumerate(DATASETS, start=1):
        x = r(d, c, "psnr_y")
        std = "" if pd.isna(x["std"]) else f" ±{x['std']:.3f}"
        dl = "" if pd.isna(x.delta) else "\n" + f"Δ {fd(x.delta)}"
        row_cells.append(f"{x['mean']:.3f}{std}{dl}")
        if c in TRAINED:
            _, bb, ff = delta_cell(x, "psnr_y")
            if bb:
                bold.add((i, j))
            if ff:
                fill[(i, j)] = ff
            if max(TRAINED, key=lambda k: r(d, k, "psnr_y")["mean"]) == c:
                row_cells[-1] += " ▲"
    rows.append(row_cells)
TABLE("테스트셋별 PSNR(Y) (dB, 시드 3개 평균 ± 표준편차, 아래 줄은 베이스라인 대비 Δ)", "results/aggregated/tables/results.csv",
      ["구성"] + DATASETS, rows, [3.0, 3.35, 3.35, 3.35, 3.35], bold=bold, fill=fill, size=8,
      note=LEGEND + " ▲: 학습 구성 중 최고값. Bicubic 하한은 학습이 없어 실행 1회.")
P(f"베이스라인은 네 테스트셋 모두 Bicubic 하한보다 PSNR(Y)가 {rng([-r(d, 'bicubic', 'psnr_y').delta for d in DATASETS])} dB 높아 학습이 "
  f"제대로 되었음을 확인했다. 학습한 다섯 구성은 모두 베이스라인보다 높았고, 네 테스트셋 모두 +C가 가장 높았다. 제안 구성 +B의 Δ는 "
  f"{b_rng} dB이며 네 테스트셋 모두 안정적인 차이였다.")
rows, bold, fill = [], set(), {}
for d in DATASETS:
    for c in TRAINED:
        cells = [f"{d} · {CFG_SHORT[c]}"]
        for j, m in enumerate(METRICS, start=1):
            txt, bb, ff = delta_cell(r(d, c, m), m)
            cells.append(txt)
            if bb:
                bold.add((len(rows), j))
            if ff:
                fill[(len(rows), j)] = ff
        rows.append(cells)
TABLE("지표 5개의 베이스라인 대비 Δ (시드 3개 평균)", "results/aggregated/tables/results.csv",
      ["테스트셋 · 구성"] + [MET[m] for m in METRICS], rows, [3.4, 2.4, 2.4, 2.4, 2.4, 2.4], bold=bold, fill=fill, size=8,
      note=LEGEND + " PSNR 계열은 dB, LPIPS는 낮을수록 좋으므로 음수가 개선이다.")
P("학습한 모든 구성(B′ 포함)에서 PSNR(Y)·SSIM(Y)·에지 PSNR이 올랐고, B′를 뺀 구성은 PSNR(RGB)도 올랐다. 반면 LPIPS는 모든 "
  "학습 구성에서 평균 Δ가 양수, 즉 나빠졌다. B′를 뺀 구성은 그 폭이 작았다. B′는 PSNR(Y)는 높지만 PSNR(RGB)가 "
  f"{rng([r(d, 'Bp', 'psnr_rgb').delta for d in DATASETS], '.2f')} dB로 크게 떨어지고 LPIPS도 가장 많이 나빠졌다.")
FIGURE(fig_delta_bars(), 16.0, "구성별 PSNR(Y) Δ — 테스트셋 4개 비교",
       "results/aggregated/tables/results.csv의 delta·seed_delta_std (집계 산출물이 아니라 보고서 생성 스크립트로 그린 그래프)", kind="그래프")
H("6.2 Ablation: 각 개선의 기여 분리", 2)
contrasts = ["A_rgb_context", "A_y_context", "B_alignment", "B_input_capacity", "B_total", "AB_total", "C_total"]
rows, bold, fill = [], set(), {}
for i, k in enumerate(contrasts):
    cells = [abl[abl.contrast == k].description.iloc[0]]
    for j, d in enumerate(DATASETS, start=1):
        x = a(d, k, "psnr_y")
        txt, bb, ff = delta_cell(x, "psnr_y")
        cells.append(f"{txt} ±{x.seed_delta_std:.3f}")
        if bb:
            bold.add((i, j))
        if ff:
            fill[(i, j)] = ff
    rows.append(cells)
T_ABL = TABLE("Ablation 분해 (PSNR(Y) Δ, dB, ± 시드별 Δ 표준편차)", "results/aggregated/tables/ablation.csv",
      ["비교"] + DATASETS, rows, [5.6, 2.45, 2.45, 2.45, 2.45], bold=bold, fill=fill, size=8, note=LEGEND)
P(f"**A (에지 손실)**: RGB 맥락(+A − 베이스라인)에서는 네 테스트셋 모두 평균 Δ가 양수였지만, {', '.join(A_RGB_SPLIT)}에서는 시드 사이에 "
  f"부호가 갈렸다. Y 맥락(+A+B − +B)에서는 네 테스트셋 모두 세 시드가 같은 음수였다. 즉 에지 손실의 효과는 어떤 모델 위에 얹느냐에 따라 "
  f"방향이 바뀌며, Y 채널 모델 위에서는 PSNR(Y)를 낮춘다.")
P(f"**B (Y 채널 처리)**: 목표-지표 정렬 효과(B′ − 베이스라인)는 {rng([a(d, 'B_alignment', 'psnr_y').delta for d in DATASETS])} dB로 "
  f"모두 양수였고, 입력·용량 효과(+B − B′)는 {rng([a(d, 'B_input_capacity', 'psnr_y').delta for d in DATASETS])} dB로 모두 음수였다. "
  f"B의 이득은 학습 목표를 평가 지표와 같은 Y 채널에 맞춘 데서 왔고, Y 1채널 입력과 파라미터 {P_CUT}% 감소는 PSNR(Y)를 조금 깎았다.")
P(f"**C (전역 잔차)**: 단독 효과(+C − 베이스라인)는 {rng([a(d, 'C_total', 'psnr_y').delta for d in DATASETS])} dB로 다섯 구성 중 가장 컸다.")
H("6.3 시드 일관성과 영상별 분포", 2)
rows, bold, fill = [], set(), {}
for d in DATASETS:
    for c in TRAINED:
        x = r(d, c, "psnr_y")
        sv = seed_vals(d, c, "psnr_y")
        rows.append([f"{d} · {CFG_SHORT[c]}", *[fd(v) for v in sv], fd(x.delta), f"{x.seed_delta_std:.3f}",
                     "예" if x.delta_sign_consistent else "아니오", "예" if x.delta_exceeds_seed_delta_std else "아니오"])
        if robust(x):
            fill[(len(rows) - 1, 4)] = IMPROVE_FILL
            bold.add((len(rows) - 1, 4))
TABLE("시드별 PSNR(Y) Δ (dB)", "results/aggregated/tables/seed_deltas.csv, results.csv",
      ["테스트셋 · 구성", "시드 0", "시드 1", "시드 2", "평균 Δ", "시드별 Δ 표준편차", "부호 일치", "Δ > 표준편차"],
      rows, [3.0, 1.75, 1.75, 1.75, 1.75, 2.3, 1.6, 1.9], bold=bold, fill=fill, size=8)
P("같은 시드끼리 짝지은 Δ로 보면, 제안 구성 +B와 +C, B′는 네 테스트셋 모두 세 시드의 Δ가 양수이고 평균 Δ가 시드 흔들림보다 컸다. "
  "+A는 작은 테스트셋(Set5·Set14)에서 시드에 따라 방향이 갈려 효과를 단정하기 어렵다.")
FIGURE(asset(FIG / "per_image_delta_distribution_BSD100.png"), 12.5, "BSD100 영상별 PSNR(Y) Δ 분포 (점 하나 = 영상 하나의 시드 평균 Δ, 숫자 = 베이스라인보다 나아진 영상 비율)",
       "results/aggregated/figures/per_image_delta_distribution_BSD100.png", kind="그래프")
FIGURE(asset(FIG / "per_image_delta_distribution_Urban100.png"), 12.5, "Urban100 영상별 PSNR(Y) Δ 분포",
       "results/aggregated/figures/per_image_delta_distribution_Urban100.png", kind="그래프")
P("영상별 Δ 분포를 보면 개선은 일부 영상에 몰린 것이 아니라 테스트셋 대부분의 영상에서 나타났다. 다만 구성에 따라 "
  f"{'·'.join(NEG_DATASETS)}에는 시드 평균 Δ가 음수인 영상도 있어(예: +A의 BSD100 {CASE_A_F.image_id}, "
  f"{CASE_A_F.mean_delta:+.3f} dB), 테스트셋 평균만으로 개별 영상의 효과를 판단할 수는 없다.")
H("6.4 B 계열의 RGB 복원 전후 차이", 2)
rows = []
for c in ["B", "AB"]:
    for d in DATASETS:
        g = bdiag[(bdiag.dataset == d) & (bdiag.config_id == c)].iloc[0]
        rows.append([f"{d} · {CFG_SHORT[c]}", f"{g.mean_psnr_y_pre_rgb:.4f}", f"{g.mean_psnr_y:.4f}", f"{g.diff_pre_minus_post:+.4f}"])
T_BDIAG = TABLE("B 계열의 RGB 복원 전·후 PSNR(Y) (dB, 시드 3개 평균)", "results/aggregated/tables/b_pre_rgb_diagnostics.csv",
      ["테스트셋 · 구성", "RGB 복원 전 (Y로 직접 평가)", "RGB 복원 후 (공통 평가 경로)", "차이 (전 − 후)"], rows,
      [3.4, 4.2, 4.2, 3.2], size=8.5)
P(f"B 계열은 복원한 Y를 Cb·Cr와 합쳐 RGB로 되돌린 뒤 다시 Y를 계산해 평가하므로, 자르기·양자화 과정에서 Y 값이 조금 바뀐다. "
  f"그 차이는 최대 {PRE_RGB_MAX:.4f} dB로, 구성 간 Δ에 비해 무시할 수 있는 크기다. 결과 표에는 모든 구성이 같은 평가 경로(RGB 복원 후)로 "
  f"잰 값만 쓴다.")

# ---------- 7. 정성 평가와 분석
H("7. 정성 평가와 분석", 1)
H("7.1 제안 구성의 선정: +B", 2)
P(f"제안 구성은 '채택한 개선을 모두 켠 구성'이다. +B는 네 테스트셋 모두 +A+B보다 PSNR(Y)가 높았고, B 위에 A를 더하면 네 테스트셋 "
  f"모두 세 시드가 같은 방향으로 PSNR(Y)가 내려갔다(표 {T_ABL}). 그래서 A는 채택하지 않았다. +C는 숫자로는 가장 높지만 탐색 개선으로 단독 "
  f"효과만 검증했고, 승격하지 않아 A·B와의 조합은 실행하지 않았으므로 채택 대상이 아니다. 따라서 채택한 개선은 B 하나이고, 제안 구성은 "
  f"+B다.")
H("7.2 B의 효과는 어디에서 왔는가", 2)
P("B′ 분해(6.2절)는 B의 이득이 '색 공간을 바꿔서'가 아니라 '학습 목표를 평가 지표에 맞춰서' 생겼음을 보여 준다. 평가 지표가 Y 채널이므로, "
  "RGB L1로 학습하면 모델 용량 일부가 지표에 반영되지 않는 색차 오차를 줄이는 데 쓰였을 수 있고, "
  "손실을 Y에서 계산하면 그 용량이 Y 복원에 더 쓰인 것으로 볼 수 있다. 반면 +B의 입력·용량 효과는 PSNR(Y)를 조금 낮췄는데, 색차 채널이 가진 "
  "경계 정보를 쓰지 못한 것과 파라미터가 줄어든 것이 함께 작용했다고 볼 수 있다. 다만 B − B′에는 두 변화가 섞여 있고 둘을 나눠 확인하지는 않았다.")
P("B′는 정렬 효과만 가진 구성이라 PSNR(Y)는 +B보다 높지만, 색차를 전혀 감독하지 않아 PSNR(RGB)와 LPIPS가 크게 나빠지고 비교 그림에서 "
  "거의 흑백으로 보인다. +B는 색차를 bicubic 경로로 처리하므로 이 문제가 없다. 이 차이 때문에 B − B′ 분해는 PSNR(Y)에서만 해석하고, "
  "PSNR(RGB)·LPIPS에는 색차 감독 유무의 효과가 섞인다.")
H("7.3 에지 손실(A)이 기대만큼 작동하지 않은 이유", 2)
P(f"진단에서는 에지 오차가 크다는 근거가 분명했지만, 에지 손실은 기대한 방식으로 작동하지 않았다. RGB 맥락에서 에지 PSNR Δ"
  f"({rng([a(d, 'A_rgb_context', 'edge_psnr').delta for d in DATASETS])} dB)는 네 테스트셋 모두 전체 PSNR(Y) Δ보다 작았다. 에지 영역을 "
  f"특별히 더 개선했다는 근거는 없고, 화면 전체가 조금씩 나아진 것에 가깝다. Y 맥락(+A+B − +B)에서는 에지 PSNR마저 네 테스트셋 모두 "
  f"세 시드가 같은 방향으로 떨어졌다({rng([a(d, 'A_y_context', 'edge_psnr').delta for d in DATASETS])} dB).")
P(f"원인은 실험으로 확인하지 않았다. 가능한 설명은 두 가지다. 첫째, λ = {LAM}은 RGB 모델로 한 λ 파일럿 실행에서 정했으므로, 정규화된 "
  f"Y 한 채널에서 계산하는 손실과는 크기 비율이 맞지 않았을 수 있다. 둘째, Sobel 차이 항은 LR 영상에 정보가 없는 고주파 기울기까지 HR 영상에 "
  f"맞추도록 밀어붙인다. 그 결과 L1이 찾는 평균적인 답에서 벗어날 수 있다. Y 채널 모델에 맞춘 λ 재탐색은 수행하지 않았다.")
H("7.4 전역 잔차(C)의 결과", 2)
P("+C는 네 테스트셋 모두 PSNR(Y)·PSNR(RGB)·에지 PSNR·SSIM(Y)의 Δ가 모든 시드에서 양수였다. 학습 곡선에서도 첫 에폭부터 손실이 "
  "낮아, bicubic 경로가 저주파를 제공해 네트워크의 부담을 줄인다는 설계와 맞는다. 그러나 LPIPS는 네 테스트셋 모두 시드 0에서만 "
  "개선되고 시드 1·2에서는 나빠졌다. 사례 그림은 모두 시드 0으로 만들었으므로, 그림에서 보이는 지각 품질을 다른 시드까지 일반화하기 "
  "어렵다. 승격하지 않았기 때문에 A·B와 조합했을 때 효과가 더해지는지는 검증하지 못했다.")
H("7.5 PSNR과 지각 품질(LPIPS)의 상충", 2)
P("B′를 제외한 학습 구성에서 PSNR 계열 지표는 오르고 LPIPS는 조금 나빠졌다. B′는 색차를 감독하지 않아 PSNR(RGB)·LPIPS가 크게 나빠졌다(7.2절). L1 손실은 가능한 HR 영상들의 '중앙값'에 가까운 답을 내므로 "
  "화소 오차는 줄지만 질감이 매끄러워지기 쉽다. 개선 구성들이 화소 오차를 더 줄이는 방향으로 학습되면서 이런 경향이 조금 강해졌다고 볼 수 "
  "있다. 이 프로젝트의 주 지표는 PSNR(Y)·SSIM(Y)이므로 제안 구성 선정은 그 기준을 따랐지만, 지각 품질이 중요하다면 다른 결론이 나올 수 있다.")
H("7.6 해석상 주의점", 2)
B(f"**B에는 세 가지 변화가 함께 들어 있다.** 색 공간 변경, 용량 감소(약 {P_CUT}%), 목표-지표 정렬이다. 이를 통제 구성 B′로 나눠 보였다(6.2절).")
B("**A와 C는 둘 다 고주파 복원을 유도하므로 효과가 겹칠 수 있다.** C를 승격하지 않아 +A+C는 실행하지 않았고, 겹침 정도는 확인하지 못했다.")
B(f"**에지 손실이 강하면 전체 PSNR(Y)을 깎을 수 있다.** Y 맥락에서 +A가 PSNR(Y)를 낮춘 결과가 그 예다(λ = {LAM}).")
B(f"**B 계열은 RGB로 되돌리는 과정에서 Y 값이 일부 바뀐다.** 차이는 최대 {PRE_RGB_MAX:.4f} dB로 결론에 영향을 주지 않는다(표 {T_BDIAG}).")
B("**C의 강의 개념은 '보간 + 주파수 대역 분리'다.** 열화 모델의 안티에일리어싱은 표본화 정리와 연결되며, 최하위 영상의 줄무늬를 어떤 구성도 "
  "복원하지 못한 이유를 설명한다(5.3절).")

# ---------- 8. 결론
H("8. 결론과 한계", 1)
H("8.1 결론", 2)
B("베이스라인 ESPCN의 약점을 진단해 에지 영역 오차, Y 채널 집중, 고주파 에너지 부족 세 가지를 찾고, 각각을 공간 필터링·색 공간 변환·"
  "보간과 대역 분리라는 강의 개념으로 고치는 개선 A·B·C를 만들었다.")
B(f"모든 구성을 같은 공정 비교 조건으로 시드 3개씩 {N_RUNS}개 실행했고, 학습한 모든 구성이 네 테스트셋에서 베이스라인보다 PSNR(Y)가 높았다.")
B(f"제안 구성은 +B다. PSNR(Y) Δ {b_rng} dB가 네 테스트셋 모두 시드 흔들림보다 컸고, 통제 구성 B′로 그 이득이 목표-지표 정렬에서 왔음을 분리했다.")
B("에지 손실은 모델 맥락에 따라 효과의 방향이 바뀌어 채택하지 않았고, 전역 잔차는 단독으로 가장 높았지만 조합은 검증하지 않았다.")
H("8.2 한계와 향후 과제", 2)
B("시드 3개는 작은 테스트셋(Set5 5장, Set14 14장)에서 시드 흔들림을 충분히 줄이지 못했다.")
B("ESPCN은 파라미터가 수만 개인 작은 모델이라 개선 폭이 수십분의 1 dB 수준이다. 더 큰 모델에서도 같은 방향이 유지되는지는 확인하지 않았다.")
B("C를 승격하지 않아 A·B·C 조합 효과는 알 수 없다. +B+C는 이번 결과로 보면 가장 먼저 실행해 볼 만한 조합이다.")
B("에지 손실의 λ는 RGB 모델 기준으로 한 번 정했다. Y 채널 모델에 맞춘 λ 재탐색은 향후 과제다.")
B("안티에일리어싱으로 사라진 고주파는 손실·구조 개선으로 되살릴 수 없다. 지각 품질을 높이려면 지각 손실·적대적 학습처럼 다른 접근이 필요하다.")

# ---------- 부록
H("부록", 1).paragraph_format.page_break_before = True
H("A. 실행 목록과 추적성", 3)
P(f"이 보고서의 모든 수치는 동결 태그 `{FREEZE}`의 `results/aggregated/`(집계 산출물)와 `results/runs/`(실행 기록)에서 나왔다. "
  "실행 ID는 '코드 커밋-구성-시드' 형식이다. 아래 명령으로 표의 모든 수치가 실행 ID로 거슬러 올라가는지, 집계 산출물이 동결 태그와 "
  "같은지 확인할 수 있다.")
P(f"`python scripts/verify_snapshot.py --freeze-tag {FREEZE}`", indent=0.6)
run_rows = []
for rid in manifest["run_ids"]:
    commit, cfg, seed = re.match(r"^([0-9a-f]{40})-(.+)-s(\d+)$", rid).groups()
    run_rows.append([CFG.get(cfg, cfg), seed, commit[:12], rid])
TABLE("실행 목록 (manifest.json)", "results/aggregated/manifest.json", ["구성", "시드", "커밋", "실행 ID"], run_rows,
      [2.6, 1.0, 2.4, 10.0], size=7.5)
H("B. 재현 방법", 3)
B("실행: `notebooks/`의 Colab 노트북이 브랜치를 가져와 데이터를 준비하고 `scripts/run_experiment.py`로 구성·시드별 실행을 한 뒤 실행 기록을 커밋한다.")
B("집계: `python scripts/aggregate_results.py`가 main에 병합된 실행 기록만 읽어 `results/aggregated/`의 표와 그림을 만든다(동결 후에는 다시 만들지 않음).")
B("보고서: `python report/build_report.py . report/out`가 집계 산출물에서 이 문서를 만든다. 본문의 주장은 스크립트 안의 assert로 데이터와 대조된다.")
H("C. 라이브 데모", 3)
P("같은 동결 스냅샷의 체크포인트로 Bicubic 하한 / 베이스라인 / 제안 구성(+B)을 3분할로 보여 주는 데모를 만들었다(`demo/app.py`, "
  "`scripts/run_demo.py`, 노트북 03). 대표 LR 영상이나 업로드한 사진을 쓸 수 있고, 같은 확대 영역을 함께 표시한다. CUDA가 없으면 CPU로 "
  "자동 전환하며, 실제로 쓴 실행 ID와 장치를 `demo_record.json`에 남긴다. Colab T4와 CPU 모두에서 실행을 확인했다.")
H("D. 본문에 싣지 않은 그림", 3)
n_case = len([f for f in manifest["figures"] if f.startswith("case_study_")])
P(f"집계 산출물에는 사례 영상 그림 {n_case}장(구성 5개 × 테스트셋 4개 × 성공·실패 × 비교·오차 지도)과 대표 영상 그림 "
  f"{len([f for f in manifest['figures'] if f.startswith(('comparison_', 'error_maps_'))])}장이 있다. 본문에 싣지 않은 그림은 "
  "`results/aggregated/figures/`에서 볼 수 있으며, 선정 기준과 실행 ID는 `case_studies.csv`와 `manifest.json`에 있다.")
H("E. 역할 분담", 3)
TABLE("역할 분담", "docs/03-plan.md", ["팀원", "1~2주차 구현", "3주차 이후 실행·분석·정리"],
      [["고용민", "공용 규칙(색 변환·bicubic·시드), 데이터 준비·샘플러, 평가(후처리·지표), 구성 스키마, 학습 엔진·실행 스크립트, "
                  "파일럿 진단 실행(공동)",
        "공정 비교 조건 고정안 작성, Bicubic 하한, +A·+A+B 실행과 A 분석, 집계·사례 그림, 동결 스냅샷 검증, 보고서·발표 자료"],
       ["차가원", "ESPCN 베이스라인 모델, L1 손실, 진단 모듈, 모델 스위치 B·C, 손실 스위치 A·B·B′, 파일럿 진단 실행(공동)",
        "에폭 파일럿, 공정 비교 조건 승인, 베이스라인·+B·B′·+C 실행, B 분해와 C 분석, 라이브 데모"]],
      [2.0, 6.75, 6.75], size=9)

# ---------------------------------------------------------------- 저장
out_path = OUT / DOCX_NAME
doc.save(out_path)
print(f"saved {out_path}")
print(f"figures={_counter['그림']} graphs={_counter['그래프']} tables={_counter['표']}")
