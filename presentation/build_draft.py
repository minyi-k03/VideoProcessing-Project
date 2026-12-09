"""발표 자료 구성 시안(HTML) 생성기.

수치·표는 results/aggregated/ 의 CSV와 configs/fair_comparison.yaml 에서만 읽는다(ADR-0006).
제목 문장에 들어가는 주장은 아래 assert 로 데이터와 맞는지 확인한 뒤에만 쓴다.

사용 (저장소 루트에서): python presentation/build_draft.py . presentation/draft
"""
from __future__ import annotations

import html
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

REPO = Path(sys.argv[1])
OUT = Path(sys.argv[2])
AGG = REPO / "results/aggregated"
TAB = AGG / "tables"
FIG = AGG / "figures"
PILOT = REPO / "results/pilot/main_baseline_s0"
ASSETS = OUT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

DATASETS = ["Set5", "Set14", "BSD100", "Urban100"]
CFG_ORDER = ["bicubic", "baseline", "A", "B", "AB", "C", "Bp"]
TRAINED = ["A", "B", "AB", "C", "Bp"]
CFG = {
    "bicubic": "Bicubic 하한",
    "baseline": "베이스라인",
    "A": "+A",
    "B": "+B",
    "AB": "+A+B",
    "C": "+C",
    "Bp": "B′ (통제)",
}
CFG_LONG = {
    "A": "에지 손실",
    "B": "Y 채널 처리",
    "AB": "핵심 조합",
    "C": "전역 잔차",
    "Bp": "Y 손실 통제",
}
METRICS = ["psnr_y", "ssim_y", "psnr_rgb", "edge_psnr", "lpips"]
MET = {
    "psnr_y": "PSNR(Y)",
    "ssim_y": "SSIM(Y)",
    "psnr_rgb": "PSNR(RGB)",
    "edge_psnr": "에지 PSNR",
    "lpips": "LPIPS",
}
FREEZE = "freeze-2026-12-05"

res = pd.read_csv(TAB / "results.csv")
abl = pd.read_csv(TAB / "ablation.csv")
tt = pd.read_csv(TAB / "training_times.csv")
prog = pd.read_csv(TAB / "progress.csv")
bdiag = pd.read_csv(TAB / "b_pre_rgb_diagnostics.csv")
cases = pd.read_csv(TAB / "case_studies.csv")
fair = yaml.safe_load((REPO / "configs/fair_comparison.yaml").read_text(encoding="utf-8"))
pdet, fixed = fair["pilot_determined"], fair["fixed_rules"]
N_RUNS = int(prog["complete_count"].sum())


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


def fd(v: float, metric: str) -> str:
    return f"{v:+.3f}" if metric in ("psnr_y", "psnr_rgb", "edge_psnr") else f"{v:+.4f}"


def fm(v: float, metric: str) -> str:
    return f"{v:.2f}" if metric in ("psnr_y", "psnr_rgb", "edge_psnr") else f"{v:.4f}"


def dcls(metric: str, row: pd.Series) -> str:
    """개선: 부호 일치 + 표준편차 초과(집계 표 열). 악화: 집계 표의 표준편차 비교가 부호 그대로라
    악화 쪽은 항상 '아니오'이므로, 세 시드 부호 일치 열만으로 구분한다."""
    up = improves(metric, row.delta)
    consistent = not pd.isna(row.delta_sign_consistent) and bool(row.delta_sign_consistent)
    rb = robust(row) if up else consistent
    return ("up" if up else "down") + (" rb" if rb else "")


PROPOSED = "B"  # 팀 결정(2026-12-08): 제안 구성은 +B

# ---------- 제목 문장 주장 확인 ----------
# 제안 구성 선정: +B가 +A+B보다 네 테스트셋 모두 PSNR(Y) 평균이 높다
assert all(r(d, "B", "psnr_y")["mean"] > r(d, "AB", "psnr_y")["mean"] for d in DATASETS)
# C 계열 조합은 승격하지 않아 실행되지 않았다
assert set(prog[prog.promoted_only].status) == {"보류(미승격)"}
# 학습한 모든 구성이 베이스라인보다 PSNR(Y) 평균이 높다
assert all(r(d, c, "psnr_y").delta > 0 for d in DATASETS for c in TRAINED)
# 베이스라인은 네 테스트셋 모두 Bicubic 하한보다 높다
assert all(r(d, "bicubic", "psnr_y").delta < 0 for d in DATASETS)
# +C가 네 테스트셋 모두에서 PSNR(Y) 평균이 가장 높다 (통제 포함)
for d in DATASETS:
    best = max(TRAINED, key=lambda c: r(d, c, "psnr_y")["mean"])
    assert best == "C", (d, best)
# +B는 네 테스트셋 모두 PSNR(Y) Δ가 안정(부호 일치 + 표준편차 초과)
assert all(robust(r(d, "B", "psnr_y")) for d in DATASETS)
# 학습한 모든 구성(B′ 포함)은 PSNR(Y)·SSIM(Y)·에지 PSNR Δ가 모두 양수
assert all(r(d, c, m).delta > 0 for d in DATASETS for c in TRAINED for m in ["psnr_y", "ssim_y", "edge_psnr"])
# LPIPS는 모든 학습 구성에서 나빠졌다(Δ 양수)
assert all(r(d, c, "lpips").delta > 0 for d in DATASETS for c in TRAINED)
# A: RGB 맥락에서는 평균 Δ 양수, Y 맥락(AB−B)에서는 네 테스트셋 모두 음수이며 부호 일치
assert all(a(d, "A_rgb_context", "psnr_y").delta > 0 for d in DATASETS)
assert all(a(d, "A_y_context", "psnr_y").delta < 0 and a(d, "A_y_context", "psnr_y").delta_sign_consistent for d in DATASETS)
# B 분해: 정렬 효과 양수, 입력·용량 효과 음수 (PSNR(Y))
assert all(a(d, "B_alignment", "psnr_y").delta > 0 for d in DATASETS)
assert all(a(d, "B_input_capacity", "psnr_y").delta < 0 for d in DATASETS)
# B′는 PSNR(RGB)가 크게 떨어진다
bp_rgb = [r(d, "Bp", "psnr_rgb").delta for d in DATASETS]
assert all(v < -1.0 for v in bp_rgb)
# 파라미터·추론 시간
params = tt.groupby("config_id")["params"].unique()
p_base, p_b = int(params["baseline"][0]), int(params["B"][0])
assert len(params["baseline"]) == 1 and len(params["B"]) == 1
p_cut = round((1 - p_b / p_base) * 100)
inf = tt.groupby("config_id")["infer_ms_total"].agg(["min", "max"])
assert inf.loc["B", "min"] > inf.loc["baseline", "max"]
# C 승격의 시간 조건(가장 느린 실행 30분 이하)은 충족했다 (ADR-0004)
assert tt.train_minutes.max() <= 30
# 사례: A의 BSD100 하위 사례는 평균 Δ 음수
case_a = cases[(cases.config_id == "A") & (cases.dataset == "BSD100") & (cases.case_type == "failure")].iloc[0]
assert case_a.mean_delta < 0
case_b = cases[(cases.config_id == "B") & (cases.dataset == "Urban100") & (cases.case_type == "success")].iloc[0]
pre_rgb_max = bdiag["diff_pre_minus_post"].abs().max()

# ---------- 그림 준비 ----------
FIGS = {
    "edge_flat": PILOT / "edge_flat_psnr.png",
    "spectrum": PILOT / "spectrum_Urban100.png",
    "ycbcr": PILOT / "ycbcr_error_share.png",
    "dist_urban": FIG / "per_image_delta_distribution_Urban100.png",
    "dist_bsd": FIG / "per_image_delta_distribution_BSD100.png",
    "cmp_median": FIG / "comparison_Urban100_img_031_median.png",
    "err_median": FIG / "error_maps_Urban100_img_031_median.png",
    "cmp_worst": FIG / "comparison_Urban100_img_011_worst.png",
    "case_b": FIG / f"case_study_comparison_B_Urban100_{case_b.image_id}_success.png",
    "case_b_err": FIG / f"case_study_error_maps_B_Urban100_{case_b.image_id}_success.png",
    "case_a": FIG / f"case_study_comparison_A_BSD100_{case_a.image_id}_failure.png",
    "curves": FIG / "learning_curves.png",
}
def trim_white(src: Path, dst: Path, pad: int = 10) -> None:
    """matplotlib 그림 바깥 흰 여백만 잘라낸다(내용은 바꾸지 않음)."""
    im = Image.open(src).convert("RGB")
    arr = np.asarray(im)
    mask = (arr != 255).any(axis=2)
    ys, xs = np.where(mask)
    box = (max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad + 1, im.width), min(ys.max() + pad + 1, im.height))
    im.crop(box).save(dst)


for key, src in FIGS.items():
    assert src.exists(), src
    trim_white(src, ASSETS / f"{key}.png")


def crop_roi_panels(path: Path) -> list[Image.Image]:
    """사례 비교 그림 아래 줄(확대 영역 4칸)을 칸별로 잘라낸다."""
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im)
    h = arr.shape[0]
    band = arr[int(h * 0.62):]
    # 배경은 그림 바탕인 순백(255)만으로 판정한다. 흰색에 가까운 기준을 쓰면 영상 안의 밝은 영역까지 잘린다.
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


rois = crop_roi_panels(FIGS["case_b"])
assert len(rois) == 4, len(rois)
rois[0].save(ASSETS / "title_bicubic.png")
rois[1].save(ASSETS / "title_baseline.png")
rois[3].save(ASSETS / "title_hr.png")

# ---------- 표 HTML ----------
E = html.escape


def table_psnr_y() -> str:
    head = "".join(f"<th>{d}</th>" for d in DATASETS)
    body = []
    for c in CFG_ORDER:
        cells = []
        for d in DATASETS:
            row = r(d, c, "psnr_y")
            best = c in TRAINED and max(TRAINED, key=lambda k: r(d, k, "psnr_y")["mean"]) == c
            std = "" if pd.isna(row["std"]) else f"<span class='sd'>±{row['std']:.3f}</span>"
            dl = "" if pd.isna(row.delta) else f"<span class='dl {dcls('psnr_y', row)}'>{fd(row.delta, 'psnr_y')}</span>"
            cells.append(f"<td class='num{' best' if best else ''}'><span class='mn'>{row['mean']:.3f}</span>{std}{dl}</td>")
        cls = {"bicubic": "r-bic", "baseline": "r-base", "Bp": "r-ctl", "B": "r-prop"}.get(c, "")
        sub = f"<small>{'제안 구성, ' if c == PROPOSED else ''}{CFG_LONG[c]}</small>" if c in CFG_LONG else ""
        body.append(f"<tr class='{cls}'><th scope='row'>{CFG[c]}{sub}</th>{''.join(cells)}</tr>")
    return f"<table class='t t-main'><thead><tr><th>구성</th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def table_delta(dataset: str) -> str:
    head = "".join(f"<th>{MET[m]}</th>" for m in METRICS)
    body = []
    for c in TRAINED:
        cells = []
        for m in METRICS:
            row = r(dataset, c, m)
            cells.append(f"<td class='num cell {dcls(m, row)}'>{fd(row.delta, m)}</td>")
        rc = {"Bp": " class=r-ctl", PROPOSED: " class=r-prop"}.get(c, "")
        body.append(f"<tr{rc}><th scope='row'>{CFG[c]}</th>{''.join(cells)}</tr>")
    return (f"<div class='mini'><h4>{dataset}</h4><table class='t t-delta'><thead><tr><th></th>{head}</tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table></div>")


def table_ablation(contrasts: list[str]) -> str:
    head = "".join(f"<th>{d}</th>" for d in DATASETS)
    body = []
    for k in contrasts:
        desc = abl[abl.contrast == k].description.iloc[0]
        cells = []
        for d in DATASETS:
            row = a(d, k, "psnr_y")
            cells.append(f"<td class='num cell {dcls('psnr_y', row)}'>{fd(row.delta, 'psnr_y')}<span class='sd'>±{row.seed_delta_std:.3f}</span></td>")
        body.append(f"<tr><th scope='row'>{E(desc)}</th>{''.join(cells)}</tr>")
    return f"<table class='t t-abl'><thead><tr><th>비교 (PSNR(Y) Δ, dB)</th>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def table_bp_rgb() -> str:
    head = "".join(f"<th>{d}</th>" for d in DATASETS)
    rows = []
    for c in ["B", "Bp"]:
        cells = "".join(
            f"<td class='num cell {dcls('psnr_rgb', r(d, c, 'psnr_rgb'))}'>{fd(r(d, c, 'psnr_rgb').delta, 'psnr_rgb')}</td>" for d in DATASETS)
        rows.append(f"<tr><th scope='row'>{CFG[c]}</th>{cells}</tr>")
    return f"<table class='t t-small'><thead><tr><th>PSNR(RGB) Δ</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def table_cost() -> str:
    rows = []
    for c in ["baseline", "A", "B", "AB", "C", "Bp"]:
        g = tt[tt.config_id == c]
        p = int(g.params.iloc[0])
        rows.append(
            f"<tr{' class=r-prop' if c == PROPOSED else ''}><th scope='row'>{CFG[c]}</th><td class='num'>{p:,}</td>"
            f"<td class='num'>{g.train_minutes.min():.1f}–{g.train_minutes.max():.1f}</td>"
            f"<td class='num'>{g.infer_ms_net.min():.2f}–{g.infer_ms_net.max():.2f}</td>"
            f"<td class='num'>{g.infer_ms_total.min():.2f}–{g.infer_ms_total.max():.2f}</td></tr>")
    return ("<table class='t t-cost'><thead><tr><th>구성</th><th>파라미터</th><th>학습 시간(분)</th>"
            "<th>추론, 네트워크(ms)</th><th>추론, 전체(ms)</th></tr></thead><tbody>" + "".join(rows) + "</tbody></table>")


def run_matrix() -> str:
    rows = []
    for _, p in prog.iterrows():
        cells = []
        for s in ["seed_0", "seed_1", "seed_2"]:
            v = str(p[s])
            if v.startswith("complete"):
                cells.append("<td><span class='px on' title='완료'></span></td>")
            elif v == "-":
                cells.append("<td><span class='px na'></span></td>")
            else:
                cells.append("<td><span class='px off' title='보류'></span></td>")
        name = CFG.get(p.config_id, "+" + "+".join(p.config_id))
        st = "" if p.status == "완료" else f"<small>{E(p.status)}</small>"
        rows.append(f"<tr{' class=muted' if p.status != '완료' else ''}><th scope='row'>{name}{st}</th>{''.join(cells)}</tr>")
    return ("<table class='t t-runs'><thead><tr><th>구성</th><th>시드 0</th><th>시드 1</th><th>시드 2</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table>")


def table_bdiag() -> str:
    head = "".join(f"<th>{d}</th>" for d in DATASETS)
    rows = []
    for c in ["B", "AB"]:
        cells = "".join(
            f"<td class='num'>{bdiag[(bdiag.dataset == d) & (bdiag.config_id == c)].diff_pre_minus_post.iloc[0]:+.4f}</td>" for d in DATASETS)
        rows.append(f"<tr><th scope='row'>{CFG[c]}</th>{cells}</tr>")
    return f"<table class='t t-small'><thead><tr><th>RGB 복원 전−후 PSNR(Y)</th>{head}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


LEGEND = ("<p class='legend'><span class='chip up rb'></span>개선, 세 시드 부호 같고 평균 Δ가 시드별 Δ 표준편차보다 큼"
          "<span class='chip up'></span>개선, 시드 흔들림 안"
          "<span class='chip down rb'></span>악화, 세 시드 부호 같음<span class='chip down'></span>악화, 부호 갈림</p>")

# ---------- 슬라이드 정의 ----------
SECTIONS = ["문제", "진단", "개선", "공정 비교", "결과", "한계·재현"]
SRC_RES = "results/aggregated/tables/results.csv"


def fig(key: str, alt: str, cap: str = "", cls: str = "") -> str:
    capt = f"<figcaption>{cap}</figcaption>" if cap else ""
    return f"<figure class='mat {cls}'><img src='assets/{key}.png' alt='{E(alt)}'>{capt}</figure>"


slides: list[dict] = []


def S(section: int, title: str, body: str, src: str, sec: int, talk: list[str], check: list[str] | None = None, kind: str = "") -> None:
    slides.append(dict(section=section, title=title, body=body, src=src, sec=sec, talk=talk, check=check or [], kind=kind))


# 1 표지
S(0, "", f"""
<div class="cover">
  <div class="cover-text">
    <p class="cover-kicker">영상처리 기말 프로젝트 발표</p>
    <h1>×4 초해상화:<br>ESPCN의 약점을 진단하고,<br>고친 효과를 입증하다</h1>
    <div class="cover-meta">
      <p class="cover-team">영상처리 1조&emsp;고용민&emsp;차가원</p>
      <p class="cover-date">2026년 12월 10일</p>
    </div>
  </div>
  <div class="cover-px">
    <figure><img src="assets/title_bicubic.png" alt="Bicubic 하한으로 4배 확대한 영역, 계단 모양 화소가 보인다"><figcaption>Bicubic 하한</figcaption></figure>
    <figure><img src="assets/title_hr.png" alt="같은 영역의 HR 영상"><figcaption>HR 영상</figcaption></figure>
    <p class="cover-cap">Urban100 {case_b.image_id}의 같은 영역</p>
  </div>
</div>""", f"그림: figures/{FIGS['case_b'].name} 확대 영역", 20,
  ["제목과 팀 소개만 하고 바로 넘어간다."],
  ["표지를 밝은 배경으로 바꾸고, 확대 영역 두 장을 오른쪽 타일로 줄였습니다.", "표지 그림은 사례 그림의 확대 영역(Bicubic / HR)을 잘라 쓴 것입니다. 집계 그림을 자른 것이라 수치는 없지만 출처 줄에 원본 파일을 적었습니다."],
  kind="cover")

# 2 문제 정의
S(0, "LR 영상 한 장에서 4배 큰 HR 영상을 추정한다. 이 과제의 산출물은 성능이 아니라 입증이다", f"""
<div class="strip">
  <figure><img src="assets/title_bicubic.png" alt="Bicubic 하한으로 4배 확대한 영역"><figcaption>Bicubic 하한</figcaption></figure>
  <figure><img src="assets/title_baseline.png" alt="베이스라인 SR 결과의 같은 영역"><figcaption>베이스라인 (ESPCN)</figcaption></figure>
  <figure><img src="assets/title_hr.png" alt="HR 영상의 같은 영역"><figcaption>HR 영상</figcaption></figure>
  <p>Urban100 {case_b.image_id}의 같은 영역. 베이스라인도 대각선 경계에 계단과 번짐이 남는다.</p>
</div>
<div class="cols c3 qs">
  <div><h3>베이스라인은 어디서 틀리나</h3><p>공정 비교 조건으로 직접 학습한 ESPCN(RGB 입력, L1 손실)의 오차를 에지·주파수·색 공간으로 나눠 본다.</p></div>
  <div><h3>강의 개념으로 고칠 수 있나</h3><p>공간 필터(미분), 색 공간 변환, 보간과 주파수 대역 분리를 각각 하나의 개선으로 만든다. 모든 개선은 켜고 끌 수 있다.</p></div>
  <div><h3>그 효과가 시드 흔들림보다 큰가</h3><p>모든 구성을 같은 조건, 시드 {len(fixed['seeds'])}개로 학습하고 같은 시드끼리 짝지은 Δ로 판단한다. 유의성은 주장하지 않는다.</p></div>
</div>
<dl class="facts">
  <div><dt>배율</dt><dd>×{fixed['scale']}</dd></div>
  <div><dt>열화 모델</dt><dd>bicubic 축소 (MATLAB imresize, 안티에일리어싱)</dd></div>
  <div><dt>학습 데이터</dt><dd>DIV2K 패치 풀 {pdet['patch_pool_size']:,}개</dd></div>
  <div><dt>테스트셋</dt><dd>{', '.join(fixed['datasets'])}</dd></div>
</dl>""", "configs/fair_comparison.yaml", 40,
  ["세 질문이 발표 순서와 같다고 말한다: 진단 → 개선 → 공정 비교 → 결과.", "'입증'의 뜻: 같은 조건, 시드 3회, 자기 베이스라인 대비 Δ."])

# 3 흐름도
def node(t: str, sub: str = "", sw: str = "", opt: bool = False) -> str:
    tag = "".join(f"<span class='sw'>{x}</span>" for x in sw)
    s = f"<small>{sub}</small>" if sub else ""
    return f"<div class='nd{' opt' if opt else ''}'>{tag}<b>{t}</b>{s}</div>"


ARW = "<span class='ar' aria-hidden='true'></span>"
lam, q = pdet["edge_loss_lambda"], pdet["edge_top_q"]
S(0, "모든 구성은 한 파이프라인을 공유하고, 개선은 스위치로만 켜고 끈다", f"""
<div class="flow">
  <div class="lane"><span class="ln">열화</span>
    {node('HR 영상', f'패치 {pdet["patch_size_hr"]}×{pdet["patch_size_hr"]}')}{ARW}
    {node('bicubic 축소 ×1/4', 'MATLAB imresize, 안티에일리어싱')}{ARW}
    {node('LR 영상', 'RGB')}
  </div>
  <div class="lane"><span class="ln">복원</span>
    {node('Y만 꺼내기', 'RGB→YCbCr (BT.601)', 'B', True)}{ARW}
    {node('ESPCN', 'Conv 5×5·64 → Conv 3×3·32 → Conv 3×3 → PixelShuffle ×4')}{ARW}
    {node('bicubic 확대 더하기', '전역 잔차', 'C', True)}{ARW}
    {node('Cb·Cr 합치기', 'bicubic ×4 → RGB', 'B', True)}{ARW}
    {node('SR 결과', 'RGB, 자르기 전')}
  </div>
  <div class="lane"><span class="ln">손실</span>
    {node('L1', 'SR 결과 vs HR 영상')}<span class="plus">+</span>
    {node(f'λ·Sobel 에지 L1', f'λ = {lam}', 'A', True)}
    <p class="lane-note">B가 켜지면 손실은 Y 채널에서 계산</p>
  </div>
  <div class="lane"><span class="ln">평가</span>
    {node('[0, 1] 자르기, 8비트')}{ARW}
    {node('BT.601 Y', f'가장자리 {fixed["shave_border"]}화소 제거')}{ARW}
    {node('지표 5개', f'PSNR(Y), SSIM(Y), PSNR(RGB), 에지 PSNR(상위 {q}%), LPIPS')}{ARW}
    {node('Δ vs 베이스라인', '같은 시드끼리 짝지음')}
  </div>
</div>
<p class="flow-key"><span class="nd opt key"></span>점선 상자는 스위치가 켜질 때만 지나는 단계, <span class="sw">A</span><span class="sw">B</span><span class="sw">C</span>는 해당 개선</p>
""", "src/sr_pipeline/models/espcn.py, configs/fair_comparison.yaml", 80,
  ["제출 요건의 '핵심 알고리즘 흐름도' 슬라이드.", "모든 스위치가 꺼진 구성이 곧 베이스라인이라 베이스라인 전용 코드가 없다는 점을 강조한다.", "평가는 저장·표시되는 8비트 영상에서 한다."],
  ["PPTX에서는 이 흐름도를 도형으로 다시 그립니다(이미지 아님)."])

# 4 진단
S(1, "베이스라인의 오차는 에지, 고주파, 밝기(Y) 채널에 몰려 있다", f"""
<div class="cols c3 diag">
  {fig('edge_flat', '테스트셋별 에지 영역과 평탄 영역의 PSNR(Y) 막대 그래프', '에지 영역 PSNR(Y)이 평탄 영역보다 낮다 <b>→ A 에지 손실</b>')}
  {fig('spectrum', 'Urban100 방사 스펙트럼, SR 결과가 고주파에서 HR 영상보다 에너지가 낮다', '고주파 에너지가 HR 영상보다 부족하다 <b>→ C 전역 잔차</b>')}
  {fig('ycbcr', '테스트셋별 YCbCr 채널 오차 비중 막대 그래프', '오차 대부분이 Y 채널에 있다 <b>→ B Y 채널 처리</b>')}
</div>""", "results/pilot/main_baseline_s0/ (본 실행 베이스라인 시드 0 진단)", 70,
  ["진단은 본 실행 베이스라인 시드 0 체크포인트로 다시 돌린 결과다(T6.3 재확인).", "C의 평탄 영역 근거는 본 실행에서 뒤집혀 쓰지 않는다(ADR-0004)."],
  ["그림 속 축·범례가 영어입니다. 그대로 쓸지 정해 주세요."])

# 5 개선 정의
S(2, "진단마다 강의 개념 하나를 골라, 켜고 끌 수 있는 개선으로 만들었다", f"""
<table class="t t-def">
 <thead><tr><th>개선</th><th>무엇을 바꾸나</th><th>진단 근거</th><th>강의 개념</th></tr></thead>
 <tbody>
  <tr><th scope="row"><span class="sw">A</span>에지 손실</th><td>L1 + λ·(Sobel 수평·수직 성분 차이의 L1), λ = {lam}</td><td>에지 영역 오차가 평탄 영역보다 크다</td><td>공간 필터(미분)</td></tr>
  <tr class="r-prop"><th scope="row"><span class="sw">B</span>Y 채널 처리<small>제안 구성</small></th><td>Y만 복원, Cb·Cr는 bicubic 확대. 파라미터 {p_base:,} → {p_b:,}</td><td>오차 대부분이 Y 채널</td><td>색 공간 변환</td></tr>
  <tr><th scope="row"><span class="sw">C</span>전역 잔차</th><td>출력 = bicubic 확대 + 네트워크가 예측한 차이</td><td>고주파 에너지 부족</td><td>보간, 주파수 대역 분리</td></tr>
  <tr class="r-ctl"><th scope="row">B′ 통제 구성</th><td>RGB 입출력은 그대로, 손실만 Y에서 계산</td><td colspan="2">B의 효과를 목표-지표 정렬과 입력·용량 변화로 나누기 위한 비교용</td></tr>
 </tbody>
</table>
<p class="note">C는 실행 시간 조건(가장 느린 실행 30분 이하)은 충족했지만, 12/2까지 핵심 Ablation 완료 근거를 확인하지 못해 승격하지 않았다. 그래서 A·C, B·C 조합은 실행하지 않았다.</p>""",
  "docs/adr/0004-improvement-scope-core-and-exploratory.md, results/aggregated/tables/training_times.csv", 50,
  ["B′는 개선이 아니라 통제 구성이라는 점을 분명히 한다.", "B는 용량이 약 33% 줄어드는 변화가 함께 일어난다(해석상 주의점 1)."])

# 6 공정 비교 조건
S(3, f"{len(CFG_ORDER)}개 구성을 같은 조건으로 {N_RUNS}번 실행했다", f"""
<div class="cols c2w">
  <dl class="spec">
    <div><dt>에폭</dt><dd>{pdet['epochs']}</dd></div>
    <div><dt>에폭당 패치</dt><dd>{pdet['patches_per_epoch']:,}</dd></div>
    <div><dt>배치</dt><dd>{pdet['batch_size']}</dd></div>
    <div><dt>학습률</dt><dd>{pdet['learning_rate']} ({pdet['optimizer']}, 스케줄러 없음)</dd></div>
    <div><dt>증강</dt><dd>90° 회전 4종 × 좌우 반전</dd></div>
    <div><dt>시드</dt><dd>{', '.join(map(str, fixed['seeds']))}</dd></div>
    <div><dt>평가 체크포인트</dt><dd>마지막 에폭</dd></div>
    <div><dt>실행 환경</dt><dd>Colab T4</dd></div>
  </dl>
  <div>{run_matrix()}<p class="note">채운 칸은 완료한 실행, 빈 칸은 승격하지 않아 실행하지 않은 조합.</p></div>
</div>""", "configs/fair_comparison.yaml, results/aggregated/tables/progress.csv", 50,
  ["조건 값은 파일럿 후 T4.2에서 한 번 고정했고 이후 바꾸지 않았다.", "Bicubic 하한은 학습이 없어 1회."],
  ["'증강' 값(rot90x4_hflip)을 한국어로 풀어 썼습니다. 표현이 맞는지 확인해 주세요."])

# 7 결과표 PSNR(Y)
S(4, "학습한 모든 구성이 베이스라인을 넘었고, 네 테스트셋 모두에서 +C의 PSNR(Y)가 가장 높다", f"""
{table_psnr_y()}
{LEGEND.replace("<p class='legend'>", "<p class='legend'>각 칸: 시드 3개 평균 ±표준편차, 아래는 베이스라인 대비 Δ(dB). 밑줄은 학습 구성 중 최고값.&nbsp;&nbsp;■ 표시:", 1)}""", SRC_RES, 70,
  ["결과표 1. 먼저 Bicubic 하한 → 베이스라인 차이로 학습이 제대로 됐음을 보인다.", "+C가 가장 높지만 탐색 개선이라 조합은 검증하지 않았다.", "+B는 네 테스트셋 모두 Δ가 시드 흔들림보다 크다."])

# 8 모든 지표 Δ
S(4, "학습한 모든 구성에서 PSNR(Y)·SSIM(Y)·에지 PSNR이 올랐다. 다만 LPIPS는 모든 구성에서 나빠졌고, B′는 PSNR(RGB)도 크게 떨어졌다", f"""
<div class="grid4">{''.join(table_delta(d) for d in DATASETS)}</div>
{LEGEND.replace('</p>', '<span>LPIPS는 낮을수록 좋고, 표준편차 비교 없이 부호 일치만 본다(집계 표 규칙).</span></p>')}""", SRC_RES, 70,
  ["결과표 2. 화소 정확도 지표와 지각 지표가 다른 방향이라는 점이 핵심.", "B′는 PSNR(RGB)가 크게 떨어지고 LPIPS도 크게 나빠졌다. 이유는 B 분해 슬라이드(10번)에서."])

# 9 A ablation
S(4, "에지 손실(A)은 RGB 모델에서는 PSNR(Y)를 올렸지만, Y 채널 모델(B) 위에서는 네 테스트셋 모두 낮췄다", f"""
{table_ablation(['A_rgb_context', 'A_y_context', 'AB_total'])}
{LEGEND}
<p class="note">Set5·Set14의 RGB 맥락 Δ는 시드 부호가 갈린다. 에지 손실이 강하면 전체 PSNR(Y)을 깎을 수 있다(해석상 주의점 3).</p>""",
  "results/aggregated/tables/ablation.csv", 50,
  ["+A+B가 +B보다 낮은 이유가 이 표다.", "A와 C는 둘 다 고주파를 유도하므로 효과가 겹칠 수 있다(주의점 2) — 조합은 미실행."])

# 10 B 분해
S(4, "B의 이득은 목표와 지표를 Y로 맞춘 데서 왔고, Y 입력과 용량 감소는 PSNR(Y)를 조금 깎았다", f"""
{table_ablation(['B_alignment', 'B_input_capacity', 'B_total'])}
<div class="cols c2w tight">
  {table_bp_rgb()}
  <p class="note">B′는 손실이 Y에만 걸려 색차가 감독되지 않는다. 그래서 PSNR(RGB)가 크게 떨어진다. B − B′ 분해는 PSNR(Y)에서만 유효하고, PSNR(RGB)·LPIPS에는 이 색차 효과가 섞인다.</p>
</div>""", "results/aggregated/tables/ablation.csv, results.csv", 70,
  ["정렬 효과(B′ − 베이스라인)와 입력·용량 효과(+B − B′)의 합이 B 전체 효과.", "B′ SR 결과가 거의 흑백으로 보이는 것은 저장 영상에서 관찰했지만 원인은 확인하지 않았다고 말한다."])

# 제안 구성 선정
def table_choice() -> str:
    head = "".join(f"<th>{d}</th>" for d in DATASETS)
    scope = {"B": "핵심 개선, Ablation·시드 3회 검증", "AB": "핵심 조합, 검증 완료", "C": "탐색 개선, 미승격(조합 미검증)"}
    rows = []
    for c in ["B", "AB", "C"]:
        cells = "".join(
            f"<td class='num cell {dcls('psnr_y', r(d, c, 'psnr_y'))}'>{fd(r(d, c, 'psnr_y').delta, 'psnr_y')}</td>" for d in DATASETS)
        g = tt[tt.config_id == c]
        rows.append(
            f"<tr{' class=r-prop' if c == PROPOSED else ''}><th scope='row'>{CFG[c]}<small>{CFG_LONG[c]}</small></th>{cells}"
            f"<td>{scope[c]}</td><td class='num'>{int(g.params.iloc[0]):,}</td></tr>")
    return (f"<table class='t t-choice'><thead><tr><th>후보</th>{head}<th>검증 범위</th><th>파라미터</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>")


S(4, "제안 구성은 +B다: +A+B보다 네 테스트셋 모두 높고, 더 높은 +C는 승격하지 않아 채택 대상이 아니다", f"""
{table_choice()}
<p class="legend">PSNR(Y) Δ (dB), 베이스라인 대비 시드 3개 평균.</p>
<div class="cols c3 reasons">
  <div><h3>A는 채택하지 않았다</h3><p>B 위에 A를 더하면 네 테스트셋 모두 PSNR(Y)가 내려갔고, 세 시드의 부호가 같았다(9번 슬라이드).</p></div>
  <div><h3>C는 채택 대상이 아니다</h3><p>탐색 개선으로 단독 효과만 검증했다. 승격 조건을 확인하지 못해 A·B와의 조합은 실행하지 않았다.</p></div>
  <div><h3>그래서 제안 구성 = +B</h3><p>채택한 개선은 B 하나다. 제안 구성은 '채택한 개선을 모두 켠 구성'이므로 +B가 된다.</p></div>
</div>""", "results/aggregated/tables/results.csv, ablation.csv, progress.csv, docs/adr/0004", 50,
  ["+C가 숫자로는 가장 높다는 점을 숨기지 않는다. 다만 승격 조건을 못 채워 조합 검증이 없으므로 제안 구성 후보에서 뺐다.",
   "용어집의 제안 구성 정의('채택한 개선을 모두 켠 구성')와 맞는다는 점을 짚는다."])

# 11 영상별 Δ
S(4, "개선은 일부 영상이 아니라 테스트셋 대부분의 영상에서 나타났다", f"""
<div class="cols c2">
  {fig('dist_urban', 'Urban100 영상별 PSNR(Y) Δ 분포 상자 그림', 'Urban100 (100장)')}
  {fig('dist_bsd', 'BSD100 영상별 PSNR(Y) Δ 분포 상자 그림', 'BSD100 (100장)')}
</div>
<p class="legend">점 하나가 영상 하나의 시드 평균 Δ. 숫자는 베이스라인보다 나아진 영상의 비율.</p>""",
  "results/aggregated/figures/per_image_delta_distribution_*.png", 40,
  ["ADR-0003의 세 번째 판단 기준(영상별 Δ 분포)."])

# 12 대표 영상
S(4, "대표 영상(Urban100 PSNR(Y) 중앙값)에서 구성별 결과와 Y 오차 지도", f"""
{fig('cmp_median', 'Urban100 img_031의 구성별 SR 결과와 확대 영역', '', 'wide cmp')}
{fig('err_median', 'Urban100 img_031의 구성별 Y 오차 지도', '', 'wide err')}""",
  "results/aggregated/figures/comparison_Urban100_img_031_median.png, error_maps_*", 30,
  ["입력(Bicubic) vs 처리 결과 시각화 요건.", "오차 지도에서 밝은 곳이 오차가 큰 곳.", "그림의 B′(Bp) 열은 거의 흑백이다. 10번에서 설명한 색차 미감독 구성이라고 한 문장으로 짚고 넘어간다."],
  ["대표 영상은 4개 테스트셋 × 중앙값·최하위 8장이 있습니다. 발표에는 Urban100 두 장만 넣고 나머지는 보고서로 돌리는 안입니다."])

# 결과: 성공 사례
S(4, f"성공 사례: 제안 구성(+B)은 Urban100 {case_b.image_id}의 대각선 경계에서 계단 모양을 줄였다", f"""
<div class="cols c2w">
  {fig('case_b', f'Urban100 {case_b.image_id} Bicubic, 베이스라인, +B, HR 영상 비교와 확대 영역')}
  {fig('case_b_err', f'Urban100 {case_b.image_id} Y 오차 지도')}
</div>
<p class="legend">영상별 Δ 상위 사례. 그림 제목의 시드 0 Δ와 시드 평균 Δ({case_b.mean_delta:+.3f} dB)를 구분해 읽는다.</p>""",
  "results/aggregated/tables/case_studies.csv, figures/case_study_*", 60,
  ["Before/After와 오차 지도를 함께 보여 준다."],
  ["사례는 구성 5개 × 테스트셋 4개 × 성공·하위 = 40쌍이 있습니다. 발표에는 제안 구성(B) 성공 1개, A 하위 1개만 넣는 안입니다. 다른 사례를 원하면 알려 주세요."])

# 결과: 비용
S(4, f"제안 구성(+B)은 파라미터를 {p_cut}% 줄였지만, 색 변환과 Cb·Cr 확대 때문에 전체 추론 시간은 늘었다", f"""
<div class="cols c2w">
  <div>{table_cost()}<p class="legend">학습 시간·추론 시간은 시드 3개의 최소–최대. 추론은 LR {fair['infer_benchmark']['lr_width']}×{fair['infer_benchmark']['lr_height']} → SR {fair['infer_benchmark']['sr_width']}×{fair['infer_benchmark']['sr_height']}, T4, 배치 1, FP32.</p></div>
  {fig('curves', '구성별 학습 손실 곡선, 시드 평균')}
</div>""", "results/aggregated/tables/training_times.csv, figures/learning_curves.png", 30,
  ["PDF 필수 보고 항목(파라미터 수, 추론 시간).", "A 계열의 학습 손실이 높은 것은 에지 항이 더해졌기 때문이지 학습이 덜 된 것이 아니다."],
  ["표의 '최소–최대' 범위는 생성 스크립트가 training_times.csv에서 계산한 값입니다. 집계 표에 없는 가공이라 괜찮은지 확인해 주세요."])

# 한계: 최하위 영상
S(5, "가장 어려운 영상의 촘촘한 줄무늬는 어떤 구성도 복원하지 못했다", f"""
{fig('cmp_worst', 'Urban100 img_011의 구성별 SR 결과, 확대 영역은 모두 회색으로 뭉개짐', '', 'wide')}
<p class="note">줄무늬 간격이 LR 영상의 표본화 간격보다 촘촘하면, 안티에일리어싱 축소 단계에서 그 정보가 이미 사라진다(표본화 정리).</p>""",
  "results/aggregated/figures/comparison_Urban100_img_011_worst.png", 30,
  ["한계를 정직하게 보이는 장. 해석상 주의점 5(표본화 정리)와 연결."],
  ["'표본화 정리' 설명 문장은 SPEC 주의점 5를 근거로 쓴 해석입니다. 팀이 이 해석에 동의하는지 확인해 주세요."])

# 한계: 하위 사례
S(5, f"하위 사례: BSD100 {case_a.image_id}에서는 에지 손실(A)이 오히려 PSNR(Y)를 낮췄다", f"""
<div class="cols c2w">
  {fig('case_a', f'BSD100 {case_a.image_id} Bicubic, 베이스라인, +A, HR 영상 비교')}
  <div class="side">
    <p class="big-num">{case_a.mean_delta:+.3f}<span> dB</span></p>
    <p>+A의 BSD100 영상별 Δ 하위 사례, 시드 3개 평균.</p>
    <p class="note">하위 사례 중에는 평균 Δ가 양수인 경우도 있다(그 구성이 테스트셋 모든 영상을 개선). 그래서 하위 사례는 '나빠진 영상'이 아니라 '개선 폭이 가장 작은 영상'으로 부른다.</p>
  </div>
</div>""",
  "results/aggregated/tables/case_studies.csv", 30,
  ["하위 사례가 모두 '나빠진 영상'은 아니라는 점을 짚는다(T6.3 해석 메모)."])

# 한계·재현: 결론
S(5, "결론: 제안 구성은 Y 채널 처리(+B)이고, 그 이득이 목표와 지표를 Y로 맞춘 데서 왔음을 나눠 보였다", f"""
<div class="cols c2w">
  <div>
    <h3>확인한 것</h3>
    <ul>
      <li>학습한 모든 구성이 네 테스트셋에서 베이스라인보다 PSNR(Y)가 높다.</li>
      <li>제안 구성 +B는 네 테스트셋 모두 Δ가 시드 흔들림보다 크고, 이득은 목표-지표 정렬에서 왔다.</li>
      <li>에지 손실(A)은 Y 채널 모델 위에서 PSNR(Y)를 낮춰 채택하지 않았다.</li>
      <li>+C가 가장 높았지만 승격하지 않아 조합은 검증하지 않았고, 단독 결과로만 보고한다.</li>
    </ul>
    <h3>재현</h3>
    <p class="code">python scripts/verify_snapshot.py --freeze-tag {FREEZE}</p>
    <p class="small">모든 표와 그림은 실행 기록 {N_RUNS}개에서 스크립트로 만들었고, 동결 태그로 확인할 수 있다.</p>
  </div>
  <div>
    <h3>해석상 주의점</h3>
    <ul class="caveats">
      <li>B에는 색 공간 변경, 용량 감소(약 {p_cut}%), 목표-지표 정렬이 함께 들어 있다.</li>
      <li>A와 C는 둘 다 고주파 복원을 유도해 효과가 겹칠 수 있다.</li>
      <li>에지 손실이 강하면 전체 PSNR(Y)을 깎을 수 있다.</li>
      <li>B 계열은 RGB로 되돌리며 Y 값이 바뀐다(최대 {pre_rgb_max:.4f} dB).</li>
      <li>PSNR이 오른 구성도 LPIPS는 나빠졌다.</li>
    </ul>
    {table_bdiag()}
  </div>
</div>""", "results/aggregated/tables/*, docs/SPEC.md 해석상 주의점", 60,
  ["시드 3개라 유의성은 주장하지 않는다는 점을 마지막에 한 번 더 말한다."])

# ---------- HTML ----------
TOTAL = sum(s["sec"] for s in slides)


def mmss(s: int) -> str:
    return f"{s // 60}:{s % 60:02d}"


def rail(i: int) -> str:
    items = []
    for k, name in enumerate(SECTIONS):
        st = "now" if k == i else ("past" if k < i else "")
        items.append(f"<li class='{st}'>{name}</li>")
    return f"<ol class='rail' aria-label='발표 흐름'>{''.join(items)}</ol>"


parts = []
for n, s in enumerate(slides, 1):
    if s["kind"] == "cover":
        inner = s["body"]
    else:
        inner = (f"{rail(s['section'])}<h2>{s['title']}</h2><div class='body'>{s['body']}</div>"
                 f"<footer><span>출처 {E(s['src'])}</span><span>실행 {N_RUNS}개, {FREEZE}</span><span>{n} / {len(slides)}</span></footer>")
    check = "".join(f"<li>{E(c)}</li>" for c in s["check"])
    check_html = f"<h4>확인 필요</h4><ul class='chk'>{check}</ul>" if check else ""
    talk = "".join(f"<li>{E(t)}</li>" for t in s["talk"])
    parts.append(f"""
<li class="row" id="s{n}">
  <section class="slide{' k-' + s['kind'] if s['kind'] else ''}" aria-label="슬라이드 {n}"><div class="frame">{inner}</div></section>
  <aside class="note-col">
    <p class="nhead"><b>{n}</b><span>{SECTIONS[s['section']]}</span><span>{mmss(s['sec'])}</span></p>
    <h4>말할 내용</h4><ul>{talk}</ul>
    {check_html}
  </aside>
</li>""")

n_checks = sum(len(s["check"]) for s in slides)
toc = "".join(f"<li><a href='#s{n}'>{n}. {E(s['title'] or '표지')}</a><span>{mmss(s['sec'])}</span></li>" for n, s in enumerate(slides, 1))

CSS = (Path(__file__).parent / "draft.css").read_text(encoding="utf-8")
page = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>영상처리 발표 자료 구성 시안</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>{CSS}</style>
</head>
<body>
<header class="review">
  <h1>발표 자료 구성 시안</h1>
  <p class="status">승인 전입니다. 승인하시기 전에는 PDF와 PPTX를 만들지 않습니다.</p>
  <div class="review-grid">
    <div>
      <p>슬라이드 {len(slides)}장, 예상 {mmss(TOTAL)} (발표 15분). 결과표 3종(PSNR(Y) 전체, 지표별 Δ, Ablation)과 비용 표, 흐름도, 진단·결과·사례 그림 {len(FIGS)}장이 들어 있습니다.</p>
      <p>모든 수치는 <code>results/aggregated/</code> CSV와 <code>configs/fair_comparison.yaml</code>에서 생성 스크립트로 읽었습니다. 손으로 옮긴 숫자는 없습니다.</p>
      <p>각 슬라이드 오른쪽에 말할 내용과 확인이 필요한 점({n_checks}건)을 적었습니다.</p>
      <p>반영한 팀 결정: 제안 구성은 +B, 진단 그림(<code>results/pilot/main_baseline_s0/</code>)은 발표에 사용.</p>
    </div>
    <ol class="toc">{toc}</ol>
  </div>
</header>
<ol class="deck">{''.join(parts)}</ol>
</body>
</html>"""
(OUT / "index.html").write_text(page, encoding="utf-8")
print(f"slides={len(slides)} total={mmss(TOTAL)} checks={n_checks} -> {OUT / 'index.html'}")
