"""15단계: 피드백 3 보강 — 업종마다 다르게 움직이는 경기 지표(A안)와 업종별 경기 민감도(C안) (2026-11-22)

피드백 원문: 경제 지식을 합쳐서, 연도별로 경제 성장률이 어떤 브랜드의 성장에 기여하는지, 수요가 얼마나 늘었는지도 확인 가능
11단계의 거시 지표 6개는 같은 해 모든 브랜드에 같은 값이라 같은 해 안의 위험 순위를 바꿀 수 없었다.

A안 자료: 국가데이터처 KOSIS '산업별 서비스업생산지수(2020=100.0)'(orgId 101, tblId DT_1KC2020), 연간, 2026-11-22 조회.
  - KOSIS가 주는 가장 세밀한 외식 분류는 소분류 2개: 음식점업(KSIC 561), 주점 및 비알코올 음료점업(KSIC 562).
  - 공정위 업종 연결: 주점·커피·음료(커피 외)·아이스크림/빙수 → 562, 나머지 외식 11개 업종 → 561.
  - 연간 지수는 다음 해 초 공표되므로 데이터 연도 t 값은 예측 시점에 알려져 있다.
  변수: svc_real_growth(불변지수 증가율), svc_nominal_growth(경상지수 증가율), svc_price_gap(명목 - 실질)
  규칙(실행 전 고정): 검증 평균 AUC +0.003 이상 & 3년 중 2년 이상 개선이면 채택. 시험은 참고.
C안(설명용, 예측 아님): 업종별로 '업종 중앙 증감률(가맹점 10곳 이상 브랜드의 올해 증감률 중앙값)'을
  같은 해 민간소비 증가율(11a단계, ECOS)에 단순회귀해 기울기와 상관을 구한다. 연도가 8개(2017~2024)뿐이라 참고용.
결과: data/external/kosis_service_index_food.csv, reports/industry_macro_results.json, reports/figures_feedback/fb7_industry_sensitivity.png
"""
import importlib.util
import json
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = load("ev", "06_train_evaluate.py")
f8 = load("f8", "08_make_figures.py")
plt.rcParams["font.family"] = ["Apple SD Gothic Neo", "Noto Sans CJK KR", "sans-serif"]
f8.OUT = ROOT / "reports" / "figures_feedback"
F, Y = list(ev.F), ev.Y
VAL, TEST = (2018, 2019, 2020), (2021, 2022, 2023)
PAR = dict(learning_rate=0.03, max_depth=3, min_samples_leaf=40)
YRS = list(range(2000, 2026))
RAW = {  # KOSIS DT_1KC2020 연간 (경상지수, 불변지수) 2000~2025, 2020=100
    "561": [58.6, 103.2, 65.3, 112.7, 73.4, 123.1, 77.3, 125.7, 78.6, 122.7, 80.0, 122.1, 83.8, 125.5, 87.4, 128.6, 92.7, 128.6,
            95.9, 127.6, 100.1, 130.2, 105.8, 128.7, 107.4, 127.5, 110.1, 128.5, 113.7, 130.8, 115.0, 129.6, 118.1, 129.9, 117.5,
            125.9, 117.0, 121.4, 117.6, 119.1, 100.0, 100.0, 104.1, 101.0, 128.2, 115.0, 135.5, 114.2, 137.0, 111.9, 141.1, 111.9],
    "562": [76.7, 115.1, 83.4, 121.1, 92.8, 129.5, 90.7, 122.8, 89.4, 119.6, 89.7, 119.5, 91.1, 120.3, 93.2, 121.9, 98.2, 124.3,
            95.3, 117.5, 92.0, 111.2, 90.2, 107.6, 89.7, 105.3, 93.5, 105.5, 97.3, 107.5, 93.7, 101.2, 105.7, 110.8, 112.0, 115.2,
            116.5, 118.4, 120.4, 120.3, 100.0, 100.0, 99.5, 99.3, 132.1, 125.0, 143.1, 131.1, 145.4, 132.1, 142.3, 126.3],
}
NEW = ["svc_real_growth", "svc_nominal_growth", "svc_price_gap"]
G562 = {"주점", "커피", "음료 (커피 외)", "아이스크림/빙수"}


def kosis():
    rows = []
    for k, v in RAW.items():
        assert len(v) == 2 * len(YRS)
        for i, y in enumerate(YRS):
            rows.append({"ksic": k, "ksic_name": "음식점업" if k == "561" else "주점 및 비알코올 음료점업",
                         "year": y, "nominal": v[2 * i], "real": v[2 * i + 1]})
    S = pd.DataFrame(rows).sort_values(["ksic", "year"])
    S["svc_real_growth"] = S.groupby("ksic").real.pct_change()
    S["svc_nominal_growth"] = S.groupby("ksic").nominal.pct_change()
    S["svc_price_gap"] = S.svc_nominal_growth - S.svc_real_growth
    out = ROOT / "data" / "external" / "kosis_service_index_food.csv"
    S.to_csv(out, index=False, encoding="utf-8-sig")
    return S


def run(D, feats, years):
    preds, aucs = [], {}
    for y in years:
        tr, te = D[D.year <= y - 1], D[D.year == y]
        p = HistGradientBoostingClassifier(max_iter=300, random_state=0, **PAR).fit(tr[feats], tr[Y]).predict_proba(te[feats])[:, 1]
        aucs[y] = round(roc_auc_score(te[Y], p), 4)
        preds.append(p)
    return aucs, np.concatenate(preds)


def main():
    S = kosis()
    P = pd.read_csv(ROOT / "data" / "processed" / "ftc_brand_year_panel.csv", low_memory=False)
    P[F] = P[F].replace([np.inf, -np.inf], np.nan)
    P["ksic"] = np.where(P.induty.fillna("").str.strip().isin(G562), "562", "561")
    P = P.merge(S[["ksic", "year"] + NEW], on=["ksic", "year"], how="left").sort_values(["year", "bid"], kind="stable")
    D = P[(P.stores >= 10) & P[Y].notna()].reset_index(drop=True)
    bv, _ = run(D, F, VAL); bt, sbt = run(D, F, TEST)
    nv, _ = run(D, F + NEW, VAL); nt, snt = run(D, F + NEW, TEST)
    d = {y: round(nv[y] - bv[y], 4) for y in VAL}
    mean_d = round(float(np.mean(list(d.values()))), 4)
    yT = D[D.year.isin(TEST)][Y].values
    eda = D[D.year <= 2023].groupby(["ksic", "year"]).agg(행=(Y, "size"), 다음해감소=(Y, "mean"), 실질증가율=("svc_real_growth", "first"))
    corr = {k: round(float(np.corrcoef(g.실질증가율, g.다음해감소)[0, 1]), 2) for k, g in eda.reset_index().groupby("ksic")}

    # C안: 업종별 경기 민감도 — 업종 중앙 증감률(t) ~ 민간소비 증가율(t), t = 2017~2024
    M = pd.read_csv(ROOT / "data" / "external" / "macro_annual.csv").sort_values("year").set_index("year")
    cons = M.priv_cons.pct_change()
    I = P[(P.stores >= 10) & P.growth.notna() & P.year.between(2017, 2024)].groupby(["induty", "year"]).agg(
        med=("growth", "median"), n=("bid", "size")).reset_index()
    I["cons"] = I.year.map(cons)
    sens = {}
    for k, g in I.groupby("induty"):
        if len(g) < 8 or g.n.min() < 5:
            continue
        b = np.polyfit(g.cons * 100, g.med * 100, 1)[0]
        sens[k.strip()] = {"기울기(%p/%p)": round(float(b), 2), "상관": round(float(np.corrcoef(g.cons, g.med)[0, 1]), 2),
                           "연도": int(len(g)), "최소 브랜드 수": int(g.n.min())}
    sens = dict(sorted(sens.items(), key=lambda kv: -kv[1]["상관"]))
    res = {"A안 업종별 서비스업생산지수": {
               "공정위 업종 → KSIC": {"562": sorted(G562), "561": "그 외 외식 11개 업종"},
               "분석 행 중 562 비중": round(float((D.ksic == "562").mean()), 3),
               "기준 검증": bv, "지표 추가 검증": nv, "검증 차이": d, "검증 평균 차이": mean_d,
               "채택": bool(mean_d >= 0.003 and sum(v > 0 for v in d.values()) >= 2),
               "기준 시험": {**bt, "전체": round(roc_auc_score(yT, sbt), 4)},
               "지표 추가 시험": {**nt, "전체": round(roc_auc_score(yT, snt), 4)},
               "실질 증가율과 다음 해 감소 비율의 상관(2016~2023, 8개 연도)": corr},
           "C안 업종별 경기 민감도(업종 중앙 증감률 ~ 민간소비 증가율, 2017~2024)": sens}
    (ROOT / "reports" / "industry_macro_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    names = list(sens)
    r = [sens[k]["상관"] for k in names]
    bt_ = [sens[k]["기울기(%p/%p)"] for k in names]
    fig, ax = plt.subplots(figsize=(7.2, 0.26 * len(names) + 0.9))
    yy = np.arange(len(names))[::-1]
    ax.barh(yy, r, color=[f8.BLUE if v >= 0 else f8.ORANGE for v in r], height=0.62)
    for y_, v, b in zip(yy, r, bt_):
        ax.text(v + (0.03 if v >= 0 else -0.03), y_, f"r = {v:+.2f} · 기울기 {b:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=7.4)
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=8)
    ax.axvline(0, color=f8.INK2, lw=0.8)
    for v in (-0.707, 0.707):   # 연도 8개일 때 5% 유의 수준의 상관 기준(|r| > 0.707)
        ax.axvline(v, color=f8.MUTED, lw=0.8, ls="--")
    ax.text(0.72, -0.9, "5% 유의 기준 |r| = 0.71", fontsize=7, color=f8.INK2, va="center")
    ax.set_ylim(-1.4, len(names) - 0.4)
    ax.set_xlim(-1.25, 1.25)
    ax.set_xlabel("업종 중앙 증감률과 민간소비 증가율의 상관(같은 해, 2017~2024년 8개)", fontsize=8)
    f8.clean(ax, grid="x")
    fig.tight_layout()
    f8.save(fig, "fb7_industry_sensitivity.png")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
