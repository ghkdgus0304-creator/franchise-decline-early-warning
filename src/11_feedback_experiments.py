"""11단계: 중간발표 피드백 반영 실험 → reports/feedback_results.json, reports/figures_feedback/*.png

피드백과 이 스크립트가 하는 일
  1. 연도별 EDA·업종 분석·유행 메뉴 → 업종×연도 표, 유행 메뉴 키워드 추이, 업종×연도 변수 3개를 모델에 넣어 본다
  2. 0/1 나누는 기준을 여러 가지로 → 상위 k% 경고, 비용(놓침:오경보) 기반 기준, 확률 기준을 비교한다
  3. 경제 지식(연도별 경제 성장 등) → 거시 지표 6개(11a단계)를 모델에 넣어 본다
  4. 사업자(점주) 교체의 영향 → 상권정보에는 사업자번호가 없어, 공정위 '명의변경 수'(점주가 가게를 넘긴 건수)로 본다

원칙(실행 전에 정함)
  - 새 변수 묶음의 채택은 검증(2018~2020) 성적으로만 정한다.
    규칙: 기준(변수 25개) 대비 검증 평균 AUC +0.003 이상, 그리고 검증 3년 중 2년 이상에서 개선.
  - 시험(2021~2023)은 모든 묶음에 대해 같은 방식으로 한 번 계산해 보고하지만, 채택 결정에는 쓰지 않는다.
  - 경고 기준(피드백 2)도 검증 기간 예측으로 고르고, 시험에는 고른 기준을 그대로 적용한다.
  - 모델 설정은 06단계에서 고른 그대로(그래디언트 부스팅, 학습률 0.03, 깊이 3, 잎 40, 반복 300) 고정한다.
"""
import importlib.util
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m6 = load("m6", "06_train_evaluate.py")
f8 = load("f8", "08_make_figures.py")
OUT = ROOT / "reports" / "figures_feedback"
OUT.mkdir(parents=True, exist_ok=True)
f8.OUT = OUT
INK, INK2, GRID, BLUE, ORANGE, BASE = f8.INK, f8.INK2, f8.GRID, f8.BLUE, f8.ORANGE, f8.BASE

Y, VAL, TEST = m6.Y, m6.VAL_YEARS, m6.TEST_YEARS
MODEL = "그래디언트 부스팅"
PARAM = dict(learning_rate=0.03, max_depth=3, min_samples_leaf=40)
BASE_KEY = "기준선: 올해 증감률(줄수록 위험)"
BASELINE = m6.BASELINES[BASE_KEY]
F = list(m6.F)
IND = ["ind_brand_growth", "ind_new_share", "ind_store_growth"]
MAC = ["gdp_growth", "cons_growth", "food_va_growth", "dining_infl", "base_rate", "min_wage_next"]
NAMES = {
    "ind_brand_growth": "업종 브랜드 수 증가율", "ind_new_share": "업종 신규 브랜드 비율", "ind_store_growth": "업종 가맹점 총수 증가율",
    "gdp_growth": "GDP 실질성장률", "cons_growth": "민간소비 증가율", "food_va_growth": "숙박·음식점업 부가가치 증가율",
    "dining_infl": "외식물가 상승률", "base_rate": "기준금리(연말)", "min_wage_next": "다음 해 최저임금 인상률",
}
ADOPT_DELTA, ADOPT_YEARS = 0.003, 2
TREND = {   # 유행 메뉴: 브랜드명 또는 공정위 '주요상품'의 첫 번째 메뉴에 들어간 말(여러 메뉴를 나열한 브랜드가 섞이지 않게)
    "대만카스테라": r"카스테라", "생과일주스": r"생과일|쥬스|주스", "마라탕": r"마라",
    "샐러드·포케": r"샐러드|포케", "탕후루": r"탕후루", "요거트 아이스크림": r"요거트|요아정",
}


# ---------------------------------------------------------------- 자료
def build():
    P = pd.read_csv(ROOT / "data" / "processed" / "ftc_brand_year_panel.csv", low_memory=False)
    P[F] = P[F].replace([np.inf, -np.inf], np.nan)
    # 피드백 1: 업종×연도 변수(그 해 말까지의 공정위 자료만 사용, 가맹점 1곳 이상인 모든 외식 브랜드 기준)
    A = P[P.stores >= 1]
    g = (A.groupby(["induty", "year"])
          .agg(n_br=("bid", "nunique"), st=("stores", "sum"), new=("years_listed", lambda s: int((s == 1).sum())))
          .reset_index().sort_values(["induty", "year"]))
    assert (g.groupby("induty").year.diff().dropna() == 1).all(), "업종별 연도가 이어지지 않음"
    g["ind_brand_growth"] = g.groupby("induty").n_br.pct_change()
    g["ind_store_growth"] = g.groupby("induty").st.pct_change()
    g["ind_new_share"] = np.where(g.year > 2016, g.new / g.n_br, np.nan)   # 2016년은 모두 '첫 등장'이라 뺀다
    P = P.merge(g[["induty", "year"] + IND], on=["induty", "year"], how="left")
    # 피드백 3: 연간 거시 지표(데이터 연도 t의 값, 최저임금만 t+1년 인상률 = t년 8월 고시)
    M = pd.read_csv(ROOT / "data" / "external" / "macro_annual.csv").sort_values("year").set_index("year")
    mac = pd.DataFrame(index=M.index)
    mac["gdp_growth"] = M.gdp_growth / 100
    mac["cons_growth"] = M.priv_cons.pct_change()
    mac["food_va_growth"] = M.food_svc_va.pct_change()
    mac["dining_infl"] = M.cpi_dining.pct_change()
    mac["base_rate"] = M.base_rate / 100
    mac["min_wage_next"] = M.min_wage.shift(-1) / M.min_wage - 1
    P = P.merge(mac.reset_index(), on="year", how="left")
    P = P.sort_values(["year", "bid"], kind="stable")          # 06단계와 같은 행 순서(롤링 예측을 연도 순으로 이어 붙임)
    D = P[(P.stores >= 10) & P[Y].notna()].copy().reset_index(drop=True)
    return P, D, g, mac


# ---------------------------------------------------------------- 평가 도구
def val_auc(D, feats):
    return [roc_auc_score(D[D.year == y][Y], m6.fit_predict(MODEL, PARAM, D, y, feats)) for y in VAL]


def warn_counts(y, s, years, k):
    """해마다 위험 상위 k%를 경고할 때의 맞힘·오경보·놓침(연도 합)."""
    tp = fp = fn = 0
    for v in np.unique(years):
        m = years == v
        n = int(round(m.sum() * k))
        flag = np.zeros(m.sum(), bool)
        flag[np.argsort(-s[m])[:n]] = True   # 06·07단계와 같은 정렬(기준선은 동점이 많아 정렬 방식에 따라 1건씩 달라진다)
        yy = y[m] == 1
        tp += int((flag & yy).sum()); fp += int((flag & ~yy).sum()); fn += int((~flag & yy).sum())
    return tp, fp, fn


def pr(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn)
    return round(p, 3), round(r, 3), round(2 * p * r / (p + r), 3) if p == p and p + r else float("nan")


# ---------------------------------------------------------------- 그림
def fig_industry_year(D):
    t = D[D.year <= 2023].pivot_table(index="induty", columns="year", values=Y, aggfunc="mean") * 100
    n = D[D.year <= 2023].pivot_table(index="induty", columns="year", values=Y, aggfunc="size")
    order = (D[D.year <= 2023].groupby("induty")[Y].mean().sort_values(ascending=False)).index
    t, n = t.loc[order], n.loc[order]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    im = ax.imshow(t.values, cmap="Oranges", vmin=10, vmax=70, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            if v == v:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 50 else INK, alpha=0.55 if n.values[i, j] < 30 else 1)
    ax.set_xticks(range(t.shape[1])); ax.set_xticklabels([f"{c}→{c + 1}" for c in t.columns], fontsize=7.5)
    ax.set_yticks(range(t.shape[0])); ax.set_yticklabels([f"{r} ({int(n.loc[r].sum()):,})" for r in t.index], fontsize=8)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7.5, length=0)
    cb.set_label("다음 해 10% 이상 감소 비율(%)", fontsize=8)
    f8.save(fig, "fb1_industry_year.png")
    return t.round(1), n


def fig_trend_menu(P):
    B = pd.read_csv(ROOT / "data" / "raw" / "ftc" / "ftc_brand_info.csv.gz", low_memory=False,   # 압축본(.csv.gz)을 읽는다
                    usecols=["jngBizCrtraYr", "brandMnno", "majrGdsNm"])
    B["year"] = B.jngBizCrtraYr - 1
    B = B.dropna(subset=["brandMnno"]).drop_duplicates(["brandMnno", "year"])
    X = P[(P.stores >= 1) & (P.year <= 2024)].merge(B[["brandMnno", "year", "majrGdsNm"]], on=["brandMnno", "year"], how="left")
    first = X.majrGdsNm.fillna("").str.split(r"[,，/·]| 등| 외", regex=True).str[0].str.strip()
    text = X.brand_name.fillna("") + " " + first
    rows, series = {}, {}
    for k, pat in TREND.items():
        hit = set(X.loc[text.str.contains(pat, regex=True), "bid"])   # 한 해라도 걸린 브랜드는 모든 해를 센다(주요상품 표기가 해마다 바뀜)
        m = X.bid.isin(hit)
        s = X[m].groupby("year").agg(brands=("bid", "nunique"), stores=("stores", "sum")).reindex(range(2016, 2025), fill_value=0)
        series[k] = s
        d = X[m & (X.stores >= 10) & X[Y].notna() & (X.year <= 2023)]
        peak = int(s.stores.idxmax())
        nxt = s.stores.get(peak + 1, np.nan)
        rows[k] = {"정점 연도": peak, "정점 가맹점 수": int(s.stores.max()), "정점 다음 해 가맹점 수": int(nxt) if nxt == nxt else None,
                   "브랜드 수(정점)": int(s.loc[peak, "brands"]), "10곳 이상 행": int(len(d)),
                   "다음 해 10% 이상 감소 비율": round(float(d[Y].mean()), 3) if len(d) else None}
    fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.9), sharex=True)
    for ax, (k, s) in zip(axs.flat, series.items()):
        ax.bar(s.index, s.stores, color=BLUE, width=0.7)
        pk = int(s.stores.idxmax())
        ax.bar([pk], [s.stores.max()], color=ORANGE, width=0.7)
        ax.set_title(k, fontsize=9, loc="left")
        ax.text(pk, s.stores.max() * 1.02, f"{int(s.stores.max()):,}", ha="center", va="bottom", fontsize=7.5)
        ax.set_ylim(0, s.stores.max() * 1.22 if s.stores.max() else 1)
        ax.set_xticks([2016, 2018, 2020, 2022, 2024]); ax.tick_params(labelsize=7.5)
        f8.clean(ax)
    fig.supylabel("가맹점 수(해당 브랜드 합계)", fontsize=8, color=INK2)
    fig.tight_layout()
    f8.save(fig, "fb2_trend_menu.png")
    return rows, {k: {int(i): int(v) for i, v in s.stores.items()} for k, s in series.items()}


def fig_macro(D, mac):
    yr = D[D.year <= 2023].groupby("year")[Y].mean() * 100
    cols = ["gdp_growth", "food_va_growth", "dining_infl", "min_wage_next"]
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.1), sharey=True)
    corr = {}
    for ax, c in zip(axs.flat, cols):
        x = mac.loc[yr.index, c] * 100
        r = float(np.corrcoef(x, yr)[0, 1]); corr[NAMES[c]] = round(r, 2)
        ax.scatter(x, yr, s=22, color=BLUE, zorder=3)
        for xi, yi, t in zip(x, yr, yr.index):
            ax.annotate(f"{str(t)[2:]}", (xi, yi), xytext=(3, 2), textcoords="offset points", fontsize=6.8, color=INK2)
        ax.set_title(f"{NAMES[c]}(%) · r = {r:+.2f}", fontsize=8.4, loc="left")
        ax.tick_params(labelsize=7.5)
        f8.clean(ax)
    for ax in axs[:, 0]:
        ax.set_ylabel("다음 해 감소 비율(%)", fontsize=7.8)
    fig.tight_layout()
    f8.save(fig, "fb3_macro.png")
    return {int(k): round(float(v), 1) for k, v in yr.items()}, corr


def fig_transfer(D):
    d = D[D.year <= 2023].copy()
    pos = d.transfer_rate > 0
    q = d.loc[pos, "transfer_rate"].quantile([0.5]).iloc[0]
    d["grp"] = np.select([d.transfer_rate.isna(), d.transfer_rate == 0, d.transfer_rate <= q], ["미기재", "0%", f"0~{q * 100:.0f}%"],
                         f"{q * 100:.0f}% 초과")
    labs = ["0%", f"0~{q * 100:.0f}%", f"{q * 100:.0f}% 초과"]
    tp = d.growth.notna() & (d.growth >= 0)
    res = {}
    for name, m in [("전체", np.ones(len(d), bool)), ("하락 전환 브랜드(올해 감소 안 함)", tp.values)]:
        r = d[m].groupby("grp")[Y].agg(["mean", "size"]).reindex(labs)
        res[name] = {k: {"감소 비율": round(float(v["mean"]), 3), "행": int(v["size"])} for k, v in r.iterrows()}
    # 규모가 섞이면 방향이 뒤집힌다(명의변경 0건은 작은 브랜드에 몰림) → 가맹점 수 구간별로 나눠 본다
    d["size"] = pd.cut(d.stores, [9, 29, 99, np.inf], labels=["10~29곳", "30~99곳", "100곳 이상"])
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    for ax, (name, m) in zip(axs, [("전체", np.ones(len(d), bool)), ("하락 전환 브랜드(올해 감소 안 함)", tp.values)]):
        strat = {}
        z = d[m & d.transfer_rate.notna().values]
        for j, (sz, x) in enumerate(z.groupby("size", observed=True)):
            a, b = x[x.transfer_rate == 0], x[x.transfer_rate > 0]
            strat[str(sz)] = {"명의변경 0건": {"감소 비율": round(float(a[Y].mean()), 4), "행": len(a)},
                              "명의변경 1건 이상": {"감소 비율": round(float(b[Y].mean()), 4), "행": len(b)}}
            for off, xx, col in ((-0.19, a, BASE), (0.19, b, BLUE)):
                v = xx[Y].mean() * 100
                ax.bar(j + off, v, width=0.36, color=col)
                ax.text(j + off, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8)
        res[f"규모별({name})"] = strat
        ax.set_xticks(range(3)); ax.set_xticklabels(list(strat), fontsize=7.8)
        ax.set_title(name, fontsize=8.6, loc="left"); ax.set_ylim(0, 60)
        f8.clean(ax)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BASE, BLUE)]
    axs[1].legend(h, ["명의변경 0건", "명의변경 1건 이상"], frameon=False, fontsize=7.5, loc="upper right")
    axs[0].set_ylabel("다음 해 10% 이상 감소 비율(%)", fontsize=7.8)
    fig.tight_layout()
    f8.save(fig, "fb4_transfer.png")
    return res, round(float(q), 4)


def fig_threshold(tab):
    ks = [r["상위 k%"] for r in tab]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), sharex=True)
    for ax, key, lab in [(axs[0], "정밀도", "정밀도(경고 중 실제 감소)"), (axs[1], "재현율", "재현율(실제 감소 중 경고함)")]:
        ax.plot(ks, [r["모델"][key] * 100 for r in tab], color=BLUE, marker="o", ms=3.5, lw=1.6, label="그래디언트 부스팅")
        ax.plot(ks, [r["기준선"][key] * 100 for r in tab], color=BASE, marker="o", ms=3.5, lw=1.6, label="기준선(올해 증감률)")
        ax.set_title(lab, fontsize=8.6, loc="left"); ax.set_xlabel("해마다 경고하는 비율(위험 상위 k%)", fontsize=7.8)
        ax.tick_params(labelsize=7.5); f8.clean(ax)
    axs[0].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    f8.save(fig, "fb5_threshold.png")


# ---------------------------------------------------------------- 실행
def main():
    P, D, g, mac = build()
    res = {"원칙": {"채택 규칙": f"검증 평균 AUC +{ADOPT_DELTA} 이상, 검증 3년 중 {ADOPT_YEARS}년 이상 개선",
                   "모델 설정": {"모델": MODEL, **PARAM, "반복": 300}}}

    # --- EDA
    t_ind, n_ind = fig_industry_year(D)
    res["EDA 업종×연도 감소 비율(%)"] = {k: {int(c): (None if v != v else v) for c, v in r.items()} for k, r in t_ind.iterrows()}
    newb = g[g.year.between(2017, 2024)].pivot_table(index="induty", columns="year", values="new", aggfunc="sum")
    res["EDA 업종×연도 신규 브랜드 수"] = {k: {int(c): int(v) for c, v in r.items()} for k, r in newb.iterrows()}
    res["EDA 유행 메뉴"], res["EDA 유행 메뉴 가맹점 수"] = fig_trend_menu(P)
    res["EDA 연도별 감소 비율(%)"], res["EDA 거시 지표와 연도별 감소 비율 상관(n=8)"] = fig_macro(D, mac)
    res["EDA 명의변경률"], q = fig_transfer(D)
    res["EDA 명의변경률 중앙값(0 초과 행)"] = q

    # --- 피드백 1·3·4: 변수 묶음 실험(검증으로 결정)
    SETS = {"기준(25개)": F, "+업종·연도 3개": F + IND, "+거시경제 6개": F + MAC, "+업종·연도+거시경제": F + IND + MAC,
            "명의변경률 제외(진단용)": [f for f in F if f != "transfer_rate"]}
    vb = val_auc(D, F)
    exp = {}
    T = D[D.year.isin(TEST)].reset_index(drop=True)
    y, yrs, grp = T[Y].values, T.year.values, T.bid.values
    tp = (T.growth.notna() & (T.growth >= 0)).values
    na = T.growth.isna().values
    S = {}
    for name, feats in SETS.items():
        va = vb if name == "기준(25개)" else val_auc(D, feats)
        dv = float(np.mean(va) - np.mean(vb))
        up = int(sum(a > b for a, b in zip(va, vb)))
        cand = name not in ("기준(25개)", "명의변경률 제외(진단용)")
        s = m6.rolling(MODEL, PARAM, D, TEST, feats); S[name] = s
        e = {"검증 연도별 AUC": {int(v): round(a, 4) for v, a in zip(VAL, va)}, "검증 평균 AUC": round(float(np.mean(va)), 4),
             "기준 대비 검증 차이": round(dv, 4), "검증에서 나아진 해": up,
             "채택": (bool(dv >= ADOPT_DELTA and up >= ADOPT_YEARS) if cand else None),
             "시험 AUC": round(roc_auc_score(y, s), 4),
             "시험 연도별 AUC": {int(v): round(roc_auc_score(y[yrs == v], s[yrs == v]), 4) for v in TEST},
             "시험 하락 전환 브랜드 AUC": round(roc_auc_score(y[tp], s[tp]), 4), "시험 미관측 AUC": round(roc_auc_score(y[na], s[na]), 4),
             "시험 상위10% 적중률": round(m6.top_precision(y, s, yrs), 4),
             "시험 Brier": round(float(np.mean((s - y) ** 2)), 4),
             "시험 연도별 예측 평균": {int(v): round(float(s[yrs == v].mean()), 3) for v in TEST}}
        if name != "기준(25개)":
            e["시험 기준 대비 차이 95%CI"] = m6.boot_diff(y, s, S["기준(25개)"], grp)[0]
        X = D[D.year == 2024]
        e["참고 2024(정답 일부)"] = round(roc_auc_score(X[Y], m6.fit_predict(MODEL, PARAM, D, 2024, feats)), 4)
        exp[name] = e
        print(f"[묶음] {name}: 검증 {e['검증 평균 AUC']:.4f} ({dv:+.4f}, {up}/3년) 채택 {e['채택']} | 시험 {e['시험 AUC']:.4f} 하락 전환 브랜드 {e['시험 하락 전환 브랜드 AUC']:.4f}")
    res["변수 묶음 실험"] = exp
    res["기준 재현 확인"] = {"본 모델 보고 검증": 0.765, "본 모델 보고 시험": 0.765,
                         "이번 검증": exp["기준(25개)"]["검증 평균 AUC"], "이번 시험": exp["기준(25개)"]["시험 AUC"]}

    # --- 피드백 2: 경고 기준(검증으로 고르고 시험에 적용)
    Vp = {"모델": [], "기준선": [], "y": [], "yr": []}
    for v in VAL:
        Dv = D[D.year == v]
        Vp["모델"].append(m6.fit_predict(MODEL, PARAM, D, v, F)); Vp["기준선"].append(BASELINE(Dv).values)
        Vp["y"].append(Dv[Y].values); Vp["yr"].append(Dv.year.values)
    Vp = {k: np.concatenate(v) for k, v in Vp.items()}
    St = {"모델": S["기준(25개)"], "기준선": BASELINE(T).values}
    tab = []
    for k in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50):
        r = {"상위 k%": int(k * 100)}
        for who in ("모델", "기준선"):
            a = warn_counts(y, St[who], yrs, k); p_, r_, f_ = pr(*a)
            r[who] = {"맞힘": a[0], "오경보": a[1], "놓침": a[2], "정밀도": p_, "재현율": r_, "F1": f_}
        tab.append(r)
    res["경고 기준: 상위 k%(시험)"] = tab
    fig_threshold(tab)
    grid = [round(x, 2) for x in np.arange(0.05, 1.001, 0.05)]   # 처음 0.65까지 잡았다가 검증 최적값이 끝에 걸려 1.00(전부 경고)까지 넓힘
    cost = {}
    for c in (1, 2, 3, 5):
        row = {}
        for who in ("모델", "기준선"):
            vc = {k: c * warn_counts(Vp["y"], Vp[who], Vp["yr"], k)[2] + warn_counts(Vp["y"], Vp[who], Vp["yr"], k)[1] for k in grid}
            kb = min(vc, key=vc.get)
            a = warn_counts(y, St[who], yrs, kb); p_, r_, _ = pr(*a)
            row[who] = {"검증으로 고른 상위 k%": int(round(kb * 100)), "시험 맞힘": a[0], "시험 오경보": a[1], "시험 놓침": a[2],
                        "시험 정밀도": p_, "시험 재현율": r_, "시험 비용": c * a[2] + a[1]}
        row["경고 안 함 비용"] = int(c * y.sum())
        row["모델 비용 절감(기준선 대비)"] = row["기준선"]["시험 비용"] - row["모델"]["시험 비용"]
        cost[f"놓침 1건 = 오경보 {c}건"] = row
    res["경고 기준: 비용 기반(검증에서 선택)"] = cost
    prob = {}
    for th in (0.3, 0.4, 0.5):
        f = St["모델"] >= th
        share = {int(v): round(float(f[yrs == v].mean()), 3) for v in TEST}
        a = (int((f & (y == 1)).sum()), int((f & (y == 0)).sum()), int((~f & (y == 1)).sum()))
        p_, r_, f_ = pr(*a)
        prob[f"확률 {th} 이상"] = {"연도별 경고 비율": share, "정밀도": p_, "재현율": r_, "F1": f_}
    res["경고 기준: 확률 기준(시험, 참고)"] = prob
    res["시험 연도별 실제 감소 비율"] = {int(v): round(float(y[yrs == v].mean()), 3) for v in TEST}

    (ROOT / "reports" / "feedback_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("기준 재현 확인", "경고 기준: 비용 기반(검증에서 선택)")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
