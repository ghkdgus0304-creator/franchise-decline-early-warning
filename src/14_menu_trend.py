"""14단계: 피드백 1 보강 — 메뉴 단위 유행 변수(A안)와 메뉴 동향·메뉴 수요 예측(B안) (2026-11-22)

피드백 원문: 연도별로 테이블을 나눠서 EDA를 해 보고 모델에 반영하면 더 좋을 듯
            (예: 연도별로 유행했던 음식, 업종 분석, 연도별 브랜드 수요 예측, 미래에 있을 브랜드 예측)
11단계는 공정위 업종(15개) 수준만 모델에 넣어 봤다. 유행은 메뉴 단위(탕후루·마라탕 등)에서 생기므로 메뉴 단위로 다시 본다.

규칙(실행 전에 코드에 고정)
- 모델·변수 25개·분할은 06단계 그대로. 새 변수 묶음만 더한다.
- 채택: 검증(2018~2020) 평균 AUC가 기준 대비 +0.003 이상이고 3년 중 2년 이상 개선.
  보조 규칙: 2018년 검증의 학습 자료(2016~2017)에서 새 변수 값이 있는 비율이 50% 미만이면 2019·2020 두 해로 판정(평균 +0.003, 두 해 모두 개선).
- 시험(2021~2023)은 참고로만 보고한다.

메뉴 묶기(사람이 유행 메뉴를 고르지 않는다 — 사후 지식 방지)
- 공정위 브랜드 목록 '주요상품'의 첫 메뉴(쉼표·'등'·'외' 앞, 괄호 제거, 공백 제거). 동의어(SYN)만 합친다.
- v2(본 실험): 데이터 연도 t의 메뉴 키는 't년까지 브랜드 3개 이상에 나온 첫 메뉴'만 쓰고, 첫 메뉴(비면 브랜드명)에
  들어 있는 가장 긴 키로 묶는다(예: 과일탕후루 → 탕후루). 미래에 생긴 메뉴 이름은 쓰지 않는다.
- v1(처음 시도, 참고): 첫 메뉴 문자열 그대로. 메뉴가 2,673개로 쪼개져(값 있는 행 68%) v2로 고쳤다.
  결과를 본 뒤 고친 것이므로 두 결과를 모두 보고한다.
메뉴×연도 변수(가맹점 1곳 이상 외식 브랜드, 그 해 브랜드 3개 이상인 메뉴만)
- menu_store_growth 메뉴 가맹점 총수 t/t-1-1 · menu_brand_growth 메뉴 브랜드 수 t/t-1-1
- menu_new_share 메뉴 브랜드 중 공정위 자료 첫 등장 비율(2016 제외) · menu_peak_ratio 메뉴 가맹점 총수 t / 2016~t 최댓값
- rel_growth_menu 브랜드 올해 증감률 - 메뉴 가맹점 총수 증가율

B안: 메뉴 수요 예측(메뉴×연도, 2021~2023 롤링 시험) — 다음 해 메뉴 가맹점 총수의 로그 변화를
  (1) 변화 없음 (2) 올해 변화 유지 (3) 그래디언트 부스팅 회귀(메뉴 변수)로 맞혀 비교한다.
결과: reports/menu_results.json, data/processed/menu_year_panel.csv, data/processed/brand_menu.csv,
     reports/figures_feedback/fb6_menu_signal.png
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
from scipy.stats import spearmanr  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor  # noqa: E402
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
OUT = ROOT / "reports" / "figures_feedback"
OUT.mkdir(parents=True, exist_ok=True)
F, Y = list(ev.F), ev.Y
VAL, TEST = (2018, 2019, 2020), (2021, 2022, 2023)
PAR = dict(learning_rate=0.03, max_depth=3, min_samples_leaf=40)
NEW = ["menu_store_growth", "menu_brand_growth", "menu_new_share", "menu_peak_ratio", "rel_growth_menu"]
SYN = {"돈가스": "돈까스", "돈카츠": "돈까스", "아메리카노": "커피", "커피전문점": "커피", "에스프레소": "커피",
       "치킨전문점": "치킨", "후라이드치킨": "치킨", "버거": "햄버거", "수제버거": "햄버거", "닭도리탕": "닭볶음탕",
       "생맥주": "맥주", "주류": "주점", "포케": "샐러드", "포케볼": "샐러드", "요아정": "요거트아이스크림"}


def brand_info():
    p = ROOT / "data" / "raw" / "ftc" / "ftc_brand_info.csv"
    b = pd.read_csv(p if p.exists() else p.with_suffix(".csv.gz"), dtype=str)
    b = b[b.indutyLclasNm == "외식"].copy()
    b["year"] = b.jngBizCrtraYr.astype(int) - 1                  # 데이터 연도(기준년도 - 1)
    first = b.majrGdsNm.fillna("").str.split(r"[,，/·]| 등| 외", regex=True).str[0].str.strip().str.replace(r"\s", "", regex=True)
    return b, first


def menu_keys(version):
    b, first = brand_info()
    if version == "v1":
        b["menu"] = first.replace(SYN).replace("", np.nan)
        return b.dropna(subset=["menu"]).drop_duplicates(["brandMnno", "year"])[["brandMnno", "year", "menu"]], b
    b["raw"] = first.str.replace(r"\(.*?\)|\[.*?\]", "", regex=True).replace(SYN).replace("", np.nan)
    b["nm"] = b.brandNm.fillna("").str.replace(r"\s|\(.*?\)", "", regex=True)
    out = []
    for t in sorted(b.year.unique()):
        cnt = b[(b.year <= t) & b.raw.notna()].groupby("raw").brandMnno.nunique()
        K = sorted([k for k, v in cnt.items() if v >= 3 and len(k) >= 2], key=len, reverse=True)
        cur = b[b.year == t]

        def mp(r):
            for src in (r.raw, r.nm):
                if isinstance(src, str) and src:
                    for k in K:
                        if k in src:
                            return k
            return np.nan
        out.append(cur.assign(menu=cur.apply(mp, axis=1)))
    b = pd.concat(out)
    return b.dropna(subset=["menu"]).drop_duplicates(["brandMnno", "year"])[["brandMnno", "year", "menu"]], b


def build(version):
    P = pd.read_csv(ROOT / "data" / "processed" / "ftc_brand_year_panel.csv", low_memory=False)
    P[F] = P[F].replace([np.inf, -np.inf], np.nan)
    B, _ = menu_keys(version)
    X = P.merge(B, on=["brandMnno", "year"], how="left")
    X = X.merge(B.rename(columns={"brandMnno": "bid", "menu": "menu2"}), on=["bid", "year"], how="left")
    X["menu"] = X.menu.fillna(X.menu2)
    X = X.drop(columns="menu2").sort_values(["bid", "year"])
    X["menu"] = X.groupby("bid").menu.ffill()                     # 과거 값으로만 채운다
    A = X[(X.stores >= 1) & X.menu.notna()]
    g = A.groupby(["menu", "year"]).agg(st=("stores", "sum"), nb=("bid", "nunique"),
                                        new=("years_listed", lambda s: int((s == 1).sum()))).reset_index()
    full = pd.MultiIndex.from_product([g.menu.unique(), range(2016, 2026)], names=["menu", "year"])
    g = g.set_index(["menu", "year"]).reindex(full).reset_index().sort_values(["menu", "year"])
    g[["st", "nb", "new"]] = g[["st", "nb", "new"]].fillna(0)
    gg = g.groupby("menu")
    g["menu_store_growth"] = g.st / gg.st.shift(1).replace(0, np.nan) - 1
    g["menu_brand_growth"] = g.nb / gg.nb.shift(1).replace(0, np.nan) - 1
    g["menu_new_share"] = np.where(g.year > 2016, g.new / g.nb.replace(0, np.nan), np.nan)
    g["menu_peak_ratio"] = g.st / gg.st.cummax().replace(0, np.nan)
    ok = g.nb >= 3
    for c in ["menu_store_growth", "menu_brand_growth", "menu_new_share", "menu_peak_ratio"]:
        g.loc[~ok, c] = np.nan
        g[c] = g[c].clip(-1, 5)
    X = X.merge(g[["menu", "year"] + NEW[:4]], on=["menu", "year"], how="left")
    X["rel_growth_menu"] = X.growth - X.menu_store_growth
    X = X.sort_values(["year", "bid"], kind="stable")
    D = X[(X.stores >= 10) & X[Y].notna()].copy().reset_index(drop=True)
    return X, D, g


def run(D, feats, years):
    preds, aucs = [], {}
    for y in years:
        tr, te = D[D.year <= y - 1], D[D.year == y]
        p = HistGradientBoostingClassifier(max_iter=300, random_state=0, **PAR).fit(tr[feats], tr[Y]).predict_proba(te[feats])[:, 1]
        aucs[y] = round(roc_auc_score(te[Y], p), 4)
        preds.append(p)
    return aucs, np.concatenate(preds)


def experiment(version):
    X, D, g = build(version)
    avail18 = float(D[D.year <= 2017][NEW].notna().any(axis=1).mean())
    bv, _ = run(D, F, VAL); bt, sbt = run(D, F, TEST)
    nv, _ = run(D, F + NEW, VAL); nt, snt = run(D, F + NEW, TEST)
    use = VAL if avail18 >= 0.5 else (2019, 2020)
    d = {y: round(nv[y] - bv[y], 4) for y in use}
    mean_d = round(float(np.mean(list(d.values()))), 4)
    need = 2
    T = D[D.year.isin(TEST)].reset_index(drop=True)
    yT = T[Y].values
    rng = np.random.default_rng(0)
    ug = T.bid.unique()
    idx = {u: np.where(T.bid.values == u)[0] for u in ug}
    diffs = []
    for _ in range(500):
        s = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        diffs.append(roc_auc_score(yT[s], snt[s]) - roc_auc_score(yT[s], sbt[s]))
    res = {"메뉴 키 수": int(X.menu.nunique()), "메뉴 키 있음(10곳 이상 행)": round(float(X[X.stores >= 10].menu.notna().mean()), 3),
           "새 변수 값 있음(분석 행)": {c: round(float(D[c].notna().mean()), 3) for c in NEW},
           "2018 검증 학습자료 값 있음": round(avail18, 3), "판정 연도": list(use),
           "기준 검증": bv, "메뉴 변수 검증": nv, "검증 차이": d, "검증 평균 차이": mean_d,
           "채택": bool(mean_d >= 0.003 and sum(v > 0 for v in d.values()) >= need),
           "기준 시험": {**bt, "전체": round(roc_auc_score(yT, sbt), 4)},
           "메뉴 변수 시험": {**nt, "전체": round(roc_auc_score(yT, snt), 4)},
           "시험 차이 95%CI(참고, 브랜드 부트스트랩 500회)": [round(float(np.percentile(diffs, q)), 4) for q in (2.5, 97.5)]}
    return res, X, D, g, T, sbt, snt


def signals(D, g, T, sbt, snt):
    d = D[D.year <= 2023]
    out = {}
    b1 = pd.cut(d.menu_store_growth, [-1, -0.3, -0.1, 0, 0.1, 0.3, 1, 5.1])
    out["메뉴 시장 증감률 구간별 다음 해 10% 이상 감소"] = {str(k): {"행": int(v["size"]), "감소비율": round(float(v["mean"]), 3)}
                                                for k, v in d.groupby(b1, observed=True)[Y].agg(["size", "mean"]).iterrows()}
    b2 = pd.cut(d.menu_peak_ratio, [0, 0.5, 0.8, 0.95, 1.01])
    out["메뉴 시장 정점 대비 구간별 다음 해 10% 이상 감소"] = {str(k): {"행": int(v["size"]), "감소비율": round(float(v["mean"]), 3)}
                                                  for k, v in d.groupby(b2, observed=True)[Y].agg(["size", "mean"]).iterrows()}
    g = g.copy()
    g["next_menu_growth"] = g.groupby("menu").st.shift(-1) / g.st.replace(0, np.nan) - 1
    T = T.merge(g[["menu", "year", "next_menu_growth"]], on=["menu", "year"], how="left")
    m = (T.next_menu_growth <= -0.3).values
    yT = T[Y].values
    out["메뉴 붕괴 구간(다음 해 메뉴 가맹점 -30% 이하, 시험)"] = {
        "행": int(m.sum()), "실제 감소비율": round(float(yT[m].mean()), 3),
        "기준 AUC": round(roc_auc_score(yT[m], sbt[m]), 3), "메뉴 변수 AUC": round(roc_auc_score(yT[m], snt[m]), 3),
        "기준 평균 위험": round(float(sbt[m].mean()), 3), "메뉴 변수 평균 위험": round(float(snt[m].mean()), 3)}
    case = T[T.brand_name.fillna("").str.contains("탕후루") & (T.year == 2023)]
    y23 = T.year.values == 2023
    out["사례: 2023년 탕후루 브랜드"] = [{
        "브랜드": r.brand_name, "가맹점": int(r.stores), "다음 해": int(r.next_stores), "메뉴": r.menu,
        "메뉴 가맹점 증가율": None if pd.isna(r.menu_store_growth) else round(float(r.menu_store_growth), 2),
        "기준 위험 상위 %": round(float((sbt[y23] > sbt[i]).mean() * 100), 1),
        "메뉴 변수 위험 상위 %": round(float((snt[y23] > snt[i]).mean() * 100), 1)} for i, r in case.iterrows()]
    return out


def forecast(g):
    """B안: 메뉴×연도 다음 해 가맹점 총수 로그 변화 예측. 대상 = t년과 t+1년 모두 브랜드 3개 이상인 메뉴."""
    M = g.sort_values(["menu", "year"]).copy()
    gm = M.groupby("menu")
    M["y_next"] = np.log1p(gm.st.shift(-1)) - np.log1p(M.st)
    M["chg_now"] = np.log1p(M.st) - np.log1p(gm.st.shift(1))
    M["chg_prev"] = gm.chg_now.shift(1)
    M["log_st"] = np.log1p(M.st)
    M["log_nb"] = np.log1p(M.nb)
    M["menu_age"] = M.year - M.where(M.nb >= 3).groupby(M.menu).year.transform("min")
    M["ok"] = (M.nb >= 3) & (gm.nb.shift(-1) >= 3)
    feats = ["chg_now", "chg_prev", "log_st", "log_nb", "menu_new_share", "menu_brand_growth", "menu_peak_ratio", "menu_age"]
    M = M[M.ok & M.y_next.notna() & (M.year <= 2023)]
    rows = []
    for t in TEST:
        tr, te = M[M.year <= t - 1], M[M.year == t]
        mdl = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.03, max_depth=3, min_samples_leaf=20,
                                            loss="absolute_error", random_state=0).fit(tr[feats], tr.y_next)
        rows.append(te.assign(p_model=mdl.predict(te[feats]), p_zero=0.0, p_keep=te.chg_now.fillna(0)))
    R = pd.concat(rows)
    res = {"대상": f"메뉴×연도 {len(M):,}행(메뉴 {M.menu.nunique()}개), 시험 {len(R):,}행"}
    for k, lab in [("p_zero", "변화 없음"), ("p_keep", "올해 변화 유지"), ("p_model", "그래디언트 부스팅")]:
        e = (R[k] - R.y_next).abs()
        res[lab] = {"MAE(로그 변화)": round(float(e.mean()), 4),
                    "가맹점 가중 MAE": round(float(np.average(e, weights=R.st)), 4),
                    "방향 적중(증가/감소)": round(float(((R[k] > 0) == (R.y_next > 0)).mean()), 3) if k != "p_zero" else None,
                    "순위상관(스피어만)": round(float(spearmanr(R[k], R.y_next).correlation), 3) if k != "p_zero" else None}
    return res


def fig_signal(sig):
    a = sig["메뉴 시장 정점 대비 구간별 다음 해 10% 이상 감소"]
    b = sig["메뉴 시장 증감률 구간별 다음 해 10% 이상 감소"]
    la = ["정점의\n50% 이하", "50~80%", "80~95%", "95% 이상\n(정점 근처)"]
    lb = ["-30%\n이하", "-30~\n-10%", "-10~0%", "0~10%", "10~30%", "30~\n100%", "100%\n초과"]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [4, 7]}, sharey=True)
    for ax, dct, labs, title in [(axs[0], a, la, "메뉴 시장의 정점 대비 위치"), (axs[1], b, lb, "메뉴 시장 올해 증감률")]:
        v = [x["감소비율"] * 100 for x in dct.values()]
        n = [x["행"] for x in dct.values()]
        ax.bar(range(len(v)), v, color=f8.BLUE, width=0.65)
        for i, (x, k) in enumerate(zip(v, n)):
            ax.text(i, x + 1.2, f"{x:.0f}%", ha="center", fontsize=8, bbox=dict(fc=f8.SURF, ec="none", pad=0.6))
            ax.text(i, 2, f"{k:,}", ha="center", fontsize=6.5, color="white")
        ax.axhline(37.0, color=f8.INK2, lw=0.8, ls="--")
        ax.set_xticks(range(len(v))); ax.set_xticklabels(labs, fontsize=7.3)
        ax.set_title(title, fontsize=9, loc="left")
        f8.clean(ax)
    axs[0].set_ylabel("다음 해 10% 이상 감소(%)", fontsize=8)
    axs[1].text(6.4, 38.2, "외식 전체 37%", ha="right", fontsize=7.3, color=f8.INK2)
    axs[0].set_ylim(0, 62)
    fig.tight_layout()
    f8.OUT = OUT
    f8.save(fig, "fb6_menu_signal.png")


def main():
    r2, X, D, g, T, sbt, snt = experiment("v2")
    r1 = experiment("v1")[0]
    sig = signals(D, g, T, sbt, snt)
    fc = forecast(g)
    res = {"규칙": "검증(2018~2020) 평균 AUC +0.003 이상 & 3년 중 2년 이상 개선(값이 부족하면 2019·2020으로)",
           "A안 메뉴 변수 v2(본 실험)": r2, "A안 메뉴 변수 v1(처음 시도, 참고)": r1, "메뉴 신호(분석 표본 2016~2023)": sig,
           "B안 메뉴 수요 예측(시험 2021~2023)": fc}
    (ROOT / "reports" / "menu_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    g.to_csv(ROOT / "data" / "processed" / "menu_year_panel.csv", index=False, encoding="utf-8-sig")
    X[X.menu.notna()][["bid", "year", "menu"]].to_csv(ROOT / "data" / "processed" / "brand_menu.csv", index=False, encoding="utf-8-sig")
    fig_signal(sig)
    print(json.dumps({k: v for k, v in res.items() if k != "규칙"}, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
