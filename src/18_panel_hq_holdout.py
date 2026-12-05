"""18단계: 패널 분석(브랜드 고유 효과 · 연도 공통효과), 본부 변경 신호, 2024년 부분 홀드아웃

06단계의 모델 · 변수 25개 · 롤링 분할 · 채택 규칙(14단계와 같음)을 그대로 쓴다. 결과: reports/panel_results.json
1) 본부 변경 신호: 공정위 브랜드 목록의 본부 사업자등록번호 · 대표자명 · 법인명을 전년 목록과 비교한 변경 여부 5개
   - 데이터 연도 t 행 → 기준년도 t+1 목록(t년 말 자료와 함께 공개)과 기준년도 t 목록을 비교한다(미래 목록은 쓰지 않는다)
   - 대표자가 여러 명이면 이름 집합으로 보고, 겹치는 이름이 하나도 없을 때만 '변경'으로 본다(공동대표 추가는 변경 아님)
   - 채택: 검증(2018~2020) 평균 AUC가 기준 대비 +0.003 이상이고 3년 중 2년 이상 개선(학습 자료에 값이 절반도 없으면 2019 · 2020년으로 판정)
2) 패널 분석(선형확률모형, 브랜드 단위 군집 표준오차): 공통 표본에서
   (a) 고정효과 없음 (b) 연도 고정효과 (c) 브랜드 + 연도 고정효과 (d) 브랜드 + 업종×연도 고정효과
   - 연도 고정효과 = 그 해 모든 브랜드가 함께 받은 충격(연도 공통효과). 신호 7개를 통제한 연도 더미로 크기와 95% CI를 구한다
   - 탕후루처럼 특정 연도 · 특정 메뉴의 사건은 메뉴 시장 × 연도 효과가 되지만, 10곳 이상 탕후루 브랜드가 1개뿐이라 따로 추정할 수 없다
3) 연도 공통효과를 예측에 넣기: 예측 시점에 알 수 있는 '올해 전체 · 업종 · 메뉴 시장의 10% 이상 감소 비율'을 변수로 넣어 채택 규칙으로 판정하고,
   같은 정보로 확률 수준을 보정(직전 해 감소 비율로 오즈 이동)했을 때 확률 오차(ECE)가 얼마나 줄어드는지 본다
4) 2024년 부분 홀드아웃: 2023년 행까지로 학습해 2024년 행을 채점(정답 = 2025년 말, 2026-11-09 수집본에서 관측된 1,990개).
   정답이 관측된 브랜드가 무작위가 아니므로, 관측 확률의 역수로 가중한 AUC도 함께 본다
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
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ev = load("ev", "06_train_evaluate.py")
pb = load("pb", "05_build_ftc_panel.py")
F, Y = list(ev.F), ev.Y
VAL, TEST = (2018, 2019, 2020), (2021, 2022, 2023)
PAR = dict(learning_rate=0.03, max_depth=3, min_samples_leaf=40)
HQ = ["hq_rep_chg", "hq_brno_chg", "hq_corp_chg", "hq_any_chg", "hq_chg_cum"]
YC = ["yr_decl_share", "ind_decl_share", "menu_decl_share"]
plt.rcParams["font.family"] = ["Apple SD Gothic Neo", "Noto Sans CJK KR", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False
logging_quiet = __import__("logging").getLogger("matplotlib.font_manager").setLevel(40)
FIG = ROOT / "reports" / "figures_feedback"
r4 = lambda x: round(float(x), 4)


# ---------------------------------------------------------------- 자료
def panel():
    P = pd.read_csv(ROOT / "data" / "processed" / "ftc_brand_year_panel.csv", low_memory=False)
    P[F] = P[F].replace([np.inf, -np.inf], np.nan)
    return P


def names(x):
    """대표자명 → 이름 집합('홍길동, 김철수' · '홍길동 외 1인' 모두 처리)."""
    x = str(x).replace("외", ",").replace("/", ",").replace("·", ",")
    return frozenset(t for t in (s.strip().split(" ")[0] for s in x.split(",")) if len(t) >= 2 and not t[-1].isdigit())


def hq_changes(P):
    s, b, _ = pb.load()
    _, canon = pb.attach_id(s, b)
    b = b[b.indutyLclasNm == "외식"].copy()
    to_bid = P.dropna(subset=["brandMnno"]).drop_duplicates("brandMnno").set_index("brandMnno").bid
    b["key"] = b.brandMnno.map(lambda x: canon.get(x, x))
    b["bid"] = b.key.map(to_bid).fillna(b.brandMnno.map(to_bid))
    b = b.dropna(subset=["bid"])
    b["rep"] = b.jnghdqrtrsRprsvNm.map(names)
    b["corp"] = pb.norm(b.corpNm)
    g = b.groupby(["bid", "yr"]).agg(rep=("rep", lambda v: frozenset().union(*v)), brno=("brno", lambda v: frozenset(v.dropna())),
                                     corp=("corp", lambda v: frozenset(v[v != ""]))).reset_index().sort_values(["bid", "yr"])
    prev = g.groupby("bid").shift(1)
    ok = (g.groupby("bid").yr.shift(1) == g.yr - 1)                  # 바로 전 해 목록이 있을 때만 비교
    for c, out in [("rep", "hq_rep_chg"), ("brno", "hq_brno_chg"), ("corp", "hq_corp_chg")]:
        v = [float(len(a) > 0 and len(p) > 0 and not (a & p)) if o and isinstance(p, frozenset) else np.nan
             for a, p, o in zip(g[c], prev[c], ok)]
        g[out] = v
    g["hq_any_chg"] = g[["hq_rep_chg", "hq_brno_chg", "hq_corp_chg"]].max(axis=1, skipna=True).where(ok)
    g["hq_chg_cum"] = g.groupby("bid").hq_any_chg.transform(lambda v: v.fillna(0).cumsum()).where(ok)
    g["year"] = g.yr - 1                                             # 기준년도 t+1 목록 → 데이터 연도 t
    return g[["bid", "year"] + HQ]


def year_common(P, menu):
    """예측 시점(t년 말 자료 공개 때)에 알 수 있는 연도 공통 신호: t-1 → t년의 10% 이상 감소 비율(전체 · 업종 · 메뉴 시장)."""
    Q = P[(P.stores >= 10) & P[Y].notna()][["bid", "year", "induty", Y]].merge(menu, on=["bid", "year"], how="left")
    yr = Q.groupby("year")[Y].mean().rename("yr_decl_share")
    ind = Q.groupby(["induty", "year"])[Y].agg(["mean", "size"])
    ind = ind["mean"].where(ind["size"] >= 10).rename("ind_decl_share")
    mn = Q.dropna(subset=["menu"]).groupby(["menu", "year"])[Y].agg(["mean", "size"])
    mn = mn["mean"].where(mn["size"] >= 5).rename("menu_decl_share")
    X = P[["bid", "year", "induty"]].merge(menu, on=["bid", "year"], how="left")
    X["prev"] = X.year - 1                                            # t-1년 행의 정답 = t년 말까지의 감소(이미 관측)
    X = X.merge(yr.rename_axis("prev").reset_index(), on="prev", how="left")
    X = X.merge(ind.reset_index().rename(columns={"year": "prev"}), on=["induty", "prev"], how="left")
    X = X.merge(mn.reset_index().rename(columns={"year": "prev"}), on=["menu", "prev"], how="left")
    return X[["bid", "year"] + YC]


# ---------------------------------------------------------------- 평가 도구
def run(D, feats, years):
    preds, aucs = [], {}
    for y in years:
        tr, te = D[D.year <= y - 1], D[D.year == y]
        p = HistGradientBoostingClassifier(max_iter=300, random_state=0, **PAR).fit(tr[feats], tr[Y]).predict_proba(te[feats])[:, 1]
        aucs[y] = r4(roc_auc_score(te[Y], p))
        preds.append(p)
    return aucs, np.concatenate(preds)


def boot(y, a, b, groups, n=500, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {u: np.where(groups == u)[0] for u in ug}
    d = []
    for _ in range(n):
        s = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        d.append(roc_auc_score(y[s], a[s]) - roc_auc_score(y[s], b[s]))
    return [r4(np.percentile(d, q)) for q in (2.5, 97.5)]


def adopt(D, new, label):
    avail = float(D[D.year <= 2017][new].notna().any(axis=1).mean())
    bv, _ = run(D, F, VAL); nv, _ = run(D, F + new, VAL)
    bt, sb = run(D, F, TEST); nt, sn = run(D, F + new, TEST)
    use = VAL if avail >= 0.5 else (2019, 2020)
    d = {y: r4(nv[y] - bv[y]) for y in use}
    md = r4(np.mean(list(d.values())))
    T = D[D.year.isin(TEST)]
    yT = T[Y].values
    res = {"묶음": label, "변수": new, "2018 검증 학습자료 값 있음": round(avail, 3), "판정 연도": list(use),
           "검증 차이": d, "검증 평균 차이": md, "나아진 해": int(sum(v > 0 for v in d.values())),
           "채택": bool(md >= 0.003 and sum(v > 0 for v in d.values()) >= 2),
           "기준 시험": r4(roc_auc_score(yT, sb)), "새 변수 시험": r4(roc_auc_score(yT, sn)),
           "시험 연도별": {y: [bt[y], nt[y]] for y in TEST},
           "시험 차이 95%CI(참고)": boot(yT, sn, sb, T.bid.values)}
    print(f"[채택 규칙] {label}: 검증 {md:+.4f} ({res['나아진 해']}/{len(use)}) → {'채택' if res['채택'] else '미채택'} | 시험 {res['기준 시험']} → {res['새 변수 시험']} CI {res['시험 차이 95%CI(참고)']}")
    return res, sb


def ece(y, p, bins=10):
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    df = pd.DataFrame({"y": y, "p": p, "q": q})
    g = df.groupby("q").agg(y=("y", "mean"), p=("p", "mean"), n=("y", "size"))
    return float((g.n * (g.y - g.p).abs()).sum() / g.n.sum())


# ---------------------------------------------------------------- 1) 본부 변경
def hq_section(D):
    out = {}
    T = D[D.year.isin(range(2017, 2024))]
    out["값 있음(분석 행, 2017~2023)"] = r4(T.hq_any_chg.notna().mean())
    out["변경 비율(본부 변경 있음)"] = {c: r4(T[c].mean()) for c in HQ[:4]}
    for c in HQ[:4]:
        m = T[c].notna()
        out[f"다음 해 감소 비율: {c}"] = {"변경": r4(T[m & (T[c] == 1)][Y].mean()), "유지": r4(T[m & (T[c] == 0)][Y].mean()),
                                    "변경 행": int((m & (T[c] == 1)).sum())}
    # 규모 구간별(같은 표본에서)
    T = T.assign(size=pd.cut(T.stores, [9, 29, 99, 1e9], labels=["10~29곳", "30~99곳", "100곳 이상"]))
    out["규모별 다음 해 감소 비율(본부 변경 / 유지)"] = {
        str(k): [r4(g[g.hq_any_chg == 1][Y].mean()), r4(g[g.hq_any_chg == 0][Y].mean()), int((g.hq_any_chg == 1).sum())]
        for k, g in T.groupby("size", observed=True)}
    out["채택 실험"], _ = adopt(D, HQ, "본부 변경 5개(사업자번호 · 대표자 · 법인명)")
    return out


# ---------------------------------------------------------------- 2) 패널 분석
SIG = {"new_rate": "신규개점률", "exit_rate": "종료·해지율", "transfer_rate": "명의변경률", "growth": "올해 증감률",
       "sales_growth": "평균매출 증감률", "sales_rel_ind": "업종 중앙값 대비 매출", "hq_any_chg": "본부 변경(0/1)"}


def panel_section(D, menu, P):
    import pyfixest as pf
    A = D[D.year <= 2023].merge(menu, on=["bid", "year"], how="left")
    cols = list(SIG)
    A = A.dropna(subset=cols).copy()
    for c in cols:
        A[c] = A[c].clip(A[c].quantile(0.01), A[c].quantile(0.99))
        if c != "hq_any_chg":
            A[c] = (A[c] - A[c].mean()) / A[c].std()                 # 1 표준편차당 효과
    A["y"] = A[Y] * 100                                               # %p 단위
    A["ind_year"] = A.induty + "_" + A.year.astype(str)
    rhs = " + ".join(cols)
    specs = {"(a) 고정효과 없음": f"y ~ {rhs}", "(b) 연도": f"y ~ {rhs} | year", "(c) 브랜드 + 연도": f"y ~ {rhs} | bid + year",
             "(d) 브랜드 + 업종×연도": f"y ~ {rhs} | bid + ind_year"}
    nb = A.groupby("bid").size()
    res = {"표본": {"행": len(A), "브랜드": int(A.bid.nunique()), "연도": f"{A.year.min()}~{A.year.max()}",
                  "양성 비율": r4(A[Y].mean()), "브랜드당 행(평균)": round(float(nb.mean()), 2),
                  "2개 연도 이상 브랜드 비율": r4((nb >= 2).mean()),
                  "제외 이유": "신호 7개가 모두 있는 행만(평균매출 증감률 · 본부 변경은 전년 자료가 필요해 2017년부터)"}, "모형": {}}
    for k, f in specs.items():
        m = pf.feols(f, data=A, vcov={"CRV1": "bid"})
        t = m.tidy()
        res["모형"][k] = {"R2": r4(m._r2), "조정 R2": r4(m._adj_r2),
                         "within R2": r4(m._r2_within) if getattr(m, "_r2_within", None) is not None else None,
                         "계수(%p, 95%CI)": {SIG[c]: [round(float(t.loc[c, "Estimate"]), 2), round(float(t.loc[c, "2.5%"]), 2),
                                                    round(float(t.loc[c, "97.5%"]), 2)] for c in cols}}
        print(f"[패널] {k}: R2 {m._r2:.3f}", {SIG[c]: round(float(t.loc[c, 'Estimate']), 2) for c in cols})
    # 연도 공통효과: 신호 7개를 통제한 연도 더미(기준 2017년), 브랜드 군집 표준오차
    m = pf.feols(f"y ~ {rhs} + C(year)", data=A, vcov={"CRV1": "bid"})
    t = m.tidy()
    ye = {int(i.split("[T.")[1].rstrip("]")): [round(float(r.Estimate), 2), round(float(r["2.5%"]), 2), round(float(r["97.5%"]), 2)]
          for i, r in t.iterrows() if i.startswith("C(year)")}
    base = int(A.year.min())
    ye = {base: [0.0, 0.0, 0.0], **ye}
    raw = (A.groupby("year")[Y].mean() * 100).round(1)
    res["연도 공통효과(신호 7개 통제, 기준 연도 대비 %p, 95%CI)"] = ye
    res["연도별 단순 감소 비율(%, 같은 표본)"] = {int(k): float(v) for k, v in raw.items()}
    res["기준 연도"] = base
    # 브랜드 고정효과를 넣은 모형의 연도 효과는 브랜드 나이(= 연도 - 개시연도)와 겹친다(나이 · 연도 · 개시 시점 식별 문제)
    fe = pf.feols(specs["(c) 브랜드 + 연도"], data=A).fixef()
    yc = fe[fe.variable == "year"].set_index("level").coefficient.astype(float).rename(index=lambda s: int(float(s))).sort_index()
    res["참고: 모형 (c)의 연도 효과(브랜드 수명주기와 섞임)"] = {int(k): round(float(v - yc.iloc[0]), 2) for k, v in yc.items()}
    # 분산 중 고정효과 묶음의 몫(신호 없이): 집단 평균으로 맞춘 R2와 조정 R2
    def r2_group(keys):
        mu = A.groupby(keys).y.transform("mean")
        ss = ((A.y - mu) ** 2).sum(); st = ((A.y - A.y.mean()) ** 2).sum()
        k = A.groupby(keys).ngroups
        return [r4(1 - ss / st), r4(1 - (ss / (len(A) - k)) / (st / (len(A) - 1)))]
    res["고정효과만의 설명력(R2, 조정 R2)"] = {"연도": r2_group(["year"]), "업종×연도": r2_group(["induty", "year"]),
                                       "브랜드": r2_group(["bid"])}
    # 탕후루: 특정 연도 · 특정 메뉴의 사건
    t2 = P[P.brand_name.fillna("").str.contains("탕후루") & (P.year == 2023)]
    Q = D[D.year <= 2023]
    res["탕후루"] = {"2023년 말 탕후루 브랜드(가맹점 1곳 이상)": int(len(t2)), "그중 10곳 이상": int((t2.stores >= 10).sum()),
                   "가맹점 합계 2023 → 2024": [int(t2.stores.sum()), int(t2.next_stores.sum())],
                   "업종": sorted(t2.induty.dropna().unique().tolist()),
                   "업종 × 2023년 다음 해 감소 비율": {i: r4(Q[(Q.induty == i) & (Q.year == 2023)][Y].mean()) for i in ["기타 외식", "기타 외국식"]},
                   "업종 8년 평균": {i: r4(Q[Q.induty == i][Y].mean()) for i in ["기타 외식", "기타 외국식"]},
                   "직전 해(2022 → 2023) 탕후루 메뉴 시장 감소 비율": r4(Q[Q.brand_name.fillna("").str.contains("탕후루") & (Q.year == 2022)][Y].mean())}
    return res, ye, raw


# ---------------------------------------------------------------- 3) 연도 공통효과와 예측 · 확률 보정
def year_common_section(D):
    out = {}
    out["채택 실험"], sb = adopt(D, YC, "연도 공통 신호 3개(올해 전체 · 업종 · 메뉴 시장 감소 비율)")
    T = D[D.year.isin(TEST)].reset_index(drop=True)
    y = T[Y].values
    # 확률 수준 보정: 학습 자료 평균 감소 비율 대비 '직전 해(t-1 → t) 감소 비율'로 오즈를 옮긴다(예측 시점에 알 수 있는 값)
    adj, info = np.empty_like(sb), {}
    for yr in TEST:
        m = T.year.values == yr
        tr = D[D.year <= yr - 1]
        base_tr = tr[Y].mean()
        last = tr[tr.year == yr - 1][Y].mean()
        k = (last / (1 - last)) / (base_tr / (1 - base_tr))
        o = sb[m] / (1 - sb[m]) * k
        adj[m] = o / (1 + o)
        info[yr] = {"학습 평균": r4(base_tr), "직전 해": r4(last), "실제": r4(y[m].mean()), "예측 평균(원래)": r4(sb[m].mean()),
                    "예측 평균(보정)": r4(adj[m].mean())}
    out["확률 수준 보정(직전 해 감소 비율로 오즈 이동)"] = {
        "연도별": info, "ECE 원래": r4(ece(y, sb)), "ECE 보정": r4(ece(y, adj)),
        "Brier 원래": r4(np.mean((sb - y) ** 2)), "Brier 보정": r4(np.mean((adj - y) ** 2)),
        "AUC 원래": r4(roc_auc_score(y, sb)), "AUC 보정": r4(roc_auc_score(y, adj)),
        "연도별 AUC 원래 = 보정": all(r4(roc_auc_score(y[T.year == v], sb[T.year == v])) == r4(roc_auc_score(y[T.year == v], adj[T.year == v])) for v in TEST)}
    print("[확률 보정]", {k: v for k, v in out["확률 수준 보정(직전 해 감소 비율로 오즈 이동)"].items() if k != "연도별"})
    return out


# ---------------------------------------------------------------- 4) 2024 부분 홀드아웃
def holdout_section(P):
    P = P.sort_values(["year", "bid"], kind="stable")
    D = P[(P.stores >= 10) & P[Y].notna()].copy().reset_index(drop=True)
    X = P[(P.stores >= 10) & (P.year == 2024)].copy().reset_index(drop=True)
    tr = D[D.year <= 2023]
    mdl = HistGradientBoostingClassifier(max_iter=300, random_state=0, **PAR).fit(tr[F], tr[Y])
    X["risk"] = mdl.predict_proba(X[F])[:, 1]
    X["base"] = -X.growth.fillna(0)
    X["obs"] = X[Y].notna().astype(int)
    L = X[X.obs == 1]
    y = L[Y].values
    out = {"2024년 말 10곳 이상 브랜드": len(X), "정답 관측(2025년 말 자료 있음)": len(L), "관측 비율": r4(X.obs.mean()),
           "AUC 모델": r4(roc_auc_score(y, L.risk)), "AUC 기준선": r4(roc_auc_score(y, L.base)),
           "AUC 차이 95%CI": boot(y, L.risk.values, L.base.values, L.bid.values),
           "양성 비율": r4(y.mean())}
    # 관측 여부는 무엇과 관련 있나
    X["size"] = pd.cut(X.stores, [9, 29, 99, 1e9], labels=["10~29곳", "30~99곳", "100곳 이상"])
    out["규모별 관측 비율"] = {str(k): r4(v) for k, v in X.groupby("size", observed=True).obs.mean().items()}
    X["rq"] = pd.qcut(X.risk, 5, labels=["위험 최하위 20%", "2", "3", "4", "위험 최상위 20%"])
    out["위험 5분위별 관측 비율"] = {str(k): r4(v) for k, v in X.groupby("rq", observed=True).obs.mean().items()}
    # 관측 확률 역수 가중: 관측 여부를 t년 말 변수로 예측(로지스틱)
    Z = X[F].fillna(X[F].median())
    Z = (Z - Z.mean()) / Z.std().replace(0, 1)
    pr = LogisticRegression(C=0.1, max_iter=5000).fit(Z, X.obs).predict_proba(Z)[:, 1]
    out["관측 여부 예측 AUC(무작위면 0.5)"] = r4(roc_auc_score(X.obs, pr))
    w = 1 / np.clip(pr[X.obs.values == 1], 0.05, 1)
    out["역수 가중 AUC 모델"] = r4(roc_auc_score(y, L.risk, sample_weight=w))
    out["역수 가중 AUC 기준선"] = r4(roc_auc_score(y, L.base, sample_weight=w))
    # 하락 전환 브랜드(올해 줄지 않음)
    m = (L.growth.notna() & (L.growth >= 0)).values
    out["하락 전환 브랜드"] = {"행": int(m.sum()), "양성": int(y[m].sum()), "AUC 모델": r4(roc_auc_score(y[m], L.risk[m])),
                          "AUC 기준선": r4(roc_auc_score(y[m], L.base[m]))}
    print("[2024 홀드아웃]", out)
    return out


# ---------------------------------------------------------------- 그림
def fig_year_effects(ye, raw):
    fig, ax = plt.subplots(figsize=(6.6, 2.6), dpi=200)
    yrs = list(raw.index)
    ax.plot(yrs, raw.values - raw.iloc[0], "o-", color="#9aa4b2", lw=1.6, ms=4, label=f"단순 감소 비율({yrs[0]}년 대비)")
    e = np.array([ye[y] for y in yrs])
    ax.fill_between(yrs, e[:, 1], e[:, 2], color="#1f66c1", alpha=0.12, lw=0)
    ax.plot(yrs, e[:, 0], "o-", color="#1f66c1", lw=2, ms=4.5, label="연도 공통효과(신호 7개 통제, 95% CI)")
    rr = raw.values - raw.iloc[0]
    for x, v, g in zip(yrs, e[:, 0], rr):
        ax.annotate(f"{v:+.1f}", (x, v), textcoords="offset points", xytext=(0, 6 if v >= g else -12), ha="center", fontsize=7, color="#1f66c1")
    ax.axhline(0, color="#cbd5e1", lw=0.8)
    ax.set_xticks(yrs); ax.set_xticklabels([f"{y}→{y + 1}" for y in yrs], fontsize=7)
    ax.set_ylabel(f"{yrs[0]}년 대비 %p", fontsize=8); ax.tick_params(axis="y", labelsize=7)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fb8_year_effects.png"); plt.close(fig)


def main():
    P = panel()
    mt = load("mt", "14_menu_trend.py")
    menu = mt.build("v2")[0][["bid", "year", "menu"]].dropna().drop_duplicates(["bid", "year"])
    P = P.merge(hq_changes(P), on=["bid", "year"], how="left").merge(year_common(P, menu), on=["bid", "year"], how="left")
    P = P.sort_values(["year", "bid"], kind="stable")
    D = P[(P.stores >= 10) & P[Y].notna()].copy().reset_index(drop=True)
    res = {"본부 변경": hq_section(D)}
    res["패널 분석"], ye, raw = panel_section(D, menu, P)
    res["연도 공통효과와 예측"] = year_common_section(D)
    res["2024 부분 홀드아웃"] = holdout_section(P)
    fig_year_effects(ye, raw)
    (ROOT / "reports" / "panel_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
