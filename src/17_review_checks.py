"""17단계: 분석 방법 검토(2026-11-22)에서 쓴 추가 점검 — 대안 방법 비교와 도메인 근거 확인

06단계의 모델·변수 25개·분할을 그대로 쓴다(여기서 다시 고르지 않는다). 결과: reports/review_checks.json
1) 대안 방법: 연속 목표(다음 해 로그 증감률) 회귀, 분류+회귀 순위 평균, 최근 가중·고정 길이 창, 작은 브랜드 정답 잡음 완화
2) 규모별 성능과 정답 잡음, 연도별 확률 보정
3) 도메인 근거: 증감 분산 분해, 직영 전환 비중, 서울 비중 가설, 공개 시점(2026-11-09 수집본 반영률), 브랜드당 관측 연수,
   평균매출 생존 편향, 급성장 구간, 계약 주기(만기 도래 변수 실험 포함), 2021년 등록 급증과 등록 코호트, 연도별 사라짐 비율,
   다음 해 감소 브랜드의 감소한 해 종료·해지율(경고 비용 근거)
"""
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ev", ROOT / "src" / "06_train_evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
F, Y = list(ev.F), ev.Y
PAR = dict(learning_rate=0.03, max_depth=3, min_samples_leaf=40)
VAL, TEST = (2018, 2019, 2020), (2021, 2022, 2023)
r3 = lambda x: round(float(x), 3)
r4 = lambda x: round(float(x), 4)


def panel():
    P = pd.read_csv(ROOT / "data" / "processed" / "ftc_brand_year_panel.csv", low_memory=False)
    P[F] = P[F].replace([np.inf, -np.inf], np.nan)
    return P


def clf(tr, te, feats=F, w=None, ycol=Y):
    m = HistGradientBoostingClassifier(max_iter=300, random_state=0, **PAR)
    return m.fit(tr[feats], tr[ycol], sample_weight=w).predict_proba(te[feats])[:, 1]


def roll(D, years, fn):
    return np.concatenate([fn(D[D.year <= y - 1], D[D.year == y]) for y in years])


def evaluate(D, years, s):
    T = D[D.year.isin(years)]
    y = T[Y].values
    by = {int(v): r4(roc_auc_score(y[T.year.values == v], s[T.year.values == v])) for v in years}
    return {"전체": r4(roc_auc_score(y, s)), "연도별": by, "연도 평균": r4(np.mean(list(by.values())))}


def alternatives(P):
    P = P.sort_values(["year", "bid"], kind="stable")
    D = P[(P.stores >= 10) & P[Y].notna()].copy().reset_index(drop=True)
    D["logchg"] = np.log1p(D.next_stores) - np.log1p(D.stores)
    out = {}
    bv, bt = roll(D, VAL, clf), roll(D, TEST, clf)
    out["재현(기준 모델)"] = {"검증": evaluate(D, VAL, bv), "시험": evaluate(D, TEST, bt)}
    T = D[D.year.isin(TEST)].reset_index(drop=True)
    yT, yrsT, yrsV = T[Y].values, T.year.values, D[D.year.isin(VAL)].year.values

    def reg(tr, te, loss):
        m = HistGradientBoostingRegressor(max_iter=300, random_state=0, loss=loss, **PAR)
        return -m.fit(tr[F], tr.logchg).predict(te[F])
    rv, rt = roll(D, VAL, lambda a, b: reg(a, b, "squared_error")), roll(D, TEST, lambda a, b: reg(a, b, "squared_error"))
    av, at = roll(D, VAL, lambda a, b: reg(a, b, "absolute_error")), roll(D, TEST, lambda a, b: reg(a, b, "absolute_error"))
    rk = lambda s, yrs: pd.Series(s).groupby(yrs).rank(pct=True).values
    out["연속 목표 회귀"] = {
        "회귀(평균 예측)": {"검증": evaluate(D, VAL, rv), "시험": evaluate(D, TEST, rt)},
        "회귀(중앙값 예측)": {"검증": evaluate(D, VAL, av), "시험": evaluate(D, TEST, at)},
        "분류+중앙값 회귀 순위 평균": {"검증": evaluate(D, VAL, rk(bv, yrsV) + rk(av, yrsV)),
                                "시험": evaluate(D, TEST, rk(bt, yrsT) + rk(at, yrsT))}}
    thr = {}
    for t in (0.0, 0.05, 0.1, 0.2, 0.3):
        yy = (T.next_stores < T.stores) if t == 0 else (T.next_stores <= (1 - t) * T.stores)
        thr[f"{int(t * 100)}%" if t else "조금이라도"] = {"분류(10% 정답 학습)": r3(roc_auc_score(yy, bt)), "중앙값 회귀": r3(roc_auc_score(yy, at))}
    out["연속 목표 회귀"]["정답 기준별 시험 AUC(한 번 학습)"] = thr

    # 규모별 성능과 정답 잡음
    bins, labs = [10, 20, 30, 50, 100, 1e9], ["10~19곳", "20~29곳", "30~49곳", "50~99곳", "100곳 이상"]
    T["size"] = pd.cut(T.stores, bins, right=False, labels=labs)
    D["size"] = pd.cut(D.stores, bins, right=False, labels=labs)
    base = -T.growth.fillna(0).values
    size = {}
    for lab in labs:
        m = (T["size"] == lab).values
        dm = D[(D["size"] == lab) & (D.year <= 2023)]
        pos = dm[dm[Y] == 1]
        size[lab] = {"시험 행": int(m.sum()), "시험 행 비중": r3(m.mean()), "양성비율": r3(yT[m].mean()),
                     "모델 AUC": r3(roc_auc_score(yT[m], bt[m])), "기준선 AUC": r3(roc_auc_score(yT[m], base[m])),
                     "양성 중 1~2곳만 감소(2016~2023)": r3(((pos.stores - pos.next_stores) <= 2).mean())}
    out["규모별"] = size
    out["연도별 확률 보정(시험)"] = {int(v): {"예측 평균": r3(bt[yrsT == v].mean()), "실제 비율": r3(yT[yrsT == v].mean())} for v in TEST}

    def recency(tr, te, half):
        return clf(tr, te, w=0.5 ** ((te.year.iloc[0] - 1 - tr.year) / half).values)

    def window(tr, te, k):
        return clf(tr[tr.year >= te.year.iloc[0] - k], te)

    def noise_label(tr, te):
        tr = tr.copy()
        tr["y2"] = ((tr.next_stores <= 0.9 * tr.stores) & (tr.stores - tr.next_stores >= 2)).astype(float)
        return clf(tr, te, ycol="y2")
    alt = {}
    for name, fn in [("최근 가중(반감기 2년)", lambda a, b: recency(a, b, 2.0)), ("최근 가중(반감기 4년)", lambda a, b: recency(a, b, 4.0)),
                     ("최근 4년 창", lambda a, b: window(a, b, 4)), ("최근 3년 창", lambda a, b: window(a, b, 3)),
                     ("학습 정답 = 10% 이상 & 2곳 이상 감소", noise_label),
                     ("로그 규모 가중", lambda a, b: clf(a, b, w=np.log(a.stores).values))]:
        alt[name] = {"검증": evaluate(D, VAL, roll(D, VAL, fn)), "시험": evaluate(D, TEST, roll(D, TEST, fn))}
    out["표류·잡음 대응"] = alt
    return out


def domain(P):
    P = P.sort_values(["bid", "year"]).copy()
    g = P.groupby("bid")
    ok1 = g.year.shift(-1) == P.year + 1
    for c in ["exit_rate", "sales_growth"]:
        P["next_" + c] = g[c].shift(-1).where(ok1)
    P["d_dms"] = g.r_dms.shift(-1) - P.r_dms
    start = (P.stores - P.newFrcsRgsCnt + P.ctrtEndCnt + P.ctrtCncltnCnt).clip(lower=1)
    for k in (1, 2, 3, 4, 5):
        P[f"new_share_l{k}"] = g.newFrcsRgsCnt.shift(k).where(g.year.shift(k) == P.year - k) / start
    D = P[(P.stores >= 10) & P[Y].notna() & (P.year <= 2023)].copy()
    out = {}
    d = D.dropna(subset=["growth", "new_rate", "exit_rate"])
    d = d[d.growth.abs() < 3]
    v = d.growth.var()
    w = D.groupby("bid").filter(lambda x: len(x) >= 4)
    out["증감 분산 분해"] = {"올해 증감률 분산 중 신규개점률과 공변 비중": r3(np.cov(d.growth, d.new_rate)[0, 1] / v),
                        "종료·해지율(-)과 공변 비중": r3(np.cov(d.growth, -d.exit_rate)[0, 1] / v),
                        "브랜드 안 연도별 표준편차 중앙값: 신규개점률": r3(w.groupby("bid").new_rate.std().median()),
                        "브랜드 안 연도별 표준편차 중앙값: 종료·해지율": r3(w.groupby("bid").exit_rate.std().median())}
    x = D[(D[Y] == 1) & D.d_dms.notna()]
    out["직영 전환"] = {"10% 이상 감소 건": int(len(x)),
                     "직영점이 감소 폭의 절반 이상 늘어난 비율": r3(((x.d_dms >= 0.5 * (x.stores - x.next_stores)) & (x.d_dms > 0)).mean()),
                     "직영점이 조금이라도 늘어난 비율": r3((x.d_dms > 0).mean())}
    sb = pd.qcut(D.seoul_share, 4, duplicates="drop")
    out["서울 비중 4분위"] = {str(k): {"종료·해지율 중앙값": r3(v["exit"]), "다음 해 감소비율": r3(v["y"])}
                         for k, v in D.groupby(sb, observed=True).agg(exit=("exit_rate", "median"), y=(Y, "mean")).iterrows()}
    b24, b23 = P[(P.year == 2024) & (P.stores >= 10)], P[(P.year == 2023) & (P.stores >= 10)]
    out["공개 시점(2026-11-09 수집본)"] = {
        "2024년 말 10곳 이상 브랜드": int(len(b24)), "그중 2025년 말 값 있음": r3(b24.next_stores.notna().mean()),
        "100곳 이상 중 2025년 말 값 있음": r3(b24[b24.stores >= 100].next_stores.notna().mean()),
        "참고: 2023년 말 10곳 이상 중 2024년 말 값 있음": r3(b23.next_stores.notna().mean()),
        "2025년 행의 출처": P[P.year == 2025].stores_src.value_counts().to_dict()}
    out["브랜드당 관측"] = {"분석 표본 행 수 중앙값": float(D.groupby("bid").size().median()),
                       "패널 전체 관측 연수 중앙값": float(P[P.bid.isin(D.bid)].groupby("bid").year.nunique().median()),
                       "4분위(25%)": float(P[P.bid.isin(D.bid)].groupby("bid").year.nunique().quantile(0.25))}
    gb = pd.cut(D.growth, [-1, -0.2, -0.05, 0.05, 0.2, 100])
    out["평균매출 생존 편향 점검(올해 증감률 구간별 평균매출 증감률 중앙값)"] = {str(k): r3(v) for k, v in D.groupby(gb, observed=True).sales_growth.median().items()}
    gb2 = pd.cut(D.growth, [-1, -0.3, -0.1, 0, 0.1, 0.3, 0.6, 1.0, 100])
    out["올해 증감률 구간별 다음 해 감소"] = {str(k): {"행": int(v["size"]), "감소비율": r3(v["mean"])} for k, v in D.groupby(gb2, observed=True)[Y].agg(["size", "mean"]).iterrows()}
    e = D[D.growth > 1]
    out["올해 +100% 초과 행의 경과 연수별 다음 해 감소"] = {str(k): {"행": int(v["size"]), "감소비율": r3(v["mean"])}
                                               for k, v in e.groupby(pd.cut(e.brand_age, [-1, 1, 3, 100]), observed=True)[Y].agg(["size", "mean"]).iterrows()}
    cyc = {}
    for k in (1, 2, 3, 4, 5):
        m = D[f"new_share_l{k}"].notna() & D.end_rate.notna()
        cyc[f"{k}년 전"] = {"계약종료율과 순위상관": r3(D.end_rate[m].corr(D[f"new_share_l{k}"][m], method="spearman")), "행": int(m.sum())}
    out["계약 주기: 계약종료율 vs k년 전 신규개점 비중"] = cyc
    # 만기 도래 변수 실험(06 설정 그대로)
    Q = P.copy()
    for k in (1, 2, 3):
        Q[f"due{k}"] = Q[f"new_share_l{k}"].clip(upper=3)
    Q = Q.sort_values(["year", "bid"], kind="stable")
    DQ = Q[(Q.stores >= 10) & Q[Y].notna()].reset_index(drop=True)
    due = {}
    for name, f in [("기준", F), ("+2년 전 신규개점 비중", F + ["due2"]), ("+1·2·3년 전 신규개점 비중", F + ["due1", "due2", "due3"])]:
        due[name] = {"검증": evaluate(DQ, VAL, roll(DQ, VAL, lambda a, b, f=f: clf(a, b, f))),
                     "시험": evaluate(DQ, TEST, roll(DQ, TEST, lambda a, b, f=f: clf(a, b, f)))}
    out["만기 도래 변수 실험"] = due
    # 2021년 등록 급증과 등록 코호트
    p = ROOT / "data" / "raw" / "ftc" / "ftc_brand_info.csv"
    b = pd.read_csv(p if p.exists() else p.with_suffix(".csv.gz"), dtype=str, usecols=["jngBizCrtraYr", "brandMnno"])
    b["yr"] = b.jngBizCrtraYr.astype(int)
    first = b.groupby("brandMnno").yr.min()
    c21, near = set(first[first == 2021].index), set(first[first.isin([2019, 2020, 2022, 2023])].index)
    X = P[(P.stores >= 10) & P[Y].notna() & P.year.isin([2022, 2023])]
    out["2021년 등록 급증"] = {
        "브랜드 목록 기준년도별 처음 나온 관리번호": {int(k): int(v) for k, v in first.value_counts().sort_index().items()},
        "2022~2023년 행의 다음 해 10% 이상 감소: 기준년도 2021 첫 등장": r3(X[X.bid.isin(c21)][Y].mean()),
        "같은 조건: 기준년도 2019·2020·2022·2023 첫 등장": r3(X[X.bid.isin(near)][Y].mean()),
        "행 수(2021 / 인접)": [int(X.bid.isin(c21).sum()), int(X.bid.isin(near).sum())]}
    O = P[(P.stores >= 10) & (P.year <= 2023)]
    out["연도별 다음 해 사라짐 비율(10곳 이상)"] = {int(k): r3(v) for k, v in O.groupby("year").y_exit.mean().items()}
    out["경고 비용 근거: 다음 해 10% 이상 감소 여부별 감소한 해(t+1)의 종료·해지율"] = {
        "감소(평균/중앙값)": [r3(D[D[Y] == 1].next_exit_rate.mean()), r3(D[D[Y] == 1].next_exit_rate.median())],
        "감소 아님(평균/중앙값)": [r3(D[D[Y] == 0].next_exit_rate.mean()), r3(D[D[Y] == 0].next_exit_rate.median())],
        "감소한 해(t+1)의 평균매출 증감률 중앙값(감소/아님)": [r3(D[D[Y] == 1].next_sales_growth.median()), r3(D[D[Y] == 0].next_sales_growth.median())]}
    return out


def main():
    P = panel()
    res = {"대안 방법": alternatives(P), "도메인 근거": domain(P)}
    (ROOT / "reports" / "review_checks.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
