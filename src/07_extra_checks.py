"""7단계: 보고서용 추가 점검 — 누수·분할 방식·정답 정의 민감도·운영 기준점·보정·학습 범위
06_train_evaluate.py에서 고른 모델·하이퍼파라미터를 그대로 쓴다(여기서 다시 고르지 않는다).
결과: reports/ftc_extra_checks.json
"""
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ev", ROOT / "src" / "06_train_evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
F, Y, TEST = ev.F, ev.Y, ev.TEST_YEARS
R = json.loads((ROOT / "reports" / "ftc_results.json").read_text(encoding="utf-8"))
BEST = R["선택"]["모델"]
PAR = R["선택"]["하이퍼파라미터"][BEST]
auc = lambda y, s: round(float(roc_auc_score(y, s)), 3)


def load():
    P = pd.read_csv(ROOT / "data" / "processed" / "ftc_brand_year_panel.csv", low_memory=False)
    P[F] = P[F].replace([np.inf, -np.inf], np.nan)
    return P.sort_values(["year", "bid"], kind="stable").reset_index(drop=True)


def rolling_with(D, ycol, feats=F, shuffle_seed=None, train_mask=None):
    out = []
    for v in TEST:
        tr = D[(D.year <= v - 1)] if train_mask is None else D[(D.year <= v - 1) & train_mask]
        te = D[D.year == v]
        yt = tr[ycol].values
        if shuffle_seed is not None:
            yt = np.random.default_rng(shuffle_seed + v).permutation(yt)
        out.append(ev.make(BEST, PAR).fit(tr[feats], yt).predict_proba(te[feats])[:, 1])
    return np.concatenate(out)


def main():
    P = load()
    out = {}
    D = P[(P.stores >= 10) & P[Y].notna() & (P.year <= 2023)].reset_index(drop=True)
    T = D[D.year.isin(TEST)].reset_index(drop=True)

    # 1) 기술 통계(문제 상황)
    yr = D.groupby("year").agg(브랜드=("bid", "size"), 가맹점합계=("stores", "sum"), 감소10=(Y, "mean"))
    yr["커피음료_감소10"] = D[D.coffee == 1].groupby("year")[Y].mean()
    yr["커피음료_브랜드"] = D[D.coffee == 1].groupby("year").size()
    out["연도별"] = {int(k): {c: (round(float(v), 3) if isinstance(v, float) else int(v)) for c, v in r.items()} for k, r in yr.iterrows()}
    g = D.growth
    out["감소의 지속성"] = {
        "올해 10%+ 감소한 브랜드의 다음 해 10%+ 감소 비율": round(float(D[g <= -0.1][Y].mean()), 3),
        "올해 감소하지 않은 브랜드의 다음 해 10%+ 감소 비율": round(float(D[g >= 0][Y].mean()), 3),
        "올해 10%+ 감소 행": int((g <= -0.1).sum()), "올해 감소 안 함 행": int((g >= 0).sum())}
    b19 = P[(P.year == 2019) & (P.stores >= 10)][["bid", "stores"]]
    s23 = P[P.year == 2023].set_index("bid").stores
    later = b19.bid.map(s23)
    out["2019년 10곳 이상 브랜드의 2023년 상태"] = {
        "브랜드": len(b19), "가맹점이 줄었음": round(float((later < b19.stores).mean()), 3),
        "절반 이하로 줄었음": round(float((later <= 0.5 * b19.stores).mean()), 3),
        "자료에서 사라짐": round(float(later.isna().mean()), 3),
        "줄었거나 사라짐": round(float(((later < b19.stores) | later.isna()).mean()), 3)}
    print("[기술]", out["감소의 지속성"], out["2019년 10곳 이상 브랜드의 2023년 상태"])

    # 2) 결측 비율(사용 컬럼)
    out["특징 결측 비율"] = {f: round(float(D[f].isna().mean()), 3) for f in F}

    # 3) 분할 방식 비교: 무작위 행 분할 / 브랜드 묶음 분할 / 시간 롤링(본 평가)
    pred = pd.read_csv(ROOT / "data" / "processed" / "ftc_test_predictions.csv")
    assert (pred.bid.values == T.bid.values).all() and (pred.year.values == T.year.values).all(), "예측 파일과 시험 행 순서 불일치"
    sm = pred.risk_model.values
    y = T[Y].values
    split = {"시간 롤링(본 평가, 2021~2023 시험)": auc(y, sm)}
    for name, cv in [("무작위 행 5겹", KFold(5, shuffle=True, random_state=0)), ("브랜드 묶음 5겹", GroupKFold(5))]:
        s = np.zeros(len(D))
        for tr, te in cv.split(D, groups=D.bid):
            s[te] = ev.make(BEST, PAR).fit(D.loc[tr, F], D.loc[tr, Y]).predict_proba(D.loc[te, F])[:, 1]
        m = D.year.isin(TEST).values
        split[f"{name}(전체 2016~2023)"] = auc(D[Y], s)
        split[f"{name}(그중 2021~2023 행만)"] = auc(D[Y][m], s[m])
    out["분할 방식 비교"] = split
    print("[분할]", split)

    # 4) 정답 섞기(학습 정답을 무작위로 섞으면 시험 AUC가 0.5 근처여야 파이프라인에 누수가 없다)
    perm = [auc(y, rolling_with(D, Y, shuffle_seed=s)) for s in range(5)]
    out["정답 섞기 검사"] = {"시험 AUC 5회": perm, "평균": round(float(np.mean(perm)), 3)}
    print("[정답 섞기]", out["정답 섞기 검사"])

    # 5) 처음 보는 브랜드(그 해 이전 학습 자료에 한 번도 없던 브랜드)
    seen = np.array([b in set(D[D.year <= v - 1].bid) for b, v in zip(T.bid, T.year)])
    sb = -T.growth.fillna(0).values
    out["처음 보는 브랜드"] = {"행": int((~seen).sum()), "양성비율": round(float(y[~seen].mean()), 3),
                         "모델": auc(y[~seen], sm[~seen]), "기준선": auc(y[~seen], sb[~seen]),
                         "본 적 있는 브랜드: 모델": auc(y[seen], sm[seen]), "본 적 있는 브랜드: 기준선": auc(y[seen], sb[seen])}
    print("[처음 보는 브랜드]", out["처음 보는 브랜드"])

    # 6) 정답 정의 민감도(모델·하이퍼파라미터는 그대로, 다시 고르지 않음)
    sens = {}
    base_all = P[P.next_stores.notna() & (P.year <= 2023)].copy()
    for lab, k, mn in [("조금이라도 감소", None, 10), ("5% 이상 감소", 0.05, 10), ("10% 이상 감소(본 정의)", 0.10, 10),
                       ("20% 이상 감소", 0.20, 10), ("30% 이상 감소", 0.30, 10),
                       ("10% 이상, 30곳 이상 브랜드", 0.10, 30), ("10% 이상, 100곳 이상 브랜드", 0.10, 100)]:
        E = base_all[base_all.stores >= mn].copy()
        E["yy"] = (E.next_stores < E.stores) if k is None else (E.next_stores <= (1 - k) * E.stores)
        E["yy"] = E.yy.astype(float)
        E = E.sort_values(["year", "bid"], kind="stable").reset_index(drop=True)
        Te = E[E.year.isin(TEST)]
        s = rolling_with(E, "yy")
        sens[lab] = {"시험 행": len(Te), "양성비율": round(float(Te.yy.mean()), 3), "모델": auc(Te.yy, s),
                     "기준선(올해 증감률)": auc(Te.yy, -Te.growth.fillna(0))}
        print("[민감도]", lab, sens[lab])
    out["정답 정의 민감도"] = sens

    # 7) 학습 범위: 커피·음료만으로 학습 vs 외식 전체로 학습 → 커피·음료 시험
    cm = T.coffee.values == 1
    s_cof = rolling_with(D, Y, train_mask=(D.coffee == 1))
    out["학습 범위(커피·음료 시험)"] = {"외식 전체로 학습": auc(y[cm], sm[cm]), "커피·음료만으로 학습": auc(y[cm], s_cof[cm]),
                                "커피·음료 학습 행(2020년까지)": int(((D.coffee == 1) & (D.year <= 2020)).sum()),
                                "외식 전체 학습 행(2020년까지)": int((D.year <= 2020).sum())}
    print("[학습 범위]", out["학습 범위(커피·음료 시험)"])

    # 8) 운영 기준점: 연도별 위험 상위 q% 경고 / 확률 0.5 기준
    yrs = T.year.values
    ops = {}
    for q in (0.1, 0.2, 0.3):
        flag = np.zeros(len(T), bool)
        for v in TEST:
            m = yrs == v
            k = int(round(m.sum() * q))
            flag[np.where(m)[0][np.argsort(-sm[m])[:k]]] = True
        fb = np.zeros(len(T), bool)
        for v in TEST:
            m = yrs == v
            k = int(round(m.sum() * q))
            fb[np.where(m)[0][np.argsort(-sb[m])[:k]]] = True
        ops[f"상위 {int(q * 100)}% 경고"] = {"정밀도(모델)": round(float(y[flag].mean()), 3), "재현율(모델)": round(float(y[flag].sum() / y.sum()), 3),
                                        "정밀도(기준선)": round(float(y[fb].mean()), 3), "재현율(기준선)": round(float(y[fb].sum() / y.sum()), 3)}
        for name, f in (("모델", flag), ("기준선", fb)):            # 혼동행렬(보고서 표용): 같은 수를 경고했을 때의 칸별 건수
            ops[f"상위 {int(q * 100)}% 경고"][f"혼동행렬({name})"] = {
                "TP": int((f & (y == 1)).sum()), "FP": int((f & (y == 0)).sum()),
                "FN": int((~f & (y == 1)).sum()), "TN": int((~f & (y == 0)).sum())}
        g = np.where(T.growth.isna(), "올해 증감률 미관측", np.where(T.growth >= 0, "하락 전환 브랜드(올해 감소 안 함)", "올해 감소"))
        ops[f"상위 {int(q * 100)}% 경고"]["경고 구성(올해 증감률 상태별)"] = {        # 모델과 기준선이 경고를 어디에 썼는지
            k: {"경고(모델)": int((flag & (g == k)).sum()), "맞힘(모델)": int((flag & (g == k) & (y == 1)).sum()),
                "경고(기준선)": int((fb & (g == k)).sum()), "맞힘(기준선)": int((fb & (g == k) & (y == 1)).sum()),
                "실제 감소": int(((g == k) & (y == 1)).sum())}
            for k in ("올해 감소", "하락 전환 브랜드(올해 감소 안 함)", "올해 증감률 미관측")}
    th = sm >= 0.5
    tp, fp, fn, tn = int((th & (y == 1)).sum()), int((th & (y == 0)).sum()), int((~th & (y == 1)).sum()), int((~th & (y == 0)).sum())
    ops["확률 0.5 기준"] = {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "정밀도": round(tp / (tp + fp), 3), "재현율": round(tp / (tp + fn), 3),
                         "F1": round(2 * tp / (2 * tp + fp + fn), 3), "정확도": round((tp + tn) / len(y), 3),
                         "항상 '감소 안 함' 정확도": round(float(1 - y.mean()), 3)}
    out["운영 기준점"] = ops
    print("[운영]", ops)

    # 9) 보정(예측 확률이 실제 비율과 맞는가)
    clim = np.concatenate([np.full((yrs == v).sum(), D[D.year <= v - 1][Y].mean()) for v in TEST])
    bins = pd.qcut(sm, 10, labels=False, duplicates="drop")
    rel = pd.DataFrame({"b": bins, "p": sm, "y": y}).groupby("b").agg(예측평균=("p", "mean"), 실제비율=("y", "mean"), 행=("y", "size"))
    out["보정"] = {"Brier(모델)": round(float(brier_score_loss(y, sm)), 4), "Brier(학습기간 평균 비율)": round(float(brier_score_loss(y, clim)), 4),
                 "예측 평균": round(float(sm.mean()), 3), "실제 비율": round(float(y.mean()), 3),
                 "10분위": [{k: round(float(v), 3) for k, v in r.items()} for _, r in rel.iterrows()]}
    print("[보정]", {k: v for k, v in out["보정"].items() if k != "10분위"})

    # 10) 랜덤 포레스트와 부스팅 차이(같은 시험 행)
    s_rf = rolling_with(D, Y) if BEST == "랜덤 포레스트" else None
    rf_par = R["선택"]["하이퍼파라미터"]["랜덤 포레스트"]
    s_rf = np.concatenate([ev.make("랜덤 포레스트", rf_par).fit(D[D.year <= v - 1][F], D[D.year <= v - 1][Y]).predict_proba(D[D.year == v][F])[:, 1] for v in TEST])
    ci = ev.boot_diff(y, sm, s_rf, T.bid.values)[0]
    out["부스팅 − 랜덤포레스트 AUC 차이 95%CI"] = ci
    print("[RF 비교]", auc(y, s_rf), ci)

    out["연도별 시험 행"] = {int(v): {"행": int((yrs == v).sum()), "양성비율": round(float(y[yrs == v].mean()), 3)} for v in TEST}
    (ROOT / "reports" / "ftc_extra_checks.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
