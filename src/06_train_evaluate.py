"""6단계: 전국 외식 브랜드 '내년 가맹점 10% 이상 감소' 예측 — 모델 3종 비교·튜닝·시간 분할 평가

대상: 올해 가맹점 10곳 이상인 외식 브랜드 × 연도(2016~2023, 정답 = 다음 해 가맹점 수)
분할(모두 '그 해 이전 자료로만 학습')
  - 검증: 2018, 2019, 2020 → 하이퍼파라미터와 '가장 강한 기준선'을 여기서 고른다(시험 자료는 보지 않음)
  - 시험: 2021, 2022, 2023 롤링(각 해마다 그 전 해까지로 다시 학습)
  - 참고: 2024(정답인 2025년 말 수치가 아직 일부만 공개 → 본 평가에서 제외)
신뢰구간: 브랜드 단위 블록 부트스트랩(같은 브랜드의 연도들은 서로 닮았으므로)
결과: reports/ftc_results.json, data/processed/ftc_test_predictions.csv
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
VAL_YEARS, TEST_YEARS, EXTRA_YEAR = (2018, 2019, 2020), (2021, 2022, 2023), 2024
Y = "y_decline10"

GROUPS = {   # 특징 묶음(어떤 정보가 기준선 이상의 가치를 더하는지 보기 위해)
    "① 매장 수 흐름": ["log_stores", "growth", "growth_lag1", "peak_ratio", "brand_age", "years_listed"],
    "② 개점·종료·해지·양도": ["new_rate", "end_rate", "cancel_rate", "exit_rate", "exit_rate_lag1", "transfer_rate"],
    "③ 평균매출": ["log_sales", "sales_growth", "log_area_sales", "sales_rel_ind"],
    "④ 지역·직영·본부·업종": ["direct_ratio", "log_direct", "n_regions", "seoul_share", "capital_share", "top_region_share",
                       "hq_n_brands", "ind_growth", "ind_exit_rate"],
}
F = [f for g in GROUPS.values() for f in g]
BASELINES = {
    "기준선: 올해 증감률(줄수록 위험)": lambda d: -d.growth.fillna(0),
    "기준선: 계약종료·해지율": lambda d: d.exit_rate.fillna(0),
    "기준선: 최고점 대비 매장 수(낮을수록 위험)": lambda d: -d.peak_ratio,
}
MODELS = {
    "로지스틱 회귀": [dict(C=c) for c in (0.01, 0.1, 1.0)],
    "랜덤 포레스트": [dict(max_depth=d, min_samples_leaf=l) for d in (6, 12) for l in (10, 40)],
    "그래디언트 부스팅": [dict(learning_rate=lr, max_depth=d, min_samples_leaf=40) for lr in (0.03, 0.1) for d in (3, 6)],
}


def make(name, p):
    if name == "로지스틱 회귀":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                             LogisticRegression(C=p["C"], max_iter=5000))
    if name == "랜덤 포레스트":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=0, **p))
    return HistGradientBoostingClassifier(max_iter=300, random_state=0, **p)


def fit_predict(name, p, D, year, feats=F):
    tr, te = D[D.year <= year - 1], D[D.year == year]
    return make(name, p).fit(tr[feats], tr[Y]).predict_proba(te[feats])[:, 1]


def rolling(name, p, D, years, feats=F):
    return np.concatenate([fit_predict(name, p, D, y, feats) for y in years])


def top_precision(y, s, years, q=0.1):
    """연도별 위험 상위 10% 브랜드 중 실제로 10% 이상 줄어든 비율(서비스의 '경고 목록' 정확도)."""
    hits = []
    for yr in np.unique(years):
        m = years == yr
        k = max(1, int(round(m.sum() * q)))
        hits.append(y[m][np.argsort(-s[m])[:k]])
    return float(np.concatenate(hits).mean())


def boot_diff(y, a, b, groups, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    out = []
    for _ in range(n):
        s = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        if 0 < y[s].mean() < 1:
            out.append((roc_auc_score(y[s], a[s]) - roc_auc_score(y[s], b[s]), roc_auc_score(y[s], a[s])))
    out = np.array(out)
    return [round(float(np.percentile(out[:, 0], q)), 3) for q in (2.5, 97.5)], [round(float(np.percentile(out[:, 1], q)), 3) for q in (2.5, 97.5)]


def main():
    P = pd.read_csv(ROOT / "data" / "processed" / "ftc_brand_year_panel.csv", low_memory=False)
    P[F] = P[F].replace([np.inf, -np.inf], np.nan)
    P = P.sort_values(["year", "bid"], kind="stable")          # 롤링 예측(연도 순으로 이어 붙임)과 행 순서를 맞춘다
    D = P[(P.stores >= 10) & P[Y].notna()].copy().reset_index(drop=True)
    res = {"대상": f"외식 브랜드×연도(가맹점 10곳 이상) {len(D[D.year <= 2023]):,}행, 브랜드 {D[D.year <= 2023].bid.nunique():,}개",
           "양성비율(2016~2023)": round(float(D[D.year <= 2023][Y].mean()), 3)}

    # 1) 검증(2018~2020)으로 하이퍼파라미터·기준선 고르기
    V = D[D.year.isin(VAL_YEARS)]
    val = {}
    for k, f in BASELINES.items():
        val[k] = float(np.mean([roc_auc_score(V[V.year == y][Y], f(V[V.year == y])) for y in VAL_YEARS]))
    best_base = max(BASELINES, key=val.get)
    chosen = {}
    for name, grid in MODELS.items():
        sc = []
        for p in grid:
            aucs = [roc_auc_score(D[D.year == y][Y], fit_predict(name, p, D, y)) for y in VAL_YEARS]
            sc.append(np.mean(aucs))
            val[f"{name} {p}"] = float(np.mean(aucs))
        chosen[name] = grid[int(np.argmax(sc))]
        print(f"[검증] {name}: {chosen[name]} AUC {max(sc):.3f}")
    best_model = max(MODELS, key=lambda n: val[f"{n} {chosen[n]}"])
    print(f"[검증] 기준선 {best_base} {val[best_base]:.3f} / 최종 모델 {best_model}")
    res["검증(2018~2020 평균 AUC)"] = {k: round(v, 3) for k, v in val.items()}
    res["선택"] = {"모델": best_model, "하이퍼파라미터": {n: chosen[n] for n in MODELS}, "가장 강한 기준선": best_base}

    # 2) 시험(2021~2023 롤링)
    T = D[D.year.isin(TEST_YEARS)].reset_index(drop=True)
    y, yrs, grp = T[Y].values, T.year.values, T.bid.values
    S = {k: f(T).values for k, f in BASELINES.items()}
    for name in MODELS:
        S[name] = rolling(name, chosen[name], D, TEST_YEARS)
    test = {}
    for k, s in S.items():
        test[k] = {"AUC": round(roc_auc_score(y, s), 3), "평균정밀도": round(average_precision_score(y, s), 3),
                   "위험 상위10% 적중률": round(top_precision(y, s, yrs), 3),
                   "연도별 AUC": {int(v): round(roc_auc_score(y[yrs == v], s[yrs == v]), 3) for v in TEST_YEARS}}
        print(f"[시험] {k:28s} AUC {test[k]['AUC']:.3f}  AP {test[k]['평균정밀도']:.3f}  상위10% {test[k]['위험 상위10% 적중률']:.3f}  {test[k]['연도별 AUC']}")
    ci_d, ci_a = boot_diff(y, S[best_model], S[best_base], grp)
    test[best_model]["AUC_95CI"] = ci_a
    res["시험(2021~2023)"] = {"행": len(T), "양성비율": round(float(y.mean()), 3), "결과": test,
                           f"{best_model} − {best_base} AUC 차이 95%CI": ci_d}
    print(f"[시험] {best_model} − 기준선 AUC 차이 95%CI {ci_d}, 모델 AUC CI {ci_a}")

    # 3) 하위 집단: 커피·음료 / 하락 전환 브랜드(올해 줄지 않음) / 50곳 이상
    sub = {}
    for lab, m in [("커피·음료", T.coffee.values == 1),
                   ("하락 전환 브랜드(올해 증감률이 관측됐고 감소 안 함)", (T.growth.notna() & (T.growth >= 0)).values),
                   ("올해 증감률 미관측(처음 등장·공백 직후)", T.growth.isna().values),
                   ("가맹점 50곳 이상", T.stores.values >= 50)]:
        r = {"행": int(m.sum()), "양성": int(y[m].sum())}
        for k in [best_base, "기준선: 계약종료·해지율", best_model]:
            r[k] = round(roc_auc_score(y[m], S[k][m]), 3)
        r["상위10% 적중률(모델)"] = round(top_precision(y[m], S[best_model][m], yrs[m]), 3)
        r["상위10% 적중률(기준선)"] = round(top_precision(y[m], S[best_base][m], yrs[m]), 3)
        r["양성비율"] = round(float(y[m].mean()), 3)
        if m.sum() > 50:
            r["모델−기준선 차이 95%CI"] = boot_diff(y[m], S[best_model][m], S[best_base][m], grp[m])[0]
        sub[lab] = r
        print(f"[하위] {lab}: {r}")
    res["하위 집단"] = sub

    # 4) 특징 묶음을 하나씩 더해 가며(최종 모델 설정 고정)
    abl, feats = {}, []
    for gname, cols in GROUPS.items():
        feats = feats + cols
        s = rolling(best_model, chosen[best_model], D, TEST_YEARS, feats)
        abl[" + ".join(list(GROUPS)[: list(GROUPS).index(gname) + 1])] = round(roc_auc_score(y, s), 3)
        print(f"[묶음] ~{gname}: AUC {abl[list(abl)[-1]]:.3f}")
    res["특징 묶음 누적"] = abl

    # 5) 민감도: 다음 해 자료에서 사라진 브랜드(등록취소·미제출)도 '감소'로 볼 때
    E = P[(P.stores >= 10) & (P.year <= 2023) & P.y_exit.notna()].copy()
    E[Y] = ((E.y_decline10 == 1) | (E.y_exit == 1)).astype(float)
    E = E[E[Y].notna()].reset_index(drop=True)
    Te = E[E.year.isin(TEST_YEARS)]
    se = rolling(best_model, chosen[best_model], E, TEST_YEARS)
    res["민감도: 사라짐도 감소로"] = {"행": len(Te), "양성비율": round(float(Te[Y].mean()), 3),
                               best_model: round(roc_auc_score(Te[Y], se), 3),
                               best_base: round(roc_auc_score(Te[Y], BASELINES[best_base](Te)), 3)}
    print("[민감도]", res["민감도: 사라짐도 감소로"])

    # 6) 참고: 2024(정답 일부 공개)
    X = D[D.year == EXTRA_YEAR]
    if len(X):
        sx = fit_predict(best_model, chosen[best_model], D, EXTRA_YEAR)
        res["참고: 2024(정답 일부만 공개)"] = {"행": len(X), best_model: round(roc_auc_score(X[Y], sx), 3),
                                        best_base: round(roc_auc_score(X[Y], BASELINES[best_base](X)), 3)}
        print("[참고 2024]", res["참고: 2024(정답 일부만 공개)"])

    # 7) 어떤 특징이 중요한가: 2020년까지 학습 → 2021~2023 시험에서 순열 중요도(AUC 감소)
    tr = D[D.year <= 2020]
    mdl = make(best_model, chosen[best_model]).fit(tr[F], tr[Y])
    pi = permutation_importance(mdl, T[F], y, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=F).sort_values(ascending=False)
    res["순열 중요도(AUC 감소, 상위 12)"] = {k: round(float(v), 4) for k, v in imp.head(12).items()}
    print("[중요도]", res["순열 중요도(AUC 감소, 상위 12)"])

    out = T[["bid", "brand_name", "induty", "year", "stores", "next_stores", "growth", Y]].copy()
    out["risk_model"], out["risk_baseline"] = S[best_model], S[best_base]
    out.to_csv(ROOT / "data" / "processed" / "ftc_test_predictions.csv", index=False, encoding="utf-8-sig")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "ftc_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
