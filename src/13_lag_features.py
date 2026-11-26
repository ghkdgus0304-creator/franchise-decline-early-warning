"""13단계: 시차(래그) 변수 실험 → reports/lag_results.json (중간발표 피드백 후속: '기간별로 테이블을 나눠 분석' 중 C안)

지금 모델은 작년 값을 2개만 쓴다(작년 증감률, 작년 종료·해지율). 같은 브랜드의 t-1, t-2년 값을 열로 붙여 '흐름'을 변수로 만든다.
모든 값은 t년 말까지 공개된 것이고, 같은 브랜드의 바로 앞 해(또는 그 앞 해) 행이 있을 때만 계산한다(공백이면 결측).

미리 정한 변수(가설)
  ① 작년 신규개점률                  new_rate(t-1)                        신규 유입의 수준이 이어지는가
  ② 신규개점률 변화                  new_rate(t) - new_rate(t-1)          신규 유입이 줄기 시작하면(둔화) 곧 꺾인다
  ③ 신규개점 수 로그 변화            log1p(신규 t) - log1p(신규 t-1)      ②를 비율 대신 개수로(분모 변화의 영향 제거)
  ④ 3년 평균 신규개점률              new_rate t-2~t 평균(2개 이상 있을 때) 한 해의 출렁임을 줄인 유입 수준
  ⑤ 종료·해지율 변화                 exit_rate(t) - exit_rate(t-1)        이탈이 빨라지는가
  ⑥ 재작년 증감률                    growth(t-1) of t-1 = t-1 / t-2 - 1   더 긴 추세
  ⑦ 2년 증감률                       stores(t) / stores(t-2) - 1          2년 사이 흐름
  ⑧ 작년 평균매출 증감률             sales_growth(t-1)                    벌이 흐름이 이어지는가
묶음: '시차 8개 전체'와 '신규개점 둔화 3개(①②③)'. 채택 규칙은 11단계와 같다(검증 +0.003 이상, 3년 중 2년 이상 개선).
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("e11", ROOT / "src" / "11_feedback_experiments.py")
e11 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e11)
m6, Y, VAL, TEST, MODEL, PARAM, F = e11.m6, e11.Y, e11.VAL, e11.TEST, e11.MODEL, e11.PARAM, e11.F
LAG = ["new_rate_lag1", "new_rate_chg", "new_cnt_logchg", "new_rate_3y", "exit_rate_chg", "growth_lag2", "growth_2y", "sales_growth_lag1"]
SLOW = ["new_rate_lag1", "new_rate_chg", "new_cnt_logchg"]
NAMES = {"new_rate_lag1": "작년 신규개점률", "new_rate_chg": "신규개점률 변화", "new_cnt_logchg": "신규개점 수 로그 변화",
         "new_rate_3y": "3년 평균 신규개점률", "exit_rate_chg": "종료·해지율 변화", "growth_lag2": "재작년 증감률",
         "growth_2y": "2년 증감률", "sales_growth_lag1": "작년 평균매출 증감률"}


def add_lags(P):
    cols = ["bid", "year", "new_rate", "newFrcsRgsCnt", "exit_rate", "growth", "stores", "sales_growth"]
    base = P[cols].copy()
    l1 = base.rename(columns={c: f"{c}_l1" for c in cols if c not in ("bid", "year")}).assign(year=lambda d: d.year + 1)
    l2 = base.rename(columns={c: f"{c}_l2" for c in cols if c not in ("bid", "year")}).assign(year=lambda d: d.year + 2)
    assert not base.duplicated(["bid", "year"]).any()
    X = P.merge(l1, on=["bid", "year"], how="left").merge(l2, on=["bid", "year"], how="left")
    X["new_rate_lag1"] = X.new_rate_l1
    X["new_rate_chg"] = X.new_rate - X.new_rate_l1
    X["new_cnt_logchg"] = np.log1p(X.newFrcsRgsCnt) - np.log1p(X.newFrcsRgsCnt_l1)
    X["new_rate_3y"] = X[["new_rate", "new_rate_l1", "new_rate_l2"]].mean(axis=1).where(
        X[["new_rate", "new_rate_l1", "new_rate_l2"]].notna().sum(axis=1) >= 2)
    X["exit_rate_chg"] = X.exit_rate - X.exit_rate_l1
    X["growth_lag2"] = X.growth_l1   # t-1년 행의 '올해 증감률' = (t-1) / (t-2) - 1
    X["growth_2y"] = np.where(X.stores_l2 > 0, X.stores / X.stores_l2 - 1, np.nan)
    X["sales_growth_lag1"] = X.sales_growth_l1
    X[LAG] = X[LAG].replace([np.inf, -np.inf], np.nan)
    return X.drop(columns=[c for c in X.columns if c.endswith(("_l1", "_l2"))])


def main():
    P, D0, _, _ = e11.build()
    P = add_lags(P).sort_values(["year", "bid"], kind="stable")
    D = P[(P.stores >= 10) & P[Y].notna()].copy().reset_index(drop=True)
    assert len(D) == len(D0) and (D.bid.values == D0.bid.values).all(), "행 순서가 11단계와 다름"
    res = {"채택 규칙": "검증 평균 AUC +0.003 이상, 검증 3년 중 2년 이상 개선(11단계와 같음)",
           "변수": NAMES,
           "결측 비율(분석 표본 2016~2023)": {NAMES[c]: round(float(D[D.year <= 2023][c].isna().mean()), 3) for c in LAG},
           "검증 첫해(2018) 학습 자료에서 값이 있는 비율": {NAMES[c]: round(float(D[D.year <= 2017][c].notna().mean()), 3) for c in LAG}}
    T = D[D.year.isin(TEST)].reset_index(drop=True)
    y, yrs, grp = T[Y].values, T.year.values, T.bid.values
    tp, na = (T.growth.notna() & (T.growth >= 0)).values, T.growth.isna().values
    SETS = {"기준(25개)": F, "+시차 8개": F + LAG, "+신규개점 둔화 3개": F + SLOW}
    vb = e11.val_auc(D, F)
    S, out = {}, {}
    for name, feats in SETS.items():
        va = vb if name == "기준(25개)" else e11.val_auc(D, feats)
        dv, up = float(np.mean(va) - np.mean(vb)), int(sum(a > b for a, b in zip(va, vb)))
        s = m6.rolling(MODEL, PARAM, D, TEST, feats); S[name] = s
        e = {"검증 연도별 AUC": {int(v): round(a, 4) for v, a in zip(VAL, va)}, "검증 평균 AUC": round(float(np.mean(va)), 4),
             "기준 대비 검증 차이": round(dv, 4), "검증에서 나아진 해": up,
             "채택": None if name == "기준(25개)" else bool(dv >= e11.ADOPT_DELTA and up >= e11.ADOPT_YEARS),
             "시험 AUC": round(roc_auc_score(y, s), 4),
             "시험 연도별 AUC": {int(v): round(roc_auc_score(y[yrs == v], s[yrs == v]), 4) for v in TEST},
             "시험 하락 전환 브랜드 AUC": round(roc_auc_score(y[tp], s[tp]), 4), "시험 미관측 AUC": round(roc_auc_score(y[na], s[na]), 4),
             "시험 상위10% 적중률": round(m6.top_precision(y, s, yrs), 4)}
        if name != "기준(25개)":
            e["시험 기준 대비 차이 95%CI"] = m6.boot_diff(y, s, S["기준(25개)"], grp)[0]
        X = D[D.year == 2024]
        e["참고 2024(정답 일부)"] = round(roc_auc_score(X[Y], m6.fit_predict(MODEL, PARAM, D, 2024, feats)), 4)
        out[name] = e
        print(f"[시차] {name}: 검증 {e['검증 평균 AUC']:.4f} ({dv:+.4f}, {up}/3년) 채택 {e['채택']} | 시험 {e['시험 AUC']:.4f} 하락 전환 브랜드 {e['시험 하락 전환 브랜드 AUC']:.4f}")
    res["묶음 실험"] = out
    # 참고: 시차 8개를 넣은 모델에서 새 변수의 순열 중요도(2020년까지 학습 → 2021~2023 시험, 06단계와 같은 방식)
    feats = F + LAG
    tr = D[D.year <= 2020]
    mdl = m6.make(MODEL, PARAM).fit(tr[feats], tr[Y])
    pi = permutation_importance(mdl, T[feats], y, scoring="roc_auc", n_repeats=5, random_state=0, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=feats).sort_values(ascending=False)
    res["참고: 시차 8개 모델의 순열 중요도(상위 12)"] = {e11.f8.NAMES.get(k, NAMES.get(k, k)): round(float(v), 4) for k, v in imp.head(12).items()}
    res["참고: 새 변수의 순열 중요도"] = {NAMES[k]: round(float(imp[k]), 4) for k in LAG}
    (ROOT / "reports" / "lag_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("검증 첫해(2018) 학습 자료에서 값이 있는 비율", "참고: 새 변수의 순열 중요도")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
