"""3단계: 서울 인허가만으로 만든 브랜드 패널로 '내년 매장 10% 이상 감소' 예측이 되는지 1차 점검.

시간 분할: 기준연도 t ≤ 2019 학습 → t = 2020~2024 시험(정답은 t+1년 매장 수, 2025년까지 확정).
기준선: (1) 올해 매장이 줄었으면 내년도 준다 (2) 올해 증가율 순위 (3) 과거 3년 내 폐점률 순위.
신뢰구간: 브랜드 단위 블록 부트스트랩(같은 브랜드의 연도들은 서로 비슷하므로).
결과: reports/feasibility_seoul_only.json
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
P = pd.read_csv(ROOT / "data" / "processed" / "brand_year_panel.csv")
rate = pd.read_csv(ROOT / "data" / "raw" / "reference" / "bok_base_rate_monthly.csv", dtype={"ym": str})
rate["year"] = rate.ym.str[:4].astype(int)
P = P.merge(rate.groupby("year").base_rate.mean().rename("base_rate").reset_index(), on="year", how="left")
P = P.sort_values(["brand", "year"])
g = P.groupby("brand")
P["growth_lag1"] = g.growth.shift(1)
P["close_rate_lag1"] = g.close_rate.shift(1)
P["log_stores"] = np.log1p(P.stores_end)
P["peak_ratio"] = P.stores_end / g.stores_end.cummax()            # 지금까지 최대 매장 수 대비
mk = P.groupby("year").agg(m_growth=("growth", "median"), m_close=("close_rate", "median")).reset_index()  # 시장 전체 흐름
P = P.merge(mk, on="year", how="left")
D = P[(P.stores_end >= 10) & P.y_decline10.notna()].copy()
F = ["growth", "growth_lag1", "close_rate", "close_rate_lag1", "open_rate", "log_stores", "peak_ratio", "brand_age",
     "close3_rate_hist", "median_area", "n_gu", "direct_brand", "base_rate", "m_growth", "m_close"]
Y = "y_decline10"
tr, te = D[D.year <= 2019], D[D.year >= 2020]
pred = {
    "기준선: 올해 감소했나": (te.growth < 0).astype(float).values + 1e-6 * (-te.growth.fillna(0).values),
    "기준선: 올해 증가율(낮을수록 위험)": -te.growth.fillna(0).values,
    "기준선: 과거 3년내 폐점률": te.close3_rate_hist.fillna(D.close3_rate_hist.median()).values,
    "로지스틱 회귀": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=3000)).fit(tr[F], tr[Y]).predict_proba(te[F])[:, 1],
    "부스팅": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=20, random_state=0).fit(tr[F], tr[Y]).predict_proba(te[F])[:, 1],
}
y = te[Y].values
res = {"학습행": len(tr), "시험행": len(te), "시험_양성비율": round(float(y.mean()), 3), "브랜드수": int(D.brand.nunique()), "결과": {}}
rng = np.random.default_rng(0); brands = te.brand.unique(); idx = {b: np.where(te.brand.values == b)[0] for b in brands}
for k, p in pred.items():
    boots = []
    for _ in range(1000):
        s = np.concatenate([idx[b] for b in rng.choice(brands, len(brands))])
        if 0 < y[s].mean() < 1:
            boots.append(roc_auc_score(y[s], p[s]))
    res["결과"][k] = {"AUC": round(roc_auc_score(y, p), 3), "AUC_95CI": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
                     "평균정밀도": round(average_precision_score(y, p), 3)}
    print(f"{k:22s} AUC {res['결과'][k]['AUC']:.3f} {res['결과'][k]['AUC_95CI']}  AP {res['결과'][k]['평균정밀도']:.3f}")
print(f"학습 {len(tr)}행 / 시험 {len(te)}행(양성 {y.mean():.2f}) / 브랜드 {D.brand.nunique()}개")
(ROOT / "reports").mkdir(exist_ok=True)
(ROOT / "reports" / "feasibility_seoul_only.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

# 하락 전환 브랜드: 올해는 줄지 않은(성장·유지) 브랜드 중 내년에 10% 이상 줄어드는 경우를 잡을 수 있나
sub = te.growth.fillna(0).values >= 0
ys = y[sub]
turn = {"시험행(올해 감소 안 함)": int(sub.sum()), "그중 내년 10%+ 감소": int(ys.sum())}
for k in ["기준선: 올해 증가율(낮을수록 위험)", "기준선: 과거 3년내 폐점률", "로지스틱 회귀", "부스팅"]:
    turn[k] = round(roc_auc_score(ys, pred[k][sub]), 3) if 0 < ys.mean() < 1 else None
res["하락 전환 브랜드(올해 감소 안 한 브랜드)"] = turn
print("하락 전환 브랜드:", turn)
ex = te[sub & (y == 1)][["brand", "year", "stores_end", "next_stores", "growth"]]
print(ex.to_string(index=False))
(ROOT / "reports" / "feasibility_seoul_only.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
