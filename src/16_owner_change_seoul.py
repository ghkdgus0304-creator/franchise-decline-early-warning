"""16단계: 피드백 4 보강 — 서울 인허가로 '점주 교체'를 추정해 공정위 명의변경 수와 비교 (2026-11-22)

피드백 원문: 상권 정보 API 활용 — 연도별 사업자 번호를 비교해, 브랜드는 같은데 사업자(사장님)가 바뀐 경우를 확인
11단계: 상권정보에는 사업자번호가 없음을 확인하고 공정위 '명의변경 수'로 대신 봤다.
여기서는 폴더에 이미 있는 서울 휴게·일반음식점 인허가(1차 점검용)로 '연도별 비교'를 직접 해 본다.

추정 규칙(2단계의 재등록 판정과 같은 기준): 같은 브랜드, 같은 자리(10m 안)에서 한 인허가가 폐업하고
±60일 안에 새 인허가가 나면 '점주 교체 추정 1건'(새 인허가의 개업 연도에 센다).
- 인허가 자료에도 사업자번호는 없다. 인허가를 그대로 넘기는 영업자 지위승계는 새 기록이 생기지 않으면 잡히지 않는다.
- 브랜드는 2단계 표기 사전(커피·음료 위주, 직영 위주 3개 제외). 공정위 브랜드와는 브랜드명으로 연결(같은 이름 중 가맹점 최다).
비교: 같은 브랜드·연도의 서울 추정 교체율 vs 공정위 명의변경률(순위상관), 규모(공정위 명의변경 수 × 서울 비중 vs 서울 추정 건수),
     서울 추정 교체율 구간별 공정위 다음 해 10% 이상 감소 비율.
결과: reports/owner_change_results.json
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("b2", ROOT / "src" / "02_build_brand_panel.py")
b2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b2)


def main():
    d = b2.load()
    d["brand"] = b2.tag_brand(d.name)
    s = d[d.brand.notna() & ~d.brand.isin(b2.DIRECT)].copy().sort_values("open").reset_index(drop=True)
    events = []
    for b, g in s[s.x.notna() & s.y.notna()].groupby("brand"):
        idx = g.index.values
        tree = cKDTree(g[["x", "y"]].values)
        used = set()
        for i in idx:
            if pd.isna(s.at[i, "close"]):
                continue
            for jp in tree.query_ball_point(g.loc[i, ["x", "y"]].values, 10):
                j = idx[jp]
                if j != i and j not in used and s.at[j, "open"] > s.at[i, "open"] and abs((s.at[j, "open"] - s.at[i, "close"]).days) <= 60:
                    events.append({"brand": b, "year": s.at[j, "open"].year})
                    used.add(j)
                    break
    E = pd.DataFrame(events).groupby(["brand", "year"]).size().rename("reopen").reset_index()
    SP = b2.panel(b2.merge_reregistrations(s.copy()))[["brand", "year", "stores_end", "stores_start"]]
    SP = SP.merge(E, on=["brand", "year"], how="left").fillna({"reopen": 0})
    SP["seoul_reopen_rate"] = SP.reopen / SP.stores_start.replace(0, np.nan)

    P = pd.read_csv(ROOT / "data" / "processed" / "ftc_brand_year_panel.csv", low_memory=False)
    P["key"] = P.brand_name.fillna("").str.lower().str.replace(r"[\s\-_.·&'()]", "", regex=True)
    big = P.groupby("bid").stores.max()
    link = {}
    for b, rx in b2.BRANDS.items():
        if b in b2.DIRECT:
            continue
        cand = P[P.key.str.contains(rx, regex=True)].bid.unique()
        if len(cand):
            link[b] = max(cand, key=lambda x: big.get(x, 0))
    SP["bid"] = SP.brand.map(link)
    M = SP.merge(P[["bid", "year", "stores", "nmChgCnt", "transfer_rate", "seoul_share", Y]], on=["bid", "year"], how="inner")
    M = M[M.year.between(2016, 2024) & (M.stores_start >= 10) & M.nmChgCnt.notna()].copy()
    M["ftc_transfer_seoul_est"] = M.nmChgCnt * M.seoul_share
    w = M.groupby("bid").filter(lambda g: len(g) >= 4).copy()
    for c in ["seoul_reopen_rate", "transfer_rate"]:
        w[c + "_dm"] = w[c] - w.groupby("bid")[c].transform("mean")
    L = M[M[Y].notna() & (M.year <= 2023)].copy()
    L["bin"] = pd.cut(L.seoul_reopen_rate, [-0.001, 0, 0.03, 0.08, 10])
    res = {"연결된 브랜드": int(M.bid.nunique()), "브랜드×연도": int(len(M)),
           "서울 추정 교체 건수 합계": int(M.reopen.sum()),
           "공정위 명의변경 수 × 서울 비중 합계": round(float(M.ftc_transfer_seoul_est.sum()), 1),
           "포착 비율(서울 추정 ÷ 공정위 기대값)": round(float(M.reopen.sum() / M.ftc_transfer_seoul_est.sum()), 3),
           "순위상관: 서울 추정 교체율 vs 공정위 명의변경률": round(float(M.seoul_reopen_rate.corr(M.transfer_rate, method="spearman")), 3),
           "순위상관: 서울 추정 건수 vs 공정위 명의변경 수 × 서울 비중": round(float(M.reopen.corr(M.ftc_transfer_seoul_est, method="spearman")), 3),
           "브랜드 안 연도 간 상관(브랜드 평균 제거)": round(float(w.seoul_reopen_rate_dm.corr(w.transfer_rate_dm)), 3),
           "서울 추정 교체율 구간별 다음 해 10% 이상 감소(공정위)": {
               str(k): {"행": int(v["size"]), "감소비율": round(float(v["mean"]), 3)}
               for k, v in L.groupby("bin", observed=True)[Y].agg(["size", "mean"]).iterrows()},
           "연도별 합계": {int(k): v for k, v in M.groupby("year").agg(
               서울추정=("reopen", "sum"), 공정위x서울비중=("ftc_transfer_seoul_est", "sum")).round(1).to_dict("index").items()}}
    (ROOT / "reports" / "owner_change_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


Y = "y_decline10"
if __name__ == "__main__":
    main()
