"""9단계: '계약 전 브랜드 건강검진' 서비스 목업 데이터 → app/index.html

서비스 시점: 2024년 말 정보공개서(2025년 공개)가 나온 뒤, 각 브랜드의 2025년 말 '가맹점 10% 이상 감소' 위험을 조회한다.
  - 최종 모델: 06에서 고른 그래디언트 부스팅 설정 그대로, 정답이 확정된 2016~2023년 행 전체로 다시 학습
  - 조회 대상: 2024년 말 가맹점 10곳 이상 외식 브랜드
  - 위험 등급: 그 해 조회 대상 전체에서의 위험 순위. 상위 10% '높음', 10~30% '주의', 나머지 '보통'
    (확률은 보정이 어긋나 있어 화면에 숫자로 보여 주지 않는다 — 보고서 10.4절)
  - 등급의 의미: 시험 기간(2021~2023)의 같은 등급 브랜드가 실제로 다음 해 10% 이상 줄어든 비율
  - 근거: 신호 묶음별 '업종 중앙값으로 바꿨을 때 위험 확률이 얼마나 달라지는가'(같은 모델로 계산)
  - 작년 성적표: 롤링 시험에서 2023년 말 자료로 낸 등급과 2024년 실제 결과
  - 메뉴 시장 동향(2026-11-22 추가, 14단계): 브랜드의 주력 메뉴(공정위 '주요상품' 첫 메뉴로 묶음) 시장의 가맹점 총수 추이.
    등급 계산에는 쓰지 않는다(메뉴 변수는 검증에서 미채택). 같은 메뉴 브랜드가 3개 미만이면 보여 주지 않는다.
결과: app/index.html (app/template.html에 데이터를 넣어 만든다)
"""
import importlib.util
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ev", ROOT / "src" / "06_train_evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
F, Y = ev.F, ev.Y
R = json.loads((ROOT / "reports" / "ftc_results.json").read_text(encoding="utf-8"))
BEST, PAR = R["선택"]["모델"], R["선택"]["하이퍼파라미터"][R["선택"]["모델"]]
BASE_YEAR = 2024

GROUPS = {   # 근거 설명용 신호 묶음(업종 집계 변수는 같은 업종 안에서 값이 같아 제외)
    "신규개점": ["new_rate"],
    "종료·해지": ["end_rate", "cancel_rate", "exit_rate", "exit_rate_lag1"],
    "증감률 추세": ["growth", "growth_lag1", "peak_ratio"],
    "평균매출": ["log_sales", "sales_growth", "log_area_sales", "sales_rel_ind"],
    "명의변경": ["transfer_rate"],
    "직영·지역 구조": ["direct_ratio", "log_direct", "n_regions", "seoul_share", "capital_share", "top_region_share"],
    "규모·경과 연수": ["log_stores", "brand_age", "years_listed"],
}


def grade(p):
    return "높음" if p <= 0.10 else ("주의" if p <= 0.30 else "보통")


def r(x, k=3):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), k)


def main():
    P = pd.read_csv(ROOT / "data" / "processed" / "ftc_brand_year_panel.csv", low_memory=False)
    P[F] = P[F].replace([np.inf, -np.inf], np.nan)
    D = P[(P.stores >= 10) & P[Y].notna() & (P.year <= 2023)]
    model = ev.make(BEST, PAR).fit(D[F], D[Y])
    X = P[(P.year == BASE_YEAR) & (P.stores >= 10)].copy().reset_index(drop=True)
    X["p"] = model.predict_proba(X[F])[:, 1]
    X["pct"] = X.p.rank(ascending=False, pct=True)               # 위험 상위 몇 %
    X["grade"] = X.pct.map(grade)
    X["ind_rank"] = X.groupby("induty").p.rank(ascending=False, method="min").astype(int)
    X["ind_n"] = X.groupby("induty").bid.transform("size")

    # 근거: 묶음별로 같은 해·같은 업종 중앙값(10곳 이상 브랜드)으로 바꿨을 때의 위험 확률 변화
    med = X.groupby("induty")[F].transform("median").fillna(X[F].median())
    contrib = {}
    for g, cols in GROUPS.items():
        Z = X[F].copy()
        Z[cols] = med[cols].values
        contrib[g] = X.p.values - model.predict_proba(Z)[:, 1]

    # 등급의 의미: 시험 기간(2021~2023) 같은 등급의 실제 감소 비율
    T = pd.read_csv(ROOT / "data" / "processed" / "ftc_test_predictions.csv")
    T["pct"] = T.groupby("year").risk_model.rank(ascending=False, pct=True)
    T["grade"] = T.pct.map(grade)
    track = {g: {"n": int((T.grade == g).sum()), "hit": r(T[T.grade == g][Y].mean())} for g in ("높음", "주의", "보통")}
    t23 = T[T.year == 2023]
    track23 = {g: {"n": int((t23.grade == g).sum()), "hit": r(t23[t23.grade == g][Y].mean())} for g in ("높음", "주의", "보통")}
    last = t23.set_index("bid")[["grade", "stores", "next_stores"]]

    # 업종 중앙값(화면 비교용)
    show = ["new_rate", "exit_rate", "transfer_rate", "growth", "sales_growth", "direct_ratio", "n_regions"]
    X["sales_man"] = X.avrgSlsAmt / 10          # 천원 → 만원
    indmed = X.groupby("induty")[show + ["sales_man"]].median()

    H = P[P.bid.isin(X.bid) & (P.year <= BASE_YEAR)].sort_values(["bid", "year"])
    hist = {b: {"y": g.year.astype(int).tolist(), "s": g.stores.round().astype(int).tolist(),
                "n": [None if pd.isna(v) else int(v) for v in g.newFrcsRgsCnt],
                "e": [None if pd.isna(a) else int(a + (0 if pd.isna(c) else c)) for a, c in zip(g.ctrtEndCnt, g.ctrtCncltnCnt)]}
            for b, g in H.groupby("bid")}

    # 메뉴 시장 동향(14단계 결과): 브랜드 → 그 해 메뉴 키, 메뉴 → 2016~기준연도 가맹점 총수
    menu = {}
    bm = ROOT / "data" / "processed" / "brand_menu.csv"
    if bm.exists():
        BM = pd.read_csv(bm)
        BM = BM[BM.year == BASE_YEAR].drop_duplicates("bid").set_index("bid").menu
        MY = pd.read_csv(ROOT / "data" / "processed" / "menu_year_panel.csv")
        MY = MY[MY.year.between(2016, BASE_YEAR)]
        X["menu"] = X.bid.map(BM)
        cur = MY[MY.year == BASE_YEAR].set_index("menu")
        for k in X.menu.dropna().unique():
            if k in cur.index and cur.loc[k, "nb"] >= 3:
                m = MY[MY.menu == k].sort_values("year")
                menu[k] = {"y": m.year.astype(int).tolist(), "s": m.st.round().astype(int).tolist(), "nb": int(cur.loc[k, "nb"]),
                           "g": r(cur.loc[k, "menu_store_growth"], 3), "pk": r(cur.loc[k, "menu_peak_ratio"], 3),
                           "ns": r(cur.loc[k, "menu_new_share"], 3)}
        MR = json.loads((ROOT / "reports" / "menu_results.json").read_text(encoding="utf-8"))
        menu_ref = MR["메뉴 신호(분석 표본 2016~2023)"]["메뉴 시장 정점 대비 구간별 다음 해 10% 이상 감소"]
    else:
        X["menu"] = np.nan
        menu_ref = {}

    brands = []
    for i, x in X.iterrows():
        c = sorted(((g, r(contrib[g][i], 4)) for g in GROUPS), key=lambda t: -abs(t[1]))
        lg = last.loc[x.bid] if x.bid in last.index else None
        brands.append({
            "id": x.bid, "name": x.brand_name, "corp": x.corpNm if isinstance(x.corpNm, str) else None, "ind": x.induty,
            "start": None if pd.isna(x.start_year) else int(x.start_year), "stores": int(round(x.stores)),
            "direct": None if pd.isna(x.r_dms) else int(x.r_dms), "regions": None if pd.isna(x.n_regions) else int(x.n_regions),
            "p": r(x.p, 4), "pct": r(x.pct, 4), "grade": x.grade, "irank": int(x.ind_rank), "in": int(x.ind_n),
            "v": {k: r(x[k], 4) for k in show} | {"sales_man": r(x.sales_man, 0)},
            "c": c, "h": hist.get(x.bid),
            "last": None if lg is None else {"grade": lg["grade"], "chg": r(lg["next_stores"] / lg["stores"] - 1, 3)},
            "menu": x.menu if isinstance(x.menu, str) and x.menu in menu else None,
        })
    data = {"base_year": BASE_YEAR, "n": len(X), "track": track, "track23": track23,
            "indmed": {k: {c: r(v, 4) for c, v in row.items()} for k, row in indmed.iterrows()},
            "brands": brands, "menus": menu,
            "menu_ref": {k: v["감소비율"] for k, v in menu_ref.items()}}
    print(f"조회 대상 {len(X):,}개 브랜드 | 등급 분포 {X.grade.value_counts().to_dict()}")
    print("시험 기간 등급별 실제 감소 비율:", track, "| 2023 → 2024:", track23)
    return X, contrib, data


def write_html(data):
    tpl = (ROOT / "app" / "template.html").read_text(encoding="utf-8")
    js = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    (ROOT / "app" / "index.html").write_text(tpl.replace("/*__DATA__*/null", js), encoding="utf-8")
    print("app/index.html 저장", round(len(js) / 1e6, 2), "MB")


if __name__ == "__main__":
    write_html(main()[2])
