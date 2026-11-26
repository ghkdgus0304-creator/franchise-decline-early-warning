"""2단계: 서울 인허가 → (매장 목록) → 브랜드 × 연도 패널

- 브랜드 판별: 상호명을 브랜드 표기 사전(BRANDS)과 대조. 같은 브랜드의 여러 표기(메가엠지씨커피/메가커피 등)를 하나로 묶는다.
- 재등록 처리: 같은 브랜드가 같은 자리(10m)에서 폐업 후 ±60일 안에 다시 인허가를 받으면 한 매장으로 이어 붙인다
  (명의 변경·업종 변경 같은 행정 처리이지 폐점이 아니다).
- 패널: 연말 영업 매장 수, 연중 개점·폐점 수, 3년 내 폐점률(그 시점에 결과가 확정된 매장만) 등
결과: data/processed/stores_brand.csv, data/processed/brand_year_panel.csv
"""
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw" / "seoul_license", ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)
DATA_END = pd.Timestamp("2025-12-31")      # 연 단위 패널의 마지막 완결 연도

# 커피·음료 가맹 브랜드 표기 사전(서울 인허가에 10곳 이상 나타나는 브랜드 중심). 값 = 정규식(소문자, 공백 제거 후 비교)
BRANDS = {
    "메가커피": r"메가엠지씨|메가mgc|메가커피|megacoffee|megamgc", "스타벅스": r"스타벅스|starbucks", "컴포즈커피": r"컴포즈|composecoffee",
    "매머드커피": r"매머드|mammoth", "투썸플레이스": r"투썸|twosome", "빽다방": r"빽다방", "커피빈": r"커피빈|coffeebean",
    "이디야": r"이디야|ediya", "우지커피": r"우지커피", "공차": r"^공차|gongcha", "커피베이": r"커피베이|coffeebay", "더벤티": r"더벤티|theventi",
    "백억커피": r"백억커피", "할리스": r"할리스|hollys", "탐앤탐스": r"탐앤탐스|tomntoms", "바나프레소": r"바나프레소|banapresso",
    "파스쿠찌": r"파스쿠찌|pascucci", "요거프레소": r"요거프레소|yogerpresso", "텐퍼센트커피": r"텐퍼센트|10퍼센트",
    "커피사피엔스": r"커피사피엔스", "카페베네": r"카페베네|caffebene", "엔제리너스": r"엔제리너스|엔젤리너스|angelinus",
    "커피에반하다": r"커피에반하다", "카페인중독": r"카페인중독", "쥬씨": r"쥬씨|^juicy", "달리는커피": r"달리는커피", "셀렉토커피": r"셀렉토|selecto",
    "토프레소": r"토프레소|topresso", "감성커피": r"감성커피", "만랩커피": r"만랩커피|만랩", "디저트39": r"디저트39|dessert39",
    "커피니": r"^커피니(?!어)", "폴바셋": r"폴바셋|paulbassett", "설빙": r"설빙", "카페게이트": r"카페게이트", "포트캔커피": r"포트캔",
    "백미당": r"백미당", "요아정": r"요아정|요거트아이스크림의정석", "커스텀커피": r"커스텀커피", "달콤커피": r"달콤커피|dalkomm",
    "아마스빈": r"아마스빈", "블루포트": r"블루포트", "커피온리": r"커피온리", "커피인류": r"커피인류", "벤티프레소": r"벤티프레소",
    "커피스미스": r"커피스미스|coffeesmith", "더리터": r"더리터|theliter", "하삼동커피": r"하삼동", "드롭탑": r"드롭탑|droptop",
    "빈스빈스": r"빈스빈스|beansbins", "읍천리382": r"읍천리", "커피명가": r"커피명가", "그라찌에": r"그라찌에|grazie", "카페봄봄": r"카페봄봄",
    "던킨": r"던킨|dunkin", "아티제": r"아티제|artisee|보나비아", "플러스82": r"플러스82|plus82", "커피나무": r"^커피나무",
    "전광수커피": r"전광수", "커피볶는집": r"^커피볶는집",
}
DIRECT = {"스타벅스", "커피빈", "폴바셋"}   # 직영 위주(가맹 창업 불가 또는 거의 없음)


def load():
    a = pd.read_csv(RAW / "LOCALDATA_072405.csv.gz", dtype=str).assign(reg="휴게")
    b = pd.read_csv(RAW / "LOCALDATA_072404.csv.gz", dtype=str).assign(reg="일반")
    d = pd.concat([a, b], ignore_index=True)
    d["open"] = pd.to_datetime(d.APVPERMYMD.str.strip(), errors="coerce")
    d["close"] = pd.to_datetime(d.DCBYMD.str.strip(), errors="coerce")
    d["x"] = pd.to_numeric(d.X, errors="coerce"); d["y"] = pd.to_numeric(d.Y, errors="coerce")
    d["name"] = d.BPLCNM.fillna("").map(lambda s: unicodedata.normalize("NFKC", s))
    d["area"] = pd.to_numeric(d.FACILTOTSCP, errors="coerce")
    d["gu"] = d.SITEWHLADDR.fillna(d.RDNWHLADDR).str.extract(r"서울특별시\s+(\S+구)")[0]
    return d[d.open.notna()]


def tag_brand(names):
    key = names.str.lower().str.replace(r"[\s\-_.·&']", "", regex=True)
    out = pd.Series(pd.NA, index=names.index, dtype="object")
    for b, rx in BRANDS.items():
        hit = out.isna() & key.str.contains(rx, regex=True)
        out[hit] = b
    return out


def merge_reregistrations(s):
    """같은 브랜드·같은 자리(10m)에서 폐업 후 ±60일 안의 재인허가 → 한 매장으로 이어 붙인다."""
    s = s.sort_values("open").reset_index(drop=True)
    s["store_id"] = np.arange(len(s))
    has_xy = s.x.notna() & s.y.notna()
    for b, g in s[has_xy].groupby("brand"):
        idx = g.index.values
        tree = cKDTree(g[["x", "y"]].values)
        for i_pos, i in enumerate(idx):
            if pd.isna(s.at[i, "close"]):
                continue
            for j_pos in tree.query_ball_point(g.loc[i, ["x", "y"]].values, 10):
                j = idx[j_pos]
                if j != i and s.at[j, "open"] > s.at[i, "open"] and abs((s.at[j, "open"] - s.at[i, "close"]).days) <= 60:
                    s.loc[s.store_id == s.at[j, "store_id"], "store_id"] = s.at[i, "store_id"]
    st = s.groupby("store_id").agg(brand=("brand", "first"), open=("open", "min"), close=("close", lambda c: c.max() if c.notna().all() else pd.NaT),
                                   area=("area", "median"), gu=("gu", "first"), x=("x", "first"), y=("y", "first"),
                                   n_records=("open", "size"), name=("name", "first"))
    return st.reset_index()


def panel(st):
    rows = []
    for b, g in st.groupby("brand"):
        first = g.open.min().year
        for t in range(max(first, 2010), DATA_END.year + 1):
            y0, y1 = pd.Timestamp(f"{t}-01-01"), pd.Timestamp(f"{t}-12-31")
            act = (g.open <= y1) & (g.close.isna() | (g.close > y1))
            opened = g.open.between(y0, y1); closed = g.close.between(y0, y1)
            # t년 말까지 결과가 확정된 매장(개업 후 3년 경과)의 3년 내 폐점률
            done = g.open <= y1 - pd.Timedelta(days=1095)
            c3 = (g.close.notna() & ((g.close - g.open).dt.days < 1095) & done)
            rows.append({"brand": b, "year": t, "stores_end": int(act.sum()), "opened": int(opened.sum()), "closed": int(closed.sum()),
                         "brand_age": t - first, "close3_rate_hist": c3.sum() / done.sum() if done.sum() else np.nan,
                         "n_hist": int(done.sum()), "median_area": float(g.area[act].median()) if act.any() else np.nan,
                         "n_gu": int(g.gu[act].nunique()), "direct_brand": int(b in DIRECT)})
    P = pd.DataFrame(rows).sort_values(["brand", "year"])
    g = P.groupby("brand")
    P["stores_start"] = g.stores_end.shift(1).fillna(0).astype(int)
    P["growth"] = (P.stores_end - P.stores_start) / P.stores_start.replace(0, np.nan)
    P["close_rate"] = P.closed / (P.stores_start + P.opened).replace(0, np.nan)
    P["open_rate"] = P.opened / P.stores_start.replace(0, np.nan)
    # 정답: 다음 해 서울 매장 수가 줄었나 / 10% 이상 줄었나
    P["next_stores"] = g.stores_end.shift(-1)
    P["y_decline"] = (P.next_stores < P.stores_end).astype(float).where(P.next_stores.notna())
    P["y_decline10"] = (P.next_stores <= P.stores_end * 0.9).astype(float).where(P.next_stores.notna())
    return P


def main():
    d = load()
    d["brand"] = tag_brand(d.name)
    s = d[d.brand.notna()].copy()
    print(f"[브랜드 매장 기록] {len(s)}건, 브랜드 {s.brand.nunique()}개")
    st = merge_reregistrations(s)
    print(f"[재등록 이어붙이기] 기록 {len(s)} → 매장 {len(st)}")
    st.to_csv(PROC / "stores_brand.csv", index=False, encoding="utf-8-sig")
    P = panel(st)
    P.to_csv(PROC / "brand_year_panel.csv", index=False, encoding="utf-8-sig")
    ok = P[(P.stores_end >= 10) & P.y_decline.notna()]
    print(f"[패널] 브랜드×연도 {len(P)}행 | 연말 10곳 이상·다음해 결과 있음 {len(ok)}행, 브랜드 {ok.brand.nunique()}개")
    print(f"  다음해 감소 비율 {ok.y_decline.mean():.3f}, 10% 이상 감소 {ok.y_decline10.mean():.3f}")
    print(ok.groupby("year").agg(rows=("brand", "size"), decline=("y_decline", "mean"), decline10=("y_decline10", "mean")).round(2).T.to_string())


if __name__ == "__main__":
    main()
