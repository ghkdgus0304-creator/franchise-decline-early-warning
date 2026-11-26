"""5단계: 공정위 가맹정보 3종 → 전국 외식 브랜드 × 연도 패널 (data/processed/ftc_brand_year_panel.csv)

연도 처리
- 정보공개서는 '전년도 말' 기준이다. API의 기준년도(yr, jngBizCrtraYr) Y의 가맹점 수 = Y-1년 말 수치.
  (예: 메가커피 yr=2024 → 2,681곳 = 2023년 말. 지역별 자료의 acntgYr도 항상 기준년도-1)
  → 이 패널의 year는 '데이터 연도' = 기준년도 - 1. 범위 2016~2025.

브랜드 식별
- 가맹점 현황(stats)에는 브랜드 관리번호가 없다 → 같은 기준년도의 브랜드 목록과 (법인명, 브랜드명)으로 맞춘다.
  못 맞추면 브랜드명만으로(그 해에 그 이름이 하나뿐일 때) 맞춘다. 그래도 안 되면 '법인명|브랜드명'을 임시 ID로 쓴다.

결측 처리(정답 오염 방지)
- 가맹점 수 0인데 계약종료·해지도 0인 행 = 미제출·공백으로 보고 결측 처리한다(메가커피 yr=2023, 투썸 2023 등).
- 비어 있는 해는 지역별 자료의 시도 합계로 채운다(겹치는 행에서 가맹점 수 99.5% 일치).
- 2025년 말 수치(기준년도 2026)는 지역별 자료에만 있다.

시점 처리(v2, 2026-11-16 외부 검토 반영)
- 가맹사업 개시연도·가맹본부 번호는 '그 시점에 공개된' 브랜드 목록에서 가져온다: 데이터 연도 t 행 → 기준년도 ≤ t+1 목록 중
  가장 최근 값. 이전에는 전 기간 중 최신 공시값을 모든 연도에 붙여, 개시일이 나중에 바뀐 브랜드(분석 표본 4.1%)의 과거 행에
  미래 값이 들어갔다. 그 시점까지 공시가 없으면 결측으로 둔다.
- 본부 번호는 그 해 지역별 자료 값을 우선 쓰고, 없을 때만 위의 시점 공시값으로 채운다.

특징 정의(v2)
- 업종 중앙값 대비 매출: 다른 업종 지표(증감률·종료해지율)와 같이 '같은 해·같은 업종, 가맹점 10곳 이상 브랜드'의 중앙값 기준.
- 자료 등장 연수: 1부터 센다(처음 등장한 해 = 1).
- 신규개점·계약종료·해지·종료해지·명의변경률: 연초 가맹점 수(항등식)가 0 이하인 첫 등장 행 등에서 분모가 1로 고정되어
  수십~수백 배로 튀므로 300%에서 자른다.

정답
- y_decline10: 다음 해 가맹점 수 ≤ 올해 × 0.9 (올해 10곳 이상, 다음 해 수치가 관측된 경우만)
- y_exit: 다음 해부터 자료에서 사라짐(등록취소·미제출 구분 불가 → 민감도 분석용)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, PROC = ROOT / "data" / "raw" / "ftc", ROOT / "data" / "processed"
PROC.mkdir(parents=True, exist_ok=True)
CAPITAL = {"서울", "경기", "인천"}


def norm(x):
    return x.fillna("").str.replace(r"\s|\(주\)|주식회사|㈜|\(유\)|유한회사|\(사\)", "", regex=True).str.lower()


def load():
    s = pd.read_csv(RAW / "ftc_brand_stats.csv.gz")
    b = pd.read_csv(RAW / "ftc_brand_info.csv.gz", dtype=str)
    r = pd.read_csv(RAW / "ftc_brand_region.csv.gz", dtype={"brandMnno": str, "jnghdqrtrsMnno": str})
    b["yr"] = b.jngBizCrtraYr.astype(int)
    r = r.rename(columns={"jngBizCrtraYr": "yr"})
    return s, b, r


def attach_id(s, b):
    """가맹점 현황 행 → 브랜드 관리번호.
    해마다 따로 맞추지 않고, 9개 연도 브랜드 목록 전체에서 (법인명, 브랜드명)에 가장 자주 붙은 번호를 쓴다.
    원자료에 특정 연도만 번호가 뒤바뀐 경우가 있기 때문이다(예: 기준년도 2024 목록에서 카페베네 ↔ 바리스텔라).
    반환: 관리번호가 붙은 현황 표, 관리번호 → 대표 번호 사전(지역별 자료에도 같은 기준을 쓰기 위해)"""
    s["c"], s["n"] = norm(s.corpNm), norm(s.brandNm)
    b["c"], b["n"] = norm(b.corpNm), norm(b.brandNm)
    b["cn"] = b.c + "|" + b.n
    id_of_name = b.groupby("cn").brandMnno.agg(lambda v: v.value_counts().index[0])
    name_of_id = b.groupby("brandMnno").cn.agg(lambda v: v.value_counts().index[0])
    canon = name_of_id.map(id_of_name)                            # 관리번호 → 대표 번호
    m = s.assign(cn=s.c + "|" + s.n)
    m["brandMnno"] = m.cn.map(id_of_name)
    miss = m.brandMnno.isna()
    u = b.groupby(["yr", "n"]).brandMnno.nunique()                # 법인명이 달라 못 맞춘 행: 그 해에 이름이 하나뿐이면 이름으로
    one = b.set_index(["yr", "n"]).index.isin(u[u == 1].index)
    fb = b[one].drop_duplicates(["yr", "n"]).set_index(["yr", "n"]).brandMnno
    m.loc[miss, "brandMnno"] = [fb.get((y, n)) for y, n in zip(m.yr[miss], m.n[miss])]
    m["brandMnno"] = m.brandMnno.map(lambda x: canon.get(x, x) if isinstance(x, str) else x)
    print(f"[브랜드 번호] 법인+브랜드명 {(~miss).mean():.3f}, 브랜드명 보충 후 {m.brandMnno.notna().mean():.3f}")
    m["bid"] = m.brandMnno.fillna("NM:" + m.c + "|" + m.n)
    return m, canon


def build():
    s, b, r = load()
    m, canon = attach_id(s, b)
    m = m[m.indutyLclasNm == "외식"].copy()
    cnt = ["frcsCnt", "newFrcsRgsCnt", "ctrtEndCnt", "ctrtCncltnCnt", "nmChgCnt"]
    blank = (m.frcsCnt == 0) & (m.ctrtEndCnt + m.ctrtCncltnCnt == 0)
    m.loc[blank, cnt + ["avrgSlsAmt", "arUnitAvrgSlsAmt"]] = np.nan
    m.loc[m.avrgSlsAmt == 0, "avrgSlsAmt"] = np.nan
    m.loc[m.arUnitAvrgSlsAmt == 0, "arUnitAvrgSlsAmt"] = np.nan
    m = m.sort_values("frcsCnt", ascending=False).drop_duplicates(["bid", "yr"])

    # 지역별 자료: 시도 합계(전체 행 제외), 직영점 수, 서울·수도권 비중, 진출 시도 수
    ra = r[r.areaNm != "전체"].copy()
    ra["orig"] = ra.brandMnno
    ra["brandMnno"] = ra.brandMnno.map(lambda x: canon.get(x, x))
    # 대표 번호가 같은 관리번호가 한 해에 둘 이상이면 가맹점 합계가 큰 쪽 하나만 쓴다(중복 합산 방지)
    ra["_t"] = ra.groupby(["yr", "orig"]).frcsCnt.transform("sum")
    ra = ra.sort_values(["_t", "orig"], ascending=[False, True])
    ra = ra[ra.groupby(["yr", "brandMnno"]).orig.transform("first") == ra.orig].drop(columns=["_t", "orig"])
    reg = ra.groupby(["yr", "brandMnno"]).agg(
        r_frcs=("frcsCnt", "sum"), r_dms=("dmsCnt", "sum"), r_nreg=("frcsCnt", lambda v: int((v > 0).sum())),
        r_seoul=("frcsCnt", lambda v: v[ra.loc[v.index, "areaNm"] == "서울"].sum()),
        r_capital=("frcsCnt", lambda v: v[ra.loc[v.index, "areaNm"].isin(CAPITAL)].sum()),
        r_top=("frcsCnt", "max"), r_lcls=("indutyLclasNm", "first"), r_mcls=("indutyMlsfcNm", "first"),
        hq=("jnghdqrtrsMnno", "first")).reset_index()
    reg = reg[reg.r_lcls == "외식"]

    P = m.merge(reg.rename(columns={"brandMnno": "bid"}), on=["yr", "bid"], how="outer")
    P["induty"] = P.indutyMlsfcNm.fillna(P.r_mcls)
    filled = P.frcsCnt.isna() & (P.r_frcs > 0)
    P["stores"] = P.frcsCnt.where(P.frcsCnt.notna(), P.r_frcs.where(P.r_frcs > 0))
    P["stores_src"] = np.where(P.frcsCnt.notna(), "현황", np.where(filled, "지역합계", "결측"))
    print(f"[결측 보충] 지역 합계로 채운 브랜드×연도 {int(filled.sum()):,}행")
    P["year"] = P.yr - 1
    info = b.drop_duplicates("brandMnno", keep="last").set_index("brandMnno")
    P["brand_name"] = P.brandNm.fillna(P.bid.map(info.brandNm))      # 화면 표시용 이름(특징 아님)
    P = P[P.stores.notna()].copy()
    P["brand_name"] = P.groupby("bid").brand_name.transform(lambda v: v.ffill().bfill())
    P["induty"] = P.groupby("bid").induty.transform(lambda v: v.ffill().bfill())
    P, link = relink(P)
    return asof_brand_info(P, b, canon, link)


def asof_brand_info(P, b, canon, link):
    """가맹사업 개시연도·본부 번호를 '그 시점에 공개된' 브랜드 목록에서 가져온다.
    데이터 연도 t 행 → 기준년도 ≤ t+1 목록 중 가장 최근 값(t+1년 공시가 t년 말 자료와 함께 나온다).
    그 전까지 공시된 값이 없으면 결측으로 둔다(미래 공시로 채우지 않는다)."""
    bb = b.assign(bid=b.brandMnno.map(lambda x: canon.get(x, x)))
    bb["bid"] = bb.bid.map(lambda x: link.get(x, x))
    bb["sy"] = pd.to_datetime(bb.jngBizStrtDate, format="%Y%m%d", errors="coerce").dt.year
    P["avail"] = P.year + 1
    P = P.sort_values("avail")
    for col, out in [("sy", "start_year"), ("jnghdqrtrsMnno", "hq_asof")]:
        R = bb.dropna(subset=[col]).sort_values("yr")[["bid", "yr", col]].rename(columns={"yr": "avail", col: out})
        P = pd.merge_asof(P, R, on="avail", by="bid", direction="backward")
    P["hq"] = P.hq.fillna(P.hq_asof)                              # 본부 번호는 그 해 지역별 자료가 우선
    return P.drop(columns=["avail", "hq_asof"])


def relink(P):
    """관리번호만 바뀐 브랜드 이어 붙이기: t년이 마지막인 ID와 t+1년에 처음 나타난 ID가
    브랜드명(괄호·공백 제거)이 같고 가맹점 수가 0.5~2배 안이면 같은 브랜드로 본다."""
    P["nn"] = P.brand_name.fillna("").str.replace(r"\(.*?\)|\s", "", regex=True).str.lower()
    n_link, link = 0, {}
    for _ in range(3):                                            # 연쇄 변경까지
        span = P.groupby("bid").agg(first=("year", "min"), last=("year", "max"), nn=("nn", "last"))
        end = P.merge(span[["last"]], left_on="bid", right_index=True)
        end = end[end.year == end["last"]][["bid", "year", "nn", "stores"]]
        beg = P.merge(span[["first"]], left_on="bid", right_index=True)
        beg = beg[beg.year == beg["first"]][["bid", "year", "nn", "stores"]]
        beg["year"] -= 1
        j = end.merge(beg, on=["year", "nn"], suffixes=("", "_new"))
        j = j[(j.nn != "") & (j.bid != j.bid_new) & (j.stores_new / j.stores.clip(lower=1)).between(0.5, 2)]
        j = j.drop_duplicates("bid").drop_duplicates("bid_new")
        if j.empty:
            break
        P["bid"] = P.bid.replace(dict(zip(j.bid_new, j.bid)))
        link.update(dict(zip(j.bid_new, j.bid)))
        n_link += len(j)
    print(f"[ID 이어붙이기] 관리번호가 바뀐 브랜드 {n_link}건 연결")
    for k in list(link):                                          # 연쇄 변경(새 → 옛 → 더 옛)을 끝까지 따라간다
        while link[k] in link and link[link[k]] != link[k]:
            link[k] = link[link[k]]
    return P.sort_values("stores", ascending=False).drop_duplicates(["bid", "year"]), link


def features(P):
    P = P.sort_values(["bid", "year"]).reset_index(drop=True)
    g = P.groupby("bid")
    consec = g.year.diff() == 1                                   # 바로 전 해가 있을 때만 증감을 계산
    prev = g.stores.shift(1).where(consec)
    P["log_stores"] = np.log1p(P.stores)
    P["growth"] = P.stores / prev.replace(0, np.nan) - 1
    P["growth_lag1"] = g.growth.shift(1).where(consec)
    start = (P.stores - P.newFrcsRgsCnt + P.ctrtEndCnt + P.ctrtCncltnCnt).clip(lower=1)   # 연초 가맹점 수(회계 항등식)
    P["new_rate"] = P.newFrcsRgsCnt / start
    P["end_rate"] = P.ctrtEndCnt / start
    P["cancel_rate"] = P.ctrtCncltnCnt / start
    P["exit_rate"] = (P.ctrtEndCnt + P.ctrtCncltnCnt) / start
    P["transfer_rate"] = P.nmChgCnt / start                      # 명의변경 = 점주가 가게를 넘김
    CAP = 3.0   # 연초 가맹점 수가 0 이하(첫 등장 등)여서 분모가 1로 고정될 때 비율이 수십~수백 배로 튀는 것을 300%에서 자른다
    for c in ["new_rate", "end_rate", "cancel_rate", "exit_rate", "transfer_rate"]:
        P[c] = P[c].clip(upper=CAP)
    P["exit_rate_lag1"] = g.exit_rate.shift(1).where(consec)
    P["log_sales"] = np.log(P.avrgSlsAmt)
    P["sales_growth"] = P.avrgSlsAmt / g.avrgSlsAmt.shift(1).where(consec) - 1
    P["log_area_sales"] = np.log(P.arUnitAvrgSlsAmt)
    P["brand_age"] = (P.year - P.start_year).clip(lower=0)
    P["years_listed"] = g.cumcount() + 1
    P["peak_ratio"] = P.stores / g.stores.cummax()
    P["direct_ratio"] = P.r_dms / (P.r_dms + P.r_frcs)
    P["log_direct"] = np.log1p(P.r_dms)
    P["n_regions"] = P.r_nreg
    P["seoul_share"] = P.r_seoul / P.r_frcs.replace(0, np.nan)
    P["capital_share"] = P.r_capital / P.r_frcs.replace(0, np.nan)
    P["top_region_share"] = P.r_top / P.r_frcs.replace(0, np.nan)
    P["hq_n_brands"] = P.groupby(["year", "hq"]).bid.transform("size").where(P.hq.notna())
    big = P.stores >= 10                                         # 업종 흐름은 10곳 이상 브랜드의 중앙값
    for col, out in [("growth", "ind_growth"), ("exit_rate", "ind_exit_rate"), ("avrgSlsAmt", "_ind_sales")]:
        med = P[big].groupby(["year", "induty"])[col].median().rename(out)
        P = P.merge(med, left_on=["year", "induty"], right_index=True, how="left")
    P["sales_rel_ind"] = P.avrgSlsAmt / P.pop("_ind_sales")
    P = P.sort_values(["bid", "year"]).reset_index(drop=True)
    g = P.groupby("bid")
    nxt_ok = g.year.shift(-1) - P.year == 1
    P["next_stores"] = g.stores.shift(-1).where(nxt_ok)
    P["y_decline10"] = (P.next_stores <= 0.9 * P.stores).astype(float).where(P.next_stores.notna())
    # 2025년 말 수치(기준년도 2026)는 아직 제출이 덜 됐다(이디야·맘스터치 등 대형 브랜드 다수 누락) → 퇴출 판단은 2023년까지만
    P["y_exit"] = ((g.year.transform("max") == P.year).astype(float)).where(P.year <= 2023)
    P["coffee"] = P.induty.isin(["커피", "음료 (커피 외)"]).astype(int)
    return P


def main():
    P = features(build())
    P.to_csv(PROC / "ftc_brand_year_panel.csv", index=False, encoding="utf-8-sig")
    ok = P[(P.stores >= 10)]
    lab = ok[ok.y_decline10.notna()]
    print(f"[패널] 외식 브랜드×연도 {len(P):,}행, 브랜드 {P.bid.nunique():,}개, 연도 {P.year.min()}~{P.year.max()}")
    print(f"  10곳 이상 {len(ok):,}행 / 정답 있음 {len(lab):,}행(브랜드 {lab.bid.nunique():,}) / 10%+ 감소 {lab.y_decline10.mean():.3f}"
          f" / 다음 해 사라짐(2016~2023) {ok.y_exit.mean():.3f}")
    t = lab.groupby("year").agg(rows=("bid", "size"), decline10=("y_decline10", "mean"), coffee=("coffee", "sum")).round(3)
    print(t.T.to_string())
    print("  커피·음료:", len(lab[lab.coffee == 1]), "행, 10%+ 감소", round(lab[lab.coffee == 1].y_decline10.mean(), 3))
    print("  하락 전환 브랜드(올해 감소 안 함 → 내년 10%+ 감소):", int((lab.growth.notna() & (lab.growth >= 0) & (lab.y_decline10 == 1)).sum()), "건")


if __name__ == "__main__":
    main()
