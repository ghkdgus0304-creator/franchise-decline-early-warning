"""11a단계: 연간 거시경제 지표 → data/external/macro_annual.csv (중간발표 피드백 3 '경제 지식 합치기')

출처: 한국은행 경제통계시스템(ECOS) OpenAPI. 공개 견본 키('sample')는 호출당 10행까지 주므로 2015~2024년(10개 연도)을 한 번에 받는다.
  - GDP 실질성장률(%)            200Y101 / 20101
  - 민간소비(실질, 십억원)         200Y110 / 1010110   → 증가율로 바꿔 쓴다
  - 숙박 및 음식점업 부가가치(실질) 200Y106 / 110602    → 증가율(외식 수요의 대리 지표)
  - 소비자물가 '음식 서비스'(2020=100) 901Y009 / K01   → 외식물가 상승률
  - 한국은행 기준금리(연말, %)      722Y001 / 0101000
최저임금(원, 시간급)은 ECOS에 없어 최저임금위원회 고시액을 적었다. t+1년 최저임금은 t년 8월에 고시되므로
데이터 연도 t의 예측 시점(t+1년 5월)에 이미 알려져 있다.
주의: ECOS 값은 지금 시점의 개정치다. 실제 예측 시점에는 잠정치가 쓰였을 것이므로 아주 작은 차이가 있을 수 있다.
"""
import json
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "external" / "macro_annual.csv"
SERIES = {
    "gdp_growth": ("200Y101", "20101"),
    "priv_cons": ("200Y110", "1010110"),
    "food_svc_va": ("200Y106", "110602"),
    "cpi_dining": ("901Y009", "K01"),
    "base_rate": ("722Y001", "0101000"),
}
MIN_WAGE = {2015: 5580, 2016: 6030, 2017: 6470, 2018: 7530, 2019: 8350, 2020: 8590,
            2021: 8720, 2022: 9160, 2023: 9620, 2024: 9860, 2025: 10030}


def fetch(stat, item, start=2015, end=2024):
    url = f"https://ecos.bok.or.kr/api/StatisticSearch/sample/json/kr/1/10/{stat}/A/{start}/{end}/{item}"
    with urllib.request.urlopen(url, timeout=20) as r:
        rows = json.load(r)["StatisticSearch"]["row"]
    return {int(x["TIME"]): float(x["DATA_VALUE"]) for x in rows}


def main():
    df = pd.DataFrame({"year": sorted(MIN_WAGE)})
    for col, (stat, item) in SERIES.items():
        v = fetch(stat, item)
        df[col] = df.year.map(v)
    df["min_wage"] = df.year.map(MIN_WAGE)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
