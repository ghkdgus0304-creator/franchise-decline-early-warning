"""4단계: 공정거래위원회 가맹정보(전국, 정보공개서 기반) 수집 → data/raw/ftc/

공공데이터포털 OpenAPI 3종(활용신청 필요). 2017~2025년이 제공된다(2016년 이전은 0건).
  - 브랜드별 가맹점 현황(15110241)      FftcBrandFrcsStatsService/getBrandFrcsStats          yr
      연도별 가맹점 수, 신규개점·계약종료·계약해지·명의변경 수, 평균매출, 면적당 평균매출
  - 브랜드 목록(15125467)               FftcBrandRlsInfo2_Service/getBrandinfo               jngBizCrtraYr
      브랜드·본부 관리번호, 업종, 주요상품, 가맹사업 개시일
  - 브랜드 가맹점 및 직영점(15125490)    FftcBrandFrcsDropInfo3_Service/getbrandFrcsDmsstus2  jngBizCrtraYr
      지역(시도)별 가맹점 수·직영점 수
인증키는 환경변수 DATA_GO_KR_KEY로만 받는다(파일에 저장하지 않는다). 개발 계정은 API마다 하루 호출 수가 제한되므로
한 번에 10,000행씩 받는다(전체 약 200회).
사용법: export DATA_GO_KR_KEY=발급받은키 && python src/04_fetch_ftc.py
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "ftc"
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://apis.data.go.kr/1130000"
APIS = {  # 저장 이름: (경로, 연도 변수, 연도 범위)
    "ftc_brand_stats": ("FftcBrandFrcsStatsService/getBrandFrcsStats", "yr", range(2017, 2026)),
    "ftc_brand_info": ("FftcBrandRlsInfo2_Service/getBrandinfo", "jngBizCrtraYr", range(2017, 2027)),
    "ftc_brand_region": ("FftcBrandFrcsDropInfo3_Service/getbrandFrcsDmsstus2", "jngBizCrtraYr", range(2017, 2027)),
}
ROWS = 10000


def get(path, params, key):
    q = urllib.parse.urlencode({"serviceKey": key, "resultType": "json", **params})
    for i in range(6):
        try:
            with urllib.request.urlopen(f"{BASE}/{path}?{q}", timeout=180) as r:
                d = json.loads(r.read().decode("utf-8"))
            if d.get("resultCode") != "00":
                raise RuntimeError(d.get("resultMsg"))
            return d
        except Exception as e:
            err = e
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"{path} {params} 실패: {err}")   # 인증키가 들어간 주소는 출력하지 않는다


def main():
    key = os.environ.get("DATA_GO_KR_KEY")
    if not key:
        sys.exit("환경변수 DATA_GO_KR_KEY가 없습니다.")
    only = sys.argv[1:] or list(APIS)
    for name in only:
        path, yv, years = APIS[name]
        jobs = []
        for y in years:
            n = get(path, {"pageNo": 1, "numOfRows": 1, yv: y}, key)["totalCount"]
            jobs += [(y, p) for p in range(1, -(-n // ROWS) + 1)]
        with ThreadPoolExecutor(4) as ex:
            parts = list(ex.map(lambda j: get(path, {"pageNo": j[1], "numOfRows": ROWS, yv: j[0]}, key).get("items") or [], jobs))
        df = pd.DataFrame([r for p in parts for r in p])
        df.to_csv(OUT / f"{name}.csv.gz", index=False, encoding="utf-8")
        print(f"{name}: {len(df):,}행, 호출 {len(jobs) + len(list(years))}회")
        print(df.groupby(df.columns[0] if yv == "yr" else yv).size().to_string())


if __name__ == "__main__":
    main()
