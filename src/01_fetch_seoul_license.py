"""1단계: 서울시 휴게·일반음식점 인허가 원자료 수집 → data/raw/seoul_license/

서울 열린데이터광장 OpenAPI(LOCALDATA_072405 휴게음식점, LOCALDATA_072404 일반음식점). 문 닫은 가게까지 개업일·폐업일이 모두 있다.
인증키는 환경변수 SEOUL_API_KEY로만 받는다(파일에 저장하지 않는다).
사용법: export SEOUL_API_KEY=발급받은키 && python src/01_fetch_seoul_license.py
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "seoul_license"
OUT.mkdir(parents=True, exist_ok=True)
COLS = ["MGTNO", "APVPERMYMD", "TRDSTATENM", "DTLSTATENM", "DCBYMD", "SITEAREA", "SITEWHLADDR", "RDNWHLADDR",
        "BPLCNM", "UPTAENM", "X", "Y", "FACILTOTSCP", "MULTUSNUPSOYN"]


def get(url):
    for i in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception:
            time.sleep(2 * (i + 1))
    raise RuntimeError(url)


def main():
    key = os.environ.get("SEOUL_API_KEY")
    if not key:
        sys.exit("환경변수 SEOUL_API_KEY가 없습니다.")
    for svc in ("LOCALDATA_072405", "LOCALDATA_072404"):
        base = f"http://openapi.seoul.go.kr:8088/{key}/json/{svc}"
        n = get(f"{base}/1/1/")[svc]["list_total_count"]
        pages = [(s, min(s + 999, n)) for s in range(1, n + 1, 1000)]
        rows = []
        with ThreadPoolExecutor(8) as ex:
            for r in ex.map(lambda p: get(f"{base}/{p[0]}/{p[1]}/")[svc]["row"], pages):
                rows += [{c: (x.get(c) or "").strip() for c in COLS} for x in r]
        pd.DataFrame(rows).to_csv(OUT / f"{svc}.csv.gz", index=False)
        print(svc, n, "건 저장")


if __name__ == "__main__":
    main()
