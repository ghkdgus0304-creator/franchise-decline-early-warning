"""8단계: 보고서 그림 → reports/figures/*.png

색 규칙(데이터 시각화 가이드 기준, 모기 예보 프로젝트와 같은 팔레트)
  - 비교 대상이 둘일 때: 모델 = 파랑, 기준선 = 회색(중립). 두 계열은 범례 + 직접 값 표기로 색에만 의존하지 않는다.
  - 외식 전체 vs 커피·음료: 범주형 앞 2슬롯(파랑·주황).
  - 사례 그림: '10% 이상 감소' = 주황, 그 외 = 파랑, 막대 끝에 값 표기.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
R = json.loads((ROOT / "reports" / "ftc_results.json").read_text(encoding="utf-8"))
E = json.loads((ROOT / "reports" / "ftc_extra_checks.json").read_text(encoding="utf-8"))

INK, INK2, MUTED, GRID, AXIS, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
BASE = MUTED
plt.rcParams.update({
    "font.family": ["Apple SD Gothic Neo", "Noto Sans CJK KR", "sans-serif"], "axes.unicode_minus": False, "figure.facecolor": SURF,
    "axes.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "font.size": 9.5,
})
NAMES = {
    "log_stores": "가맹점 수(로그)", "growth": "올해 증감률", "growth_lag1": "작년 증감률", "peak_ratio": "최고점 대비 매장 수",
    "brand_age": "가맹사업 경과 연수", "years_listed": "자료 등장 연수", "new_rate": "신규개점률", "end_rate": "계약종료율",
    "cancel_rate": "계약해지율", "exit_rate": "종료·해지율", "exit_rate_lag1": "작년 종료·해지율", "transfer_rate": "명의변경률",
    "log_sales": "평균매출(로그)", "sales_growth": "평균매출 증감률", "log_area_sales": "면적당 평균매출(로그)",
    "sales_rel_ind": "업종 중앙값 대비 매출", "direct_ratio": "직영점 비율", "log_direct": "직영점 수(로그)", "n_regions": "진출 시도 수",
    "seoul_share": "서울 비중", "capital_share": "수도권 비중", "top_region_share": "최대 시도 비중", "hq_n_brands": "본부 보유 브랜드 수",
    "ind_growth": "업종 중앙 증감률", "ind_exit_rate": "업종 중앙 종료·해지율",
}


def clean(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid == "x":
        ax.spines["left"].set_visible(False)
    else:
        ax.spines["left"].set_visible(False)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_trend():
    d = pd.DataFrame(E["연도별"]).T
    d.index = d.index.astype(int)
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for col, c, lab in [("감소10", BLUE, "외식 전체"), ("커피음료_감소10", ORANGE, "커피·음료")]:
        ax.plot(d.index, d[col] * 100, color=c, lw=2, marker="o", ms=5, mec=SURF, mew=1.5, label=lab)
        ax.text(d.index[-1] + 0.12, d[col].iloc[-1] * 100, f"{lab} {d[col].iloc[-1] * 100:.0f}%", va="center", fontsize=9, color=INK)
    ax.text(d.index[0] - 0.1, d["감소10"].iloc[0] * 100 + 2.2, f"{d['감소10'].iloc[0] * 100:.0f}%", fontsize=9, color=INK, ha="center")
    ax.set_xlim(2015.6, 2024.4); ax.set_ylim(20, 50)
    ax.set_xticks(d.index); ax.set_xticklabels([f"{y}→{y + 1}" for y in d.index], fontsize=8.5)
    ax.set_ylabel("다음 해 가맹점 10% 이상 감소 비율(%)")
    ax.legend(frameon=False, loc="upper left", ncol=2)
    clean(ax)
    save(fig, "fig01_decline_trend.png")


def fig_split():
    years = list(range(2016, 2024))
    rows = [("검증 1", 2018), ("검증 2", 2019), ("검증 3", 2020), ("시험 1", 2021), ("시험 2", 2022), ("시험 3", 2023)]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for i, (lab, v) in enumerate(rows):
        yy = len(rows) - 1 - i
        for y in years:
            c = BLUE if y <= v - 1 else (ORANGE if y == v else "#ecebe6")
            ax.add_patch(plt.Rectangle((y - 0.45, yy - 0.38), 0.9, 0.76, color=c, lw=0))
            if y == v:
                ax.text(y, yy, "평가", ha="center", va="center", fontsize=8, color="white")
        ax.text(2015.3, yy, lab, ha="right", va="center", fontsize=9, color=INK)
    ax.axhline(2.5, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.text(2023.6, 4, "하이퍼파라미터·기준선 선택", fontsize=8.5, color=INK2, va="center")
    ax.text(2023.6, 1, "최종 성능 보고", fontsize=8.5, color=INK2, va="center")
    ax.set_xlim(2014.2, 2026.6); ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xticks(years); ax.set_xticklabels([str(y) for y in years], fontsize=8.5); ax.set_yticks([])
    ax.set_xlabel("기준연도 t (특징 = t년 말까지, 정답 = t+1년 말 가맹점 수)")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    h = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color="#ecebe6")]
    ax.legend(h, ["학습", "평가", "사용 안 함"], frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0.12, 1.16), fontsize=8.5)
    save(fig, "fig02_time_split.png")


def fig_test_auc():
    t = R["시험(2021~2023)"]["결과"]
    order = ["기준선: 계약종료·해지율", "기준선: 최고점 대비 매장 수(낮을수록 위험)", "기준선: 올해 증감률(줄수록 위험)", "로지스틱 회귀", "랜덤 포레스트", "그래디언트 부스팅"]
    lab = ["기준선: 계약종료·해지율", "기준선: 최고점 대비 매장 수", "기준선: 올해 증감률", "로지스틱 회귀", "랜덤 포레스트", "그래디언트 부스팅(선택)"]
    v = [t[k]["AUC"] for k in order]
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    cols = [BASE] * 3 + [BLUE] * 3
    ax.barh(range(6), [x - 0.5 for x in v], left=0.5, color=cols, height=0.62)   # 막대는 무작위 수준(0.5)에서 시작
    ci = t["그래디언트 부스팅"]["AUC_95CI"]
    ax.errorbar(v[5], 5, xerr=[[v[5] - ci[0]], [ci[1] - v[5]]], color=INK, capsize=3, lw=1)
    for i, x in enumerate(v):
        ax.text((ci[1] + 0.004) if i == 5 else x + 0.004, i, f"{x:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(6)); ax.set_yticklabels(lab)
    ax.set_xlim(0.5, 0.82); ax.set_xlabel("시험 AUC (2021~2023 롤링, 6,894행) · 0.5 = 무작위 수준")
    ax.axvline(0.5, color=AXIS, lw=0.8)
    h = [plt.Rectangle((0, 0), 1, 1, color=BASE), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    ax.legend(h, ["규칙 기준선", "머신러닝 모델"], frameon=False, loc="lower right", fontsize=8.5)
    clean(ax, "x")
    save(fig, "fig03_test_auc.png")


def fig_subgroups():
    t = R["시험(2021~2023)"]["결과"]; s = R["하위 집단"]; u = E["처음 보는 브랜드"]
    b, m = "기준선: 올해 증감률(줄수록 위험)", "그래디언트 부스팅"
    rows = [("전체", t[b]["AUC"], t[m]["AUC"], R["시험(2021~2023)"]["행"]),
            ("커피·음료", s["커피·음료"][b], s["커피·음료"][m], s["커피·음료"]["행"]),
            ("가맹점 50곳 이상", s["가맹점 50곳 이상"][b], s["가맹점 50곳 이상"][m], s["가맹점 50곳 이상"]["행"]),
            ("처음 보는 브랜드", u["기준선"], u["모델"], u["행"]),
            ("하락 전환 브랜드(올해 감소 안 함)", s["하락 전환 브랜드(올해 증감률이 관측됐고 감소 안 함)"][b], s["하락 전환 브랜드(올해 증감률이 관측됐고 감소 안 함)"][m],
             s["하락 전환 브랜드(올해 증감률이 관측됐고 감소 안 함)"]["행"]),
            ("올해 증감률 미관측", s["올해 증감률 미관측(처음 등장·공백 직후)"][b], s["올해 증감률 미관측(처음 등장·공백 직후)"][m],
             s["올해 증감률 미관측(처음 등장·공백 직후)"]["행"])]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    n = len(rows)
    for i, (lab, bv, mv, k) in enumerate(rows):
        y = n - 1 - i
        ax.barh(y + 0.18, mv - 0.5, left=0.5, height=0.34, color=BLUE)
        ax.barh(y - 0.18, bv - 0.5, left=0.5, height=0.34, color=BASE)
        ax.text(mv + 0.004, y + 0.18, f"{mv:.3f}", va="center", fontsize=8.5)
        ax.text(bv + 0.004, y - 0.18, f"{bv:.3f}", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(n)); ax.set_yticklabels([f"{r[0]}\n({r[3]:,}행)" for r in rows][::-1], fontsize=8.5)
    ax.set_xlim(0.5, 0.9); ax.set_xlabel("시험 AUC · 0.5 = 무작위 수준")
    h = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=BASE)]
    ax.legend(h, ["모델(그래디언트 부스팅)", "기준선(올해 증감률)"], frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.1), fontsize=8.5)
    clean(ax, "x")
    save(fig, "fig04_subgroups.png")


def fig_ablation():
    a = R["특징 묶음 누적"]
    labs = ["① 매장 수 흐름", "① + ② 개점·종료·해지·\n명의변경", "①~③ + 평균매출", "①~④ + 지역·직영·\n본부·업종"]
    v = list(a.values())
    base = R["시험(2021~2023)"]["결과"]["기준선: 올해 증감률(줄수록 위험)"]["AUC"]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.bar(range(4), [x - 0.5 for x in v], bottom=0.5, color=BLUE, width=0.55)
    for i, x in enumerate(v):
        ax.text(i, x + 0.003, f"{x:.3f}", ha="center", fontsize=9)
    ax.axhline(base, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(3.45, base + 0.002, f"기준선 {base:.3f}", ha="right", va="bottom", fontsize=8.5, color=INK2)
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylim(0.5, 0.8); ax.set_ylabel("시험 AUC (0.5 = 무작위 수준)")
    clean(ax)
    save(fig, "fig05_ablation.png")


def fig_importance():
    imp = R["순열 중요도(AUC 감소, 상위 12)"]
    k = list(imp)[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.barh(range(len(k)), [imp[x] for x in k], color=BLUE, height=0.6)
    for i, x in enumerate(k):
        ax.text(imp[x] + 0.0004, i, f"{imp[x]:.4f}", va="center", fontsize=8.5)
    ax.set_yticks(range(len(k))); ax.set_yticklabels([NAMES[x] for x in k], fontsize=8.5)
    ax.set_xlabel("값을 섞었을 때 시험 AUC 감소폭(5회 평균)")
    ax.set_xlim(0, max(imp.values()) * 1.18)
    clean(ax, "x")
    save(fig, "fig06_importance.png")


def fig_sensitivity():
    s = E["정답 정의 민감도"]
    k = list(s)
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    for i, lab in enumerate(k):
        y = len(k) - 1 - i
        b, m = s[lab]["기준선(올해 증감률)"], s[lab]["모델"]
        ax.plot([b, m], [y, y], color=GRID, lw=3, zorder=1)
        ax.scatter([b], [y], color=BASE, s=46, zorder=2, edgecolor=SURF, lw=1.5)
        ax.scatter([m], [y], color=BLUE, s=46, zorder=3, edgecolor=SURF, lw=1.5)
        ax.text(m + 0.006, y, f"{m:.3f}", va="center", fontsize=8.5)
        ax.text(b - 0.006, y, f"{b:.3f}", va="center", ha="right", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(k))); ax.set_yticklabels([f"{x} (양성 {s[x]['양성비율'] * 100:.0f}%)" for x in k][::-1], fontsize=8.5)
    ax.set_xlim(0.6, 0.9); ax.set_xlabel("시험 AUC")
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE), plt.Line2D([], [], marker="o", ls="", color=BASE)]
    ax.legend(h, ["모델", "기준선(올해 증감률)"], frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.1), fontsize=8.5)
    clean(ax, "x")
    save(fig, "fig07_label_sensitivity.png")


def fig_calibration():
    b = pd.DataFrame(E["보정"]["10분위"])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=(0, (4, 3)))
    ax.plot(b["예측평균"], b["실제비율"], color=BLUE, lw=2, marker="o", ms=5, mec=SURF, mew=1.5)
    ax.text(0.52, 0.42, "완벽한 보정(대각선)", fontsize=8, color=INK2, rotation=40)
    ax.set_xlim(0, 0.9); ax.set_ylim(0, 0.9)
    ax.set_xlabel("예측 확률(10분위 평균)"); ax.set_ylabel("실제 10% 이상 감소 비율")
    clean(ax)
    ax.spines["left"].set_visible(True)
    save(fig, "fig08_calibration.png")


def fig_cases():
    d = pd.read_csv(ROOT / "data" / "processed" / "ftc_test_predictions.csv")
    d["pct"] = d.groupby("year").risk_model.rank(pct=True, ascending=False)
    c = d[d.induty.isin(["커피", "음료 (커피 외)"]) & (d.year == 2023) & (d.stores >= 200)].sort_values("risk_model")
    c["chg"] = (c.next_stores / c.stores - 1) * 100
    short = c.brand_name.str.replace(r"\s*\(.*?\)|\s*THE LITER\s*", "", regex=True).str.strip()
    short = short.replace({"": "더리터"})
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    cols = [ORANGE if y == 1 else BLUE for y in c.y_decline10]
    ax.barh(range(len(c)), c.chg, color=cols, height=0.65)
    for i, (x, p) in enumerate(zip(c.chg, c.pct)):
        xx = x + 1 if x >= 0 else min(x, -10) - 1                 # 음수 값은 -10% 선 바깥(왼쪽)에 써서 선과 겹치지 않게
        ax.text(xx, i, f"{x:+.0f}%", va="center", ha="left" if x >= 0 else "right", fontsize=8)
    ax.set_yticks(range(len(c)))
    ax.set_yticklabels([f"{n}  (위험 상위 {p * 100:.0f}%)" for n, p in zip(short, c.pct)], fontsize=8)
    ax.axvline(-10, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(-10.5, len(c) - 0.3, "-10%", ha="right", fontsize=8, color=INK2)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_xlim(-45, 85); ax.set_xlabel("2023년 말 → 2024년 말 가맹점 증감률(%)")
    h = [plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    ax.legend(h, ["실제로 10% 이상 감소", "그 외"], frameon=False, loc="lower right", fontsize=8.5)
    clean(ax, "x")
    save(fig, "fig09_coffee_cases.png")
    tp = d[d.induty.isin(["커피", "음료 (커피 외)"]) & d.growth.notna() & (d.growth >= 0)]
    print("커피 하락 전환 브랜드(엄밀):", len(tp), int(tp.y_decline10.sum()), round(roc_auc_score(tp.y_decline10, tp.risk_model), 3),
          round(roc_auc_score(tp.y_decline10, tp.risk_baseline), 3))
    print("2023 커피 200+ 브랜드 수", len(c), "상위6 모두 감소:", c.sort_values("risk_model", ascending=False).head(6).y_decline10.tolist())


if __name__ == "__main__":
    for f in (fig_trend, fig_split, fig_test_auc, fig_subgroups, fig_ablation, fig_importance, fig_sensitivity, fig_calibration, fig_cases):
        f()
    print("그림 저장:", sorted(p.name for p in OUT.glob("*.png")))
