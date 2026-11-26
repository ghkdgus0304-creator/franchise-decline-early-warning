"""10단계: 제출용 보고서(학회 가이드라인판) 그림 → reports/figures_submit/*.png

08_make_figures.py의 그림을 그대로 쓰되, 축·범례의 용어를 제출용 보고서 2장의 용어 표에 맞춘다.
  - '최고점 대비 매장 수' → '최고점 대비 가맹점 수', '계약종료·해지율' → '종료·해지율'
  - '기준연도 t' → '데이터 연도 t', 특징 묶음 이름 → '① 가맹점 수 흐름' 등
새 그림 1개: 다음 해 10% 이상 감소 사례를 올해 증감률 상태로 나눈 구성(문제 정의의 근거).
그림 파일 번호는 보고서의 그림 번호와 같다.
"""
import importlib.util
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("figs", ROOT / "src" / "08_make_figures.py")
f8 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(f8)

OUT = ROOT / "reports" / "figures_submit"
OUT.mkdir(parents=True, exist_ok=True)
f8.OUT = OUT                                    # 08의 save()가 이 폴더에 저장하도록
f8.NAMES["peak_ratio"] = "최고점 대비 가맹점 수"
R, E = f8.R, f8.E
INK, INK2, GRID, AXIS, SURF, BLUE, ORANGE, BASE = f8.INK, f8.INK2, f8.GRID, f8.AXIS, f8.SURF, f8.BLUE, f8.ORANGE, f8.BASE
B_KEY = "기준선: 올해 증감률(줄수록 위험)"


def rename(src, dst):
    (OUT / src).replace(OUT / dst)


def fig_composition():
    """다음 해 10% 이상 감소 5,463건을 그 해(올해) 증감률 상태로 나눈다."""
    P = pd.read_csv(ROOT / "data" / "processed" / "ftc_brand_year_panel.csv", usecols=["year", "stores", "y_decline10", "growth"])
    d = P[(P.stores >= 10) & P.year.between(2016, 2023) & (P.y_decline10 == 1)]
    parts = [("올해 감소", int((d.growth < 0).sum()), BASE, None),
             ("하락 전환 브랜드(올해 감소 안 함)", int((d.growth >= 0).sum()), ORANGE, None),
             ("올해 증감률 미관측", int(d.growth.isna().sum()), ORANGE, "////")]
    n = sum(p[1] for p in parts)
    fig, ax = plt.subplots(figsize=(7.2, 1.55))
    left = 0
    for lab, k, c, h in parts:
        w = k / n * 100
        ax.barh(0, w - 0.4, left=left, height=0.5, color=c, hatch=h, edgecolor=SURF if h else None, lw=0)
        ax.text(left + w / 2, 0.42, f"{lab}\n{k:,}건 ({w:.1f}%)", ha="center", va="bottom", fontsize=8.5, color=INK)
        left += w
    miss = (parts[1][1] + parts[2][1]) / n * 100
    x0 = parts[0][1] / n * 100
    ax.plot([x0, x0, 100 - 0.4, 100 - 0.4], [-0.32, -0.42, -0.42, -0.32], color=INK2, lw=0.9)
    ax.text((x0 + 100) / 2, -0.5, f"'올해 줄었으면 위험' 규칙이 위험으로 표시하지 못하는 감소: {miss:.1f}%",
            ha="center", va="top", fontsize=8.5, color=INK)
    ax.set_xlim(0, 100); ax.set_ylim(-0.95, 1.25)
    ax.axis("off")
    f8.save(fig, "fig02_decline_composition.png")
    print("[구성]", [(p[0], p[1]) for p in parts], "합계", n, f"놓침 {miss:.1f}%")


def fig_split():
    years = list(range(2016, 2024))
    rows = [("검증 1", 2018), ("검증 2", 2019), ("검증 3", 2020), ("시험 1", 2021), ("시험 2", 2022), ("시험 3", 2023)]
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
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
    ax.set_xlabel("데이터 연도 t (변수 = t년 말까지, 정답 = t+1년 말 가맹점 수)")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, "#ecebe6")]
    ax.legend(h, ["학습", "평가", "사용 안 함"], frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0.12, 1.16), fontsize=8.5)
    f8.save(fig, "fig03_time_split.png")


def fig_test_auc():
    t = R["시험(2021~2023)"]["결과"]
    order = ["기준선: 계약종료·해지율", "기준선: 최고점 대비 매장 수(낮을수록 위험)", B_KEY, "로지스틱 회귀", "랜덤 포레스트", "그래디언트 부스팅"]
    lab = ["기준선: 종료·해지율", "기준선: 최고점 대비 가맹점 수", "기준선: 올해 증감률", "로지스틱 회귀", "랜덤 포레스트", "그래디언트 부스팅(선택)"]
    v = [t[k]["AUC"] for k in order]
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.barh(range(6), [x - 0.5 for x in v], left=0.5, color=[BASE] * 3 + [BLUE] * 3, height=0.62)
    ci = t["그래디언트 부스팅"]["AUC_95CI"]
    ax.errorbar(v[5], 5, xerr=[[v[5] - ci[0]], [ci[1] - v[5]]], color=INK, capsize=3, lw=1)
    for i, x in enumerate(v):
        ax.text((ci[1] + 0.004) if i == 5 else x + 0.004, i, f"{x:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(6)); ax.set_yticklabels(lab)
    ax.set_xlim(0.5, 0.82); ax.set_xlabel("시험 AUC (2021~2023 롤링, 6,894행) · 0.5 = 무작위 수준")
    ax.axvline(0.5, color=AXIS, lw=0.8)
    h = [plt.Rectangle((0, 0), 1, 1, color=BASE), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    ax.legend(h, ["규칙 기준선", "머신러닝 모델"], frameon=False, loc="lower right", fontsize=8.5)
    f8.clean(ax, "x")
    f8.save(fig, "fig04_test_auc.png")


def fig_ablation():
    a = R["특징 묶음 누적"]
    labs = ["① 가맹점 수 흐름", "① + ② 개점·종료·\n해지·명의변경", "①~② + ③ 평균매출", "①~③ + ④ 지역·직영·\n본부·업종"]
    v = list(a.values())
    base = R["시험(2021~2023)"]["결과"][B_KEY]["AUC"]
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.bar(range(4), [x - 0.5 for x in v], bottom=0.5, color=BLUE, width=0.55)
    for i, x in enumerate(v):
        ax.text(i, x + 0.003, f"{x:.3f}", ha="center", fontsize=9)
    ax.axhline(base, color=INK2, lw=1, ls=(0, (4, 3)), label=f"기준선(올해 증감률) {base:.3f}")
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)   # 선 위 글자는 막대와 겹치므로 범례로
    ax.set_xticks(range(4)); ax.set_xticklabels(labs, fontsize=8.5)
    ax.set_ylim(0.5, 0.82); ax.set_ylabel("시험 AUC (0.5 = 무작위 수준)")
    f8.clean(ax)
    f8.save(fig, "fig07_ablation.png")


def fig_cases():
    """08의 사례 그림을 보고서 반 폭에서도 읽히게 작게 다시 그린다(같은 자료, 같은 색 규칙)."""
    d = pd.read_csv(ROOT / "data" / "processed" / "ftc_test_predictions.csv")
    d["pct"] = d.groupby("year").risk_model.rank(pct=True, ascending=False)
    c = d[d.induty.isin(["커피", "음료 (커피 외)"]) & (d.year == 2023) & (d.stores >= 200)].sort_values("risk_model")
    c["chg"] = (c.next_stores / c.stores - 1) * 100
    short = c.brand_name.str.replace(r"\s*\(.*?\)|\s*THE LITER\s*", "", regex=True).str.strip().replace({"": "더리터"})
    fig, ax = plt.subplots(figsize=(4.7, 5.4))
    ax.barh(range(len(c)), c.chg, color=[ORANGE if y == 1 else BLUE for y in c.y_decline10], height=0.68)
    for i, x in enumerate(c.chg):
        xx = x + 1 if x >= 0 else min(x, -10) - 1
        ax.text(xx, i, f"{x:+.0f}%", va="center", ha="left" if x >= 0 else "right", fontsize=7.5)
    ax.set_yticks(range(len(c)))
    ax.set_yticklabels([f"{n} (상위 {p * 100:.0f}%)" for n, p in zip(short, c.pct)], fontsize=7.5)
    ax.axvline(-10, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(-10.5, len(c) - 0.4, "-10%", ha="right", fontsize=7.5, color=INK2)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_xlim(-45, 85); ax.set_ylim(-0.7, len(c) - 0.3)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_xlabel("2023년 말 → 2024년 말 가맹점 증감률(%)", fontsize=8)
    h = [plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)]
    ax.legend(h, ["실제로 10% 이상 감소", "그 외"], frameon=False, loc="lower right", fontsize=7.5)
    f8.clean(ax, "x")
    f8.save(fig, "fig08_coffee_cases.png")
    top6 = c.sort_values("risk_model", ascending=False).head(6)
    print("[사례] 브랜드", len(c), "| 위험 상위 6개 모두 감소:", bool(top6.y_decline10.all()),
          "| 나머지 21개 중 감소:", int(c.y_decline10.sum() - top6.y_decline10.sum()))


if __name__ == "__main__":
    f8.fig_trend(); rename("fig01_decline_trend.png", "fig01_decline_trend.png")
    fig_composition()
    fig_split()
    fig_test_auc()
    f8.fig_subgroups(); rename("fig04_subgroups.png", "fig05_subgroups.png")
    f8.fig_importance(); rename("fig06_importance.png", "fig06_importance.png")
    fig_ablation()
    fig_cases()
    print("그림 저장:", sorted(p.name for p in OUT.glob("*.png")))
