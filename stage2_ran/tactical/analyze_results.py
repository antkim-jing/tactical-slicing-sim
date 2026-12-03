"""시험 결과 분석: 정책별·부하별 평균과 95% 신뢰구간, 비슬라이싱 대비 짝지은 비교, 그림.

사용법 (저장소 최상위)
  python -m stage2_ran.tactical.analyze_results results/stage3/baselines_test.csv [results/stage3/ppo_test.csv ...]
  python -m stage2_ran.tactical.analyze_results <CSV...> --exclude 110-115,130-133 --tag independent
    (환경 보정에 쓴 시험 에피소드를 빼고 분석 -> 출력 파일 이름에 _independent 가 붙음)
출력
  results/stage3/summary_by_policy.csv   부하·정책별 평균과 95% 신뢰구간
  results/stage3/paired_vs_nonslicing.csv 비슬라이싱과 같은 에피소드끼리 뺀 차이
  results/stage3/summary.md               표로 정리한 요약
  results/stage3/fig_*.png                발표용 그림

통계 방법
  - 시드 3개를 에피소드별로 평균 -> 부하당 에피소드 20개가 표본 (같은 에피소드의 시드는 독립이 아니므로)
  - 95% 신뢰구간: t 분포 (자유도 19)
  - 짝지은 비교: 같은 에피소드에서 (정책 - 비슬라이싱) 차이의 평균, 95% CI, 윌콕슨 부호순위 검정 p 값
  - 다중비교 보정: 짝지은 비교 전체(부하 x 정책 x 지표)에 홀름-본페로니 보정 (p_holm)
  - 단말 단위 QoS(보조지표): 슬라이스별 위반률을 단말 수로 가중 평균한 값의 여집합
    = 단말-시간(1 ms) 기준 QoS 충족률. 서비스 단위 QoS(4개 서비스 동일 가중)와 함께 제시
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

OUT = "results/stage3"
POLICY_ORDER = ["non_slicing", "static_A", "static_B", "static_E", "equal_split", "priority_dynamic",
                "demand_prop", "priority_dynamic_w1.5", "priority_dynamic_w3", "priority_dynamic_w4", "ppo", "ppo_v2", "ppo_v2_seed20", "ppo_v2_seed30", "ppo_v2_norel", "ppo_v2_nofix"]
LABEL = {"non_slicing": "비슬라이싱", "static_A": "정적 A", "static_B": "정적 B", "static_E": "정적 E",
         "equal_split": "균등 분할", "priority_dynamic": "우선순위 동적(규칙)", "ppo": "AI 동적(PPO v1)", "ppo_rel": "AI 동적(PPO, 보상 정합)",
         "ppo_v2": "AI 동적(PPO v2)",
         "ppo_v2_seed20": "AI 동적(PPO v2, 학습 시드 20)", "ppo_v2_seed30": "AI 동적(PPO v2, 학습 시드 30)",
         "ppo_v2_norel": "PPO v2 - 신뢰성 의도", "ppo_v2_nofix": "PPO v2 - 매핑 보정",
         "demand_prop": "요구량 비례(규칙)", "priority_dynamic_w1.5": "우선순위 동적(가중치 1.5)",
         "priority_dynamic_w3": "우선순위 동적(가중치 3)", "priority_dynamic_w4": "우선순위 동적(가중치 4)"}
LOADS = [("normal", "정상 부하 (접적 전, 13대)"), ("high", "고부하 (돌파 단계, 25대)")]
METRICS = [("hp_violation", "고우선 위반률 (%)"), ("normal_violation", "일반 위반률 (%)"),
           ("qos_satisfaction", "QoS 충족률 (%, 서비스 단위)"), ("qos_ue", "QoS 충족률 (%, 단말 단위)"),
           ("resource_utilization", "자원 활용률 (%)")]
SLICES = ["C2", "UxV_Control", "ISR_Video", "AIoT_Sensor"]
UES = {"normal": [4, 4, 4, 1], "high": [5, 5, 12, 3]}   # config.LOADS 와 같음 (C2, UxV, ISR, AIoT)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def parse_eps(text):
    out = set()
    for part in filter(None, text.split(",")):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def ci(x):
    x = np.asarray(x, float)
    m = x.mean()
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return m, h


def main(paths, exclude=(), tag=""):
    global OUT_SUFFIX
    OUT_SUFFIX = f"_{tag}" if tag else ""
    d = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if exclude:
        d = d[~d.episode.isin(exclude)]
    n = d.load.map(lambda x: np.array(UES[x]))
    v = np.stack([d[f"{s}.violation_pct"].to_numpy() for s in SLICES], axis=1)
    d["qos_ue"] = 100 - (np.stack(n.to_numpy()) * v).sum(axis=1) / np.stack(n.to_numpy()).sum(axis=1)
    cols = [m for m, _ in METRICS] + [f"{s}.violation_pct" for s in SLICES]
    ep = d.groupby(["load", "policy", "episode"], as_index=False)[cols].mean()   # 시드 평균
    pols = [p for p in POLICY_ORDER if p in set(ep.policy)]

    rows = []
    for load, _ in LOADS:
        for p in pols:
            g = ep[(ep.load == load) & (ep.policy == p)]
            r = {"load": load, "policy": p, "n_episodes": len(g)}
            for c in cols:
                r[c], r[c + "_ci95"] = ci(g[c])
            rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(f"{OUT}/summary_by_policy{OUT_SUFFIX}.csv", index=False)

    prow = []
    for load, _ in LOADS:
        base = ep[(ep.load == load) & (ep.policy == "non_slicing")].set_index("episode")
        for p in pols:
            if p == "non_slicing":
                continue
            g = ep[(ep.load == load) & (ep.policy == p)].set_index("episode").loc[base.index]
            for c, _ in METRICS:
                diff = g[c] - base[c]
                m, h = ci(diff)
                pv = stats.wilcoxon(diff).pvalue if np.any(np.abs(diff) > 1e-9) else 1.0
                prow.append({"load": load, "policy": p, "metric": c, "diff_mean": m, "diff_ci95": h,
                             "wilcoxon_p": pv, "better_eps": int((diff < 0).sum() if c.endswith("violation")
                                                                 else (diff > 0).sum()), "n": len(diff)})
    paired = pd.DataFrame(prow)
    paired["p_holm"] = holm(paired.wilcoxon_p)
    paired.to_csv(f"{OUT}/paired_vs_nonslicing{OUT_SUFFIX}.csv", index=False)

    write_md(summ, paired, pols, d, exclude)
    if not tag:
        figures(summ, pols)
    print(f"완료: {OUT}/summary{OUT_SUFFIX}.md (+ csv{', 그림' if not tag else ''})")


def write_md(summ, paired, pols, d, exclude):
    per_load = d.groupby("load").episode.nunique().to_dict()
    L = ["# 시험 결과 요약" + (" (환경 보정에 쓴 에피소드 제외)" if exclude else ""), "",
         f"- 원자료: {len(d)}회 실행 (에피소드 {d.episode.nunique()}개 × 시드 {d.seed.nunique()}개 × 정책 {d.policy.nunique()}개)",
         f"- 표의 값: 에피소드별 시드 평균의 평균 ± 95% 신뢰구간 (에피소드 정상 {per_load.get('normal', 0)}개, "
         f"고부하 {per_load.get('high', 0)}개)"]
    if exclude:
        L.append(f"- 제외한 에피소드: {', '.join(map(str, sorted(exclude)))}")
    L += ["- QoS(서비스 단위): 4개 서비스 위반률의 단순 평균 기준 / QoS(단말 단위, 보조): 단말 수로 가중한 "
          "단말-시간(1 ms) 기준 충족률", ""]
    for load, ltxt in LOADS:
        L += [f"## {ltxt}", "", "| 정책 | 고우선 위반 | 일반 위반 | QoS (서비스) | QoS (단말, 보조) | 자원 활용 | C2 | UxV | ISR | AIoT |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for p in pols:
            r = summ[(summ.load == load) & (summ.policy == p)].iloc[0]
            f = lambda c: f"{r[c]:.1f} ± {r[c + '_ci95']:.1f}"
            L.append(f"| {LABEL[p]} | {f('hp_violation')} | {f('normal_violation')} | {f('qos_satisfaction')} | "
                     f"{f('qos_ue')} | {f('resource_utilization')} | " + " | ".join(f"{r[s + '.violation_pct']:.1f}" for s in SLICES) + " |")
        L += ["", "슬라이스 열은 위반률(%) 평균이에요.", "",
              "**비슬라이싱 대비 차이 (같은 에피소드끼리, 음수 = 위반 감소)**", "",
              "| 정책 | 고우선 위반 차이 | 일반 위반 차이 | QoS (서비스) 차이 | QoS (단말) 차이 | 일반 위반이 줄어든 에피소드 |",
              "|---|---|---|---|---|---|"]
        for p in pols:
            if p == "non_slicing":
                continue
            q = paired[(paired.load == load) & (paired.policy == p)].set_index("metric")
            f = lambda c: (f"{q.loc[c, 'diff_mean']:+.1f} ± {q.loc[c, 'diff_ci95']:.1f}"
                           f"{' *' if q.loc[c, 'p_holm'] < 0.05 else ''}")
            L.append(f"| {LABEL[p]} | {f('hp_violation')} | {f('normal_violation')} | {f('qos_satisfaction')} | "
                     f"{f('qos_ue')} | {q.loc['normal_violation', 'better_eps']}/{q.loc['normal_violation', 'n']} |")
        L += ["", f"\\* 윌콕슨 부호순위 검정, 홀름-본페로니 보정 후 p < 0.05 (비교 {len(paired)}개 전체 기준)", ""]
    open(f"{OUT}/summary{OUT_SUFFIX}.md", "w", encoding="utf-8").write("\n".join(L))


def figures(summ, pols):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    for path in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"]:
        if os.path.exists(path):
            fm.fontManager.addfont(path)
            plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#8a8a8a",
                         "axes.labelcolor": "#333", "xtick.color": "#555", "ytick.color": "#333",
                         "font.size": 11})
    color = {"normal": "#257de0", "high": "#f47230"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), sharey=True)
    y = np.arange(len(pols))[::-1]
    for ax, (m, mt) in zip(axes, METRICS[:3]):
        for k, (load, ltxt) in enumerate(LOADS):
            s = summ[summ.load == load].set_index("policy").loc[pols]
            yy = y + (0.17 if load == "normal" else -0.17)
            ax.errorbar(s[m], yy, xerr=s[m + "_ci95"], fmt="o", ms=8, color=color[load], ecolor=color[load],
                        elinewidth=2, capsize=0, label=ltxt.split(" (")[0])
            for xv, hv, yv in zip(s[m], s[m + "_ci95"], yy):
                ax.text(xv + hv, yv, f"  {xv:.1f}", ha="left", va="center", fontsize=9, color="#333")
        ax.set_title(mt, loc="left", fontsize=12, fontweight="bold", color="#222")
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        lo = 0 if m != "qos_satisfaction" else None
        ax.set_xlim(left=lo)
        ax.set_xlim(right=ax.get_xlim()[1] * 1.08 if m != "qos_satisfaction" else 100)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([LABEL[p] for p in pols])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False, fontsize=11)
    fig.suptitle("정책별 성능 (시험 에피소드 부하당 20개, 점 = 평균, 막대 = 95% 신뢰구간)", x=0.01, ha="left",
                 fontsize=13, color="#222")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_policy_metrics.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    sl_col = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    sl_lab = ["C2", "UxV", "ISR", "AIoT"]
    w = 0.2
    for ax, (load, ltxt) in zip(axes, LOADS):
        s = summ[summ.load == load].set_index("policy").loc[pols]
        x = np.arange(len(pols))
        for i, sname in enumerate(SLICES):
            ax.bar(x + (i - 1.5) * w, s[f"{sname}.violation_pct"], w * 0.9, color=sl_col[i], label=sl_lab[i])
        ax.set_xticks(x)
        ax.set_xticklabels([LABEL[p].replace("(", "\n(") for p in pols], fontsize=10)
        ax.set_title(ltxt, loc="left", fontsize=12, fontweight="bold", color="#222")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("슬라이스별 위반률 (%)")
    axes[1].legend(frameon=False, ncol=4, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_slice_violation.png", dpi=150)


OUT_SUFFIX = ""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="*", default=[f"{OUT}/baselines_test.csv"])
    ap.add_argument("--exclude", default="", help="뺄 에피소드, 예: 110-115,130-133")
    ap.add_argument("--tag", default="", help="출력 파일 이름 꼬리표")
    a = ap.parse_args()
    main(a.csv, parse_eps(a.exclude), a.tag)
