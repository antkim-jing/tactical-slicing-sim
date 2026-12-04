"""부하 단계별 곡선 (docs/05 4-16절): 정상 → mid1 → mid2 → 고부하.

정상·고부하는 시험 110~149 + 독립 시험 150~189 (각 40개), mid1·mid2 는 190~199, 200~209 (각 10개).
AI 는 PPO v2 학습 시드 10·20·30 의 에피소드별 평균(선)과 시드별 최소~최대(띠).
출력: results/stage3/summary_load_curve.md, fig_load_curve.png
"""
import os

import numpy as np
import pandas as pd

R = "results/stage3"
FILES = ["baselines_test", "extra_test", "ppo_v2_test", "ppo_v2_seed20_test", "ppo_v2_seed30_test",
         "baselines_indep", "ppo_v2_indep", "ppo_v2_seed20_indep", "ppo_v2_seed30_indep",
         "baselines_midload", "ppo_v2_midload", "ppo_v2_seed20_midload", "ppo_v2_seed30_midload"]
LOADS = ["normal", "mid1", "mid2", "high"]
XLAB = ["정상\n13대 (0.43)", "중간1\n18대 (0.67~0.79)", "중간2\n22대 (0.87)", "고부하\n25대 (1.07~1.08)"]
M = ["hp_violation", "normal_violation", "qos_satisfaction"]
AI = ["ppo_v2", "ppo_v2_seed20", "ppo_v2_seed30"]
NAMES = {"non_slicing": "비슬라이싱", "static_A": "정적 A", "static_B": "정적 B", "static_E": "정적 E",
         "equal_split": "균등 분할", "priority_dynamic": "규칙 동적", "demand_prop": "요구량 비례",
         "ppo_v2": "AI (학습 시드 10)", "ppo_v2_seed20": "AI (학습 시드 20)", "ppo_v2_seed30": "AI (학습 시드 30)",
         "AI_mean": "AI 평균 (시드 3개)"}


def load_table():
    d = pd.concat([pd.read_csv(os.path.join(R, f + ".csv")) for f in FILES])
    d = d.drop_duplicates(["episode", "seed", "policy"])
    ep = d.groupby(["policy", "load", "episode"])[M].mean().reset_index()
    ai = ep[ep.policy.isin(AI)].groupby(["load", "episode"])[M].mean().reset_index()
    ai["policy"] = "AI_mean"
    return pd.concat([ep, ai]), ep


def main():
    e2, ep = load_table()
    tab = e2.groupby(["policy", "load"])[M].mean().unstack("load")
    n_ep = ep.groupby("load").episode.nunique()
    order = list(NAMES)
    L = ["# 부하 단계별 결과 (정상 → 중간1 → 중간2 → 고부하)", "",
         f"- 에피소드 수: 정상 {n_ep['normal']}, 중간1 {n_ep['mid1']}, 중간2 {n_ep['mid2']}, 고부하 {n_ep['high']} (각 시험 시드 3 평균)",
         "- 괄호 안 부하율은 채널별 실측 (총 트래픽 ÷ 절단 섀넌 용량)",
         "- AI 는 정상·고부하로만 학습. 중간 단계는 학습하지 않은 부하", ""]
    for m, title in [("hp_violation", "고우선 위반률 (%)"), ("normal_violation", "일반 위반률 (%)"),
                     ("qos_satisfaction", "서비스 QoS 충족률 (%)")]:
        L += [f"## {title}", "", "| 정책 | " + " | ".join(x.replace("\n", " ") for x in XLAB) + " |",
              "|---|" + "---|" * 4]
        for p in order:
            if p in tab.index:
                L.append(f"| {NAMES[p]} | " + " | ".join(f"{tab.loc[p, (m, l)]:.2f}" for l in LOADS) + " |")
        L.append("")
    open(os.path.join(R, "summary_load_curve.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    plot(e2, ep)


def plot(e2, ep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    for path in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
        if os.path.exists(path):
            fm.fontManager.addfont(path)
            plt.rcParams["font.family"] = "Noto Sans CJK JP"
    plt.rcParams["axes.unicode_minus"] = False
    # 범주 색 (고정 순서): 파랑, 주황, 청록, 노랑, 자홍
    show = [("non_slicing", "#257de0", "o"), ("static_B", "#f47230", "s"), ("priority_dynamic", "#00b894", "^"),
            ("demand_prop", "#f2a600", "D"), ("AI_mean", "#e24d8b", "o")]
    x = np.arange(4)
    m = e2.groupby(["policy", "load"])[["hp_violation", "normal_violation"]].mean()
    seed = ep[ep.policy.isin(AI)].groupby(["policy", "load"])[["hp_violation", "normal_violation"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, col, title in [(axes[0], "hp_violation", "고우선 위반률 (C2·UxV)"),
                           (axes[1], "normal_violation", "일반 위반률 (ISR·AIoT)")]:
        lo = [seed.xs(l, level="load")[col].min() for l in LOADS]
        hi = [seed.xs(l, level="load")[col].max() for l in LOADS]
        ax.fill_between(x, lo, hi, color="#e24d8b", alpha=0.15, linewidth=0, label="AI 학습 시드별 범위")
        for p, c, mk in show:
            y = [m.loc[(p, l), col] for l in LOADS]
            ax.plot(x, y, color=c, marker=mk, markersize=8, linewidth=2, label=NAMES[p])
        ax.set_xticks(x, XLAB, fontsize=9)
        ax.set_ylabel("위반률 (%)")
        ax.set_title(title, fontsize=12)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color="#dddddd", linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(fontsize=9, frameon=False, loc="upper left")
    fig.text(0.5, -0.02, "정상·고부하: 에피소드 40개, 중간1·2: 10개 (각 시험 시드 3). 괄호는 실측 부하율. AI는 정상·고부하로만 학습",
             ha="center", fontsize=9, color="#666666")
    fig.tight_layout()
    fig.savefig(os.path.join(R, "fig_load_curve.png"), dpi=160, bbox_inches="tight")


if __name__ == "__main__":
    main()
