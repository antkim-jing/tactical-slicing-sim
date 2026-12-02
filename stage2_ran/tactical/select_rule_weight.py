"""규칙 기반 우선순위 동적 정책의 가중치를 검증 에피소드(100~109)로만 고른다 (docs/05 4-13절).

선택 기준 (실행 전에 고정)
  1. 주 지표: 서비스 단위 QoS 충족률을 검증 에피소드 10개(정상 5, 고부하 5)에서 평균 (에피소드별 시드 평균 후)
  2. 0.1%p 이내 동률이면 원래 값 2에 가까운 가중치
시험 에피소드(110~149)는 보지 않는다.

사용법: python -m stage2_ran.tactical.select_rule_weight [results/stage3/rule_weight_val.csv]
출력:   results/stage3/rule_weight_selection.md, 마지막 줄에 고른 정책 이름
"""
import sys

import pandas as pd

from .env import NAHUM  # noqa: F401  원저자 코드 경로 등록 (policies 가 agents 를 불러옴)
from .policies import RULE_WEIGHTS, rule_weight_name

COLS = ["hp_violation", "normal_violation", "qos_satisfaction"]


def main(path="results/stage3/rule_weight_val.csv"):
    d = pd.read_csv(path)
    ep = d.groupby(["policy", "load", "episode"], as_index=False)[COLS].mean()   # 시드 평균
    by_load = ep.groupby(["policy", "load"])[COLS].mean().unstack("load")
    overall = ep.groupby("policy")["qos_satisfaction"].mean()
    names = [rule_weight_name(w) for w in RULE_WEIGHTS if rule_weight_name(w) in overall.index]
    best_q = max(overall[n] for n in names)
    ties = [w for w in RULE_WEIGHTS if rule_weight_name(w) in names and overall[rule_weight_name(w)] >= best_q - 0.1]
    w = min(ties, key=lambda x: abs(x - 2))
    chosen = rule_weight_name(w)

    L = ["# 규칙 가중치 탐색 결과 (검증 에피소드 100~109)", "",
         f"- 원자료: {path} ({len(d)}회 실행), 에피소드별 시드 평균",
         "- 선택 기준(실행 전 고정): 서비스 단위 QoS 평균 최대, 0.1%p 이내 동률이면 2에 가까운 값",
         "- 가중치 w: C2·UxV 에 w, ISR·AIoT 에 1 (w=1 은 요구량 비례와 같음)", "",
         "| 가중치 | QoS 평균 (전체) | 고우선 위반 정상 | 고우선 위반 고부하 | 일반 위반 정상 | 일반 위반 고부하 | QoS 정상 | QoS 고부하 |",
         "|---|---|---|---|---|---|---|---|"]
    for x in RULE_WEIGHTS:
        n = rule_weight_name(x)
        if n not in names:
            continue
        r = by_load.loc[n]
        mark = " **(선택)**" if n == chosen else ""
        L.append(f"| {x:g}{mark} | {overall[n]:.2f} | {r[('hp_violation', 'normal')]:.2f} | {r[('hp_violation', 'high')]:.2f} | "
                 f"{r[('normal_violation', 'normal')]:.2f} | {r[('normal_violation', 'high')]:.2f} | "
                 f"{r[('qos_satisfaction', 'normal')]:.2f} | {r[('qos_satisfaction', 'high')]:.2f} |")
    L += ["", f"선택: w = {w:g} ({chosen})" + (" — 기존 규칙 동적(가중치 2)과 같아 시험 재실행 없음" if w == 2 else "")]
    with open("results/stage3/rule_weight_selection.md", "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(chosen)


if __name__ == "__main__":
    main(*sys.argv[1:])
