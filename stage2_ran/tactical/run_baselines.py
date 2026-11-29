"""학습 없는 비교 정책을 에피소드별로 실행하고 지표를 저장한다.

사용법 (저장소 최상위에서):
  python -m stage2_ran.tactical.run_baselines --episodes 130 --seeds 1
  python -m stage2_ran.tactical.run_baselines --episodes 110-149 --seeds 3 --out results/stage2/baselines.csv
"""
import argparse
import csv
import os
import time

import numpy as np

from . import config as C
from .env import NAHUM
from .metrics import episode_metrics
from .policies import all_baselines


def parse_eps(text):
    if "-" in text:
        a, b = text.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in text.split(",")]


def run_one(policy, ep, seed):
    from sixg_radio_mgmt import CommunicationEnv
    from mobilities.simple import SimpleMobility
    from traffics.mult_slice import MultSliceTraffic
    from .association import TacticalAssociation
    from .channel import TacticalQuadrigaChannel
    from .env import install_env_config
    install_env_config()
    agent_name = f"{policy.name}_s{seed}"
    env = CommunicationEnv(TacticalQuadrigaChannel, MultSliceTraffic, SimpleMobility, TacticalAssociation,
                           "tactical", agent_name, seed, policy.action_format, policy.obs_space_format,
                           policy.calculate_reward, debug=False, root_path=NAHUM,
                           initial_episode_number=ep, max_episode_number=ep + 1, simu_name="tactical",
                           save_hist=True, enable_random_episodes=False)
    policy.last.clear()
    obs, _ = env.reset(seed=seed, options={"initial_episode": ep})
    for _ in range(C.NUM_STEPS):
        obs, *_ = env.step(policy.step(obs))
    return episode_metrics(f"{NAHUM}/hist/tactical/{agent_name}/ep_{ep}.npz")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--policies", default="all")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    plan = C.episode_plan()
    pols = all_baselines()
    if a.policies != "all":
        pols = [p for p in pols if p.name in a.policies.split(",")]
    rows = []
    for ep in parse_eps(a.episodes):
        for seed in range(a.seeds):
            for p in pols:
                t = time.time()
                m = run_one(p, ep, seed)
                row = {"episode": ep, "load": plan[ep][1], "seed": seed, "policy": p.name,
                       "hp_violation": m["hp_violation"], "normal_violation": m["normal_violation"],
                       "qos_satisfaction": m["qos_satisfaction"], "resource_utilization": m["resource_utilization"]}
                for name, v in m["slice"].items():
                    for k in ("latency_ms", "throughput_mbps_per_ue", "pkt_loss_pct", "rbs", "violation_pct"):
                        row[f"{name}.{k}"] = v[k]
                rows.append(row)
                print(f"ep {ep} {plan[ep][1]:6s} s{seed} {p.name:17s} 고우선위반 {m['hp_violation']:5.1f}%  "
                      f"일반위반 {m['normal_violation']:5.1f}%  QoS충족 {m['qos_satisfaction']:5.1f}%  "
                      f"({time.time() - t:.0f}s)", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("저장:", a.out)


if __name__ == "__main__":
    main()
