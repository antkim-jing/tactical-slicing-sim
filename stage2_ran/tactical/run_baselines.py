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
from .policies import all_baselines, extra_policies


def parse_eps(text):
    """'110-149', '190,200', '210-219,230-239' 모두 받는다 (순서 유지)."""
    out = []
    for part in filter(None, text.split(",")):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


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
    path = f"{NAHUM}/hist/tactical/{agent_name}/ep_{ep}.npz"
    m = episode_metrics(path)
    drop_hist(path, ep, seed)
    return m


# 실행 기록(hist)은 1번에 20~27 MB 라 모두 남기면 수십 GB 가 된다 (2026-12-01 디스크 가득 참 사고).
# 지표를 뽑은 뒤 지우고, 재생 뷰어에 쓸 에피소드(시드 0)만 남긴다.
KEEP_HIST = {110, 130}


def drop_hist(path, ep, seed):
    if not (seed == 0 and ep in KEEP_HIST) and os.path.exists(path):
        os.remove(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--keep-hist", default="110,130", help="실행 기록을 남길 에피소드 (시드 0만, 재생 뷰어용)")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--policies", default="all")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    KEEP_HIST.clear()
    KEEP_HIST.update(int(x) for x in a.keep_hist.split(",") if x)
    plan = C.episode_plan()
    pols = all_baselines()
    if a.policies != "all":   # 기준선 6종 + 추가 비교정책(요구량 비례, 규칙 가중치 후보) 중에서 이름으로 고름
        names = a.policies.split(",")
        pols = [p for p in all_baselines() + extra_policies() if p.name in names]
        missing = set(names) - {p.name for p in pols}
        if missing:
            raise SystemExit(f"없는 정책 이름: {sorted(missing)}")
    rows = []
    # 중간에 멈춰도 이어서 돌릴 수 있게: 이미 저장된 (에피소드, 시드, 정책)은 건너뛴다
    if a.out and os.path.exists(a.out):
        with open(a.out, newline="") as f:
            rows = list(csv.DictReader(f))
        print(f"이어하기: 이미 저장된 결과 {len(rows)}줄")
    done = {(int(r["episode"]), int(r["seed"]), r["policy"]) for r in rows}

    def save():
        if not a.out or not rows:
            return
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        keys = list(rows[-1])
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    for ep in parse_eps(a.episodes):
        for seed in range(a.seeds):
            for p in pols:
                if (ep, seed, p.name) in done:
                    continue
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
                save()   # 한 줄 끝날 때마다 저장
    if a.out:
        print("저장:", a.out)


if __name__ == "__main__":
    main()
