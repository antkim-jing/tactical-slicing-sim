"""AI 동적 슬라이싱(PPO) 학습과 시험.

사용법 (저장소 최상위, 가상환경 켠 상태)
  학습:  python -m stage2_ran.tactical.run_ppo train
         (기본: 학습 0~99, 검증 100~109, 5바퀴, 25 에피소드마다 검증 -> 가장 좋은 모델 저장)
  시험:  python -m stage2_ran.tactical.run_ppo test --episodes 110-149 --seeds 3 \
             --out results/stage3/ppo_test.csv
         (결과 형식은 run_baselines 와 같아서 두 CSV 를 합쳐 바로 비교할 수 있다)

저장 위치
  results/stage4/models/<이름>/best_model.zip   검증 보상이 가장 좋았던 모델 (시험 기본값)
  results/stage4/models/<이름>/final_model.zip  학습이 끝난 시점의 모델
  results/stage4/eval/<이름>.npz               검증 보상 기록 (학습 곡선)
  results/stage4/tb/<이름>/                    텐서보드 기록
"""
import argparse
import csv
import json
import os
import time

from . import config as C
from .env import NAHUM, make_env
from .metrics import episode_metrics
from .run_baselines import parse_eps


AGENT_CFG = "agent_config.json"
V1_CFG = {"fix_action_mapping": False, "rescale_obs": False, "use_reliability": True}   # 설정 기록이 없는 모델 = 1차(ppo) 방식


def model_cfg(name):
    from .ppo_agent import STAGE4
    path = os.path.join(STAGE4, "models", name, AGENT_CFG)
    return json.load(open(path)) if os.path.exists(path) else dict(V1_CFG)


def build(env, eval_env=None, **kw):
    from .ppo_agent import TacticalPPO
    agent = TacticalPPO(env, eval_env=eval_env, **kw)
    for e in (env, eval_env):
        if e is not None:
            e.set_agent_functions(agent.obs_space_format, agent.action_format, agent.calculate_reward,
                                  agent.get_obs_space(), agent.get_action_space())
    return agent


def train(a):
    tr, ev = parse_eps(a.train_eps), parse_eps(a.eval_eps)
    env = make_env(a.name, a.seed, tr[0], tr[-1] + 1, save_hist=False)
    eval_env = make_env(a.name + "_eval", a.seed, ev[0], ev[-1] + 1, save_hist=False)
    cfg = {"fix_action_mapping": not a.no_fix_mapping, "rescale_obs": not a.no_rescale_obs,
           "use_reliability": not a.no_reliability,
           "intents": {n: s["intents"] for n, s in C.SLICES.items()}, "seed": a.seed,
           "train_eps": a.train_eps, "eval_eps": a.eval_eps, "epochs": a.epochs}
    agent = build(env, eval_env, name=a.name, seed=a.seed, episode_evaluation_freq=a.eval_every,
                  number_evaluation_episodes=len(ev), checkpoint_episode_freq=a.eval_every,
                  eval_initial_env_episode=ev[0], fix_action_mapping=cfg["fix_action_mapping"],
                  rescale_obs=cfg["rescale_obs"], use_reliability=cfg["use_reliability"])
    agent.init_agent()
    with open(os.path.join(agent.dir, AGENT_CFG), "w") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=1)
    print(f"설정: 행동 매핑 보정 {cfg['fix_action_mapping']}, 관측 정규화 조정 {cfg['rescale_obs']}, "
          f"신뢰성 의도 {cfg['use_reliability']}", flush=True)
    steps = len(tr) * a.epochs * C.NUM_STEPS
    print(f"학습 시작: 에피소드 {tr[0]}~{tr[-1]} x {a.epochs}바퀴 = {steps:,} 스텝, "
          f"{a.eval_every} 에피소드마다 검증({ev[0]}~{ev[-1]})", flush=True)
    t = time.time()
    agent.train(steps)
    print(f"학습 끝 ({(time.time() - t) / 3600:.1f}시간). 모델: {agent.dir}", flush=True)


def test(a):
    eps = parse_eps(a.episodes)
    keep = {int(x) for x in a.keep_hist.split(",") if x}
    plan = C.episode_plan()
    rows = []
    if a.out and os.path.exists(a.out):
        with open(a.out, newline="") as f:
            rows = list(csv.DictReader(f))
        print(f"이어하기: 이미 저장된 결과 {len(rows)}줄")
    done = {(int(r["episode"]), int(r["seed"]), r["policy"]) for r in rows}

    def save():
        if a.out and rows:
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[-1]))
                w.writeheader()
                w.writerows(rows)

    for seed in range(a.seeds):
        todo = [ep for ep in eps if (ep, seed, a.policy_name) not in done]
        if not todo:
            continue
        agent_name = f"{a.policy_name}_s{seed}"
        env = make_env(agent_name, seed, min(todo), max(todo) + 1, save_hist=True)
        cfg = model_cfg(a.name)
        agent = build(env, name=a.name, seed=seed, fix_action_mapping=cfg["fix_action_mapping"],
                      rescale_obs=cfg["rescale_obs"], use_reliability=cfg.get("use_reliability", True))
        agent.load(a.model)
        if seed == 0 or len(todo) == len(eps):
            print(f"모델 {a.name}: 행동 매핑 보정 {cfg['fix_action_mapping']}, 관측 정규화 조정 {cfg['rescale_obs']}")
        for ep in todo:
            t = time.time()
            obs, _ = env.reset(seed=seed, options={"initial_episode": ep})
            for _ in range(C.NUM_STEPS):
                obs, *_ = env.step(agent.step(obs))
            path = f"{NAHUM}/hist/tactical/{agent_name}/ep_{ep}.npz"
            m = episode_metrics(path)
            if not (seed == 0 and ep in keep) and os.path.exists(path):
                os.remove(path)   # 기록은 재생 뷰어용(기본 110·130, 시드 0)만 남김 (디스크 보호)
            row = {"episode": ep, "load": plan[ep][1], "seed": seed, "policy": a.policy_name,
                   "hp_violation": m["hp_violation"], "normal_violation": m["normal_violation"],
                   "qos_satisfaction": m["qos_satisfaction"], "resource_utilization": m["resource_utilization"]}
            for name, v in m["slice"].items():
                for k in ("latency_ms", "throughput_mbps_per_ue", "pkt_loss_pct", "rbs", "violation_pct"):
                    row[f"{name}.{k}"] = v[k]
            rows.append(row)
            save()
            print(f"ep {ep} {plan[ep][1]:6s} s{seed} {a.policy_name:17s} 고우선위반 {m['hp_violation']:5.1f}%  "
                  f"일반위반 {m['normal_violation']:5.1f}%  QoS충족 {m['qos_satisfaction']:5.1f}%  "
                  f"({time.time() - t:.0f}s)", flush=True)
    if a.out:
        print("저장:", a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train-eps", default="0-99")
    t.add_argument("--eval-eps", default="100-109")
    t.add_argument("--epochs", type=int, default=5, help="학습 에피소드를 몇 바퀴 돌지")
    t.add_argument("--eval-every", type=int, default=25, help="몇 에피소드마다 검증할지")
    t.add_argument("--name", default="ppo")
    t.add_argument("--seed", type=int, default=10)
    t.add_argument("--no-fix-mapping", action="store_true", help="원저자 행동 매핑 그대로 (비교 실험용)")
    t.add_argument("--no-rescale-obs", action="store_true", help="원저자 관측 정규화 그대로 (비교 실험용)")
    t.add_argument("--no-reliability", action="store_true", help="에이전트가 신뢰성 의도를 보지 않음 (비교 실험용)")
    s = sub.add_parser("test")
    s.add_argument("--episodes", required=True)
    s.add_argument("--seeds", type=int, default=1)
    s.add_argument("--model", default="best", choices=["best", "final"])
    s.add_argument("--name", default="ppo", help="학습 때 쓴 이름 (모델 폴더)")
    s.add_argument("--policy-name", default="ppo", help="결과 CSV·기록에 쓸 정책 이름")
    s.add_argument("--out", default="")
    s.add_argument("--keep-hist", default="110,130", help="실행 기록을 남길 에피소드 (시드 0만, 재생 뷰어용)")
    a = ap.parse_args()
    train(a) if a.mode == "train" else test(a)


if __name__ == "__main__":
    main()
