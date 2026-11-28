"""1단계: 논문 4.2절 몬테카를로 예비실험 (재현용 정리본)

논문 표기와 대응:
- 4개 서비스(C2, UxV, ISR, AIoT), 총 27 RBG, RBG당 5.8 Mbps
- 트래픽·처리용량에 평균 1 로그정규 난수 (로그 표준편차 0.38 / 0.20), 서비스별로 적용
- 요구 RBG = ceil(UE 수 x UE당 트래픽 x 난수 / (5.8 x 용량 난수))
- 비슬라이싱: 요구량 비례 배분, 정적: [2,4,17,4], 동적: 가중치 [2,2,1,1] 비례 배분(요구량 상한)
- 지표: 고우선순위 자원요구 미충족률 = C2·UxV 각각에서 할당 < 요구인 경우의 비율(두 서비스 평균)

사용법: python mc_preliminary.py --runs 1000 --seeds 30 --out results/
"""
import argparse
import json
import os

import numpy as np

SERVICES = ["C2", "UxV Control", "ISR Video", "AIoT Sensor"]
UES = {"Normal": np.array([8, 8, 4, 40]), "High": np.array([16, 16, 12, 120])}
TRAFFIC = np.array([0.7, 0.9, 12.0, 0.15])  # Mbps per UE
CAP_PER_RBG = 5.8                            # Mbps
TOTAL_RBG = 27
WEIGHTS = np.array([2, 2, 1, 1])
HIGH_PRIO = np.array([True, True, False, False])
SIGMA_TRAFFIC, SIGMA_CAP = 0.38, 0.20


def lognormal_mean1(rng, sigma, size):
    return rng.lognormal(-sigma ** 2 / 2, sigma, size)


def largest_remainder(x, total):
    base = np.floor(x).astype(int)
    rest = total - base.sum()
    if rest > 0:
        base[np.argsort(-(x - base))[:rest]] += 1
    return base


def required_rbg(rng, ues):
    load = ues * TRAFFIC * lognormal_mean1(rng, SIGMA_TRAFFIC, 4)
    cap = CAP_PER_RBG * lognormal_mean1(rng, SIGMA_CAP, 4)
    return np.ceil(load / cap).astype(int)


def no_slicing(req):
    if req.sum() <= TOTAL_RBG:
        return req.copy()
    return largest_remainder(req * TOTAL_RBG / req.sum(), TOTAL_RBG)


def make_static(split):
    split = np.array(split)
    assert split.sum() == TOTAL_RBG
    return lambda req: split


def priority_dynamic(req):
    alloc = np.zeros(4, int)
    active = req > 0
    while alloc.sum() < TOTAL_RBG and active.any():
        left = TOTAL_RBG - alloc.sum()
        share = WEIGHTS * req * active
        add = np.minimum(largest_remainder(share / share.sum() * left, left), req - alloc)
        if add.sum() == 0:
            break
        alloc += add
        active = alloc < req
    return alloc


def run(policies, load, runs, seed):
    rng = np.random.default_rng(seed)
    reqs = [required_rbg(rng, UES[load]) for _ in range(runs)]  # 모든 정책에 같은 시나리오
    out = {}
    for name, f in policies.items():
        miss = np.array([f(r) < r for r in reqs])           # runs x 4
        out[name] = {
            "hp_unmet_rate": float(miss[:, HIGH_PRIO].mean() * 100),
            "normal_unmet_rate": float(miss[:, ~HIGH_PRIO].mean() * 100),
            "per_service_unmet": dict(zip(SERVICES, (miss.mean(0) * 100).round(2).tolist())),
        }
    out["_mean_required_rbg"] = float(np.mean([r.sum() for r in reqs]))
    return out


def plot(summary, path):
    """논문 그림 3과 같은 형태의 막대그래프(시드 평균 ± 표준편차)."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib이 없어 그래프는 건너뜀")
        return
    loads = list(summary)
    pols = list(summary[loads[0]])
    x = np.arange(len(loads))
    w = 0.8 / len(pols)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, p in enumerate(pols):
        m = [summary[l][p]["mean"] for l in loads]
        e = [summary[l][p]["std"] for l in loads]
        bars = ax.bar(x + (i - (len(pols) - 1) / 2) * w, m, w, yerr=e, capsize=3, label=p)
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(x, [f"{l} load" for l in loads])
    ax.set_ylabel("High-priority unmet rate (%)")
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print("그래프 저장:", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    policies = {
        "Non-slicing": no_slicing,
        "Static [2,4,17,4]": make_static([2, 4, 17, 4]),
        "Static [3,4,16,4]": make_static([3, 4, 16, 4]),
        "Static [4,5,16,2]": make_static([4, 5, 16, 2]),  # 고우선순위 95% 예약형
        "Priority dynamic": priority_dynamic,
    }
    summary = {}
    for load in UES:
        vals = {p: [] for p in policies}
        nvals = {p: [] for p in policies}
        for s in range(a.seeds):
            r = run(policies, load, a.runs, seed=s)
            for p in policies:
                vals[p].append(r[p]["hp_unmet_rate"])
                nvals[p].append(r[p]["normal_unmet_rate"])
        summary[load] = {p: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)),
                             "min": float(np.min(v)), "max": float(np.max(v)),
                             "normal_unmet_mean": float(np.mean(nvals[p]))} for p, v in vals.items()}
    with open(os.path.join(a.out, "mc_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    plot(summary, os.path.join(a.out, "mc_hp_unmet.png"))
    print(f"고우선순위 자원요구 미충족률 (%), {a.runs}회 x 시드 {a.seeds}개")
    for load, d in summary.items():
        print(f"[{load}]")
        for p, v in d.items():
            print(f"  {p:18s} 평균 {v['mean']:5.1f}  표준편차 {v['std']:4.1f}  범위 {v['min']:.1f}~{v['max']:.1f}"
                  f"   | 일반 서비스 미충족 {v['normal_unmet_mean']:5.1f}")


if __name__ == "__main__":
    main()
