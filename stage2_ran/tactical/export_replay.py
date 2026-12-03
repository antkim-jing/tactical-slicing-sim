"""재생 뷰어용 데이터 내보내기: 기록(hist) + 단말 위치 -> 브라우저에서 바로 열리는 HTML 한 파일.

시뮬레이터는 1 ms 마다 단말별 상태를 기록한다. 이 스크립트는 그 기록을 뷰어가 읽기 좋은 형태로
줄여서 viewer/replay_template.html 안에 넣고, viewer/out/replay.html 을 만든다.
(데이터를 파일 안에 넣어 두므로 서버 없이 더블클릭으로 열린다)

필요한 것
  1) 정책 실행 기록: python -m stage2_ran.tactical.run_baselines --episodes 110,130
  2) 단말 위치:      python -m stage2_ran.tactical.extract_positions --start 110 --end 130

사용법 (저장소 최상위)
  python -m stage2_ran.tactical.export_replay --episodes 110 130
  python -m stage2_ran.tactical.export_replay --episodes 130 --policies non_slicing static_B ppo_v2
  -> viewer/out/replay.html 을 브라우저(크롬·엣지)로 열기

단말별로 담는 값 (모두 1 ms 단위)
  rb    배정받은 RB 수            thr   실제 전송량 [Mbps, 소수 1자리]
  lat   버퍼 대기 지연 [ms]        drop  폐기된 패킷 수
  bad   요구조건 위반 여부 (metrics.violation_matrix 와 같은 판정)
  se    배정 RB 의 평균 스펙트럼 효율 [bit/s/Hz, 소수 1자리]
"""
import argparse
import json
import os

import numpy as np

from . import config as C
from .env import NAHUM
from .metrics import violation_matrix

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
HIST = os.path.join(NAHUM, "hist", C.SCENARIO)
POS = os.path.join(ROOT, "results", "tactical", "positions")
VIEWER = os.path.join(ROOT, "viewer")

POLICY_LABELS = {
    "non_slicing": "비슬라이싱",
    "static_A": "정적 A [2,4,17,4]",
    "static_B": "정적 B [3,4,16,4]",
    "static_E": "정적 E [4,5,16,2]",
    "equal_split": "균등 분할",
    "priority_dynamic": "우선순위 동적 (규칙)",
    "demand_prop": "요구량 비례 (규칙)",
    "ppo": "AI 동적 (PPO v1, 원저자 그대로)",
    "ppo_v2": "AI 동적 (PPO v2, 보정)",
    "ppo_v2_norel": "PPO v2 − 신뢰성 의도",
    "ppo_v2_nofix": "PPO v2 − 매핑 보정",
}
SLICE_LABELS = {"C2": "C2 지휘통제", "UxV_Control": "UxV 무인체계 제어",
                "ISR_Video": "ISR 정찰영상", "AIoT_Sensor": "AIoT 센서"}


def _req_text(name):
    kind, val, unit, op = C.SLICES[name]["intents"][0]
    return f"{'지연' if kind == 'latency' else '처리량'} {'≤' if op == 'at_most' else '≥'} {val:g} {unit}"


def export_episode(ep, policies):
    pos = np.load(os.path.join(POS, f"ep_{ep}.npz"))["positions"]          # (T, 25, 2)
    first = None
    out = {"episode": ep, "load": C.episode_plan()[ep][1],
           "policies": {}}
    for p in policies:
        path = os.path.join(HIST, f"{p}_s0", f"ep_{ep}.npz")
        if not os.path.exists(path):
            print(f"  [건너뜀] {p}: 기록 없음 ({path})")
            continue
        h = np.load(path, allow_pickle=True)
        if first is None:
            first = h
        T = h["buffer_latencies"].shape[0]
        su = h["slice_ue_assoc"][0]
        active = np.nonzero(su[:4].sum(axis=0))[0]
        sched = h["sched_decision"][:, 0][:, active]                         # (T, n, RB)
        rb = sched.sum(axis=2)
        se_all = h["spectral_efficiencies"][:, 0][:, active]
        se = np.where(rb > 0, (se_all * sched).sum(axis=2) / np.maximum(rb, 1), 0.0)
        bad = np.zeros((T, len(active)), np.uint8)
        col = {u: i for i, u in enumerate(active)}
        for name, (ues, b) in violation_matrix(h).items():
            for j, u in enumerate(ues):
                bad[:, col[u]] = b[:, j]
        msg = np.array([C.SLICES[C.SLICE_NAMES[int(np.argmax(su[:4, u]))]]["message_size"] for u in active])
        thr = h["pkt_effective_thr"][:, active] * msg / 1e6
        out["policies"][p] = {
            "label": POLICY_LABELS.get(p, p),
            "rb": rb.astype(int).tolist(),
            "thr": np.round(thr, 1).tolist(),
            "lat": np.round(h["buffer_latencies"][:, active]).astype(int).tolist(),
            "drop": np.round(h["dropped_pkts"][:, active]).astype(int).tolist(),
            "bad": bad.tolist(),
            "se": np.round(se, 1).tolist(),
        }
    if first is None:
        return None
    su = first["slice_ue_assoc"][0]
    active = np.nonzero(su[:4].sum(axis=0))[0]
    req = first["slice_req"][0]
    out["ues"] = []
    count = {}
    for u in active:
        s = int(np.argmax(su[:4, u]))
        name = C.SLICE_NAMES[s]
        count[name] = count.get(name, 0) + 1
        out["ues"].append({"id": f"{name.split('_')[0]}-{count[name]:02d}", "slice": s,
                           "speed_kmh": C.SLICES[name]["mobility"],
                           "offered_mbps": round(float(req[f"slice_{s}"]["ues"]["traffic"]), 2)})
    out["pos"] = np.round(pos[:, active], 1).tolist()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, nargs="+", default=[110, 130])
    ap.add_argument("--policies", nargs="+",
                    default=["non_slicing", "static_A", "static_B", "static_E", "equal_split",
                             "priority_dynamic", "demand_prop", "ppo", "ppo_v2"])
    ap.add_argument("--out", default=os.path.join(VIEWER, "out", "replay.html"))
    a = ap.parse_args()

    data = {
        "meta": {
            "num_rbs": C.NUM_RBS, "rbs_per_rbg": C.RBS_PER_RBG, "bandwidth_mhz": C.BANDWIDTH_HZ / 1e6,
            "radius_m": C.CELL_RADIUS_M, "link": C.LINK, "carrier_ghz": C.CARRIER_FREQ_HZ / 1e9,
            "slices": [{"name": n, "label": SLICE_LABELS[n], "req": _req_text(n),
                        "high_priority": bool(C.HIGH_PRIORITY[i]),
                        "max_wait_ms": C.SLICES[n]["buffer_latency"]}
                       for i, n in enumerate(C.SLICE_NAMES)],
        },
        "episodes": [],
    }
    for ep in a.episodes:
        e = export_episode(ep, a.policies)
        if e:
            data["episodes"].append(e)
            print(f"  ep {ep}: 정책 {len(e['policies'])}개, 단말 {len(e['ues'])}대")
    if not data["episodes"]:
        raise SystemExit("내보낼 기록이 없어요. run_baselines 와 extract_positions 를 먼저 실행하세요.")

    tpl = open(os.path.join(VIEWER, "replay_template.html"), encoding="utf-8").read()
    html = tpl.replace("/*__REPLAY_DATA__*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"완료: {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB) -> 브라우저로 열기")


if __name__ == "__main__":
    main()
