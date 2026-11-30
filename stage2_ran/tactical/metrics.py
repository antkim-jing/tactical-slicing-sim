"""기록 파일(hist)에서 논문 지표를 계산한다 (설계 문서 3.8절).

판정 단위는 (step, UE). 원저자 intent_drift_calc 와 같이 UE마다 표 1 요구조건을 판정한다.
- 지연: 그 step 의 버퍼 지연(ms) > 요구값 이거나, 대기시간 초과로 버려진 패킷이 있으면 위반
  (버려진 패킷은 요구 지연보다 오래 기다린 패킷이라 위반으로 셈. 이걸 빼면 손실이 클수록
   남은 패킷 지연이 오히려 짧아 보이는 착시가 생김)
- 처리량: 실제 전송량(pkt_effective_thr x 메시지 크기)의 100 ms 이동평균 < 요구값 이면 위반.
  단, 이번 step 이나 직전 step 에 버퍼가 비어 있던 UE는 만족으로 봄 (원저자 intent_drift_calc 와
  같은 규칙: 버퍼가 비었다는 것은 들어온 트래픽을 모두 보냈다는 뜻이라 요구 처리량을 '요청'하지 않은 상태)
  ※ 처음에는 '최근 100 ms 안에 데이터가 있었으면 판정'으로 했는데, 이러면 제공 트래픽이 요구값과
    같을 때(배율 1.0) 무작위 도착 변동만으로도 이동평균이 요구값 아래로 내려가 위반이 절반쯤 잡혀
    원저자 규칙으로 맞춤

슬라이스 위반률 = 그 슬라이스 UE-step 중 위반 비율
고우선순위 위반률 = C2·UxV 위반률의 평균 (몬테카를로와 같은 서비스 단위 평균)
QoS 충족률 = 4개 슬라이스 충족률(100 - 위반률)의 평균
"""
import numpy as np

from . import config as C

WINDOW = 100  # ms


def _moving_avg(x, w):
    c = np.cumsum(np.insert(x, 0, 0.0, axis=0), axis=0)
    t = np.arange(1, x.shape[0] + 1)
    lo = np.maximum(0, t - w)
    return (c[t] - c[lo]) / (t - lo)[:, None]


def violation_matrix(h) -> dict:
    """(step, UE) 위반 여부를 슬라이스별로 돌려준다: {슬라이스 이름: (UE 번호 배열, bool[T, n])}.

    episode_metrics 와 시각화 뷰어(export_replay)가 같은 판정을 쓰도록 한 곳에 둔다.
    """
    su = h["slice_ue_assoc"][0]
    req = h["slice_req"][0]
    lat = h["buffer_latencies"]                     # (T, UE) step = ms
    occ = h["buffer_occupancies"]
    drop, sent = h["dropped_pkts"], h["pkt_effective_thr"]
    out = {}
    for s, name in enumerate(C.SLICE_NAMES):
        ues = su[s].nonzero()[0]
        r = req[f"slice_{s}"]
        thr = sent[:, ues] * r["ues"]["message_size"] / 1e6               # Mbps
        bad = np.zeros((lat.shape[0], len(ues)), bool)
        for p in r["parameters"].values():
            if p["name"] == "latency":
                bad |= (lat[:, ues] > p["value"]) | (drop[:, ues] > 0)
            elif p["name"] == "throughput":
                busy = occ[:, ues] > 0
                had_data = busy & np.vstack([busy[:1], busy[:-1]])   # 이번·직전 step 모두 버퍼에 데이터
                bad |= had_data & (_moving_avg(thr, WINDOW) < p["value"])
        out[name] = (ues, bad)
    return out


def episode_metrics(hist_path: str) -> dict:
    h = np.load(hist_path, allow_pickle=True)
    req = h["slice_req"][0]
    lat = h["buffer_latencies"]
    occ = h["buffer_occupancies"]
    inc, drop, sent = h["pkt_incoming"], h["dropped_pkts"], h["pkt_effective_thr"]
    rb = h["sched_decision"][:, 0]                  # (T, UE, RB)
    out = {"slice": {}}
    viol = []
    used = (rb.sum(axis=2) * (occ > 0)).sum(axis=1)
    out["resource_utilization"] = float(used.mean() / C.NUM_RBS * 100)
    vm = violation_matrix(h)
    for s, name in enumerate(C.SLICE_NAMES):
        ues, bad = vm[name]
        r = req[f"slice_{s}"]
        thr = sent[:, ues] * r["ues"]["message_size"] / 1e6
        v = float(bad.mean() * 100)
        viol.append(v)
        out["slice"][name] = {
            "ues": int(len(ues)),
            "latency_ms": float(lat[:, ues].mean()),
            "throughput_mbps_per_ue": float(thr.mean()),
            "offered_mbps_per_ue": float(r["ues"]["traffic"]),
            "pkt_loss_pct": float(drop[:, ues].sum() / max(inc[:, ues].sum(), 1) * 100),
            "rbs": float(rb[:, ues].sum(axis=(1, 2)).mean()),
            "violation_pct": v,
        }
    viol = np.array(viol)
    out["hp_violation"] = float(viol[C.HIGH_PRIORITY].mean())
    out["normal_violation"] = float(viol[~C.HIGH_PRIORITY].mean())
    out["qos_satisfaction"] = float(100 - viol.mean())
    return out
