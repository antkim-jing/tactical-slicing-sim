"""채널 파일로 셀 용량과 부하율을 계산한다 (부하율 보정용).

셀 용량 = 활성 UE·RB·시간 평균 스펙트럼 효율 x 대역폭 (모든 UE에 자원을 고르게 줄 때의 평균 용량)
  상향(config.LINK="uplink"): 활성 단말 n 대가 RB 를 135/n 개씩 나눠 받고, 단말 전력 0.2 W 를
  그 RB 에 나눠 쓴다고 본다.  하향: 기지국 100 W 를 135 RB 에 균등 분배 (원저자).
부하율 = 슬라이스별 총 트래픽 합 / 셀 용량  (몬테카를로 목표: 정상 약 0.5, 고부하 약 1.3)

사용법: python -m stage2_ran.tactical.measure_capacity --episodes 130 131
"""
import argparse
import os

import h5py
import numpy as np

from . import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
NAHUM = os.path.join(HERE, "..", "external", "nahum")
TX_POWER, NOISE = 100.0, 10e-14  # 원저자 QuadrigaChannel 값

MC_CAPACITY = 5.8 * 27  # 몬테카를로 셀 용량 (Mbps)


def episode_stats(ep):
    path = f"{NAHUM}/mult_slice_channel_generation/results/{C.SCENARIO}/freq_channel/assoc_{C.source_episode(ep)}/ep_0/target_cell_power.mat"
    g = np.squeeze(h5py.File(path, "r")["target_cell_power"][()])[:, :C.NUM_RBS]  # (time, rb, ue)
    a = np.load(f"{NAHUM}/associations/data/{C.SCENARIO}/ep_{ep}.npz", allow_pickle=True)
    active = a["hist_basestation_ue_assoc"][0, 0] > 0
    if C.LINK == "uplink":
        rb_share = C.NUM_RBS / active.sum()
        sinr = (C.UE_TX_POWER_W / rb_share) * g[:, :, active] * C.BS_RX_GAIN / C.NOISE_W
    else:
        sinr = (TX_POWER / C.NUM_RBS) * g[:, :, active] / NOISE
    se_ts = C.truncated_shannon(sinr)
    ul = C.UL_TIME_FRACTION if C.LINK == "uplink" else 1.0   # TDD 상향 시간 비율
    se_sh = np.log2(1 + sinr)
    outage = (10 * np.log10(sinr) < C.TS_SINR_MIN_DB).mean()
    req = a["hist_slice_req"][0]
    offered = sum(v["ues"]["traffic"] * len(np.nonzero(a["hist_slice_ue_assoc"][0][int(k[6])])[0])
                  for k, v in req.items() if v)
    db = 10 * np.log10(sinr)
    return {
        "sinr_db_p10_50_90": np.percentile(db, [10, 50, 90]).round(1).tolist(),
        "cap_shannon": se_sh.mean() * C.BANDWIDTH_HZ / 1e6 * ul,
        "cap_truncated": se_ts.mean() * C.BANDWIDTH_HZ / 1e6 * ul,
        "offered": offered,
        "outage": outage,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, nargs="+", required=True)
    a = ap.parse_args()
    for ep in a.episodes:
        s = episode_stats(ep)
        print(f"[{C.LINK}] ep {ep}: SINR(dB) p10/50/90 {s['sinr_db_p10_50_90']}  "
              f"용량 섀넌 {s['cap_shannon']:.0f} / 절단섀넌 {s['cap_truncated']:.0f} Mbps  "
              f"SINR<-10dB {s['outage']*100:.1f}%  총 트래픽 {s['offered']:.1f} Mbps  부하율 {s['offered'] / s['cap_truncated']:.2f}  "
              f"(몬테카를로 용량 {MC_CAPACITY:.1f} 대비 x{s['cap_truncated'] / MC_CAPACITY:.2f})")


if __name__ == "__main__":
    main()
