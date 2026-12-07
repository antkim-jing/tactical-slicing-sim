"""전술 시나리오(에피소드) 생성기.

에피소드마다 부하(정상/고부하)에 맞게 슬라이스 4개와 UE를 배정하고 두 가지 파일을 만든다.
  associations/data/tactical/ep_N.npz : 시뮬레이터가 읽는 슬라이스·UE 배정
  associations/data/tactical/ep_N.mat : 채널 생성기(Octave)가 읽는 UE 이동속도

사용법 (저장소 최상위에서):
  python -m stage2_ran.tactical.gen_scenarios --start 0 --end 149
"""
import argparse
import os
import sys

import numpy as np
from scipy.io import savemat

HERE = os.path.dirname(os.path.abspath(__file__))
NAHUM = os.path.join(HERE, "..", "external", "nahum")
sys.path.insert(0, NAHUM)

from sixg_radio_mgmt import UEs  # noqa: E402

from . import config as C  # noqa: E402
from .association import TacticalAssociation  # noqa: E402


def generate(ep: int, load: str, out_dir: str, seed: int):
    # 노드 고정 에피소드는 대응하는 정상 에피소드와 같은 난수 -> 같은 단말 번호·슬라이스 배정 (채널을 그대로 씀)
    rng = np.random.default_rng(seed + C.source_episode(ep))
    ues = UEs(C.MAX_UES, np.repeat(100, C.MAX_UES), np.repeat(1024, C.MAX_UES), np.repeat(100, C.MAX_UES))
    assoc = TacticalAssociation(ues, C.MAX_UES, 1, C.MAX_SLICES, rng, generator_mode=True, load=load)
    bs_ue = np.zeros((1, C.MAX_UES))
    bs_slice = np.zeros((1, C.MAX_SLICES))
    slice_ue = np.zeros((C.MAX_SLICES, C.MAX_UES))
    bs_ue, bs_slice, slice_ue, slice_req = assoc.step(bs_ue, bs_slice, slice_ue, {}, 0, ep)

    T = C.NUM_STEPS
    np.savez_compressed(
        os.path.join(out_dir, f"ep_{ep}.npz"),
        hist_basestation_ue_assoc=np.repeat(bs_ue[None], T, axis=0),
        hist_basestation_slice_assoc=np.repeat(bs_slice[None], T, axis=0),
        hist_slice_ue_assoc=np.repeat(slice_ue[None], T, axis=0),
        hist_slice_req=np.array([slice_req.copy() for _ in range(T)], dtype=object),
        hist_slices_lifetime=np.zeros((T, C.MAX_SLICES)),
        hist_slices_to_use=np.array([assoc.slices_to_use.copy() for _ in range(T)], dtype=object),
    )
    # 채널 생성기용 이동속도 (m/s). 슬라이스 배정이 에피소드 동안 고정이라 속도도 한 번만 정해짐
    vel = np.zeros((1, C.MAX_UES))
    for i, name in enumerate(C.SLICE_NAMES):
        vel[0, slice_ue[i] == 1] = C.SLICES[name]["mobility"] / 3.6
    savemat(os.path.join(out_dir, f"ep_{ep}.mat"),
            {"ues_velocities": vel, "speed_change_steps": np.array([]), "basestation_ue_assoc": bs_ue})
    return int(slice_ue.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=C.NUM_EPISODES - 1)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    out_dir = os.path.join(NAHUM, "associations", "data", C.SCENARIO)
    os.makedirs(out_dir, exist_ok=True)
    plan = C.episode_plan(a.seed)
    counts = {}
    for ep in range(a.start, a.end + 1):
        role, load = plan[ep]
        n = generate(ep, load, out_dir, a.seed)
        counts[(role, load)] = counts.get((role, load), 0) + 1
        print(f"ep {ep:3d}  {role:5s}  {load:6s}  UE {n}")
    print("요약:", {f"{r}/{l}": c for (r, l), c in sorted(counts.items())})


if __name__ == "__main__":
    main()
