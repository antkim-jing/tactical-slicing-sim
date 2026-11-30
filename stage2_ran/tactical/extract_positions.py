"""단말 위치(이동 경로) 추출: 시각화 뷰어용.

채널 생성(Octave + QuaDRiGa)은 단말 위치를 계산에만 쓰고 저장하지 않는다. 원저자 시뮬레이터의
이동성 기록도 비어 있다(모두 1). 그래서 채널 생성과 **같은 난수 시드·같은 순서**로 원저자
create_tracks 의 위치 계산 부분만 다시 돌려 위치를 뽑는다. 채널은 다시 만들지 않으며 몇 초면 끝난다.

  rng(seed + 에피소드) -> 초기 위치(randi, rand) -> 1 ms 마다 이동(move_ues, 방향 전환 rand)
  (create_tracks.m 과 같은 호출 순서. QuaDRiGa 의 qd_track 객체만 만들지 않음)

결과: results/tactical/positions/ep_N.npz
  positions (1000, 25, 2) float32, 기지국 기준 x, y [m]   radius_m, min_dist_m

사용법 (저장소 최상위, gen_scenarios 실행 후):
  python -m stage2_ran.tactical.extract_positions --start 110 --end 149
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np
import scipy.io as sio

from . import config as C
from .run_channel_gen import GEN

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "tactical", "positions")

OCTAVE = r"""
addpath(genpath(pwd));
cfg = mult_slice();
seed = {seed}; R = {radius}; dmin = {min_dist};
for ep = {start}:{end}
  rng(seed + ep);
  f = load(["../associations/data/{scenario}/ep_", num2str(ep), ".mat"]);
  n = cfg.n_ues; fs = cfg.sampling_frequency;
  speeds = f.ues_velocities ./ fs; scs = f.speed_change_steps;
  mag = randi([dmin, R], 1, n);
  ang = rand(1, n) * 2 * pi;
  init = [mag .* cos(ang); mag .* sin(ang); repmat(cfg.ue_height, 1, n)];
  v = speeds(1, :);
  T = round(fs * cfg.total_simu_time); turn = round(cfg.turn_time * fs);
  dirs = ang; pos = zeros(T, 3, n);
  for k = 2:T
    if mod(k, turn) == 0 && rand() < cfg.prob_turn
      dirs = rand(1, n) * 2 * pi;
    end
    if ismember(k, scs)
      ix = find(scs == k); v = speeds(ix(1) + 1, :);
    end
    [pos(k, :, :), dirs] = move_ues(pos, init, k, v, dirs, cfg.ue_height, n, R, dmin);
  end
  xy = zeros(T, n, 2);
  for u = 1:n
    xy(:, u, 1) = pos(:, 1, u) + init(1, u);
    xy(:, u, 2) = pos(:, 2, u) + init(2, u);
  end
  save("-mat7-binary", [outdir, "/ep_", num2str(ep), ".mat"], "xy");
end
"""


def extract(start, end, radius, min_dist, seed):
    os.makedirs(OUT, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        code = OCTAVE.format(seed=seed, radius=radius, min_dist=min_dist, start=start, end=end,
                             scenario=C.SCENARIO)
        subprocess.run(["octave", "--no-gui", "--quiet", "--eval", f"outdir='{tmp}';" + code],
                       cwd=GEN, check=True)
        for ep in range(start, end + 1):
            xy = sio.loadmat(os.path.join(tmp, f"ep_{ep}.mat"))["xy"].astype(np.float32)
            np.savez_compressed(os.path.join(OUT, f"ep_{ep}.npz"), positions=xy,
                                radius_m=radius, min_dist_m=min_dist)
            print(f"  ep {ep}: 위치 저장 ({xy.shape[0]} step x {xy.shape[1]} 단말)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--radius", type=int, default=C.CELL_RADIUS_M)
    ap.add_argument("--min-dist", type=int, default=C.MIN_DIST_M)
    ap.add_argument("--seed", type=int, default=10)
    a = ap.parse_args()
    extract(a.start, a.end, a.radius, a.min_dist, a.seed)


if __name__ == "__main__":
    main()
