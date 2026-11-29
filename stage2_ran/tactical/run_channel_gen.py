"""Octave + QuaDRiGa 로 전술 시나리오 채널을 생성하고 원저자 형식으로 변환한다.

팀원이 에피소드 번호를 나눠서 돌릴 수 있게 했다. 같은 번호는 누가 돌려도 같은 채널이 나온다
(에피소드 번호마다 난수 시드를 고정).

사용법 (저장소 최상위에서, gen_scenarios 실행 후):
  python -m stage2_ran.tactical.run_channel_gen --start 0 --end 9
  python -m stage2_ran.tactical.run_channel_gen --start 0 --end 9 --radius 1000
"""
import argparse
import os
import subprocess
import sys
import time

from . import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "..", "external", "nahum", "mult_slice_channel_generation")
QUADRIGA = os.path.join(HERE, "..", "external", "quadriga", "quadriga_src")

TEMPLATE = """function [config] = {fname}()
config = mult_slice();
config.scenario_name = '{scenario}';
config.root_path_velocities = "../associations/data/{scenario}/";
config.assoc_initial_episode = {start};
config.assoc_final_episode = {end};
config.eps_per_assoc = 1;
config.assoc_single_episode = {start}:{end};
config.seed = {seed};
config.plot_track = false;
config.plot_beam_footprint = false;
config.show_progress_bars = false;
config.max_bs_radius = {radius};
config.min_dist_ue_bs = {min_dist};
end
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--radius", type=int, default=500, help="셀 반경 m (원저자 250, 우리 500)")
    ap.add_argument("--min-dist", type=int, default=35, help="기지국-UE 최소 거리 m (원저자 35)")
    ap.add_argument("--seed", type=int, default=10)
    a = ap.parse_args()
    if not os.path.isfile(os.path.join(GEN, "simu_octave.m")):
        sys.exit("먼저 'bash stage2_ran/channel/patch_for_octave.sh' 를 실행하세요.")

    # 여러 개를 동시에 돌려도 겹치지 않게 실행 범위마다 설정 파일을 따로 만든다
    fname = f"tactical_run_{a.start}_{a.end}"
    with open(os.path.join(GEN, "configs", f"{fname}.m"), "w") as f:
        f.write(TEMPLATE.format(fname=fname, scenario=C.SCENARIO, start=a.start, end=a.end, seed=a.seed,
                                radius=a.radius, min_dist=a.min_dist))
    # 에피소드마다 같은 난수에서 시작하도록 시드 고정 (분담 실행 재현성)
    sim = open(os.path.join(GEN, "simu_octave.m")).read()
    marker = "for association_number=config.assoc_initial_episode:config.assoc_final_episode\n"
    if "rng(config.seed + association_number)" not in sim:
        sim = sim.replace(marker, marker + "    rng(config.seed + association_number);\n")
        open(os.path.join(GEN, "simu_octave.m"), "w").write(sim)

    cmd = ["octave", "--no-gui", "--quiet", "--eval",
           f"addpath(genpath('{QUADRIGA}')); config_name='{fname}'; simu_octave"]
    t = time.time()
    print(f"채널 생성: 에피소드 {a.start}~{a.end}, 셀 반경 {a.radius} m ...", flush=True)
    log = open(os.path.join(GEN, f"octave_{a.start}_{a.end}.log"), "w")
    r = subprocess.run(cmd, cwd=GEN, stdout=log, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        sys.exit(f"Octave 오류 (로그: {log.name})")
    for ep in range(a.start, a.end + 1):
        subprocess.run([sys.executable, os.path.join(HERE, "..", "channel", "convert_octave_h5.py"),
                        os.path.join(GEN, "results", C.SCENARIO, "freq_channel", f"assoc_{ep}")], check=True)
    n = a.end - a.start + 1
    print(f"완료: {n}개, {time.time() - t:.0f}초 (개당 {(time.time() - t) / n:.0f}초)")


if __name__ == "__main__":
    main()
