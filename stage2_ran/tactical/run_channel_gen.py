"""Octave + QuaDRiGa 로 전술 시나리오 채널을 생성하고 원저자 형식으로 변환한다.

- 에피소드 하나씩 생성하고, 이미 만들어진 에피소드는 건너뛴다 (중간에 끊겨도 같은 명령으로 이어서 실행)
- 에피소드 번호마다 난수 시드가 고정이라 누가 어디서 돌려도 같은 채널이 나온다 (팀원 분담 가능)

사용법 (저장소 최상위에서, gen_scenarios 실행 후):
  python -m stage2_ran.tactical.run_channel_gen --start 110 --end 149
"""
import argparse
import os
import subprocess
import sys
import time

import h5py

from . import config as C

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "..", "external", "nahum", "mult_slice_channel_generation")
QUADRIGA = os.path.abspath(os.path.join(HERE, "..", "external", "quadriga", "quadriga_src"))

TEMPLATE = """function [config] = {fname}()
config = mult_slice();
config.scenario_name = '{scenario}';
config.root_path_velocities = "../associations/data/{scenario}/";
config.assoc_initial_episode = {ep};
config.assoc_final_episode = {ep};
config.eps_per_assoc = 1;
config.assoc_single_episode = {ep};
config.seed = {seed};
config.plot_track = false;
config.plot_beam_footprint = false;
config.show_progress_bars = false;
config.max_bs_radius = {radius};
config.center_frequency = {fc};
config.bs_height = {bs_h};
config.scenario = '{chan}';
config.min_dist_ue_bs = {min_dist};
end
"""


def channel_file(ep):
    return os.path.join(GEN, "results", C.SCENARIO, "freq_channel", f"assoc_{ep}", "ep_0", "target_cell_power.mat")


def params_file(ep):
    return os.path.join(os.path.dirname(channel_file(ep)), "channel_params.txt")


def params_text(radius):
    return (f"radius_m={radius} carrier_hz={C.CARRIER_FREQ_HZ:.0f} "
            f"bs_height_m={C.BS_HEIGHT_M} scenario={C.CHANNEL_SCENARIO}")


def is_done(ep, radius):
    """변환까지 끝났고 같은 셀 반경·주파수로 만든 파일만 완료로 본다.

    중간에 끊긴 파일, 기록이 없거나 다른 조건으로 만든 파일(예: 예전 500 m, 2.6 GHz)은 다시 만든다.
    """
    try:
        if open(params_file(ep)).read().strip() != params_text(radius):
            return False
        with h5py.File(channel_file(ep), "r") as f:
            return isinstance(f["target_cell_power"], h5py.Dataset)
    except Exception:
        return False


def prepare_simu():
    sim_path = os.path.join(GEN, "simu_octave.m")
    if not os.path.isfile(sim_path):
        sys.exit("먼저 'bash stage2_ran/channel/patch_for_octave.sh' 를 실행하세요.")
    sim = open(sim_path).read()
    marker = "for association_number=config.assoc_initial_episode:config.assoc_final_episode\n"
    changed = False
    if "rng(config.seed + association_number)" not in sim:
        sim = sim.replace(marker, marker + "    rng(config.seed + association_number);\n")
        changed = True
    # 기지국 높이: QuaDRiGa 기본 배치는 25 m. 설정값(config.bs_height)이 있으면 그 높이로 바꾼다.
    gen_line = "layout = qd_layout.generate('hexagonal', config.num_cells, config.inter_site_distance, tx_antenna, config.num_sectors);\n"
    height_line = "        if isfield(config, 'bs_height'); layout.tx_position(3,:) = config.bs_height; end\n"
    if height_line not in sim:
        if gen_line not in sim:
            sys.exit("simu_octave.m 에서 layout 생성 줄을 찾지 못했어요. patch_for_octave.sh 를 다시 실행하세요.")
        sim = sim.replace(gen_line, gen_line + height_line)
        changed = True
    if changed:
        open(sim_path, "w").write(sim)


def generate(ep, radius, min_dist, seed):
    fname = f"tactical_run_{ep}"
    with open(os.path.join(GEN, "configs", f"{fname}.m"), "w") as f:
        f.write(TEMPLATE.format(fname=fname, scenario=C.SCENARIO, ep=ep, seed=seed,
                                radius=radius, min_dist=min_dist, fc=f"{C.CARRIER_FREQ_HZ:.6g}",
                                bs_h=C.BS_HEIGHT_M, chan=C.CHANNEL_SCENARIO))
    os.makedirs(os.path.join(GEN, "logs"), exist_ok=True)
    with open(os.path.join(GEN, "logs", f"octave_ep{ep}.log"), "w") as log:
        r = subprocess.run(["octave", "--no-gui", "--quiet", "--eval",
                            f"addpath(genpath('{QUADRIGA}')); config_name='{fname}'; simu_octave"],
                           cwd=GEN, stdout=log, stderr=subprocess.STDOUT)
    os.remove(os.path.join(GEN, "configs", f"{fname}.m"))
    if r.returncode != 0:
        raise RuntimeError(f"Octave 오류 (로그: {log.name})")
    subprocess.run([sys.executable, os.path.join(HERE, "..", "channel", "convert_octave_h5.py"),
                    os.path.dirname(channel_file(ep))], check=True, stdout=subprocess.DEVNULL)
    with open(params_file(ep), "w") as f:
        f.write(params_text(radius))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True)
    ap.add_argument("--radius", type=int, default=C.CELL_RADIUS_M, help="셀 반경 m (기본: config.CELL_RADIUS_M)")
    ap.add_argument("--min-dist", type=int, default=C.MIN_DIST_M, help="기지국-UE 최소 거리 m (원저자 35)")
    ap.add_argument("--seed", type=int, default=10)
    a = ap.parse_args()
    prepare_simu()
    todo = [ep for ep in range(a.start, a.end + 1) if not is_done(ep, a.radius)]
    print(f"에피소드 {a.start}~{a.end}: 완료 {a.end - a.start + 1 - len(todo)}개, 남은 {len(todo)}개 "
          f"(셀 반경 {a.radius} m, {C.CARRIER_FREQ_HZ / 1e9:.2f} GHz, 기지국 {C.BS_HEIGHT_M} m, {C.CHANNEL_SCENARIO.split('_')[-1]})", flush=True)
    t0 = time.time()
    for i, ep in enumerate(todo, 1):
        t = time.time()
        generate(ep, a.radius, a.min_dist, a.seed)
        left = (time.time() - t0) / i * (len(todo) - i)
        print(f"  ep {ep} 완료 ({time.time() - t:.0f}초)  [{i}/{len(todo)}, 남은 예상 {left / 60:.0f}분]", flush=True)
    print("끝")


if __name__ == "__main__":
    main()
