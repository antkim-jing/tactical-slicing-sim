#!/usr/bin/env bash
# 원저자 채널 생성기(MATLAB용)를 무료 Octave에서 돌 수 있게 고치는 스크립트
# - simu.m 을 복사해 simu_octave.m 생성 (원본은 그대로 둠)
# - Octave에 없는/다른 동작 5곳 수정: strjoin, round(x,2), contains, save -v7.3,
#   채널 배열 방향(Octave는 세로로 반환해 첫 UE만 저장되는 문제 → numel 로 반복)
# - QuaDRiGa 를 stage2_ran/external/quadriga 에 내려받음
# 사용법: bash stage2_ran/channel/patch_for_octave.sh   (setup_nahum.sh 실행 후)
# 채널 생성: cd stage2_ran/external/nahum/mult_slice_channel_generation
#            octave --no-gui --eval "addpath(genpath('../../quadriga/quadriga_src')); config_name='mult_slice'; simu_octave"
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
G="$HERE/external/nahum/mult_slice_channel_generation"
[ -f "$G/simu.m" ] || { echo "먼저 setup_nahum.sh 를 실행하세요"; exit 1; }

sed -e 's/file = load(strjoin(\[config.root_path_velocities, "ep_", num2str(association_number),".mat"\], .*));/file = load([config.root_path_velocities, "ep_", num2str(association_number), ".mat"]);/' \
    -e 's/if contains(channels(ch_idx).name, "Tx0001")/if ~isempty(strfind(channels(ch_idx).name, "Tx0001"))/' \
    -e "s/'target_cell_power', '-v7.3');/'target_cell_power', '-hdf5');/" \
    -e 's/for ch_idx = 1:(config.num_cells\*size(channels,2))/for ch_idx = 1:numel(channels)/' \
    -e "s/'intercell_interference', '-v7.3');/'intercell_interference', '-hdf5');/" \
    -e 's/^config = mult_slice();.*/if ~exist("config_name", "var"); config_name = "mult_slice"; end\nconfig = feval(config_name);/' \
    "$G/simu.m" > "$G/simu_octave.m"
sed -i 's/round(ue_norm,2)/(round(ue_norm*100)\/100)/g' "$G/src/track/move_ues.m"

# 원저자 설정은 다른 폴더 이름을 가리키므로 같은 저장소 안의 시나리오 폴더로 연결
sed -i 's#"../intent_radio_sched_multi_bs/associations/data/"#"../associations/data/"#' "$G/configs/mult_slice.m"

# QuaDRiGa(무료, 비상업 연구용 라이선스) 내려받기
Q="$HERE/external/quadriga"
[ -d "$Q/quadriga_src" ] || git clone --depth 1 https://github.com/fraunhoferhhi/QuaDRiGa.git "$Q"

grep -q "strfind" "$G/simu_octave.m" && grep -q "hdf5" "$G/simu_octave.m" && echo "[완료] Octave용 채널 생성기 준비: $G/simu_octave.m"
