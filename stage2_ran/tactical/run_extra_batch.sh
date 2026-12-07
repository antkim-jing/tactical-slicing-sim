#!/usr/bin/env bash
# 발표 이후 추가 실험 (2026-12-07). 명령 한 줄로 끝까지 돌고, 끝나면 결과를 GitHub 에 자동으로 올린다.
# 중간에 멈추면 같은 명령으로 이어서 돈다 (끝난 단계·끝난 줄은 건너뜀). 재학습은 하지 않는다 (PPO v2 학습 시드 10 모델).
#   0) 점검        노드 고정 시나리오 생성, 단말 배치·채널 재사용 확인, 짧은 실행 1회      (약 10분)
#   1) 재생 기록    중간1(190)·중간2(200) × 슬라이싱 미적용·정적·AI -> 발표용 시뮬레이터 데이터 (약 20~30분)
#   2) 노드 고정    단말 13대 고정, 총 요구량만 중간1·중간2·고부하 수준 -> 세 방식 비교    (에피소드 10개씩 약 2~3시간)
#   3) 올리기      결과 csv·재생 데이터를 커밋하고 push
# 사용법 (저장소 최상위):
#   nohup bash stage2_ran/tactical/run_extra_batch.sh > /dev/null 2>&1 &        # 단계별 에피소드 10개 (기본)
#   nohup bash stage2_ran/tactical/run_extra_batch.sh 20 > /dev/null 2>&1 &     # 20개 (정상·고부하와 같은 수)
# 진행 확인: cat logs/extra_batch.log
set -u
cd "$(dirname "$0")/../.."
N=${1:-10}
SEEDS=3
mkdir -p logs results/replay
LOG=logs/extra_batch.log
log() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }
fail() { log "실패: $* — 로그를 확인하고 같은 명령으로 다시 실행하세요"; exit 1; }
disk_ok() {
  for d in "$HOME" /mnt/c; do
    [ -d "$d" ] || continue
    free=$(df -BG --output=avail "$d" | tail -1 | tr -dc '0-9')
    if [ "$free" -lt 3 ]; then fail "디스크($d) 남은 공간 ${free} GB (3 GB 미만)"; fi
  done
}
case "$N" in 10|20) ;; *) echo "에피소드 수는 10 또는 20"; exit 1 ;; esac
# 노드 고정 에피소드: 210~ fix_mid1, 230~ fix_mid2, 250~ fix_high (각각 정상 110~ 과 같은 배치·채널)
FIX="210-$((209 + N)),230-$((229 + N)),250-$((249 + N))"
log "===== 추가 실험 시작 (노드 고정 단계별 에피소드 ${N}개: $FIX) ====="

# ---------------------------------------------------------------- 0) 점검
disk_ok
if [ ! -f logs/.extra_check_ok ]; then
  log "0) 점검 시작"
  python -m stage2_ran.tactical.gen_scenarios --start 210 --end 269 >> logs/fixnode_scenarios.log 2>&1 \
    || fail "노드 고정 시나리오 생성 (logs/fixnode_scenarios.log)"
  python - "$N" <<'PY' 2>&1 | tee -a "$LOG"
import os, sys
import numpy as np
from stage2_ran.tactical import config as C
from stage2_ran.tactical.env import NAHUM
n = int(sys.argv[1])
D = f"{NAHUM}/associations/data/{C.SCENARIO}"
CH = f"{NAHUM}/mult_slice_channel_generation/results/{C.SCENARIO}/freq_channel"
bad = []
for ep, (load, src) in sorted(C.FIX_EPISODES.items()):
    if (ep - 210) % 20 >= n:
        continue
    a = np.load(f"{D}/ep_{src}.npz", allow_pickle=True)["hist_slice_ue_assoc"][0]
    b = np.load(f"{D}/ep_{ep}.npz", allow_pickle=True)["hist_slice_ue_assoc"][0]
    if not np.array_equal(a, b):
        bad.append(f"ep {ep}: 단말 배정이 ep {src} 와 다름")
    if not os.path.exists(f"{CH}/assoc_{src}/ep_0/target_cell_power.mat"):
        bad.append(f"ep {src}: 채널 파일 없음")
for ep in (190, 200):
    if not os.path.exists(f"{CH}/assoc_{ep}/ep_0/target_cell_power.mat"):
        bad.append(f"ep {ep}: 채널 파일 없음 (재생 기록용)")
r = np.load(f"{D}/ep_250.npz", allow_pickle=True)["hist_slice_req"][0]
print("점검: fix_high 단말당 트래픽/처리량 요구 —",
      ", ".join(f"{v['name']} {v['ues']['traffic']:.2f} Mbps" for v in r.values() if v))
if bad:
    print("점검 실패:", *bad, sep="\n  ")
    sys.exit(1)
print("점검: 단말 배정·채널 재사용 정상")
PY
  [ "${PIPESTATUS[0]}" -eq 0 ] || fail "점검 (위 메시지)"
  python -m stage2_ran.tactical.measure_capacity --episodes 110 210 230 250 2>&1 | tee -a logs/fixnode_capacity.log | tee -a "$LOG"
  python -m stage2_ran.tactical.run_baselines --episodes 250 --seeds 1 --policies static_B --keep-hist "" \
    2>&1 | tail -n 2 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" -eq 0 ] || fail "점검 실행: 정적 슬라이싱"
  python -m stage2_ran.tactical.run_ppo test --name ppo_v2 --policy-name ppo_v2_check --episodes 250 --seeds 1 \
    --keep-hist "" 2>&1 | tail -n 2 | tee -a "$LOG"
  [ "${PIPESTATUS[0]}" -eq 0 ] || fail "점검 실행: AI(PPO v2)"
  touch logs/.extra_check_ok
  log "0) 점검 끝"
fi

# ---------------------------------------------------------------- 1) 재생 기록 (중간1·중간2)
disk_ok
if [ ! -f results/replay/replay_mid.html ]; then
  log "1) 재생 기록 시작 (190, 200)"
  python -m stage2_ran.tactical.run_baselines --episodes 190,200 --seeds 1 --policies non_slicing,static_B \
    --keep-hist 190,200 >> logs/replay_mid.log 2>&1 || fail "재생 기록: 규칙 정책 (logs/replay_mid.log)"
  python -m stage2_ran.tactical.run_ppo test --name ppo_v2 --policy-name ppo_v2 --episodes 190,200 --seeds 1 \
    --keep-hist 190,200 >> logs/replay_mid.log 2>&1 || fail "재생 기록: AI (logs/replay_mid.log)"
  python -m stage2_ran.tactical.extract_positions --start 190 --end 190 >> logs/replay_mid.log 2>&1 \
    && python -m stage2_ran.tactical.extract_positions --start 200 --end 200 >> logs/replay_mid.log 2>&1 \
    || fail "재생 기록: 단말 위치 (logs/replay_mid.log)"
  python -m stage2_ran.tactical.export_replay --episodes 190 200 --policies non_slicing static_B ppo_v2 \
    --out results/replay/replay_mid.html >> logs/replay_mid.log 2>&1 || fail "재생 기록: 내보내기 (logs/replay_mid.log)"
  log "1) 재생 기록 끝"
fi

# ---------------------------------------------------------------- 2) 노드 고정 실험
disk_ok
log "2) 노드 고정: 슬라이싱 미적용·정적 슬라이싱 시작"
python -m stage2_ran.tactical.run_baselines --episodes "$FIX" --seeds "$SEEDS" --policies non_slicing,static_B \
  --keep-hist "" --out results/stage3/baselines_fixnode.csv >> logs/fixnode_baselines.log 2>&1 \
  || fail "노드 고정: 규칙 정책 (logs/fixnode_baselines.log)"
disk_ok
log "2) 노드 고정: AI(PPO v2) 시작"
python -m stage2_ran.tactical.run_ppo test --name ppo_v2 --policy-name ppo_v2 --episodes "$FIX" --seeds "$SEEDS" \
  --keep-hist "" --out results/stage3/ppo_v2_fixnode.csv >> logs/fixnode_ppo_v2.log 2>&1 \
  || fail "노드 고정: AI (logs/fixnode_ppo_v2.log)"
log "2) 노드 고정 끝"

# ---------------------------------------------------------------- 3) 올리기
log "3) 결과 올리기"
git add results/stage3/baselines_fixnode.csv results/stage3/ppo_v2_fixnode.csv
git add -f results/replay/replay_mid.html logs/fixnode_capacity.log
git commit -q -m "추가 실험: 노드 고정 부하(단계별 에피소드 ${N}개) + 중간1·2 재생 기록" >> "$LOG" 2>&1
if git pull --no-edit >> "$LOG" 2>&1 && git push >> "$LOG" 2>&1; then
  log "===== 전체 끝 (GitHub 올리기 완료) ====="
else
  log "===== 실험은 끝, GitHub 올리기 실패 — 'git pull --no-edit && git push' 를 직접 입력하세요 ====="
fi
