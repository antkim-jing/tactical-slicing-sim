#!/usr/bin/env bash
# 중간 부하 단계 실험 (docs/05 4-16절). 기존 학습 모델·정책을 그대로 쓰고 재학습하지 않는다.
#   mid1 = 에피소드 190~199 (단말 18대), mid2 = 200~209 (단말 22대)
# 사용법:
#   bash stage2_ran/tactical/run_midload_batch.sh check   # 실행 전 점검 (약 10~15분, 에피소드 190·200 하나씩)
#   bash stage2_ran/tactical/run_midload_batch.sh full    # 본 실행 (약 5~6시간, 이어서 돌기 가능)
set -u
cd "$(dirname "$0")/../.."
MODE=${1:-}
SEEDS=3
mkdir -p logs
LOG=logs/midload_batch.log
log() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }
disk_ok() {
  for d in "$HOME" /mnt/c; do
    [ -d "$d" ] || continue
    free=$(df -BG --output=avail "$d" | tail -1 | tr -dc '0-9')
    if [ "$free" -lt 3 ]; then log "디스크($d) 남은 공간 ${free} GB — 3 GB 미만이라 멈춤"; exit 1; fi
  done
}
BASE=non_slicing,static_A,static_B,static_E,equal_split,priority_dynamic,demand_prop
AI="ppo_v2 ppo_v2_seed20 ppo_v2_seed30"

python -m stage2_ran.tactical.gen_scenarios --start 190 --end 209 >> logs/midload_scenarios.log 2>&1 \
  || { log "시나리오 생성 실패 (logs/midload_scenarios.log)"; exit 1; }

if [ "$MODE" = "check" ]; then
  log "점검 시작: 시나리오 190~209 생성 완료, 채널 190·200 생성"
  python -m stage2_ran.tactical.run_channel_gen --start 190 --end 190 >> logs/midload_check.log 2>&1 &
  P1=$!
  python -m stage2_ran.tactical.run_channel_gen --start 200 --end 200 >> logs/midload_check.log 2>&1 &
  P2=$!
  wait $P1 && wait $P2 || { log "점검: 채널 생성 실패 (logs/midload_check.log)"; exit 1; }
  python -m stage2_ran.tactical.measure_capacity --episodes 190 200 2>&1 | tee -a logs/midload_check.log
  rm -f results/stage3/check_midload*.csv
  python -m stage2_ran.tactical.run_baselines --episodes 190,200 --seeds 1 --policies static_B \
    --keep-hist "" --out results/stage3/check_midload_base.csv 2>&1 | tail -n 3 | tee -a logs/midload_check.log
  python -m stage2_ran.tactical.run_ppo test --name ppo_v2 --policy-name ppo_v2 --episodes 190,200 --seeds 1 \
    --out results/stage3/check_midload_ppo.csv 2>&1 | tail -n 3 | tee -a logs/midload_check.log
  rm -f results/stage3/check_midload*.csv
  log "점검 끝 — 위 출력에 부하율, 정적 B·PPO v2 결과가 보이면 full 로 본 실행"
  exit 0
fi

if [ "$MODE" != "full" ]; then echo "사용법: $0 check | full"; exit 1; fi

disk_ok
log "중간 부하: 채널 생성 시작 (190~199, 200~209 동시, 이미 만든 건 건너뜀)"
python -m stage2_ran.tactical.run_channel_gen --start 190 --end 199 >> logs/channels_190_199.log 2>&1 &
P1=$!
python -m stage2_ran.tactical.run_channel_gen --start 200 --end 209 >> logs/channels_200_209.log 2>&1 &
P2=$!
wait $P1 || { log "채널 생성 실패 (logs/channels_190_199.log)"; exit 1; }
wait $P2 || { log "채널 생성 실패 (logs/channels_200_209.log)"; exit 1; }
log "채널 생성 끝"
python -m stage2_ran.tactical.measure_capacity --episodes 190 195 200 205 >> logs/midload_capacity.log 2>&1

disk_ok
log "중간 부하: 규칙 정책 7종 시작"
python -m stage2_ran.tactical.run_baselines --episodes 190-209 --seeds "$SEEDS" --policies "$BASE" \
  --keep-hist "" --out results/stage3/baselines_midload.csv >> logs/midload_baselines.log 2>&1 \
  || { log "규칙 정책 실패 (logs/midload_baselines.log)"; exit 1; }
log "중간 부하: 규칙 정책 끝"

for name in $AI; do
  disk_ok
  log "중간 부하: $name 시작"
  python -m stage2_ran.tactical.run_ppo test --name "$name" --policy-name "$name" --episodes 190-209 \
    --seeds "$SEEDS" --out "results/stage3/${name}_midload.csv" >> "logs/midload_$name.log" 2>&1 \
    || { log "$name 실패 (logs/midload_$name.log)"; exit 1; }
done
log "전체 끝"
