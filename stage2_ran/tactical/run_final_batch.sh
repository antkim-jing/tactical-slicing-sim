#!/usr/bin/env bash
# 우선순위 4번 중 두 가지 (docs/05 4-14절). 사람이 지켜보지 않아도 끝까지 돈다. 중간에 멈추면 같은 명령으로 이어서 돈다.
#   1) PPO v2 학습 시드 추가: 시드 20, 30 으로 학습 -> 기존 시험 에피소드 110~149 에서 시험
#   2) 독립 시험 세트: 새 에피소드 150~189 (정상 20, 고부하 20) 시나리오·채널 생성
#      -> 기준선 6종 + 요구량 비례 + PPO 6종(v1, v2, 시드 20, 시드 30, norel, nofix)을 시험
# 사용법: bash stage2_ran/tactical/run_final_batch.sh [시험 시드 수, 기본 3]
set -u
cd "$(dirname "$0")/../.."
SEEDS=${1:-3}
mkdir -p logs
LOG=logs/final_batch.log
log() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }
disk_ok() {   # 남은 공간이 3 GB 아래면 멈춤 (2026-12-01 디스크 가득 참 사고 방지)
  # WSL 안의 df 는 가상 디스크 최대 크기(수백 GB)를 보여 주므로, 실제 한계인 윈도우 C 드라이브도 함께 본다
  for d in "$HOME" /mnt/c; do
    [ -d "$d" ] || continue
    free=$(df -BG --output=avail "$d" | tail -1 | tr -dc '0-9')
    if [ "$free" -lt 3 ]; then log "디스크($d) 남은 공간 ${free} GB — 3 GB 미만이라 멈춤"; exit 1; fi
  done
}

# ---------------------------------------------------------------- 1) 학습 시드 추가
train_test() {   # $1 이름, $2 학습 시드
  name=$1; seed=$2
  disk_ok
  if [ ! -f "results/stage4/models/$name/final_model.zip" ]; then
    log "$name 학습 시작 (학습 시드 $seed)"
    python -m stage2_ran.tactical.run_ppo train --name "$name" --seed "$seed" >> "logs/train_$name.log" 2>&1 \
      || { log "$name 학습 실패 (logs/train_$name.log 확인)"; exit 1; }
  fi
  log "$name 시험 시작 (110~149)"
  python -m stage2_ran.tactical.run_ppo test --name "$name" --policy-name "$name" --episodes 110-149 \
    --seeds "$SEEDS" --out "results/stage3/${name}_test.csv" >> "logs/test_$name.log" 2>&1 \
    || { log "$name 시험 실패 (logs/test_$name.log 확인)"; exit 1; }
  log "$name 끝"
}
train_test ppo_v2_seed20 20
train_test ppo_v2_seed30 30
log "1단계(학습 시드 추가) 끝"

# ---------------------------------------------------------------- 2) 독립 시험 세트 150~189
disk_ok
log "독립 시험 세트: 시나리오 생성 (150~189)"
python -m stage2_ran.tactical.gen_scenarios --start 150 --end 189 >> logs/indep_scenarios.log 2>&1 \
  || { log "시나리오 생성 실패 (logs/indep_scenarios.log 확인)"; exit 1; }

log "독립 시험 세트: 채널 생성 시작 (2개 동시, 이미 만든 건 건너뜀)"
python -m stage2_ran.tactical.run_channel_gen --start 150 --end 169 >> logs/channels_150_169.log 2>&1 &
P1=$!
python -m stage2_ran.tactical.run_channel_gen --start 170 --end 189 >> logs/channels_170_189.log 2>&1 &
P2=$!
wait $P1 || { log "채널 생성 실패 (logs/channels_150_169.log 확인)"; exit 1; }
wait $P2 || { log "채널 생성 실패 (logs/channels_170_189.log 확인)"; exit 1; }
log "채널 생성 끝"

disk_ok
BASE=non_slicing,static_A,static_B,static_E,equal_split,priority_dynamic,demand_prop
log "독립 시험: 규칙 정책 7종 시작"
python -m stage2_ran.tactical.run_baselines --episodes 150-189 --seeds "$SEEDS" --policies "$BASE" \
  --keep-hist "" --out results/stage3/baselines_indep.csv >> logs/indep_baselines.log 2>&1 \
  || { log "규칙 정책 시험 실패 (logs/indep_baselines.log 확인)"; exit 1; }
log "독립 시험: 규칙 정책 끝"

for name in ppo_v2 ppo_v2_seed20 ppo_v2_seed30 ppo ppo_v2_norel ppo_v2_nofix; do
  disk_ok
  log "독립 시험: $name 시작"
  python -m stage2_ran.tactical.run_ppo test --name "$name" --policy-name "$name" --episodes 150-189 \
    --seeds "$SEEDS" --out "results/stage3/${name}_indep.csv" >> "logs/indep_$name.log" 2>&1 \
    || { log "독립 시험 $name 실패 (logs/indep_$name.log 확인)"; exit 1; }
done
log "전체 끝"
