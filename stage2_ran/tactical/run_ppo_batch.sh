#!/usr/bin/env bash
# PPO 변경 효과 구분 실험을 순서대로 학습·시험한다. 사람이 지켜보지 않아도 끝까지 돈다.
#   ppo_v2        : 신뢰성 의도 + 행동 매핑 보정 + 관측 정규화 조정 (본 실험)
#   ppo_v2_norel  : 신뢰성 의도만 뺌      -> v2 와 비교하면 '보상 정합(신뢰성)'의 효과
#   ppo_v2_nofix  : 행동 매핑 보정만 뺌   -> v2 와 비교하면 '매핑 버그 보정'의 효과
# 이미 학습이 끝난 모델(final_model.zip 존재)은 건너뛰고, 시험은 이어서 돈다.
# 사용법: bash stage2_ran/tactical/run_ppo_batch.sh [시험 시드 수, 기본 3]
set -u
cd "$(dirname "$0")/../.."
SEEDS=${1:-3}
mkdir -p logs
LOG=logs/ppo_batch.log
run() {
  name=$1; shift
  if [ ! -f "results/stage4/models/$name/final_model.zip" ]; then
    echo "[$(date '+%m-%d %H:%M')] $name 학습 시작" | tee -a "$LOG"
    python -m stage2_ran.tactical.run_ppo train --name "$name" "$@" >> "logs/train_$name.log" 2>&1 \
      || { echo "[$(date '+%m-%d %H:%M')] $name 학습 실패 (logs/train_$name.log 확인)" | tee -a "$LOG"; return; }
  fi
  echo "[$(date '+%m-%d %H:%M')] $name 시험 시작" | tee -a "$LOG"
  python -m stage2_ran.tactical.run_ppo test --name "$name" --policy-name "$name" --episodes 110-149 \
    --seeds "$SEEDS" --out "results/stage3/${name}_test.csv" >> "logs/test_$name.log" 2>&1 \
    || echo "[$(date '+%m-%d %H:%M')] $name 시험 실패 (logs/test_$name.log 확인)" | tee -a "$LOG"
  echo "[$(date '+%m-%d %H:%M')] $name 끝" | tee -a "$LOG"
}
run ppo_v2
run ppo_v2_norel --no-reliability
run ppo_v2_nofix --no-fix-mapping
echo "[$(date '+%m-%d %H:%M')] 전체 끝" | tee -a "$LOG"
