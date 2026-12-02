#!/usr/bin/env bash
# 우선순위 3번 추가 실험 (docs/05 4-13절). PPO 묶음 실행이 돌고 있으면 끝날 때까지 기다렸다가 시작한다.
#   1) 규칙 가중치 후보 5개(1, 1.5, 2, 3, 4)를 검증 에피소드 100~109 로 실행 -> 기준에 따라 하나 선택
#   2) 시험 에피소드 110~149: 요구량 비례 정책 + (선택된 가중치가 2나 1이 아니면) 그 가중치 정책
# 사용법: bash stage2_ran/tactical/run_rule_batch.sh [시드 수, 기본 3]
set -u
cd "$(dirname "$0")/../.."
SEEDS=${1:-3}
mkdir -p logs
LOG=logs/rule_batch.log
log() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a "$LOG"; }

if pgrep -f run_ppo_batch.sh > /dev/null; then
  log "PPO 묶음 실행이 끝나길 기다리는 중"
  while pgrep -f run_ppo_batch.sh > /dev/null; do sleep 300; done
fi

CANDS=priority_dynamic_w1,priority_dynamic_w1.5,priority_dynamic_w2,priority_dynamic_w3,priority_dynamic_w4
log "가중치 탐색 시작 (검증 100~109, 시드 $SEEDS)"
python -m stage2_ran.tactical.run_baselines --episodes 100-109 --seeds "$SEEDS" --policies "$CANDS" \
  --keep-hist "" --out results/stage3/rule_weight_val.csv >> logs/rule_weight_val.log 2>&1 \
  || { log "가중치 탐색 실패 (logs/rule_weight_val.log 확인)"; exit 1; }
CHOSEN=$(python -m stage2_ran.tactical.select_rule_weight 2>> logs/rule_weight_val.log | tail -n 1)
case "$CHOSEN" in
  priority_dynamic_w*) ;;
  *) log "가중치 선택 실패 (logs/rule_weight_val.log 확인)"; exit 1 ;;
esac
log "선택된 가중치 정책: $CHOSEN (근거: results/stage3/rule_weight_selection.md)"

POLS=demand_prop
case "$CHOSEN" in
  priority_dynamic_w2|priority_dynamic_w1) ;;   # w2 = 기존 규칙 동적, w1 = 요구량 비례와 같음
  *) POLS="$POLS,$CHOSEN" ;;
esac
log "시험 시작 ($POLS, 110~149, 시드 $SEEDS)"
python -m stage2_ran.tactical.run_baselines --episodes 110-149 --seeds "$SEEDS" --policies "$POLS" \
  --out results/stage3/extra_test.csv >> logs/extra_test.log 2>&1 \
  || { log "시험 실패 (logs/extra_test.log 확인)"; exit 1; }
log "전체 끝"
