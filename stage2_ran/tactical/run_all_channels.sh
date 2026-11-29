#!/usr/bin/env bash
# 채널 생성을 여러 개 동시에 돌린다 (CPU 코어를 나눠 씀).
# 사용법 (저장소 최상위, 가상환경 켠 상태):
#   bash stage2_ran/tactical/run_all_channels.sh 4            # 전체 0~149를 4개로 나눠 실행
#   bash stage2_ran/tactical/run_all_channels.sh 4 110 149    # 시험용 110~149만
# 진행 상황: tail -f logs/channels_*.log
# 중간에 끊겨도 같은 명령을 다시 실행하면 이미 만든 에피소드는 건너뛴다.
set -euo pipefail
JOBS=${1:-2}
START=${2:-0}
END=${3:-149}
mkdir -p logs
TOTAL=$((END - START + 1))
CHUNK=$(( (TOTAL + JOBS - 1) / JOBS ))
for ((i = 0; i < JOBS; i++)); do
  S=$((START + i * CHUNK))
  E=$((S + CHUNK - 1)); [ "$E" -gt "$END" ] && E=$END
  [ "$S" -gt "$END" ] && break
  nohup python -m stage2_ran.tactical.run_channel_gen --start "$S" --end "$E" > "logs/channels_${S}_${E}.log" 2>&1 &
  echo "작업 $((i + 1)): 에피소드 ${S}~${E} 시작 (로그: logs/channels_${S}_${E}.log)"
done
echo
echo "모두 시작했어요. 진행 확인: tail -f logs/channels_*.log"
echo "창을 닫거나 PC가 잠들면 멈춰요. 멈추면 같은 명령을 다시 실행하면 이어서 해요."
