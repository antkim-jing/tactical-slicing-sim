#!/usr/bin/env bash
# 원저자(Nahum et al.) 공개 코드를 논문 작성 시점 버전으로 받아 external/nahum 에 설치
# 사용법: bash stage2_ran/setup_nahum.sh   (저장소 최상위 폴더에서 실행)
set -euo pipefail

NAHUM_COMMIT=1db86f3595ad585f48188059737bca870c4f360c
HERE="$(cd "$(dirname "$0")" && pwd)"
DEST="$HERE/external/nahum"

if [ -d "$DEST/.git" ]; then
  echo "[알림] 이미 설치되어 있음: $DEST"
else
  mkdir -p "$HERE/external"
  git clone https://github.com/lasseufpa/intent_radio_sched_multi_slice.git "$DEST"
fi

cd "$DEST"
git checkout -q "$NAHUM_COMMIT"
# 원저자 하위모듈 주소가 SSH(git@github.com:)라서 HTTPS로 바꿔서 받음 (SSH 키 없이도 동작)
git -c url."https://github.com/".insteadOf="git@github.com:" submodule update --init --recursive

echo
echo "[완료] 원저자 코드 설치: $DEST"
echo "  - sixg_radio_mgmt              : $(git -C sixg_radio_mgmt rev-parse --short HEAD)"
echo "  - mult_slice_channel_generation: $(git -C mult_slice_channel_generation rev-parse --short HEAD)"
