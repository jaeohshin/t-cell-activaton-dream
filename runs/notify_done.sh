#!/bin/bash
# Waits for finish_all.sh to exit, then writes a completion summary and raises a
# desktop notification. Separate from finish_all.sh on purpose: bash reads a
# running script lazily from disk, so editing finish_all.sh while it runs could
# corrupt its execution.
#
#   setsid nohup /data/work/dream/runs/notify_done.sh \
#     > /data/work/dream/runs/notify_done.log 2>&1 < /dev/null &

set -uo pipefail
ROOT=/data/work/dream
PY="/data/work/chemeleon-admet/env/bin/python -I"
OUT=$ROOT/runs/DONE_SUMMARY.md

while pgrep -f "[f]inish_all.sh" >/dev/null; do sleep 60; done

{
  echo "# 파이프라인 완료"
  echo
  echo "완료 시각: $(date '+%F %T')"
  echo
  echo '## finish_all.sh 단계별 결과'
  echo
  echo '```'
  cat "$ROOT/runs/finish_all.state" 2>/dev/null
  echo '```'
  echo
  echo '## 최종 결과표 (results/SUMMARY.csv)'
  echo
  echo '```'
  $PY -c "
import pandas as pd
d = pd.read_csv('$ROOT/results/SUMMARY.csv')
print(d.to_string(index=False))
" 2>&1
  echo '```'
  echo
  echo '## 남은 일'
  echo
  echo '- `results/REPORT.md` 는 자동 갱신되었습니다.'
  echo '- **발행된 20장 슬라이드 덱은 갱신되지 않았습니다.** 아티팩트 발행은'
  echo '  VS Code 의 Claude 세션에서만 가능합니다. VS Code 를 다시 열고'
  echo '  "덱 갱신해줘" 라고만 하시면 됩니다. 덱 소스: `/data/work/dream/deck`'
} >"$OUT"

MSG="CASP-DREAM TAP 파이프라인 완료. $OUT 확인"
command -v notify-send >/dev/null && \
  DISPLAY=${DISPLAY:-:0} notify-send -u critical "dream: 완료" "$MSG" 2>/dev/null
command -v wall >/dev/null && echo "$MSG" | wall 2>/dev/null
echo "$(date '+%F %T') done; wrote $OUT"
