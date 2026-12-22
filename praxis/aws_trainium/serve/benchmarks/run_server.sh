#!/bin/bash
# Start the Trainium server, wait for it to listen, run the benchmark client, stop the server.
#
# Usage, from the root of the repository:
#   bash praxis/aws_trainium/serve/benchmarks/run_server.sh CONFIG OUT_DIR [--set KEY=VALUE ...]
# Example (MXFP8, layout shared, client paced at 15 Hz):
#   bash praxis/aws_trainium/serve/benchmarks/run_server.sh \
#     praxis/aws_trainium/configs/serve_yam_mxfp8.yaml outputs/bench/mxfp8_shared \
#     --set model.checkpoint=checkpoints/praxis-1-yam-mxfp8
# CLIENT_ARGS sets the client options (default: --paced --sessions 3 --calls 3 --samples 150).
# PRAXIS_TRN_TRACE=1 or PRAXIS_TRN_PHASE_TIMING=1 in the environment traces the server;
# add --trace to CLIENT_ARGS to keep the spans (see timeline.py).
set -u
CONFIG=$1
OUT=$2
shift 2
CLIENT_ARGS=${CLIENT_ARGS:---paced --sessions 3 --calls 3 --samples 150}
mkdir -p "$OUT"
SETS=()
while [ $# -gt 0 ]; do SETS+=("$1"); shift; done

python -m praxis.aws_trainium.serve --config "$CONFIG" "${SETS[@]}" > "$OUT/server.log" 2>&1 &
PID=$!
trap 'kill -INT $PID 2>/dev/null; wait $PID 2>/dev/null' EXIT
until grep -q "Uvicorn running" "$OUT/server.log"; do
  if ! kill -0 $PID 2>/dev/null; then
    echo "the server exited during the boot; see $OUT/server.log" >&2
    exit 1
  fi
  sleep 10
done
grep -E "worker groups|warmup:" "$OUT/server.log"
# shellcheck disable=SC2086
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m praxis.aws_trainium.serve.benchmarks.client $CLIENT_ARGS \
  | tee "$OUT/client.jsonl"
