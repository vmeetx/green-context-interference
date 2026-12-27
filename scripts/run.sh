#!/bin/bash
# Runs one experiment on one GPU.
#
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run.sh EXPERIMENT SESSION [REPETITIONS]
#
# Every line of experiments/EXPERIMENT/runs.txt is run once per repetition, in a new random order each time.
# The output goes to runs/EXPERIMENT/SESSION/<repetition>_<name>/. Give each GPU its own session name, such as node1.
set -u
cd "$(dirname "$0")/.."

[ $# -ge 2 ] || { sed -n '2,7p' "$0"; exit 1; }
list=experiments/$1/runs.txt
out=runs/$1/$2
repetitions=${3:-6}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export CUDA_DEVICE_ORDER=PCI_BUS_ID   # so that CUDA and nvidia-smi number the GPUs in the same way

[ -f "$list" ] || { echo "no such experiment: $1"; exit 1; }
[ -x src/interference ] || { echo "build the program first: make -C src"; exit 1; }
[ ! -e "$out" ] || { echo "$out exists already"; exit 1; }
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" > /dev/null || { echo "nvidia-smi does not work, cannot check for other processes"; exit 1; }
mkdir -p "$out"

other_processes() {
    nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,name --format=csv,noheader
}

failed=0
for repetition in $(seq "$repetitions"); do
    while read -r name options; do
        dir=$out/${repetition}_$name
        others=$(other_processes)
        # shellcheck disable=SC2086
        if src/interference $options --out "$dir" < /dev/null > "$dir.log" 2>&1; then
            echo "ok      $dir"
        else
            echo "FAILED  $dir (see $dir.log)"
            failed=$((failed + 1))
        fi
        others+=$(other_processes)
        # Another program on the GPU disturbs the measurement. collect.py leaves such runs out.
        [ -z "$others" ] || echo "$others" > "$dir/other_processes.txt"
    done < <(grep -vE '^(#|$)' "$list" | shuf)
done
echo "finished, $failed failed"
[ "$failed" -eq 0 ]
