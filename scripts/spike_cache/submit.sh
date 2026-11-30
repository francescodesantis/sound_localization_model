#!/bin/bash
# Submit a spike-cache protocol: prefetch array (cochlea only, chunks of (stimulus, seed) pairs),
# then the run array (chunks of (config, stimulus, seed) tasks), which starts only after every
# prefetch job succeeded.
#
#   scripts/spike_cache/submit.sh <protocol> [run_chunk_size] [prefetch_chunk_size]
#   e.g. scripts/spike_cache/submit.sh monaural 4 2
#
# Env: MAX_PARALLEL (default 50) caps concurrently running run-array jobs.
# Resubmitting the same command only re-runs tasks whose output is missing (prefetch is a no-op
# for cached ANF responses). NEST threads are fixed by THREADS in spike_cache_config.py, which
# must match --cpus-per-task in run.slurm.
set -euo pipefail
PROTOCOL=${1:?usage: submit.sh <protocol> [run_chunk_size] [prefetch_chunk_size]}
CHUNK_SIZE=${2:-1}
PF_CHUNK_SIZE=${3:-1}

REPO=$(cd "$(dirname "$0")/../.." && pwd)
HERE="$REPO/scripts/spike_cache"
LOGS="$REPO/logs/spike_cache/$PROTOCOL"
mkdir -p "$LOGS"

source "$REPO/scripts/ild50_sweep/env.sh"
INFO=$(cd "$REPO/simulate" && python main_spike_cache.py list --protocol "$PROTOCOL" \
    --chunk-size "$CHUNK_SIZE" --prefetch-chunk-size "$PF_CHUNK_SIZE")
echo "$INFO" | tail -n 5
N_PF=$(echo "$INFO" | sed -n 's/^N_PREFETCH_CHUNKS=//p')
N_CHUNKS=$(echo "$INFO" | sed -n 's/^N_CHUNKS=//p')

export REPO PROTOCOL CHUNK_SIZE PF_CHUNK_SIZE
PF=$(sbatch --parsable --array=0-$((N_PF - 1))%${MAX_PARALLEL:-50} \
    --output="$LOGS/prefetch_%A_%a.out" --export=ALL "$HERE/prefetch.slurm")
RUN=$(sbatch --parsable --array=0-$((N_CHUNKS - 1))%${MAX_PARALLEL:-50} \
    --dependency=afterok:"$PF" \
    --output="$LOGS/run_%A_%a.out" --export=ALL "$HERE/run.slurm")
echo "prefetch job: $PF  ($N_PF chunks of $PF_CHUNK_SIZE)"
echo "run job:      $RUN ($N_CHUNKS chunks of $CHUNK_SIZE)"
