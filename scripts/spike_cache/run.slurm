#!/bin/bash
#SBATCH --job-name=sc_run
#SBATCH --account=EUHPC_D36_180
#SBATCH --partition=dcgp_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=60GB
#SBATCH --time=02:00:00
# One array element per chunk of (config, stimulus, seed) tasks.
# --cpus-per-task must equal THREADS in spike_cache_config.py (it is part of the params hash).
# Submitted by submit.sh, which sets REPO, PROTOCOL and CHUNK_SIZE.
set -euo pipefail
source "$REPO/scripts/ild50_sweep/env.sh"
cd "$REPO/simulate"
python main_spike_cache.py run --protocol "$PROTOCOL" --chunk "$SLURM_ARRAY_TASK_ID" --chunk-size "$CHUNK_SIZE"
