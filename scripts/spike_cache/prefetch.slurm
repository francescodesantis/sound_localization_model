#!/bin/bash
#SBATCH --job-name=sc_prefetch
#SBATCH --account=EUHPC_D36_180
#SBATCH --partition=dcgp_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=32GB
#SBATCH --time=02:00:00
# One array element per chunk of (stimulus, seed) pairs: runs the cochlea (no NEST).
# Submitted by submit.sh, which sets REPO, PROTOCOL and PF_CHUNK_SIZE.
set -euo pipefail
source "$REPO/scripts/ild50_sweep/env.sh"
cd "$REPO/simulate"
python main_spike_cache.py prefetch --protocol "$PROTOCOL" --chunk "$SLURM_ARRAY_TASK_ID" --chunk-size "$PF_CHUNK_SIZE"
