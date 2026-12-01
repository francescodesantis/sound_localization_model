"""
Spike cache driver: simulate (config, stimulus, seed) tasks once and keep the spike times.

Protocols (stimuli x configs x seeds, populations to save) are defined in spike_cache_config.py.
Each task is one NEST simulation; its spike times are saved to

    <results>/spike_cache/<protocol>/<config>__<params hash>/<stimulus name>/seed_XXX.npz

The params hash covers the full parameter set (params.py defaults + overrides + NEST threads)
and the model source, so editing params.py while tuning starts a new directory instead of
silently reusing spikes of the old model. Tasks whose output exists are skipped, so failed
array jobs can simply be resubmitted. Analyses (plot/monaural_metrics.py, later the DNLL/IC)
read these files instead of re-running the brainstem.

Usage (run from simulate/):
    python main_spike_cache.py list     --protocol monaural [--chunk-size 4] [--prefetch-chunk-size 2]
    python main_spike_cache.py prefetch --protocol monaural --chunk 3 --chunk-size 2
    python main_spike_cache.py run      --protocol monaural --chunk 7 --chunk-size 4

`prefetch` runs the cochlea only (no NEST import: on Linux the cochlea must run before
`import nest`). `run` only reads the ANF cache. Set SPIKE_CACHE_DIR to move the output.

Networks: a protocol's "network" key (spike_cache_config.py) picks the brainstem network, "lif"
(default) or "hh_point"; each has its own Parameters class, model and source files in NETWORKS.
The cochlea settings are the same for both, so they share the ANF cache.
"""
import argparse
import dataclasses
import hashlib
import importlib
import json
import os
from datetime import timedelta
from pathlib import Path
from timeit import default_timer as timer

import brian2 as b2
import numpy as np

from utils.log_utils import logger
from utils.path_utils import Paths
from utils.custom_sounds import PaddedClick, PaddedTone
from utils.anf_utils import ZI_COC_KEY, load_anf_response
from models.lif.params import Parameters as LIFParameters
from models.hh_point.params import Parameters as HHParameters
from main_ild50_sweep import _get, _set, config_name, effective_overrides
import spike_cache_config as C

HERE = Path(__file__).resolve().parent
# Source files whose changes change the spikes for identical parameters, common to all networks
COMMON_SOURCES = [
    HERE / "models/lif/BrainstemModel.py",  # wiring and recording (the point-HH model subclasses it)
    HERE / "utils/manual_fixes_to_nest/connect.py",
    HERE / "utils/anf_utils.py",
    HERE / "cochleas/ZilanyCochlea.py",
]
# network -> (Parameters class, module of BrainstemModel, extra source files)
NETWORKS = {
    "lif": (LIFParameters, "models.lif.BrainstemModel", []),
    "hh_point": (HHParameters, "models.hh_point.BrainstemModel",
                 [HERE / "models/hh_point/BrainstemModel.py", HERE / "models/hh_point/params.py"]
                 + sorted((HERE / "models/hh_point").glob("*.nestml"))),
}


def network_of(protocol):
    return C.PROTOCOLS[protocol].get("network", "lif")

# =============================================================================
# Stimuli
# =============================================================================


def _short_hash(obj, n=8):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


def stim_name(spec):
    h = _short_hash(spec, 6)
    if spec["type"] == "tone":
        return f"tone_{spec['freq_hz']:g}Hz_{spec['level_db']:g}dB_{h}"
    if spec["type"] == "click":
        return f"click_{spec['level_db']:g}dB_{h}"
    raise ValueError(spec["type"])


def stim_duration_ms(spec):
    if spec["type"] == "tone":
        return spec["pre_ms"] + spec["on_ms"] + spec["post_ms"]
    return spec["total_ms"]


def make_sound(spec):
    if spec["type"] == "tone":
        return PaddedTone(spec["freq_hz"] * b2.Hz, spec["on_ms"] * b2.ms, spec["level_db"], spec["ramp_ms"],
                          spec["pre_ms"] * b2.ms, spec["post_ms"] * b2.ms)
    if spec["type"] == "click":
        return PaddedClick(spec["level_db"], spec["click_ms"] * b2.ms, spec["pre_ms"] * b2.ms, spec["total_ms"] * b2.ms)
    raise ValueError(spec["type"])


# =============================================================================
# Parameters
# =============================================================================


def make_params(eff, seed, mode, network="lif", threads=C.THREADS):
    p = NETWORKS[network][0](config_name(eff))
    rng = 42 + seed  # same seed convention as main_ild50_sweep: ANF caches are shared
    # the cochlea dict must be identical between prefetch and run (joblib cache key)
    p.cochlea[ZI_COC_KEY]["rng_seed"] = rng
    p.cochlea[ZI_COC_KEY]["hrtf_params"]["simulation_mode"] = mode
    p.CONFIG.NEST_KERNEL_PARAMS["rng_seed"] = rng
    p.CONFIG.NEST_KERNEL_PARAMS["total_num_virtual_procs"] = threads
    p.CONFIG.NEST_KERNEL_PARAMS["local_num_threads"] = threads
    for path, v in eff.items():
        _set(p, path, v)
    return p


def params_dict(p):
    """Full parameter set as plain data (the nested groups are instance attributes, not fields)."""
    d = {}
    for k, v in vars(p).items():
        if k == "key":
            continue
        d[k] = dataclasses.asdict(v) if dataclasses.is_dataclass(v) else v
    return json.loads(json.dumps(d, sort_keys=True, default=str))


def params_hash(eff, network="lif", threads=C.THREADS):
    """Hash of everything but the seed and the per-stimulus cochlea mode."""
    d = params_dict(make_params(eff, 0, None, network, threads))
    d["cochlea"][ZI_COC_KEY]["rng_seed"] = None
    d["CONFIG"]["NEST_KERNEL_PARAMS"]["rng_seed"] = None
    sources = COMMON_SOURCES + NETWORKS[network][2]
    src = {str(f.relative_to(HERE)): hashlib.sha1(f.read_bytes()).hexdigest() for f in sources}
    return _short_hash({"params": d, "src": src}), d


# =============================================================================
# Tasks and paths
# =============================================================================


def protocol_root(protocol):
    base = Path(os.environ.get("SPIKE_CACHE_DIR", Path(Paths.RESULTS_DIR) / "spike_cache"))
    return base / protocol


def build_configs(protocol):
    configs = {}
    for cfg in C.PROTOCOLS[protocol]["configs"]:
        eff = effective_overrides(cfg, NETWORKS[network_of(protocol)][0])
        configs.setdefault(config_name(eff), eff)
    return configs


def config_dirs(protocol):
    """config name -> (directory, overrides, params dict)."""
    out = {}
    for name, eff in build_configs(protocol).items():
        h, d = params_hash(eff, network_of(protocol))
        out[name] = (protocol_root(protocol) / f"{name}__{h}", eff, d)
    return out


def build_tasks(protocol):
    """(config name, overrides, stimulus spec, seed, output path), seed-major within each config."""
    proto = C.PROTOCOLS[protocol]
    tasks = []
    for name, (cdir, eff, _) in config_dirs(protocol).items():
        for seed in range(proto["n_seeds"]):
            for spec in proto["stimuli"]:
                tasks.append((name, eff, spec, seed, cdir / stim_name(spec) / f"seed_{seed:03d}.npz"))
    return tasks


def prefetch_tasks(protocol):
    """Unique (stimulus, seed) pairs: the cochlea does not depend on the brainstem config."""
    proto = C.PROTOCOLS[protocol]
    return [(spec, seed) for seed in range(proto["n_seeds"]) for spec in proto["stimuli"]]


def _chunk(items, chunk, size):
    return items[chunk * size:(chunk + 1) * size]


def write_config_meta(protocol):
    for name, (cdir, eff, d) in config_dirs(protocol).items():
        cdir.mkdir(parents=True, exist_ok=True)
        meta = cdir / "params.json"
        if not meta.exists():
            meta.write_text(json.dumps({"config": name, "network": network_of(protocol), "overrides": eff,
                                        "threads": C.THREADS, "params": d},
                                       indent=1, sort_keys=True))


# =============================================================================
# Commands
# =============================================================================


def cmd_list(args):
    tasks = build_tasks(args.protocol)
    missing = [t for t in tasks if not t[4].exists()]
    pf = prefetch_tasks(args.protocol)
    for name, (cdir, eff, _) in config_dirs(args.protocol).items():
        n_miss = sum(t[0] == name for t in missing)
        print(f"{cdir.name}  missing={n_miss}")
    print(f"\noutput: {protocol_root(args.protocol).resolve()}")
    print(f"network={network_of(args.protocol)} stimuli={len(C.PROTOCOLS[args.protocol]['stimuli'])} seeds={C.PROTOCOLS[args.protocol]['n_seeds']} "
          f"tasks={len(tasks)} missing={len(missing)} threads={C.THREADS}")
    # last lines are parsed by scripts/spike_cache/submit.sh
    print(f"N_PREFETCH_CHUNKS={-(-len(pf) // args.prefetch_chunk_size)}")
    print(f"N_CHUNKS={-(-len(tasks) // args.chunk_size)}")


def prefetch(pairs):
    for spec, seed in pairs:
        p = make_params({}, seed, spec["mode"])
        load_anf_response(make_sound(spec), spec["cue"], ZI_COC_KEY, p.cochlea)


def cmd_prefetch(args):
    pairs = _chunk(prefetch_tasks(args.protocol), args.chunk, args.chunk_size)
    logger.info(f"=== prefetching ANF for {len(pairs)} (stimulus, seed) pairs ===")
    prefetch(pairs)
    logger.info("=== prefetch complete ===")


def run_task(Model, nest, network, name, eff, spec, seed, path, save):
    p = make_params(eff, seed, spec["mode"], network)
    nest.ResetKernel()
    nest.SetKernelStatus(p.CONFIG.NEST_KERNEL_PARAMS)
    anf = load_anf_response(make_sound(spec), spec["cue"], ZI_COC_KEY, p.cochlea)
    t_sim = stim_duration_ms(spec)
    model = Model(p, anf)
    model.simulate(t_sim)
    result = model.analyze()

    arrays = {}
    for side, pops in save.items():
        for pop in pops:
            ev = result[side][pop]
            gids = np.atleast_1d(np.asarray(ev["global_ids"]))
            idx = np.asarray(ev["senders"], dtype=np.int64) - int(gids[0])
            t = np.asarray(ev["times"], dtype=np.float32)
            order = np.lexsort((t, idx))  # sorted by neuron, then time
            dtype = np.uint16 if len(gids) <= np.iinfo(np.uint16).max else np.uint32
            arrays[f"t_{side}_{pop}"] = t[order]
            arrays[f"i_{side}_{pop}"] = idx[order].astype(dtype)
            arrays[f"n_{side}_{pop}"] = len(gids)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.tmp.npz")
    np.savez_compressed(
        tmp,
        stim=json.dumps(spec, sort_keys=True),
        network=network,
        config=name,
        overrides=json.dumps(eff),
        seed=seed,
        threads=C.THREADS,
        sim_time_ms=t_sim,
        left_level=float(anf.left_sound.level),
        right_level=float(anf.right_sound.level),
        pops=json.dumps(save),
        **arrays,
    )
    os.replace(tmp, path)


def cmd_run(args):
    slurm_cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if slurm_cpus and int(slurm_cpus) != C.THREADS:
        logger.warning(f"SLURM_CPUS_PER_TASK={slurm_cpus} but NEST runs with THREADS={C.THREADS}")
    write_config_meta(args.protocol)
    chunk = _chunk(build_tasks(args.protocol), args.chunk, args.chunk_size)
    todo = [t for t in chunk if not t[4].exists()]
    logger.info(f"chunk {args.chunk}: {len(chunk)} tasks, {len(todo)} to run -> {protocol_root(args.protocol)}")
    if not todo:
        return

    # Warm the ANF cache before NEST is imported (a no-op after `prefetch`)
    prefetch([(spec, seed) for _, _, spec, seed, _ in todo])

    import nest
    network = network_of(args.protocol)
    BrainstemModel = importlib.import_module(NETWORKS[network][1]).BrainstemModel

    nest.set_verbosity("M_ERROR")
    save = C.PROTOCOLS[args.protocol]["save"]
    for name, eff, spec, seed, path in todo:
        start = timer()
        logger.info(f">>>>> {name} | {stim_name(spec)} | seed {seed}")
        run_task(BrainstemModel, nest, network, name, eff, spec, seed, path, save)
        logger.info(f"done in {timedelta(seconds=timer() - start)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ["list", "prefetch", "run"]:
        s = sub.add_parser(cmd)
        s.add_argument("--protocol", required=True, choices=list(C.PROTOCOLS))
        if cmd == "list":
            s.add_argument("--chunk-size", type=int, default=1, help="run tasks per array element")
            s.add_argument("--prefetch-chunk-size", type=int, default=1, help="(stimulus, seed) pairs per prefetch job")
        else:
            s.add_argument("--chunk", type=int, required=True, help="array index")
            s.add_argument("--chunk-size", type=int, default=1)
    args = parser.parse_args()
    {"list": cmd_list, "prefetch": cmd_prefetch, "run": cmd_run}[args.cmd](args)
