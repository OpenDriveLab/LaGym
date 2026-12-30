"""Shared HUGSIM execution and reporting for the 436 and 345 benchmarks."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import uuid
import zipfile

import yaml

from hugsim_scenarios import SCENARIO_SETS, difficulty, digest, json_once, read_json, require, save_json


METRICS = ("nc", "dac", "ttc", "c", "pdms", "rc", "hdscore")
DIFFICULTIES = ("easy", "medium", "hard", "extreme")
RUNNER = Path(__file__).resolve()
AGENT_CONFIG = RUNNER.parents[2] / "navsim/planning/script/config/common/agent/lagym_agent.yaml"


def check_hashes(expected):
    errors = []
    for name, before in expected.items():
        path = Path(name)
        now = digest(path) if path.is_file() else None
        if now != before:
            errors.append({"path": name, "expected": before, "actual": now})
    return errors


def case_dir(run_dir, row):
    return run_dir / "cases" / row["dataset"] / f"{row['scene']}_{row['mode']}"


def parse_gpu_ids(value):
    require(isinstance(value, str) and re.fullmatch(r"\d+(,\d+)*", value),
            "Use numeric GPU indices, for example --gpu 0 or --gpu 0,1")
    ids = value.split(",")
    require(len(ids) == len(set(ids)), "Duplicate GPU indices")
    return ids


def parse_runner_args(argv=None):
    """Resolve paths and execution options before creating any output files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "summary"))
    parser.add_argument("--split", choices=SCENARIO_SETS, default="436", help="Benchmark split (default: 436)")
    parser.add_argument("--scenarios-zip", type=Path, help="Local copy of the pinned scenario YAML archive")
    parser.add_argument("--run-dir", type=Path, required=True, help="Evaluation output directory")
    parser.add_argument("--data-root", type=Path, default=os.environ.get("DATA_ROOT") or None,
                        help="HUGSIM workspace directory (defaults to DATA_ROOT)")
    parser.add_argument("--launcher", type=Path, default=RUNNER.with_name("hugsim_e2e.sh"),
                        help="Path to the LaGym client launcher")
    parser.add_argument("--gpu", default="0", help="GPU index or comma-separated indices, e.g. 0,1")
    parser.add_argument("--timeout", type=float, default=3600, help="Wall-clock seconds per scenario")
    parser.add_argument("--max-consecutive-errors", type=int, default=3)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--parent-lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.run_dir = args.run_dir.expanduser().resolve()
    args.gpu_ids = parse_gpu_ids(args.gpu)
    args.launcher = args.launcher.expanduser().resolve()
    if args.command == "run":
        if args.data_root is None:
            parser.error("Set DATA_ROOT or pass --data-root to specify the HUGSIM workspace.")
        args.data_root = args.data_root.expanduser().resolve()
    if not math.isfinite(args.timeout) or args.timeout <= 0 or args.max_consecutive_errors <= 0:
        parser.error("Timeout and error limit must be positive.")
    return args


def model_environment():
    """Record only the model switches inherited by the HUGSIM launcher."""
    enabled = os.environ.get("ENABLE_SEARCH", "true")
    require(enabled in ("true", "false"), "ENABLE_SEARCH must be true or false")
    env = {"ENABLE_SEARCH": enabled}
    if enabled == "true":
        for key in ("HUGSIM_SEARCH_TAIL_REUSE_PREFIX_REWARD", "HUGSIM_SEARCH_TAIL_CACHE_OBSERVATIONS"):
            if key in os.environ:
                env[key] = os.environ[key]
    return env


def freeze_runtime(args, rows, prepared, inputs):
    """Record one set of validated inputs for the parent and all its workers."""
    from omegaconf import OmegaConf

    hugsim = args.data_root / "HUGSIM"
    cache = prepared / "nusc_map_cache"
    require((cache / "nusc_trainval/scenes_list.dill").is_file(), f"Missing map cache: {cache}")
    kinematic = hugsim / "configs/sim/kinematic.yaml"
    require(math.isclose(float(OmegaConf.load(kinematic).dt), 0.25), "Expected kinematic.dt=0.25")
    paths = {RUNNER, args.launcher, AGENT_CONFIG,
             RUNNER.with_name("hugsim_lagym_client.py"),
             hugsim / "closed_loop.py", kinematic, *inputs}
    paths.update(hugsim.glob("sim/**/*.py"))
    for ds in {row["dataset"] for row in rows}:
        paths.add(prepared / "configs/sim" / f"{ds}_base.yaml")
        paths.add(hugsim / "configs/sim" / f"{ds}_camera.yaml")
    for row in rows:
        scenario = Path(row["scenario_path"])
        cfg = OmegaConf.load(scenario)
        require(str(cfg.scene_name) == row["scene"] and cfg.mode == row["mode"],
                f"Manifest/scenario mismatch: {row['id']}")
        paths.update([scenario, Path(row["scene_path"]) / "cfg.yaml"])
    receipt = {
        "format": args.format, "data_root": str(args.data_root), "gpu": args.gpu,
        "launcher": str(args.launcher), "prepared": str(prepared),
        "inputs_sha256": {str(p): digest(p) for p in sorted(paths)},
        "model_environment": model_environment(),
        "seed_policy": "No simulator RNG override; existing model seed settings are retained.",
        "checkpoint_policy": "Use launcher paths unchanged. Keep the weights stable across resumes.",
    }
    if len(args.gpu_ids) > 1:
        receipt["parallel_execution"] = {"mode": "isolated_gpu_shards_v1", "gpus": args.gpu_ids,
                                         "assignment": "manifest_order_round_robin"}
    json_once(args.run_dir / "run.json", receipt)


def validate_output(output, camera_path):
    """Exit code zero alone is not success: upstream can swallow exceptions."""
    output = Path(output)
    statuses = list(output.glob("lagym_*.status.json"))
    require(len(statuses) == 1, f"Expected exactly one client status in {output}")
    status = read_json(statuses[0])
    require(status.get("state") == "completed", f"Client did not complete: {status}")
    require(status.get("plans_sent", 0) > 0 and status.get("fallback_count") == 0,
            f"Invalid inference status: {status}")
    adapter = read_json(str(statuses[0]).replace(".status.json", ".adapter.json"))
    require(adapter["camera_yaml_sha256"] == digest(camera_path), "Client used a different camera YAML")
    require(math.isclose(adapter["sim_dt"], 0.25), "Unexpected client simulation dt")
    raw = read_json(output / "eval.json")
    metrics = {}
    for name in METRICS:
        value = raw[name]
        require(type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1,
                f"Invalid metric {name}={value!r}")
        metrics[name] = float(value)
    require(math.isclose(metrics["hdscore"], metrics["pdms"] * metrics["rc"], abs_tol=1e-7),
            "HD-score differs from per-scenario PDMS * RC")
    return metrics, status


def load_record(run_dir, row):
    path = case_dir(run_dir, row) / "result.json"
    if not path.exists():
        return {"id": row["id"], "state": "pending"}
    try:
        record = read_json(path)
        require(record["id"] == row["id"], f"Wrong result ID: {path}")
        if record["state"] == "completed":
            require(record["returncode"] == 0 and not record["timed_out"], "Unsuccessful process")
            metrics, status = validate_output(record["output"], record["camera_path"])
            require(metrics == record["metrics"], "Saved metrics changed; inspect this attempt")
            require(status["plans_sent"] == record["plans_sent"], "Client status changed")
        return record
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"id": row["id"], "state": "error", "error": str(error)}


def mean_metrics(records):
    if not records:
        return None
    return {k: math.fsum(r["metrics"][k] for r in records) / len(records) for k in METRICS}


def aggregate(rows, records):
    """Average validated per-scenario metrics, including zero scores."""
    ids = [row["id"] for row in rows]
    require(len(set(ids)) == len(ids) and ids == [r["id"] for r in records], "Record/manifest mismatch")
    completed = []
    by_difficulty = {level: [] for level in DIFFICULTIES}
    by_dataset = {name: [] for name in sorted({row["dataset"] for row in rows})}
    for row, record in zip(rows, records):
        if record["state"] == "completed":
            completed.append(record)
            by_difficulty[difficulty(row)].append(record)
            by_dataset[row["dataset"]].append(record)

    return {
        "complete": bool(rows) and len(completed) == len(rows),
        "valid": len(completed),
        "expected": len(rows),
        "counts": dict(Counter(r["state"] for r in records)),
        "overall": mean_metrics(completed),
        "by_difficulty": {level: mean_metrics(group) for level, group in by_difficulty.items()},
        "by_dataset": {name: mean_metrics(group) for name, group in by_dataset.items()},
        "unfinished": [r for r in records if r["state"] != "completed"],
    }


def summarize(run_dir, rows, records):
    report = {"benchmark": f"HUGSIM-{len(rows)}", **aggregate(rows, records)}
    path = run_dir / "summary.json"
    save_json(path, report)
    print(f"{report['benchmark']}  {report['valid']}/{report['expected']} valid  {report['counts']}  {path}", flush=True)
    if report["complete"]:
        scores = report["overall"]
        print(f"RC {100 * scores['rc']:.1f}  HD-Score {100 * scores['hdscore']:.1f}", flush=True)
    return report


def run_process(command, cwd, env, log_path, timeout):
    """Terminate only this attempt's new process group, including FIFO clients."""
    timed_out = False
    with Path(log_path).open("x") as log:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            try:
                code = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out, code = True, None
        finally:
            # Upstream may kill only the launcher, leaving its Python child alive.
            # The process group belongs exclusively to this attempt.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            # Reap an exited leader before signalling the remaining group (a
            # zombie-only group can report EPERM on macOS instead of ESRCH).
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
    return code, timed_out


def configure_runtime(hugsim, cache):
    """Use prepared HD-map caches without loading raw nuScenes data."""
    os.chdir(hugsim)
    sys.path.insert(0, str(hugsim))
    from trajdata.dataset_specific.nusc.nusc_dataset import NuscDataset
    from sim.utils import plan

    original = plan.UnifiedDataset

    def dataset_from_cache(*args, **kwargs):
        kwargs.update(cache_location=str(cache), num_workers=0, rebuild_cache=False,
                      rebuild_maps=False, save_index=False)
        return original(*args, **kwargs)

    def refuse_raw_data(self, *args, **kwargs):
        raise RuntimeError("HD map/scene cache miss: raw nuScenes loading is disabled")

    plan.UnifiedDataset = dataset_from_cache
    NuscDataset.load_dataset_obj = refuse_raw_data


def entrypoint(hugsim, cache, arguments):
    """Start the simulator using the prepared map cache."""
    import runpy

    configure_runtime(hugsim, cache)
    sys.argv = [str(hugsim / "closed_loop.py"), *arguments]
    runpy.run_path(str(hugsim / "closed_loop.py"), run_name="__main__")


def run_case(args, row, prepared):
    from omegaconf import OmegaConf

    hugsim = args.data_root / "HUGSIM"
    cache = prepared / "nusc_map_cache"
    destination = case_dir(args.run_dir, row)
    attempt = destination / f"attempt-{time.time_ns()}-{uuid.uuid4().hex[:8]}"
    attempt.mkdir(parents=True)
    ds = row["dataset"]
    camera = hugsim / "configs/sim" / f"{ds}_camera.yaml"
    base = OmegaConf.load(prepared / "configs/sim" / f"{ds}_base.yaml")
    base.ltf_path = str(args.launcher)
    base.output_dir = str(attempt / "sim_")
    if "HD_map" in base:
        base.HD_map.path = str(attempt / "__CACHE_ONLY_NO_RAW_DATA__")
    OmegaConf.save(base, attempt / "base.yaml")
    output = attempt / "sim_ltf" / f"{row['scene']}_{row['mode']}"
    env = os.environ.copy()
    env.update(DATA_ROOT=str(args.data_root), CUDA_VISIBLE_DEVICES=args.gpu,
               HUGSIM_CAMERA_PATH=str(camera))
    command = [sys.executable, "-u", str(RUNNER), "_entry", str(hugsim), str(cache),
               "--scenario_path", row["scenario_path"], "--base_path", str(attempt / "base.yaml"),
               "--camera_path", str(camera), "--kinematic_path", str(hugsim / "configs/sim/kinematic.yaml"),
               "--ad", "ltf", "--ad_cuda", args.gpu]
    record = {"id": row["id"], "state": "error", "attempt": str(attempt), "output": str(output),
              "camera_path": str(camera), "command": command, "timeout_seconds": args.timeout}
    started = time.monotonic()
    try:
        code, timed_out = run_process(command, hugsim, env, attempt / "simulator.log", args.timeout)
        record.update(returncode=code, timed_out=timed_out)
        require(not timed_out, f"Wall-clock timeout after {args.timeout}s")
        require(code == 0, f"Simulator exited with code {code}")
        metrics, status = validate_output(output, camera)
        cfg = OmegaConf.load(row["scenario_path"])
        exposure = []
        for index, plan in enumerate(cfg.get("plan_list", [])):
            if plan[6] == "ConstantPlanner" and "max_t" in plan[7]:
                max_t = float(plan[7]["max_t"])
                exposure.append({"agent": index, "max_t": max_t,
                                 "episode_reached_max_t": status["plans_sent"] * 0.25 >= max_t})
        record.update(state="completed", metrics=metrics, plans_sent=status["plans_sent"],
                      constant_max_t=exposure)
    except Exception as error:
        record["error"] = f"{type(error).__name__}: {error}"
    except KeyboardInterrupt:
        record.update(state="interrupted", error="Interrupted by user")
        raise
    finally:
        record["wall_seconds"] = time.monotonic() - started
        save_json(attempt / "result.json", record)
        save_json(destination / "result.json", record)
    return record


def run_cases(args, rows, prepared, on_result=None):
    """Run one GPU's scenarios serially, revalidating any completed outputs."""
    consecutive = 0
    for index, row in enumerate(rows, 1):
        label = f"[{index}/{len(rows)}] {row['id']}"
        if load_record(args.run_dir, row)["state"] == "completed":
            print(f"SKIP {label} (validated)", flush=True)
            continue
        print(f"RUN {label}", flush=True)
        result = run_case(args, row, prepared)
        if result["state"] == "completed":
            consecutive = 0
            print(f"  OK HD={result['metrics']['hdscore']:.6f} RC={result['metrics']['rc']:.6f}", flush=True)
        else:
            consecutive += 1
            print(f"  ERROR {result['error']}\n  Log: {result['attempt']}/simulator.log", flush=True)
        if on_result is not None:
            on_result(result)
        if consecutive >= args.max_consecutive_errors:
            print("Stopping after consecutive errors. Resume with the same command.", flush=True)
            break
    return 0 if all(load_record(args.run_dir, row)["state"] == "completed" for row in rows) else 2


def shard_assignments(rows, gpu_ids):
    return {gpu: [r["id"] for r in rows[index::len(gpu_ids)]]
            for index, gpu in enumerate(gpu_ids)}


def shard_receipt(parent, gpu, ids):
    return {"format": read_json(parent / "run.json")["format"],
            "parent_run_sha256": digest(parent / "run.json"), "gpu": gpu, "case_ids": ids}


def read_assignments(parent, rows):
    receipt = read_json(parent / "run.json")
    gpu_ids = parse_gpu_ids(receipt["gpu"])
    assignments = read_json(parent / "shard_assignments.json")
    require(len(gpu_ids) > 1 and assignments == shard_assignments(rows, gpu_ids),
            "GPU assignments differ from the saved run. Check the split and GPU list.")
    return assignments


def collect_records(parent, rows):
    """Check shard ownership before accepting results for the full benchmark."""
    if not (parent / "shard_assignments.json").exists():
        if (parent / "run.json").exists():
            require(len(parse_gpu_ids(read_json(parent / "run.json")["gpu"])) == 1,
                    "Missing GPU assignments. Resume with the original command.")
        return [load_record(parent, row) for row in rows]
    require(not any(parent.glob("cases/*/*/result.json")), "Cannot mix serial and parallel results")
    locations = {}
    for gpu, ids in read_assignments(parent, rows).items():
        child = parent / "shards" / f"gpu-{gpu}"
        if (child / "run.json").exists():
            require(read_json(child / "run.json") == shard_receipt(parent, gpu, ids),
                    f"Worker receipt changed for GPU {gpu}")
        else:
            require(not any(child.glob("cases/*/*/result.json")), "Shard results have no receipt")
        seen = set()
        for path in child.glob("cases/*/*/result.json"):
            ident = read_json(path)["id"]
            require(ident in ids and ident not in seen, f"Duplicate or unassigned shard output: {ident}")
            seen.add(ident)
        locations.update({ident: child for ident in ids})
    return [load_record(locations[row["id"]], row) for row in rows]


@contextmanager
def run_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".runner.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another runner is active in {directory}") from error
        yield lock.fileno()


def run_worker(args, scenarios):
    """Use the parent's prepared manifest and execute only this GPU's assignment."""
    require(args.command == "run" and args.parent_lock_fd is not None,
            "Only the coordinator can start a worker")
    parent = args.run_dir
    actual, expected = os.fstat(args.parent_lock_fd), (parent / ".runner.lock").stat()
    require((actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino), "Invalid parent lock")
    fcntl.flock(args.parent_lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    receipt = read_json(parent / "run.json")
    require(receipt["format"] == args.format and str(args.data_root) == receipt["data_root"],
            "Worker split or data root differs from the parent run")
    require(str(args.launcher) == receipt["launcher"] and model_environment() == receipt["model_environment"],
            "Worker launcher or environment differs from the parent run")
    require(not check_hashes(receipt["inputs_sha256"]), "Runtime inputs changed after preparation")
    rows = scenarios.load_rows(parent)
    assignments = read_assignments(parent, rows)
    require(args.gpu in assignments, "Worker GPU is absent from the assignments")
    ids = assignments[args.gpu]
    args.run_dir = parent / "shards" / f"gpu-{args.gpu}"
    with run_lock(args.run_dir):
        require(read_json(args.run_dir / "run.json") == shard_receipt(parent, args.gpu, ids),
                f"Worker receipt changed for GPU {args.gpu}")
        lookup = {row["id"]: row for row in rows}
        return run_cases(args, [lookup[ident] for ident in ids], Path(receipt["prepared"]))


def stop_children(children):
    """Ask only owned child sessions to unwind and clean their own attempts."""
    for process in children:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
    for process in children:
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def run_parallel(args, rows, update):
    assignments = shard_assignments(rows, args.gpu_ids)
    json_once(args.run_dir / "shard_assignments.json", assignments)
    shard_root = args.run_dir / "shards"
    # Validate existing outputs before writing worker receipts, even on a partial resume.
    records = update()
    completed = {record["id"] for record in records if record["state"] == "completed"}
    children, logs = [], []
    try:
        for gpu, ids in assignments.items():
            if completed.issuperset(ids):
                continue
            child = shard_root / f"gpu-{gpu}"
            child.mkdir(parents=True, exist_ok=True)
            json_once(child / "run.json", shard_receipt(args.run_dir, gpu, ids))
            log = (shard_root / f"gpu-{gpu}.log").open("a")
            logs.append(log)
            command = [sys.executable, "-u", str(RUNNER), "run", "--worker", "--split", args.split,
                       "--data-root", str(args.data_root), "--gpu", gpu,
                       "--run-dir", str(args.run_dir), "--launcher", str(args.launcher),
                       "--parent-lock-fd", str(args.parent_lock_fd),
                       "--timeout", str(args.timeout), "--max-consecutive-errors", str(args.max_consecutive_errors)]
            children.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True, pass_fds=(args.parent_lock_fd,)))
            print(f"GPU {gpu}: {len(ids)} assigned cases, log {log.name}", flush=True)
        while any(process.poll() is None for process in children):
            require(all(process.poll() in (None, 0, 2) for process in children),
                    "A worker failed. Check shards/gpu-*.log and resume the same run.")
            time.sleep(5)
            update()
        require(all(process.returncode in (0, 2) for process in children),
                "A worker failed. Check shards/gpu-*.log and resume the same run.")
    finally:
        stop_children(children)
        for log in logs:
            log.close()


def evaluate(args, rows, prepared):
    def update():
        records = collect_records(args.run_dir, rows)
        summarize(args.run_dir, rows, records)
        return records

    if args.command == "run":
        try:
            if len(args.gpu_ids) > 1:
                run_parallel(args, rows, update)
            else:
                records = collect_records(args.run_dir, rows)
                indices = {row["id"]: i for i, row in enumerate(rows)}

                def on_result(result):
                    records[indices[result["id"]]] = result
                    summarize(args.run_dir, rows, records)

                run_cases(args, rows, prepared, on_result)
        finally:
            records = update()
    else:
        records = update()
    return 0 if all(record["state"] == "completed" for record in records) else 2


def main(argv=None):
    args = parse_runner_args(argv)
    scenarios = SCENARIO_SETS[args.split]
    args.format = f"lagym-hugsim-{scenarios.size}-v2"
    if args.worker:
        return run_worker(args, scenarios)
    if args.command == "summary":
        require(args.run_dir.is_dir(), "Run directory does not exist")
    with run_lock(args.run_dir) as args.parent_lock_fd:
        if args.command == "summary":
            rows, prepared = scenarios.load_rows(args.run_dir), None
        else:
            rows, prepared, inputs = scenarios.prepare(args)
            freeze_runtime(args, rows, prepared, inputs)
        return evaluate(args, rows, prepared)


def cli():
    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, yaml.YAMLError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
    except KeyboardInterrupt:
        print("Interrupted. Repeat the same command to resume.", file=sys.stderr)
        raise SystemExit(130)


if __name__ == "__main__":
    if sys.argv[1:2] == ["_entry"]:
        entrypoint(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
    else:
        cli()
