"""P06b: time three V2 folds together, then resume the frozen M6 roster."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_final_evaluation import PILOT, fit_job, fit_status, read_json, run_key
from src.training.final_protocol import FINAL_PROTOCOL, load_freeze
from src.training.sanity import sha, write_json


WORKERS = 3
LIMIT_SECONDS = 8 * 3600
FIRST_BATCH = [run_key("e8", 0, fold) for fold in (2, 3, 4)]


def timestamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def timed_job(key, entry, ledger):
    record = dict(id=key, method=entry["method"], seed=entry["seed"], fold=entry["fold"],
                  pid=os.getpid(), started=timestamp(), config_sha256=entry["config_sha256"])
    write_json(ledger/f"{key}.start.json", record)
    row = fit_job(entry)
    write_json(ledger/f"{key}.done.json", dict(**record, finished=timestamp(),
                                             wall_seconds=row["wall_seconds"],
                                             checkpoint_sha256=row["checkpoint_sha256"]))
    return row


def run_batch(pool, keys, runs, ledger, done):
    pending = {pool.submit(timed_job, key, runs[key], ledger):key for key in keys}
    try:
        for future in as_completed(pending):
            key = pending[future]
            row = future.result()
            done[key] = row
            print(f"{len(done)}/{len(runs)} {key}: {row['wall_seconds']:.1f}s", flush=True)
    except BaseException:
        for future in pending:
            future.cancel()
        raise


def main():
    frozen = load_freeze()
    out = ROOT/frozen["output_dir"]
    runs = frozen["runs"]
    pilot = read_json(out/"pilot.json")
    done = {PILOT:fit_status(runs[PILOT])}
    if done[PILOT] != pilot["pilot"] or len(runs) != 120 or (out/"holdout_ready.json").exists():
        raise ValueError("Inconsistent pilot or roster, or holdout already opened")
    ledger = out/"parallel_ledger"
    ledger.mkdir(exist_ok=True)
    decision = out/"parallel_timing.json"
    pilot_seconds = pilot["pilot"]["wall_seconds"]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        if not decision.exists():
            first_start = timestamp()
            run_batch(pool, FIRST_BATCH, runs, ledger, done)
            seconds = time.perf_counter()-started
            processes = {read_json(ledger/f"{key}.done.json")["pid"] for key in FIRST_BATCH}
            if len(processes) != WORKERS:
                raise RuntimeError("First parallel timing requires three distinct workers")
            batches_left = math.ceil((len(runs)-len(done))/WORKERS)
            elapsed = pilot_seconds+seconds
            estimate = elapsed+batches_left*seconds
            write_json(decision, dict(
                started=first_start, finished=timestamp(), processes=WORKERS,
                first_batch=FIRST_BATCH, batch_seconds=seconds, pilot_seconds=pilot_seconds,
                used_seconds=elapsed, remaining_batches=batches_left, projected_seconds=estimate,
                limit_seconds=LIMIT_SECONDS, accepted=estimate <= LIMIT_SECONDS,
                freeze_sha256=sha(FINAL_PROTOCOL), pilot_sha256=sha(out/"pilot.json"),
                scheduler_sha256=sha(__file__),
            ))
        timing = read_json(decision)
        if (timing["freeze_sha256"] != sha(FINAL_PROTOCOL) or timing["pilot_sha256"] != sha(out/"pilot.json")
                or timing["scheduler_sha256"] != sha(__file__)):
            raise ValueError("P06b provenance mismatch")
        print(f"Three-fold batch {timing['batch_seconds']:.2f}s, "
              f"projected wall time {timing['projected_seconds']/3600:.2f}h", flush=True)
        if not timing["accepted"] or timing["projected_seconds"] > LIMIT_SECONDS:
            raise SystemExit("STOP: P06b projection exceeds eight hours")
        for key, entry in runs.items():
            if key != PILOT and (ledger/f"{key}.done.json").exists():
                done[key] = fit_status(entry)
        remaining = [key for key in runs if key not in done]
        run_batch(pool, remaining, runs, ledger, done)
    if set(done) != set(runs):
        raise ValueError("Incomplete V2 roster")
    for key, row in done.items():
        if fit_status(runs[key]) != row:
            raise ValueError(f"Result mismatch: {key}")
    write_json(out/"v2_development_index.json", {key:done[key] for key in runs})
    write_json(out/"development_timing.json", dict(
        processes=WORKERS, session_seconds=time.perf_counter()-started, finished=timestamp(),
        serial_pilot_seconds=pilot_seconds, total_job_seconds=sum(r["wall_seconds"] for r in done.values()),
    ))


if __name__ == "__main__":
    main()
