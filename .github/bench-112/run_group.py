"""Run one group of colony bench runs side by side on a CI runner.

    python run_group.py --matrix    print the job matrix of plan.json for the workflow
    python run_group.py <index>     run group <index>; one JSON line per finished run goes to rows.jsonl
"""
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PLAN = json.loads((HERE / "plan.json").read_text(encoding="utf-8"))["groups"]

if sys.argv[1] == "--matrix":
    include = [{"idx": i, "name": g["name"], "python": g["python"], "os": g.get("os", "ubuntu-latest")} for i, g in enumerate(PLAN)]
    print("matrix=" + json.dumps({"include": include}))
    sys.exit(0)

group = PLAN[int(sys.argv[1])]
cpu = ""
try:
    cpu = next(ln.split(":", 1)[1].strip() for ln in open("/proc/cpuinfo") if ln.startswith("model name"))
except (OSError, StopIteration):
    pass
pypy = ".".join(map(str, sys.pypy_version_info[:3])) if hasattr(sys, "pypy_version_info") else ""
where = {"cpu": cpu or platform.processor(), "nproc": os.cpu_count(), "system": platform.system(), "pypy": pypy,
         "python": platform.python_implementation() + " " + platform.python_version(),
         "side_by_side": len(group["runs"]), "group": group["name"]}
print("runner", json.dumps(where), flush=True)

env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", BENCH_FAST="1", PYTHONHASHSEED="0")
started = time.time()
live = {}
for n, run in enumerate(group["runs"]):
    out, err = open(f"out{n}.txt", "w+", encoding="utf-8"), open(f"err{n}.txt", "w+", encoding="utf-8")
    script = ROOT / run.get("script", "tools/bench_issue_112_colony.py")
    proc = subprocess.Popen([sys.executable, str(script), *run["args"]], stdin=subprocess.DEVNULL, stdout=out, stderr=err,
                            env=dict(env, CLOCK_PROBE_OUT=f"clock_probe_{n}.json"), cwd=str(ROOT))
    live[n] = (run, proc, out, err)
    print("started", run["tag"], flush=True)

failed = 0
beat = time.time()
with open("rows.jsonl", "a", encoding="utf-8") as rows:
    while live:
        time.sleep(5)
        if time.time() - beat >= 600:
            beat = time.time()
            print(f"running {len(live)} for {int(beat - started)} s", flush=True)
        for n in list(live):
            run, proc, out, err = live[n]
            if proc.poll() is None:
                continue
            del live[n]
            wall = round(time.time() - started, 1)
            out.seek(0)
            err.seek(0)
            lines = [ln for ln in out.read().splitlines() if ln.startswith("{")]
            if proc.returncode != 0 or not lines:
                failed += 1
                row = {"error": err.read()[-1500:], "rc": proc.returncode}
            else:
                row = json.loads(lines[-1])
            row.update(tag=run["tag"], wall_s=wall, ci=where)
            rows.write(json.dumps(row) + "\n")
            rows.flush()
            short = {k: v for k, v in row.items() if k not in ("samples", "cortex_removed", "cortex_night_runs", "ci")}
            print("done", json.dumps(short), flush=True)
sys.exit(1 if failed else 0)
