"""Colony bench of --root with wall timers on the two functions. Usage: timed.py ROOT SEED MINUTES LABEL"""
import contextlib, io, json, os, platform, sys, time
from pathlib import Path

root, seed, minutes, label = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3], sys.argv[4]
assert os.environ.get("PYTHONHASHSEED") == "0"
sys.path.insert(0, str(Path("bench/tools").resolve()))
import bench_issue_112_colony as colony  # the bench of main for every tree: it has --no-offset-cache

TIMES = {}
clock = time.perf_counter


def timed(owner, name):
    inner = getattr(owner, name)
    row = TIMES.setdefault(f"{owner.__name__}.{name}", {"calls": 0, "s": 0.0, "max_len_9": 0})

    def wrapper(*a, **kw):
        start = clock()
        try:
            return inner(*a, **kw)
        finally:
            row["s"] += clock() - start
            row["calls"] += 1
            row["max_len_9"] += kw.get("max_len") == 9
    setattr(owner, name, wrapper)


apply = colony.apply_cortex_settings


def install(settings):  # main() calls this once, after the modules of the tree are imported
    import sleep, colony_swarm_bridge, agent
    assert Path(sleep.__file__).resolve().is_relative_to(root), sleep.__file__
    assert Path(colony_swarm_bridge.__file__).resolve().is_relative_to(root), colony_swarm_bridge.__file__
    timed(sleep.SleepManager, "_form_chains_from_recent")
    timed(colony_swarm_bridge.ColonySwarmBridge, "sync_positions")
    timed(agent.Agent, "sleep")
    return apply(settings)


colony.apply_cortex_settings = install
out = io.StringIO()
start = clock()
with contextlib.redirect_stdout(out):
    rc = colony.main(["--root", str(root), "--seed", seed, "--minutes", minutes, "--no-offset-cache"])
wall = clock() - start
row = json.loads(out.getvalue().strip().splitlines()[-1])
assert rc == 0 and row["offset_cache"] is False
keep = {k: row[k] for k in ("seed", "minutes", "digest", "births", "deaths", "mean_stress", "min_population")}
keep.update(tree=label, population=row["samples"][-1]["population"] if row["samples"] else None, wall_s=round(wall, 1), times=TIMES,
            python=platform.python_version(), impl=platform.python_implementation(), os=platform.platform(),
            pypy=".".join(map(str, getattr(sys, "pypy_version_info", ())[:3])),
            cpu=next((l.split(":")[1].strip() for l in (open("/proc/cpuinfo") if os.path.exists("/proc/cpuinfo") else ()) if l.startswith("model name")), ""))
print("ROW " + json.dumps(keep), flush=True)
Path("row.json").write_text(json.dumps(keep) + "\n")
