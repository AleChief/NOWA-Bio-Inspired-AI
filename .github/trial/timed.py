"""timed.py ROOT SEED MINUTES LABEL: the colony bench of ROOT with wall timers on the functions that loop over pairs of animals"""
import contextlib, io, json, os, platform, sys, time
from pathlib import Path
root, seed, minutes, label = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3], sys.argv[4]
assert os.environ.get("PYTHONHASHSEED") == "0"
sys.path.insert(0, str(root / "tools"))
import bench_issue_112_colony as colony
clock = time.perf_counter
TIMES = {}
def timed(owner, name):
    inner = getattr(owner, name); row = TIMES.setdefault(name if name != "__init__" else owner.__name__, [0, 0.0])
    def wrapper(*a, **kw):
        start = clock()
        try: return inner(*a, **kw)
        finally: row[1] += clock() - start; row[0] += 1
    setattr(owner, name, wrapper)
apply = colony.apply_cortex_settings
def install(settings):
    import colony_swarm_bridge, colony_agent, simulation_runner, zone_snapshot, swarm, agent
    for module in (colony_swarm_bridge, colony_agent, simulation_runner, swarm): assert Path(module.__file__).resolve().is_relative_to(root), module.__file__
    animal = colony_agent.ChinchillaAgent
    timed(colony_swarm_bridge.ColonySwarmBridge, "sync_positions"); timed(colony_swarm_bridge.ColonySwarmBridge, "check_reproduction")
    timed(swarm.SwarmEnvironment, "move_agent"); timed(zone_snapshot.ZoneSnapshot, "__init__"); timed(simulation_runner.SimulationRunner, "_turn_order")
    for name in ("_age_step", "_apply_reproduction", "_apply_mortality", "_perceive", "_perception_candidates", "_compute_conflict", "_build_context_events", "_advance_autonomous_body", "_sim_step_body", "step", "sleep"): timed(animal, name)
    return apply(settings)
colony.apply_cortex_settings = install
out = io.StringIO(); start = clock()
with contextlib.redirect_stdout(out): rc = colony.main(["--root", str(root), "--seed", seed, "--minutes", minutes])
wall = clock() - start; row = json.loads(out.getvalue().strip().splitlines()[-1]); assert rc == 0
keep = {k: row[k] for k in ("seed", "minutes", "digest", "births", "deaths")}
keep.update(tree=label, population=row["samples"][-1]["population"] if row["samples"] else None, wall_s=round(wall, 1), times={k: [v[0], round(v[1], 2)] for k, v in TIMES.items()}, python=platform.python_version(), impl=platform.python_implementation())
print("ROW " + json.dumps(keep), flush=True)
