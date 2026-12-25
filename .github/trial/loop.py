"""loop.py ROOT SEED MINUTES OUT [LIMIT]: how long the animals of the colony stand at critical sleep pressure with a critical need unmet.
With LIMIT an animal that is awake for a meal stays awake until Process S reaches LIMIT instead of 0.90."""
import json, os, random, sys, tempfile
assert os.environ.get("PYTHONHASHSEED") == "0"
root, seed, minutes, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
limit = float(sys.argv[5]) if len(sys.argv) > 5 else None
sys.path[:0] = [root + "/tools", root + "/src"]
import logging; logging.disable(logging.WARNING)
import bench_issue_28_colony as bench
from bench_issue_112_colony import _make_deterministic
from genome import GenomeVector
_make_deterministic(seed)
A = bench.ChinchillaAgent
ca = sys.modules[A.__module__]
if limit is not None:
    clamp = ca._clamp
    def must_wake(self):
        thirst, hunger = clamp(self.thirst, 0.0, 1.0), clamp(self.hunger, 0.0, 1.0)
        wake = clamp(float(self.wakefulness.wakefulness), 0.0, 1.0)
        line = limit if self._wake_for_meal else ca.SLEEP_CRITICAL_THRESHOLD
        if (thirst >= ca.THIRST_NEED_THRESHOLD or hunger >= ca.HUNGER_NEED_THRESHOLD) and wake < line:
            self._wake_for_meal = True
            return True
        if not self._wake_for_meal:
            return False
        if wake >= line:
            self._wake_for_meal = False
            return False
        if (not self._needs_eat_action()) and (not self._needs_drink_action()):
            self._wake_for_meal = False
            return False
        return True
    A._must_wake_to_drink_or_eat = must_wake
animals = {}
inner = A._sim_step_body
def step(self, dt):
    t0, h0 = self.thirst, self.hunger
    r = inner(self, dt)
    q = animals.setdefault(self.agent_id, dict(ticks=0, critical_need_s=0.0, stuck_s=0.0, longest_s=0.0, longest_from=None, run=0.0, travel_drops=0, travel=None, s_max=0.0, energy_min=1.0, meals=0))
    s = float(self.wakefulness.wakefulness); need = self.thirst >= ca.THIRST_CRITICAL_THRESHOLD or self.hunger >= ca.HUNGER_CRITICAL_THRESHOLD
    fed = self.thirst < t0 - 0.05 or self.hunger < h0 - 0.05
    q["ticks"] += 1; q["meals"] += fed; q["critical_need_s"] += need * dt; q["s_max"] = max(q["s_max"], s); q["energy_min"] = min(q["energy_min"], float(self.energy))
    if need and 0.895 <= s <= 0.905 and not fed:
        if q["run"] == 0.0: q["start"] = self.sim_time
        q["run"] += dt; q["stuck_s"] += dt
        if q["run"] > q["longest_s"]: q["longest_s"], q["longest_from"] = q["run"], q["start"]
    else: q["run"] = 0.0
    q["travel_drops"] += q["travel"] is not None and self._travel_action is None and not fed; q["travel"] = self._travel_action
    return r
A._sim_step_body = step
def founder(*a, **kw):
    kw.setdefault("genome", GenomeVector.random(random.Random(int(kw.get("rng_seed", 0)) + 500_000)))
    return A(*a, **kw)
bench.ChinchillaAgent = founder
with tempfile.TemporaryDirectory() as d: row = bench.run(seed, 12, minutes, d, sim_clock=True)
for q in animals.values():
    for k in ("run", "travel", "start"): q.pop(k, None)
    for k, v in q.items():
        if isinstance(v, float): q[k] = round(v, 4)
keep = {k: row.get(k) for k in ("digest", "births", "deaths", "mean_stress")}
json.dump(dict(seed=seed, minutes=minutes, limit=limit, **keep, animals=animals), open(out, "w"))
worst = sorted(((q["longest_s"], a) for a, q in animals.items()), reverse=True)[:3]
print(json.dumps(dict(seed=seed, limit=limit, **keep, animals=len(animals), stuck_over_60s=sum(q["longest_s"] >= 60 for q in animals.values()), stuck_min=round(sum(q["stuck_s"] for q in animals.values()) / 60, 1), worst=worst)))
