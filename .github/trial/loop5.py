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
    if os.environ.get("KEEP_MEAL") == "1":  # the held walk and the held drink are not cut at 0.90 either
        inner_reason = A._hold_interrupt_reason
        def reason(self, events):
            found = inner_reason(self, events)
            wake = clamp(float(self.wakefulness.wakefulness), 0.0, 1.0)
            if found == "forced_sleep" and self._wake_for_meal and wake < limit:
                return self._drive_interrupt_reason(str(self.current_action or ""), clamp(self.hunger, 0.0, 1.0), clamp(self.thirst, 0.0, 1.0), float(self.action_hold_interrupt_threshold))
            return found
        A._hold_interrupt_reason = reason
if os.environ.get("RECOVERY") == "exp":
    # Process S falls in proportion to itself (two-process model). The rate is set so that the usual bout, 0.70 -> 0.49, lasts as long as now.
    import math, time
    W = type(A(sex="F", agent_id="probe", rng_seed=1).wakefulness)
    K = math.log(0.70 / 0.49) / 0.21
    def update_sleeping(self, elapsed_seconds=None):
        if elapsed_seconds is None:
            now = time.time(); elapsed_seconds = max(0.0, now - self.last_update_ts); self.last_update_ts = now
        if elapsed_seconds <= 0: return self._wakefulness
        self.total_sleep_time += elapsed_seconds; self._advance_circadian_time(elapsed_seconds)
        self._wakefulness = self._clamp(self._wakefulness * math.exp(-elapsed_seconds * self.recovery_rate * K))
        return self._wakefulness
    W.update_sleeping = update_sleeping
    _make_deterministic(seed)
animals = {}; CLOCK = [0.0]; minutes_log = []; tally = {}
R = bench.SimulationRunner; inner_tick, inner_refill = R.tick, R._maybe_refill_resources
if os.environ.get("PLENTY") == "1":  # the bowls never run dry
    def refill(self): self.resources.food_pellets = self.resources.hay = self.resources.water = 1.0
    R._maybe_refill_resources = refill
def tick(self, dt):
    CLOCK[0] = self.sim_time; x = inner_tick(self, dt); u = self.resources
    tally["n"] = tally.get("n", 0) + 1; tally["food_dry"] = tally.get("food_dry", 0) + (u.food_pellets + u.hay <= 1e-9); tally["water_dry"] = tally.get("water_dry", 0) + (u.water <= 1e-9)
    if tally["n"] == 600:
        g = self.agents; hi = [a for a in g if a.wakefulness.wakefulness >= 0.895]
        minutes_log.append([round(self.sim_time / 60), len(g), round(u.food_pellets + u.hay, 3), round(u.water, 3), round(tally["food_dry"] / 10), round(tally["water_dry"] / 10), sum(a.hunger >= ca.HUNGER_CRITICAL_THRESHOLD for a in g), sum(a.thirst >= ca.THIRST_CRITICAL_THRESHOLD for a in g), sum(bool(a.is_sleeping) for a in g), len(hi), sum(a.hunger >= ca.HUNGER_CRITICAL_THRESHOLD or a.thirst >= ca.THIRST_CRITICAL_THRESHOLD for a in hi)])
        tally.clear()
    return x
R.tick = tick
inner = A._sim_step_body
def step(self, dt):
    t0, h0 = self.thirst, self.hunger
    r = inner(self, dt)
    q = animals.setdefault(self.agent_id, dict(ticks=0, critical_need_s=0.0, stuck_s=0.0, longest_s=0.0, longest_from=None, run=0.0, travel_drops=0, travel=None, s_max=0.0, energy_min=1.0, meals=0))
    s = float(self.wakefulness.wakefulness); need = self.thirst >= ca.THIRST_CRITICAL_THRESHOLD or self.hunger >= ca.HUNGER_CRITICAL_THRESHOLD
    fed = self.thirst < t0 - 1e-9 or self.hunger < h0 - 1e-9
    q["ticks"] += 1; q["meals"] += fed and not q.get("fed", False); q["fed"] = fed; q["s_end"] = s; q["critical_need_s"] += need * dt; q["s_max"] = max(q["s_max"], s); q["energy_min"] = min(q["energy_min"], float(self.energy))
    if need and 0.895 <= s <= 0.905 and not fed:
        if q["run"] == 0.0:
            u = self.resources; q["start"] = self.sim_time; q["now_at"] = [round(CLOCK[0] / 60, 2), round(self.thirst, 2), round(self.hunger, 2), round(u.food_pellets, 3), round(u.hay, 3), round(u.water, 3)]
        q["run"] += dt; q["stuck_s"] += dt
        if q["run"] > q["longest_s"]: q["longest_s"], q["longest_from"], q["at"] = q["run"], q["start"], q["now_at"]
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
    for k in ("run", "travel", "start", "fed", "now_at"): q.pop(k, None)
    for k, v in q.items():
        if isinstance(v, float): q[k] = round(v, 4)
keep = {k: row.get(k) for k in ("digest", "births", "deaths", "mean_stress")}
json.dump(dict(seed=seed, minutes=minutes, limit=limit, **keep, minutes_log=minutes_log, animals=animals), open(out, "w"))
worst = sorted(((q["longest_s"], a) for a, q in animals.items()), reverse=True)[:3]
print(json.dumps(dict(seed=seed, limit=limit, **keep, animals=len(animals), stuck_over_60s=sum(q["longest_s"] >= 60 for q in animals.values()), stuck_min=round(sum(q["stuck_s"] for q in animals.values()) / 60, 1), worst=worst)))
