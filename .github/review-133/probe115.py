"""Independent behaviour probe for issue #115 on a given source tree.

Scripted world: contexts c0..c2, actions eat/rest/wait; rest in c0 pays 0 now
and 0.8 on the next step of the same trajectory. A trajectory ends every 40
steps. Episodes are stored the normal way (step(decision_only=True) and
commit_executed_transition). Simulated clock, every generator seeded.

Modes: "natural" (nothing writes next_experience) and "linked" (each stored
episode gets next_experience = next episode of its trajectory, the control of
the issue). Output: one JSON row per seed and mode.
"""
import argparse
import json
import os
import platform
import random
import sys
import time
from pathlib import Path as FsPath

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--tree", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--seeds", default="5,11,23")
ap.add_argument("--decisions", type=int, default=400)
args = ap.parse_args()
OUT = FsPath(args.out).resolve()
ROOT = FsPath(args.root).resolve()
sys.path.insert(0, str(ROOT / "src"))

_clock = {"t": 1.8e9}
time.time = lambda: _clock["t"]

from agent import Agent  # noqa: E402
from hippocampus import NOWAHippocampus  # noqa: E402
from intent_memory import IntentMemory  # noqa: E402
from selector import ActionSelector  # noqa: E402
from sleep import SleepManager  # noqa: E402

try:
    from cortex import CortexMemory  # noqa: E402
except ImportError:
    from sleep import CortexMemory  # noqa: E402

ACTIONS = ("eat", "rest", "wait")
CONTEXTS = ("c0", "c1", "c2")
BASE = {
    "c0": {"eat": 0.2, "rest": 0.0, "wait": 0.1},
    "c1": {"eat": 0.1, "rest": 0.05, "wait": 0.15},
    "c2": {"eat": 0.05, "rest": 0.1, "wait": 0.0},
}
TRAJ_LEN = 40
DEPTHS = (1, 2, 3, 4, 5, 6)
GAMMAS = (0.0, 0.5, 0.95, 0.999)


def build(seed):
    random.seed(seed)
    hip = NOWAHippocampus(max_experiences=5000)
    cortex = CortexMemory()
    intent = IntentMemory()
    sleep = SleepManager(hip, cortex, intent)
    sleep._rng.seed(seed)
    selector = ActionSelector(actions=list(ACTIONS))
    agent = Agent(hip, cortex, selector, sleep, intent, rng_seed=seed)
    for action in ACTIONS:
        agent.register_action_channel(action, go_weight=0.4, nogo_weight=0.4, habit_strength=0.1)
    return agent


def force_deliberative(**_kwargs):
    return {
        "decision_mode": "DELIBERATIVE",
        "global_uncertainty": 0.0,
        "global_uncertainty_raw": 0.0,
        "uncertainty_ema": 0.0,
        "policy_temperature": 0.35,
        "policy_reliability": 0.9,
    }


def live(agent, seed, mode, decisions, ctx_of, forced_depth=None):
    """Run the agent in the scripted world; returns decided actions and stats."""
    world = random.Random(seed * 1000 + 7)
    if forced_depth is not None:
        agent.imagination_enabled = False
        agent.planning_rollout_depth = int(forced_depth)
        agent.planning_uncertainty_depth_gain = 0.0
        agent.decision_arbitrator.arbitrate = force_deliberative
    prev = None  # (ctx, action, traj_step) of the previous step in this trajectory
    last_in_traj = None
    out = []
    planner_calls = 0
    bias_applied = 0
    links = 0
    for i in range(decisions):
        _clock["t"] += 1.5
        ctx = CONTEXTS[world.randrange(3)]
        decided = agent.step(context_events=[ctx], reward=None, decision_only=True, dt=1.5)
        action = decided if decided in ACTIONS else ACTIONS[world.randrange(3)]
        snap = dict(getattr(agent, "_last_decision_arbitration_output", {}) or {})
        if snap.get("decision_mode") == "DELIBERATIVE":
            planner_calls += 1
            if snap.get("planning_bias_applied"):
                bias_applied += 1
        reward = BASE[ctx][action]
        if prev == ("c0", "rest"):
            reward += 0.8
        terminal = (i + 1) % TRAJ_LEN == 0
        agent.commit_executed_transition(
            action=action, reward=reward, context_events=[ctx],
            decided_action=decided or None, terminal=terminal, dt=1.5,
        )
        stored = agent.hippocampus.experiences[-1]
        ctx_of[id(stored)] = ctx
        if mode == "linked" and last_in_traj is not None:
            last_in_traj.next_experience = stored
            links += 1
        last_in_traj = None if terminal else stored
        prev = None if terminal else (ctx, action)
        out.append(str(decided))
    return out, {"planner_calls": planner_calls, "bias_applied": bias_applied, "links": links}


def pressures_key(p):
    return tuple(sorted((k, round(float(v), 12)) for k, v in p.items()))


def run_seed(seed, mode):
    _clock["t"] = 1.8e9
    agent = build(seed)
    ctx_of = {}
    decided, stats = live(agent, seed, mode, args.decisions, ctx_of)
    exps = list(agent.hippocampus.experiences)
    row = {
        "tree": args.tree, "seed": seed, "mode": mode,
        "python": platform.python_implementation() + " " + platform.python_version(),
        "os": platform.system(),
        "episodes": len(exps),
        "with_next_experience": sum(1 for e in exps if getattr(e, "next_experience", None) is not None),
        "with_trajectory_id": sum(1 for e in exps if getattr(e, "trajectory_id", None)),
        "links_written": stats["links"],
        "natural_planner_calls": stats["planner_calls"],
    }
    # Step 2: _estimate_rollout_value per (context, action) over depth x gamma.
    window = exps[-max(16, int(agent.planning_memory_scan)):]
    step2_cases = 0
    step2_varying = 0
    step2_values = {}
    for ctx in CONTEXTS:
        for action in ACTIONS:
            cand = [e for e in window
                    if ctx_of.get(id(e)) == ctx
                    and str(agent._extract_action_id_from_experience(e)) == action]
            if not cand:
                continue
            step2_cases += 1
            vals = {}
            for d in DEPTHS:
                for g in GAMMAS:
                    vals[f"{d}/{g}"] = round(agent._estimate_rollout_value(action, cand, depth=d, gamma=g), 12)
            step2_values[f"{ctx}/{action}"] = vals
            if len(set(vals.values())) > 1:
                step2_varying += 1
    row["step2_cases"] = step2_cases
    row["step2_varying"] = step2_varying
    row["step2_values"] = step2_values
    # Step 3: _apply_deliberative_planning, imagination off/on, base depth 1/3/6.
    for imag in (False, True):
        cases = 0
        differ = 0
        for ctx in CONTEXTS:
            for unc in (0.0, 1.0):
                keys = []
                for base in (1, 3, 6):
                    agent.imagination_enabled = imag
                    agent.planning_rollout_depth = base
                    st = random.getstate()
                    random.seed(seed + base)
                    planned, _meta = agent._apply_deliberative_planning(
                        pressure_vector={a: 0.5 for a in ACTIONS},
                        context_events=[ctx], intensity=1.0, novelty=0.0, conflict=0.0,
                        decision_state={"global_uncertainty": unc},
                    )
                    random.setstate(st)
                    keys.append(pressures_key(planned))
                cases += 1
                if len(set(keys)) > 1:
                    differ += 1
        row[f"step3_imag_{'on' if imag else 'off'}_cases"] = cases
        row[f"step3_imag_{'on' if imag else 'off'}_differ"] = differ
    # Step 4: whole forced-deliberative runs, imagination off, base depth 1 vs 6.
    runs = {}
    for depth in (1, 6):
        _clock["t"] = 1.8e9
        a = build(seed)
        d, st = live(a, seed, mode, args.decisions, {}, forced_depth=depth)
        runs[depth] = (d, st)
    d1, d6 = runs[1][0], runs[6][0]
    row["step4_planner_calls"] = [runs[1][1]["planner_calls"], runs[6][1]["planner_calls"]]
    row["step4_bias_applied"] = [runs[1][1]["bias_applied"], runs[6][1]["bias_applied"]]
    row["step4_differ_1_vs_6"] = sum(1 for x, y in zip(d1, d6) if x != y)
    row["step4_decisions_depth1"] = "".join(x[0] for x in d1)
    row["step4_decisions_depth6"] = "".join(x[0] for x in d6)
    row["natural_decisions"] = "".join(x[0] for x in decided)
    return row


OUT.parent.mkdir(parents=True, exist_ok=True)
os.chdir(OUT.parent)
with OUT.open("w", encoding="utf-8") as fh:
    for seed in [int(s) for s in args.seeds.split(",")]:
        for mode in ("natural", "linked"):
            r = run_seed(seed, mode)
            fh.write(json.dumps(r) + "\n")
            brief = {k: v for k, v in r.items() if not k.startswith(("step2_values", "step4_decisions", "natural_decisions"))}
            print("ROW", json.dumps(brief), flush=True)
