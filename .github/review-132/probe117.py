"""Issue #117 / PR #132 probe: does a loaded agent continue like the uninterrupted one?

Method of the issue #117 behaviour section: the #85 contingency task as tools/bench_issue_86.py drives it,
300 decisions, save, then 800 more. Simulated clock, PYTHONHASHSEED=0, every random.Random reachable from the
agent reseeded before the 300 and before the 800.

Arms after the save:
  O   the original agent continues in memory
  L1  plain core load into a fresh agent of the same genome
  L2  the same again (control: must equal L1)
  X   plain core load into a fresh agent of another genome
  S   sandbox save_checkpoint -> restore_agent into a fresh agent of another genome
  SS  sandbox restore into a fresh agent of the same genome

Usage: python probe117.py --root <tree> --genomes 101,102,default --streams A,B --pre 300 --post 800 --out rows.jsonl
"""
import argparse, json, os, sys, time, zlib, random, tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--genomes", default="101,102,103,104,105,default")
ap.add_argument("--streams", default="A,B")
ap.add_argument("--pre", type=int, default=300)
ap.add_argument("--post", type=int, default=800)
ap.add_argument("--arms", default="L1,L2,X,S,SS")
ap.add_argument("--out", default=None)
args = ap.parse_args()

T0 = 1_800_000_000.0
_clock = [T0]
time.time = lambda: _clock[0]

ROOT = Path(args.root).resolve()
for p in (ROOT / "src", ROOT / "Demo" / "Virtual company" / "src"):
    sys.path.insert(0, str(p))
OUT = Path(args.out).resolve() if args.out else None
os.chdir(tempfile.mkdtemp(prefix="probe117_"))

from agent_factory import AgentConfig, AgentFactory  # noqa: E402
from genome import GenomeVector  # noqa: E402
from storage import AgentStorage  # noqa: E402
from learning_guard import initializing  # noqa: E402
try:
    from nowa_sandbox.sandbox_checkpoint import save_checkpoint, load_checkpoint, restore_agent  # noqa: E402
    from nowa_sandbox.training_loop import SandboxTrainingResult  # noqa: E402
except Exception as exc:  # pragma: no cover
    save_checkpoint = None
    print("sandbox import failed:", exc, file=sys.stderr)

ACTIONS = ("forage", "school", "flee", "hide", "rest", "explore", "mate")
EVASIVE = {"flee", "hide"}
STREAMS = {"A": (77, 78), "B": (177, 178)}
PRE_C, PRE_K = 5, 6
_UNEXPRESSED = ("dr_perception_radius_factor", "lt_max_lifespan_factor")


def genome_of(tag):
    if tag == "default":
        return GenomeVector.default()
    return GenomeVector.random(random.Random(int(tag)))


def other_tag(tag):
    return "150" if tag == "default" else str(int(tag) + 50)


def factory():
    return AgentFactory(AgentConfig(actions=list(ACTIONS)))


def spawn(genome):
    _clock[0] = T0
    with initializing():
        return factory().spawn(genome, rng=random.Random(1))


def reseed(agent, k):
    random.seed(k)
    seen = set()
    stack = [("agent", agent, 0)]
    while stack:
        path, obj, depth = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, random.Random):
            obj.seed((zlib.crc32(path.encode()) + k) & 0xFFFFFFFF)
            continue
        if depth >= 3:
            continue
        d = getattr(obj, "__dict__", None)
        if not isinstance(d, dict):
            continue
        for name in sorted(d, reverse=True):
            val = d[name]
            if isinstance(val, (int, float, str, bytes, bool, type(None), list, tuple, dict, set)):
                continue
            stack.append((path + "." + name, val, depth + 1))


def phenotype(agent):
    stored = getattr(agent, "genome", None)
    agent.genome = None
    try:
        return dict(factory().extract_genome(agent).genes)
    finally:
        agent.genome = stored


def run(agent, n, c, k, start_index):
    reseed(agent, k)
    rng = random.Random(c)
    decisions, ne, reward_sum, dn, en = [], [], 0.0, 0, 0
    for j in range(n):
        i = start_index + j
        _clock[0] = T0 + 1.5 * i
        danger = rng.random() < 0.4
        ctx = ["threat:near" if danger else "threat:none", "food:" + rng.choice(("near", "far")),
               "energy:" + rng.choice(("mid", "high")), "light:day"]
        action = agent.step(context_events=ctx, reward=None, decision_only=True, dt=1.5)
        action = action if action in ACTIONS else "rest"
        if danger:
            dn += 1
            en += action in EVASIVE
            reward = 0.5 if action in EVASIVE else -0.5
        else:
            reward = 0.25 if action == "forage" else 0.0
        reward_sum += reward
        agent.commit_executed_transition(action=action, reward=reward, context_events=ctx)
        nm = agent.neuromodulators
        ne.append((float(nm.norepinephrine), float(nm.dopamine), float(nm.acetylcholine)))
        decisions.append(action)
        if (i + 1) % 200 == 0:
            agent.sleep(cycles=3)
    return {"decisions": decisions, "levels": ne, "reward": reward_sum, "evasive": en / max(1, dn)}


def core_load(path, dest):
    _clock[0] = T0 + 1.5 * args.pre
    with initializing():
        AgentStorage(save_dir=str(Path(path).parent)).load_agent(
            dest.hippocampus, dest.cortex, dest.selector, str(path), agent=dest)
    return dest


def main():
    out = open(OUT, "a", encoding="utf-8") if OUT else None
    arms = [a for a in args.arms.split(",") if a]
    for tag in args.genomes.split(","):
        g = genome_of(tag)
        source_genes = dict(g.genes)
        for stream in args.streams.split(","):
            c, k = STREAMS[stream]
            t_start = time.perf_counter()
            base = spawn(g)
            run(base, args.pre, PRE_C, PRE_K, 0)
            folder = Path(tempfile.mkdtemp(prefix="save117_"))
            _clock[0] = T0 + 1.5 * args.pre
            core_path = AgentStorage(save_dir=str(folder)).save_agent(
                base.hippocampus, base.cortex, base.selector, filename="a.nowa", agent=base)
            ckpt = None
            if save_checkpoint is not None and any(a in arms for a in ("S", "SS")):
                ckpt = load_checkpoint(save_checkpoint(folder / "ckpt.pkl", base, SandboxTrainingResult()))
            results = {}
            pheno = {}
            for arm in arms:
                if arm in ("L1", "L2"):
                    ag = core_load(core_path, spawn(g))
                elif arm == "X":
                    ag = core_load(core_path, spawn(genome_of(other_tag(tag))))
                elif arm in ("S", "SS"):
                    if ckpt is None:
                        continue
                    ag = spawn(genome_of(other_tag(tag)) if arm == "S" else g)
                    _clock[0] = T0 + 1.5 * args.pre
                    with initializing():
                        restore_agent(ckpt, ag)
                else:
                    continue
                ph = phenotype(ag)
                pheno[arm] = sorted(key for key, v in source_genes.items()
                                    if key not in _UNEXPRESSED and abs(ph.get(key, float("nan")) - v) > 1e-9)
                results[arm] = run(ag, args.post, c, k, args.pre)
            o = run(base, args.post, c, k, args.pre)
            for arm, r in results.items():
                diff = [i for i, (a, b) in enumerate(zip(o["decisions"], r["decisions"])) if a != b]
                dne = [abs(a[0] - b[0]) for a, b in zip(o["levels"], r["levels"])]
                row = {
                    "genome": tag, "stream": stream, "arm": arm, "vs": "O",
                    "decisions_differ": len(diff), "first": diff[0] if diff else None,
                    "max_ne": round(max(dne), 4), "mean_ne": round(sum(dne) / len(dne), 4),
                    "levels_identical": all(a == b for a, b in zip(o["levels"], r["levels"])),
                    "reward_O": o["reward"], "reward_arm": r["reward"],
                    "evasive_O": round(o["evasive"], 3), "evasive_arm": round(r["evasive"], 3),
                    "genes_off_after_load": pheno.get(arm),
                    "level_diff_detail": (lambda ix: None if not ix else {"first": ix[0], "count": len(ix), "max_abs": [max(abs(a[t] - b[t]) for a, b in zip(o["levels"], r["levels"])) for t in range(3)]})(
                        [i for i, (a, b) in enumerate(zip(o["levels"], r["levels"])) if a != b]),
                }
                print(json.dumps(row), flush=True)
                if out:
                    out.write(json.dumps(row) + "\n")
            if "L1" in results and "L2" in results:
                same = results["L1"]["decisions"] == results["L2"]["decisions"] and results["L1"]["levels"] == results["L2"]["levels"]
                row = {"genome": tag, "stream": stream, "arm": "L2", "vs": "L1", "identical": same,
                       "wall_s": round(time.perf_counter() - t_start, 1)}
                print(json.dumps(row), flush=True)
                if out:
                    out.write(json.dumps(row) + "\n")
    if out:
        out.close()


main()
