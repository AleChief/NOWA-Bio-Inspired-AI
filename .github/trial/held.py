"""The choices of the bench animals while their novelty is held at one value for life."""
import collections, json, logging, sys
sys.path.insert(0, "tools"); logging.disable(50)
import bench_issue_125_mirror as m
seed, value = int(sys.argv[1]), float(sys.argv[2]); n = collections.Counter(); L = m.Listener
record, novelty = L._record_executed_action, L._compute_novelty
def _record(self, **kw):
    act = kw["decided_action"]
    if act is not None: n["choices"] += 1; n["groom"] += act == "groom_self"
    record(self, **kw)
def _novelty(self): novelty(self); return value
L._record_executed_action, L._compute_novelty = _record, _novelty
m.run(seed); print(json.dumps({"seed": seed, "held": value, **n}))
