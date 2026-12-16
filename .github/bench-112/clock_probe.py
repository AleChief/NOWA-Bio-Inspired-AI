"""Run the colony bench with every real clock reader recorded by caller.

    python clock_probe.py <arguments of tools/bench_issue_112_colony.py>

The bench replaces time.time with the simulated clock itself. This wrapper counts the calls of the other clock
functions, and of time.time while it is still the real one, by the file and line of the caller. The counts go to the
file named by CLOCK_PROBE_OUT. The run itself is not changed: each wrapper returns what the real function returns.
"""
import atexit
import importlib.util
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
calls = Counter()


def wrap(owner, name):
    real = getattr(owner, name)

    def probe(*args, **kwargs):
        frame = sys._getframe(1)
        calls[f"{name} <- {os.path.relpath(frame.f_code.co_filename, ROOT)}:{frame.f_lineno}"] += 1
        return real(*args, **kwargs)

    setattr(owner, name, probe)


for fn in ("time", "time_ns", "monotonic", "monotonic_ns", "perf_counter", "perf_counter_ns", "process_time", "sleep"):
    wrap(time, fn)
patched_datetime = False
try:
    import datetime as _dt

    class ProbedDatetime(_dt.datetime):
        @classmethod
        def now(cls, tz=None):
            frame = sys._getframe(1)
            calls[f"datetime.now <- {os.path.relpath(frame.f_code.co_filename, ROOT)}:{frame.f_lineno}"] += 1
            return super().now(tz)

    _dt.datetime = ProbedDatetime
    patched_datetime = True
except Exception as exc:  # the probe must not stop the run
    print("datetime not probed:", exc, file=sys.stderr)


def report():
    out = {"datetime_probed": patched_datetime, "calls": dict(calls.most_common())}
    Path(os.environ.get("CLOCK_PROBE_OUT", "clock_probe.json")).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("clock probe:", json.dumps(dict(calls.most_common(25))), file=sys.stderr)


atexit.register(report)
spec = importlib.util.spec_from_file_location("bench_issue_112_colony", ROOT / "tools" / "bench_issue_112_colony.py")
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)
sys.exit(bench.main(sys.argv[1:]))
