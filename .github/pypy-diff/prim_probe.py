"""Outputs of interpreter primitives on fixed inputs, one line per value, to compare two interpreter versions.

    python prim_probe.py <out file>

Each line is "<section>\t<index>\t<value>"; floats are written with float.hex, so one last bit is visible.
"""
import bisect
import heapq
import json
import math
import random
import statistics
import sys

out = open(sys.argv[1], "w", encoding="utf-8", newline="\n")


def emit(section, values):
    for i, v in enumerate(values):
        out.write(f"{section}\t{i}\t{v.hex() if isinstance(v, float) else repr(v)}\n")


def safe(fn, *a):
    try:
        return fn(*a)
    except (ValueError, OverflowError, ZeroDivisionError) as exc:
        return type(exc).__name__


src = random.Random(20261216)
xs = [src.uniform(-40.0, 40.0) for _ in range(4000)] + [src.uniform(-1.0, 1.0) for _ in range(4000)] + \
     [src.uniform(0.0, 1e-6) for _ in range(500)] + [src.uniform(1e3, 1e9) for _ in range(500)]
pos = [abs(x) + 1e-12 for x in xs]
unit = [max(-1.0, min(1.0, x / 40.0)) for x in xs]
emit("inputs", xs[:20])
for name in ("exp", "expm1", "tanh", "sinh", "cosh", "sin", "cos", "tan", "atan", "erf", "erfc", "floor", "ceil", "trunc"):
    emit("math." + name, [safe(getattr(math, name), x) for x in xs])
for name in ("log", "log2", "log10", "log1p", "sqrt", "gamma", "lgamma", "cbrt", "exp2"):
    if hasattr(math, name):
        emit("math." + name, [safe(getattr(math, name), x) for x in pos])
for name in ("asin", "acos", "atanh"):
    emit("math." + name, [safe(getattr(math, name), x * 0.999) for x in unit])
pairs = list(zip(xs, xs[1:] + xs[:1]))
emit("math.atan2", [math.atan2(a, b) for a, b in pairs])
emit("math.hypot", [math.hypot(a, b) for a, b in pairs])
emit("math.fmod", [safe(math.fmod, a, b) for a, b in pairs])
emit("math.pow", [safe(math.pow, abs(a) + 1e-9, b / 8.0) for a, b in pairs])
emit("math.copysign_ldexp", [math.ldexp(math.copysign(a, b), 3) for a, b in pairs[:2000]])
emit("op.pow_float", [safe(lambda a, b: (abs(a) + 1e-9) ** (b / 8.0), a, b) for a, b in pairs])
emit("op.pow_int", [safe(lambda a, k: a ** k, a, k) for a, k in zip(xs, [2, 3, 4, 5, -1, -2, 0, 7] * 2000)])
emit("op.pow_half", [(abs(a)) ** 0.5 for a in xs])
emit("op.mod", [safe(lambda a, b: a % b, a, b) for a, b in pairs])
emit("op.floordiv", [safe(lambda a, b: a // b, a, b) for a, b in pairs])
emit("op.divmod", [safe(divmod, a, b) for a, b in pairs[:3000]])
emit("op.div", [safe(lambda a, b: a / b, a, b) for a, b in pairs])
emit("op.mul_add", [a * b + a - b for a, b in pairs])
emit("round", [round(a, k) for a, k in zip(xs, [0, 1, 2, 3, 4, 6] * 2000)] + [round(a) for a in xs[:2000]])
emit("int_float", [int(a) for a in xs[:2000]] + [float(int(a * 1e6)) for a in xs[:2000]])
emit("format", [f"{a:.3f}|{a:.6g}|{a:e}|{a!r}|{'%.4f' % a}|{str(a)}" for a in xs[:3000]])
emit("float_parse", [float(repr(a)) for a in xs[:3000]] + [float(f"{a:.17g}") for a in xs[:3000]])
chunks = [xs[i:i + 37] for i in range(0, len(xs) - 37, 37)]
emit("sum", [sum(c) for c in chunks])
emit("sum_start", [sum(c, 0.5) for c in chunks])
emit("sum_gen", [sum(v * 0.1 for v in c) for c in chunks])
emit("sum_int_float", [sum([1, 2] + c) for c in chunks])
emit("fsum", [math.fsum(c) for c in chunks])
emit("prod", [math.prod(c[:6]) for c in chunks])
if hasattr(math, "sumprod"):
    emit("sumprod", [math.sumprod(c, c[::-1]) for c in chunks])
emit("dist", [math.dist(c[:5], c[5:10]) for c in chunks])
emit("min_max", [(min(c), max(c), min(c, key=abs), max(c, key=abs)) for c in chunks])
for name in ("mean", "fmean", "median", "pstdev", "stdev", "variance", "pvariance", "harmonic_mean", "geometric_mean"):
    fn = getattr(statistics, name)
    emit("statistics." + name, [safe(fn, [abs(v) + 0.01 for v in c]) for c in chunks[:150]])
emit("statistics.quantiles", [tuple(statistics.quantiles(c, n=4)) for c in chunks[:100]])
emit("sorted", [tuple(sorted(c)[:5]) for c in chunks[:100]] + [tuple(sorted(c, key=lambda v: round(v, 0))[:8]) for c in chunks[:100]])
emit("heap_bisect", [tuple(heapq.nsmallest(4, c)) + (bisect.bisect(sorted(c), 0.0),) for c in chunks[:100]])

rng = random.Random(12345)
pop = list(range(50))
weights = [0.1 + (i % 7) * 0.37 for i in range(50)]
emit("random.random", [rng.random() for _ in range(3000)])
emit("random.uniform", [rng.uniform(-3.0, 7.5) for _ in range(2000)])
emit("random.gauss", [rng.gauss(0.0, 1.0) for _ in range(3000)])
emit("random.normalvariate", [rng.normalvariate(1.0, 2.0) for _ in range(2000)])
emit("random.lognormvariate", [rng.lognormvariate(0.0, 0.5) for _ in range(1000)])
emit("random.expovariate", [rng.expovariate(1.5) for _ in range(2000)])
emit("random.betavariate", [rng.betavariate(2.0, 5.0) for _ in range(1000)])
emit("random.gammavariate", [rng.gammavariate(0.7, 1.0) for _ in range(500)] + [rng.gammavariate(3.0, 2.0) for _ in range(500)])
emit("random.triangular", [rng.triangular(0.0, 1.0, 0.3) for _ in range(1000)])
emit("random.vonmises", [rng.vonmisesvariate(1.0, 2.0) for _ in range(500)])
emit("random.pareto_weibull", [rng.paretovariate(2.0) for _ in range(300)] + [rng.weibullvariate(1.0, 1.5) for _ in range(300)])
emit("random.randint", [rng.randint(0, 10 ** 6) for _ in range(2000)] + [rng.randint(-5, 5) for _ in range(1000)])
emit("random.randrange", [rng.randrange(0, 1000, 7) for _ in range(1000)] + [rng.randrange(3) for _ in range(1000)])
emit("random.getrandbits", [rng.getrandbits(k) for k in (1, 7, 31, 32, 33, 53, 64, 128) * 100])
emit("random.choice", [rng.choice(pop) for _ in range(3000)] + [rng.choice("abcdefg") for _ in range(500)])
emit("random.choices", [tuple(rng.choices(pop, k=5)) for _ in range(500)] + [tuple(rng.choices(pop, weights=weights, k=5)) for _ in range(800)] +
     [tuple(rng.choices(pop, cum_weights=list(range(1, 51)), k=3)) for _ in range(300)])
emit("random.sample", [tuple(rng.sample(pop, 6)) for _ in range(800)] + [tuple(rng.sample(pop, 45)) for _ in range(50)])
shuffled = []
for _ in range(400):
    deck = list(range(30))
    rng.shuffle(deck)
    shuffled.append(tuple(deck))
emit("random.shuffle", shuffled)
if hasattr(rng, "binomialvariate"):
    emit("random.binomial", [rng.binomialvariate(20, 0.3) for _ in range(500)])
emit("random.seed_kinds", [random.Random(s).random() for s in (0, 1, 2 ** 40 + 3, -7, "abc", "state:1", b"bytes", 1.5, None.__class__.__name__)] +
     [random.Random(8 * 1_000_003 + k).random() for k in range(1, 400)])
state = random.Random(5)
before = state.getstate()
state.random()
state.setstate(before)
emit("random.state", [state.random(), state.gauss(0, 1), state.gauss(0, 1)])
emit("random.module", [random.Random(7).randbytes(4).hex()])

words = [f"{a}:{i}" for i, a in enumerate(["place", "action", "zone", "agent", "food", "water", "sleep", "alarm"] * 60)]
emit("hash", [hash(w) for w in words[:60]] + [hash((w, i)) for i, w in enumerate(words[:60])] + [hash(x) for x in xs[:60]] +
     [hash(frozenset(words[i:i + 4])) for i in range(40)] + [hash(i) for i in (0, -1, 2 ** 61 - 1, 2 ** 70)])
emit("set_order", [tuple(set(words[i:i + 9])) for i in range(0, 300, 9)] + [tuple({w: 1 for w in words[i:i + 9]}) for i in range(0, 90, 9)] +
     [tuple(set(range(i, i + 40, 3))) for i in range(0, 60, 7)] + [tuple(frozenset(words[:12]) | set(words[20:26]))] +
     [tuple(set(words[:30]) - set(words[5:12]))] + [tuple(set(words[:30]) & set(words[10:40]))] + [tuple(sorted(set(words[:40])))[:5]])
emit("set_pop", [tuple(sorted(set(words[i:i + 6])).__iter__().__next__() for i in range(0, 60, 6))] + [set(words[:9]).pop()])
emit("str", [w.upper().casefold().title() for w in words[:20]] + ["{:>8}|{:<6}|{:^7}".format(w[:5], i, i * 1.5) for i, w in enumerate(words[:40])] +
     [repr(tuple(words[:3])), repr({"a": 1.5, "b": (1, 2.25)}), str(sorted({"b": 2, "a": 1}.items())), repr(("place:1", "action:idle_1"))])
emit("json", [json.dumps({"x": xs[i], "y": [xs[i + 1], i], "z": None}, sort_keys=True) for i in range(300)])
emit("int", [pow(3, 200, 10 ** 9 + 7), 7 ** 77, (2 ** 200) // 3, -7 // 2, -7 % 3, int("9" * 30) % 97, int.bit_length(2 ** 70), (10 ** 20).bit_count()])
emit("complex_bool", [abs(complex(a, b)) for a, b in pairs[:500]] + [bool(a) + (a > b) + (a == b) for a, b in pairs[:500]])
out.close()
print("lines", sum(1 for _ in open(sys.argv[1], encoding="utf-8")), sys.version.replace("\n", " "))
