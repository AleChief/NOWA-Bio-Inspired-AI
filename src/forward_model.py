"""Forward model: what comes next, and how much of it my own act brings (issue #125, phase 1).

The agent compares what it felt after an act with what it expected. The expectation has two parts:

- the world part: what comes in this situation whatever the agent does;
- the own part: what the executed act adds, read from its efference copy.

One prediction error teaches both, so the cues of the situation and the act compete for the explanation. Thunder that
hurts whatever the agent does takes the blame, and the act that was running does not. Nothing here says which change
belongs to whom: it follows from what kept coming together.

Biology: the cerebellar forward model (Wolpert, Miall, Kawato 1998). Granule cells combine the sensory context with a
copy of the motor command, and the climbing fibre brings one shared error to their synapses. Competition for a shared
error is Kamin's blocking. The attribution is a ratio with a noise floor, as in divisive normalization.

The model is stable memory. It learns only in sleep, from the episodes of the day, and it records only: no choice, no
value and no replay reads it.
"""

from typing import Any, Dict, Iterable, List, Optional, Tuple

from learning_guard import guard_owned_writer

# The felt outcome of an act (reward or pain), learned next to the sensory events.
OUTCOME = "<outcome>"

# No motor command, no efference copy: only the world part can explain what comes next.
_NO_COMMAND = ("", "NO_ACTION")

Row = Tuple[str, str]


def sensed_change(before: Iterable[str], after: Iterable[str]) -> Dict[str, float]:
    """Events that came (+1) and went (-1) between two contexts."""
    before = dict.fromkeys(map(str, before or ()))
    after = dict.fromkeys(map(str, after or ()))
    change = {event: 1.0 for event in after if event not in before}
    change.update((event, -1.0) for event in before if event not in after)
    return change


class ForwardModel:
    """Local delta rule over the cues that are present.

    A row is one input: ``("", cue)`` for the world part, ``(act, cue)`` for the own part. It holds the weights to the
    events it predicts.
    """

    learning_rate = 0.3
    # Attribution = own / (noise_floor + own + world). A change nothing predicted is not claimed as one's own.
    noise_floor = 0.05
    # Forgetting, once a night, by the rule of the cortex (issue #112): a row not met for more than idle_grace_nights
    # fades, and a weight below prune_weight is dropped. Above capacity the smallest weights go first.
    idle_grace_nights = 3
    idle_decay_per_night = 0.15
    prune_weight = 0.01
    capacity = 8192

    def __init__(self):
        self.rows: Dict[Row, Dict[str, float]] = {}
        self.last_met: Dict[Row, int] = {}
        self.night = 0

    @staticmethod
    def _command(act: Any) -> str:
        act = str(act or "")
        return "" if act in _NO_COMMAND else act

    def _active(self, context: Iterable[str], act: Any) -> List[Row]:
        cues = list(dict.fromkeys(map(str, context or ())))
        command = self._command(act)
        rows = [("", cue) for cue in cues]
        if command:
            rows += [(command, cue) for cue in cues]
        return rows

    def _sum(self, rows: Iterable[Row], event: str) -> float:
        total = 0.0
        for row in rows:
            weights = self.rows.get(row)
            if weights:
                total += weights.get(event, 0.0)
        return total

    def predict(self, context: Iterable[str], act: Any) -> Dict[str, float]:
        """Expected change of every event these rows know, and the expected outcome under ``OUTCOME``."""
        expected: Dict[str, float] = {}
        for row in self._active(context, act):
            for event, weight in self.rows.get(row, {}).items():
                expected[event] = expected.get(event, 0.0) + weight
        return expected

    def parts(self, context: Iterable[str], act: Any, events: Iterable[str]) -> Dict[str, Tuple[float, float]]:
        """``{event: (own, world)}``.

        Own is what this act adds to what would come otherwise, averaged over the acts the agent knows and doing
        nothing. World is the rest of the prediction.
        """
        cues = list(dict.fromkeys(map(str, context or ())))
        command = self._command(act)
        acts = {name for name, _cue in self.rows if name}
        result = {}
        for event in events:
            added = {name: self._sum(((name, cue) for cue in cues), event) for name in sorted(acts)}
            otherwise = sum(added.values()) / (len(added) + 1)
            world = self._sum((("", cue) for cue in cues), event) + otherwise
            result[event] = (added.get(command, 0.0) - otherwise, world)
        return result

    def attribution(self, context: Iterable[str], act: Any, felt: Dict[str, float]) -> Dict[str, float]:
        """How much of each felt change the act brought, in [0, 1)."""
        shares = {}
        for event, (own, world) in self.parts(context, act, felt).items():
            sign = 1.0 if felt[event] >= 0.0 else -1.0
            mine, other = max(0.0, own * sign), max(0.0, world * sign)
            shares[event] = mine / (self.noise_floor + mine + other)
        return shares

    def learn_change(self, context: Iterable[str], act: Any, after: Iterable[str]) -> None:
        """One lesson: the context, the executed act and the context that came next."""
        context = list(context or ())
        target = {event: 0.0 for event in self.predict(context, act) if event != OUTCOME}
        target.update(sensed_change(context, after))
        self._learn(context, act, target)

    def learn_outcome(self, context: Iterable[str], act: Any, outcome: float) -> None:
        self._learn(context, act, {OUTCOME: float(outcome)})

    def _learn(self, context: Iterable[str], act: Any, target: Dict[str, float]) -> None:
        if not guard_owned_writer(self, "ForwardModel.learn"):
            return
        active = self._active(context, act)
        if not active:
            return
        rate = self.learning_rate / len(active)
        steps = {event: rate * (value - self._sum(active, event)) for event, value in target.items()}
        for row in active:
            weights = self.rows.setdefault(row, {})
            self.last_met[row] = self.night
            for event, step in steps.items():
                if step:
                    weights[event] = weights.get(event, 0.0) + step

    def close_night(self) -> Dict[str, int]:
        """Forget: fade the rows not met for long, drop what is too weak, keep at most ``capacity`` weights."""
        if not guard_owned_writer(self, "ForwardModel.close_night"):
            return {}
        before = self.size()
        for row, weights in list(self.rows.items()):
            idle = self.night - self.last_met.get(row, self.night)
            fade = 1.0 - self.idle_decay_per_night if idle > self.idle_grace_nights else 1.0
            kept = {event: weight * fade for event, weight in weights.items() if abs(weight * fade) >= self.prune_weight}
            if kept or idle <= self.idle_grace_nights:
                self.rows[row] = kept
            else:
                del self.rows[row]
                self.last_met.pop(row, None)
        self._keep_strongest()
        self.night += 1
        return {"forward_weights": self.size(), "forward_forgotten": before - self.size()}

    def _keep_strongest(self) -> None:
        excess = self.size() - int(self.capacity or 0)
        if not self.capacity or excess <= 0:
            return
        weakest = sorted((abs(weight), row, event) for row, weights in self.rows.items() for event, weight in weights.items())
        for _weight, row, event in weakest[:excess]:
            del self.rows[row][event]

    def size(self) -> int:
        return sum(map(len, self.rows.values()))

    def to_dict(self) -> Dict[str, Any]:
        return {
            "night": self.night,
            "rows": [
                [act, cue, self.last_met.get((act, cue), self.night), dict(weights)]
                for (act, cue), weights in sorted(self.rows.items())
            ],
        }

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> "ForwardModel":
        """A save from before the model existed gives an empty one."""
        model = cls()
        data = data or {}
        model.night = int(data.get("night", 0))
        for act, cue, met, weights in data.get("rows", ()):
            row = (str(act), str(cue))
            model.rows[row] = {str(event): float(weight) for event, weight in weights.items()}
            model.last_met[row] = int(met)
        return model
