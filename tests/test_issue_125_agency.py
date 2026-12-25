"""Issue #125, phase 2: an outcome teaches the act at the share the act answers for.

``PlasticityConfig.learn_by_agency`` is off by default: the episodes get their tags and nothing else changes.
"""

import json
import random
import sys
import time
from pathlib import Path

import pytest

from agent import Agent
from agent_factory import AgentConfig, AgentFactory
from forward_model import OUTCOME, ForwardModel
from genome import GenomeVector
from intent_memory import IntentMemory
from labile_layer import PlasticityConfig
from learning_guard import learning_allowed
from storage import AgentStorage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import bench_issue_125 as bench  # noqa: E402

ACTS = ("press", "wait", "groom")


def build(learn_by_agency=True, seed=1) -> Agent:
    factory = AgentFactory(AgentConfig(actions=list(ACTS), hippocampus_capacity=128))
    agent = factory.spawn(GenomeVector.default(), rng=random.Random(seed), rng_seed=seed)
    agent.plasticity.learn_by_agency = learn_by_agency
    return agent


def commit(agent, act, context, outcome=0.0, **kwargs):
    agent.commit_executed_transition(act, outcome, context_events=list(context), dt=1.0, **kwargs)
    return agent.hippocampus.experiences[-1]


def know_the_thunder(agent, pain=-0.8):
    """The agent has learned before: thunder hurts whatever it does, and nothing comes without it."""
    with learning_allowed():
        for _ in range(40):
            for act in ACTS:
                agent.forward_model.learn_outcome(["thunder"], act, pain)
                agent.forward_model.learn_outcome(["cage"], act, 0.0)


# --- how much an act answers for ---------------------------------------------------------------------------------


def test_an_act_answers_for_what_nothing_else_explains():
    model = ForwardModel()
    assert model.agency(["cage"], "press", -0.8) == 1.0
    for _ in range(40):
        for act in ACTS:
            model.learn_outcome(["thunder"], act, -0.8)
            model.learn_outcome(["cage"], act, 0.5 if act == "press" else 0.0)
    assert model.agency(["thunder"], "press", -0.8) < 0.15
    assert model.agency(["cage"], "press", 0.5) > 0.7
    # The thunder explains a pain. It does not explain food.
    assert model.agency(["thunder"], "press", 0.5) == 1.0


def test_agency_and_attribution_never_exceed_the_whole():
    rng, model = random.Random(3), ForwardModel()
    contexts = [["cage"], ["cage", "lamp"], ["lamp", "bell"], []]
    for _ in range(300):
        model.learn_outcome(rng.choice(contexts), rng.choice(ACTS + ("NO_ACTION",)), rng.uniform(-1.0, 1.0))
    for context in contexts:
        for act in ACTS + ("NO_ACTION", "a new act"):
            for outcome in (-1.0, -0.1, 0.0, 0.1, 1.0):
                mine = model.attribution(context, act, {OUTCOME: outcome})[OUTCOME]
                assert 0.0 <= mine <= model.agency(context, act, outcome) <= 1.0


# --- the tags of an episode --------------------------------------------------------------------------------------


@pytest.mark.parametrize("on", [False, True])
def test_an_episode_is_tagged_with_the_agency_of_its_outcome(on):
    agent = build(on)
    know_the_thunder(agent)
    struck = commit(agent, "press", ["thunder"], -0.8)
    fed = commit(agent, "press", ["cage"], 0.5)
    assert struck.agency == agent.forward_model.agency(["thunder"], "press", -0.8) < 0.15
    assert fed.agency > 0.9


def test_an_episode_is_tagged_with_its_changes_and_the_one_in_contact():
    agent = build()
    for _ in range(8):
        commit(agent, "press", ["cage"])
        commit(agent, "wait", ["cage", "lamp"])
        commit(agent, "groom", ["cage"])
    agent.sleep(cycles=1)
    pressed = commit(agent, "press", ["cage"])
    assert not hasattr(pressed, "self_attribution") and not hasattr(pressed, "contact_at_change")
    after = commit(agent, "wait", ["cage", "lamp", "bell"], contact_id="chin-7")
    assert pressed.self_attribution == agent.last_self_attribution
    assert pressed.self_attribution["lamp"] > 0.5 and pressed.self_attribution["bell"] == 0.0
    assert pressed.contact_at_change == "chin-7"
    agent.step(["cage"], dt=1.0)
    assert after.self_attribution and not hasattr(after, "contact_at_change")


def test_the_night_corrects_the_tag_with_what_the_day_taught():
    agent = build()
    day = [commit(agent, act, ["thunder"], -0.8) for _ in range(8) for act in ACTS]
    assert {episode.agency for episode in day} == {1.0}
    agent.sleep(cycles=1)
    kept = [episode for episode in day if episode in agent.hippocampus.experiences]
    assert kept and max(episode.agency for episode in kept) < 0.2


def test_the_tags_survive_a_save(tmp_path):
    agent = build()
    know_the_thunder(agent)
    commit(agent, "press", ["thunder"], -0.8)
    commit(agent, "wait", ["cage"], 0.0)
    storage = AgentStorage(save_dir=str(tmp_path))
    path = storage.save_agent(agent.hippocampus, agent.cortex, agent.selector, filename="a.nowa", agent=agent)
    fresh = build(learn_by_agency=False)
    storage.load_agent(fresh.hippocampus, fresh.cortex, fresh.selector, path, agent=fresh)
    saved, loaded = agent.hippocampus.experiences[0], fresh.hippocampus.experiences[0]
    assert loaded.agency == saved.agency < 0.15
    assert loaded.self_attribution == saved.self_attribution != {}
    assert fresh.plasticity.learn_by_agency is True


# --- what learns by it -------------------------------------------------------------------------------------------


def learned(agent, act="press"):
    channel = agent.bg_action_channels[act]
    return channel.go_weight, channel.nogo_weight, channel.habit_strength


def night_after(on, context, outcome, before=know_the_thunder):
    agent = build(on)
    before(agent)
    start = learned(agent)
    episode = commit(agent, "press", context, outcome)
    waking = dict(episode.labile_contribution)
    agent.sleep(cycles=1)
    return waking, [after - earlier for after, earlier in zip(learned(agent), start)], episode, agent


def test_an_act_does_not_learn_the_pain_of_the_thunder():
    waking, night, episode, _ = night_after(True, ["thunder"], -0.8)
    waking_off, night_off, _, _ = night_after(False, ["thunder"], -0.8)
    for part, whole in ((waking["nogo_delta"], waking_off["nogo_delta"]), (night[1], night_off[1])):
        assert 0.0 < part < 0.2 * whole
    assert night_off[0] < night[0] < 0.0
    assert episode.td_committed_reward == episode.reward == -0.8  # what happened stays what happened


def test_an_unexpected_pain_of_ones_own_is_learned():
    """While awake nothing explains it, so it counts whole. The night leaves a part of one such pain to the place."""
    on, off = night_after(True, ["cage"], -0.8), night_after(False, ["cage"], -0.8)
    assert on[0]["nogo_delta"] == pytest.approx(off[0]["nogo_delta"], rel=0.05)
    assert 0.4 * off[1][1] < on[1][1] < off[1][1]


def test_a_pain_that_comes_only_with_the_act_ends_up_its_own():
    agent = build()
    for _ in range(4):
        for _ in range(8):
            for act in ACTS:
                commit(agent, act, ["cage"], -0.8 if act == "press" else 0.0)
        agent.sleep(cycles=1)
    assert commit(agent, "press", ["cage"], -0.8).agency > 0.7


@pytest.mark.parametrize("outcome", [-0.8, 0.8])
def test_the_night_scales_the_channel_and_both_habits(outcome, monkeypatch):
    """With agency a, the night step of Go/NoGo and the rate of the habits are a times the ones without it."""
    seen = []
    keep = IntentMemory.apply_outcome
    monkeypatch.setattr(IntentMemory, "apply_outcome", lambda self, *a, **kw: (seen.append(kw), keep(self, *a, **kw))[1])

    def night(agency):
        agent = build()
        agent.bg_action_channels["press"].habit_strength = 0.5
        commit(agent, "press", ["cage"], outcome)
        agent.labile.pop_contribution(agent.last_episode_id, 0.0)
        monkeypatch.setattr(agent, "_outcome_agency", lambda *a: agency)
        start = learned(agent)
        agent.sleep_manager._apply_episode_channel_and_habit(agent.hippocampus.experiences[-1])
        return [after - earlier for after, earlier in zip(learned(agent), start)]

    with learning_allowed():
        whole, half = night(1.0), night(0.5)
    assert half == pytest.approx([0.5 * step for step in whole]) and all(whole)
    assert "agency" not in seen[-2] and seen[-1]["agency"] == 0.5


def test_a_habit_of_a_context_learns_at_the_share_of_the_act():
    strengths = []
    for agency in (0.0, 0.1, 1.0):
        memory = IntentMemory()
        with learning_allowed():
            memory.apply_outcome(["cage"], "press", 1.0, agency=agency)
        strengths.append(next(trace.strength for key, trace in memory.traces.items() if key.startswith("press:")))
    start, tenth, whole = strengths
    assert tenth - start == pytest.approx(0.1 * (whole - start)) and whole > start


def test_the_first_day_learns_as_without_the_setting():
    """Nothing is known yet, so nothing explains the outcome away while awake."""
    contributions = []
    for on in (False, True):
        agent = build(on)
        contributions.append([commit(agent, act, ["cage"], 0.5).labile_contribution["go_delta"] for act in ACTS])
    assert contributions[0] == contributions[1]


def test_an_error_in_the_agency_leaves_the_lesson_whole(monkeypatch):
    monkeypatch.setenv("NOWA_STRICT_ERRORS", "0")
    agent, control = build(True), build(False)
    monkeypatch.setattr(agent.forward_model, "agency", lambda *a: 1 / 0)
    broken, whole = (commit(each, "press", ["cage"], 0.5) for each in (agent, control))
    assert broken.labile_contribution["go_delta"] == whole.labile_contribution["go_delta"] > 0.0
    assert broken.td_outcome_committed and not hasattr(broken, "agency")


def test_an_agent_without_a_model_learns_every_outcome_whole():
    agent, control = build(True), build(False)
    agent.forward_model = None
    for each in (agent, control):
        for act in ACTS * 3:
            commit(each, act, ["cage"], 0.5)
        each.sleep(cycles=1)
    assert [learned(agent, act) for act in ACTS] == [learned(control, act) for act in ACTS]


# --- the setting -------------------------------------------------------------------------------------------------


def test_the_setting_is_off_and_survives_a_save():
    assert PlasticityConfig().learn_by_agency is False
    assert PlasticityConfig.from_dict({}).learn_by_agency is False
    data = json.loads(json.dumps(PlasticityConfig(learn_by_agency=True).to_dict()))
    assert PlasticityConfig.from_dict(data).learn_by_agency is True


def test_switched_off_the_tags_change_nothing(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(time, "time", lambda: clock[0])
    lives = []
    for tagged in (True, False):
        clock[0] = 1_700_000_000.0
        agent, rng, life = build(False), random.Random(5), []
        if not tagged:
            agent.forward_model = None
        for step in range(150):
            clock[0] += 1.0
            context = ["cage"] + ["thunder"] * (rng.random() < 0.3)
            act = agent.step(context, decision_only=True, dt=1.0) or "wait"
            commit(agent, act, context, -0.5 if "thunder" in context else 0.2)
            life.append(act)
            if step % 50 == 49:
                agent.sleep(cycles=2)
        lives.append((life, [learned(agent, act) for act in ACTS], agent._rng.getstate()))
    assert lives[0] == lives[1]


# --- the gate ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [2, 5])
def test_the_thunder_no_longer_spoils_the_foraging(seed):
    off, on = bench.forage(seed), bench.forage(seed, learn_by_agency=True)
    assert on["thunder"] > off["thunder"] + 0.01
    assert on["gift"] > off["gift"] + 0.05
    assert on["calm"] > off["calm"]
    assert on["trap"] < off["trap"] + 0.03
    assert on["wasps"] < off["wasps"] + 0.03
