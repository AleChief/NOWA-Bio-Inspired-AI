"""Issue #125, phase 1: the agent learns what comes next and how much of it its own act brings.

The causes in these worlds are known to the test only. The agent gets a context, an executed act and an outcome.
"""

import random
import sys
from pathlib import Path

import pytest

import error_guard
from agent import Agent
from agent_factory import AgentConfig, AgentFactory
from experience import Event, EventType
from forward_model import OUTCOME, ForwardModel, sensed_change
from genome import GenomeVector
from learning_guard import WakingLearningError, stable_fingerprint, stable_payload
from storage import AgentStorage, read_agent_state, write_agent_state

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import bench_issue_125 as bench  # noqa: E402

ACTS = ("press", "wait", "groom")


def build(seed=1, capacity=128) -> Agent:
    factory = AgentFactory(AgentConfig(actions=list(ACTS), hippocampus_capacity=capacity))
    return factory.spawn(GenomeVector.default(), rng=random.Random(seed), rng_seed=seed)


def commit(agent, act, context, outcome=0.0, **kwargs):
    agent.commit_executed_transition(act, outcome, context_events=list(context), dt=1.0, **kwargs)
    return agent.hippocampus.experiences[-1]


def lamp_day(agent, rounds=8):
    """Pressing lights the lamp for one step. Nothing else does."""
    for _ in range(rounds):
        commit(agent, "press", ["cage"])
        commit(agent, "wait", ["cage", "lamp"])
        commit(agent, "groom", ["cage"])


def lit_by(agent, act):
    return agent.forward_model.attribution(["cage"], act, {"lamp": 1.0})["lamp"]


# --- the model ---------------------------------------------------------------------------------------------------


def test_a_change_is_what_came_and_what_went():
    assert sensed_change(["cage", "lamp"], ["cage", "bell"]) == {"bell": 1.0, "lamp": -1.0}
    assert sensed_change([], []) == {}


def test_a_cue_that_explains_the_outcome_blocks_a_new_one():
    blocked, control = ForwardModel(), ForwardModel()
    for _ in range(60):
        blocked.learn_outcome(["light"], "NO_ACTION", 1.0)
    for model in (blocked, control):
        for _ in range(60):
            model.learn_outcome(["light", "tone"], "NO_ACTION", 1.0)
    assert blocked.predict(["tone"], "NO_ACTION")[OUTCOME] < 0.05
    assert control.predict(["tone"], "NO_ACTION")[OUTCOME] == pytest.approx(0.5, abs=0.01)


def test_the_parts_add_up_to_the_prediction():
    model = ForwardModel()
    for act, after in (("press", ["cage", "lamp"]), ("wait", ["cage"]), ("press", ["cage", "bell"])):
        model.learn_change(["cage"], act, after)
    own, world = model.parts(["cage"], "press", ["lamp"])["lamp"]
    assert own > 0.0
    assert own + world == pytest.approx(model.predict(["cage"], "press")["lamp"])


@pytest.mark.parametrize("act", ["", "NO_ACTION", None])
def test_without_a_motor_command_the_world_did_it(act):
    model = ForwardModel()
    for _ in range(30):
        model.learn_change(["cage"], act, ["cage", "lamp"])
    assert {row[0] for row in model.rows} == {""}
    assert model.predict(["cage"], act)["lamp"] > 0.9
    assert model.attribution(["cage"], act, {"lamp": 1.0})["lamp"] == 0.0


def test_a_change_that_nothing_predicted_is_not_ones_own():
    assert ForwardModel().attribution(["cage"], "press", {"lamp": 1.0}) == {"lamp": 0.0}


def test_no_context_teaches_nothing():
    model = ForwardModel()
    model.learn_change([], "press", ["lamp"])
    model.learn_outcome([], "press", 1.0)
    assert model.rows == {}


# --- forgetting ----------------------------------------------------------------------------------------------------


def test_unused_rows_fade_and_go_and_used_ones_stay():
    model = ForwardModel()
    for _ in range(10):
        model.learn_change(["old"], "press", ["lamp"])
    before = model.rows[("press", "old")]["lamp"]
    for night in range(40):
        model.learn_change(["cage"], "press", ["cage", "bell"])
        model.close_night()
        if night == model.idle_grace_nights:
            assert model.rows[("press", "old")]["lamp"] == before
    assert {cue for _act, cue in model.rows} == {"cage"}
    assert set(model.last_met) == set(model.rows)
    assert model.rows[("press", "cage")]["bell"] > 0.3


def test_weak_weights_go_first_and_the_capacity_holds():
    model = ForwardModel()
    model.capacity = 6
    for _ in range(20):
        model.learn_change(["cage"], "press", ["cage", "lamp"])
    model.learn_change(["cage"], "press", ["cage"] + [f"spark:{index}" for index in range(20)])
    model.rows[("", "cage")]["trace"] = model.prune_weight / 2
    stats = model.close_night()
    assert model.size() == stats["forward_weights"] == 6
    assert stats["forward_forgotten"] > 0
    assert "lamp" in model.rows[("press", "cage")] and "trace" not in model.rows[("", "cage")]


# --- the agent -------------------------------------------------------------------------------------------------------


def test_an_episode_keeps_the_context_that_really_followed():
    agent = build()
    first = commit(agent, "press", ["cage"])
    assert not hasattr(first, "sensed_next_events")
    second = commit(agent, "wait", ["cage", "lamp"])
    assert first.sensed_next_events == ["cage", "lamp"]
    assert not hasattr(second, "sensed_next_events")


def test_a_consequence_of_the_host_is_felt_too():
    agent = build()
    first = commit(agent, "press", ["cage"], consequence=Event("click", event_type=EventType.CONSEQUENCE))
    commit(agent, "wait", ["cage"])
    assert first.sensed_next_events == ["cage", "consequence:click"]


def test_nothing_follows_the_end_of_a_life_story():
    agent = build()
    last = commit(agent, "press", ["cage"], terminal=True)
    commit(agent, "wait", ["elsewhere"])
    assert not hasattr(last, "sensed_next_events")


def test_a_forgotten_episode_does_not_hand_its_place_to_an_older_one():
    agent = build()
    older = commit(agent, "press", ["cage"])
    commit(agent, "wait", ["cage", "lamp"])
    kept = older.sensed_next_events
    del agent.hippocampus.experiences[-1]
    commit(agent, "groom", ["cage", "bell"])
    assert older.sensed_next_events is kept


def test_the_agent_learns_in_sleep_what_its_act_brings():
    agent = build()
    lamp_day(agent)
    assert agent.forward_model.rows == {}
    assert lit_by(agent, "press") == 0.0
    for _ in range(3):
        agent.sleep(cycles=1)
        lamp_day(agent)
    assert lit_by(agent, "press") > 0.6
    assert lit_by(agent, "wait") == lit_by(agent, "groom") == 0.0
    commit(agent, "press", ["cage"])
    commit(agent, "wait", ["cage", "lamp"])
    assert agent.last_self_attribution == {"lamp": pytest.approx(lit_by(agent, "press"))}


def test_the_copy_is_of_the_act_the_body_did():
    agent = build()
    commit(agent, "press", ["cage"], decided_action="wait", overridden=True, override_source="reflex")
    commit(agent, "press", ["cage"], decided_action="wait", overridden=True, override_source="reflex")
    agent.sleep(cycles=1)
    assert {act for act, _cue in agent.forward_model.rows} == {"", "press"}


def test_waking_life_does_not_change_the_model():
    agent = build()
    lamp_day(agent)
    agent.sleep(cycles=1)
    before = stable_payload(agent)["forward_model"]
    assert before
    lamp_day(agent)
    assert stable_payload(agent)["forward_model"] == before
    for write in (lambda m: m.learn_change(["cage"], "press", []), lambda m: m.close_night()):
        with pytest.raises(WakingLearningError):
            write(agent.forward_model)


def test_the_model_only_records(monkeypatch):
    """With and without it the agent makes the same choices and learns the same."""
    clock, lives = [0], []
    monkeypatch.setattr("time.time", lambda: clock[0])  # the core reads the wall clock (issue #14)
    for on in (True, False):
        clock[0] = 1_700_000_000
        agent = build(seed=5)
        if not on:
            agent.forward_model = None
        rng, chosen = random.Random(3), []
        for step in range(90):
            clock[0] += 1
            context = ["cage"] + ["lamp"] * (rng.random() < 0.5)
            chosen.append(agent.step(context, reward=rng.choice((-1.0, 0.2, 1.0)), dt=1.0))
            if step % 30 == 29:
                agent.sleep(cycles=2)
        payload = stable_payload(agent)
        lives.append((chosen, payload.pop("forward_model"), payload, agent._rng.getstate()))
    assert lives[0][1] and not lives[1][1]
    assert lives[0][0] == lives[1][0]
    assert lives[0][2:] == lives[1][2:]


# --- the night -------------------------------------------------------------------------------------------------------


def count_lessons(agent, monkeypatch):
    lessons = []
    for name in ("learn_change", "learn_outcome"):
        original = getattr(agent.forward_model, name)

        def counted(context, act, felt, name=name, original=original):
            lessons.append((name, act))
            return original(context, act, felt)

        monkeypatch.setattr(agent.forward_model, name, counted)
    return lessons


def test_each_transition_and_each_outcome_is_learned_once(monkeypatch):
    agent = build()
    lessons = count_lessons(agent, monkeypatch)
    commit(agent, "press", ["cage"], 1.0)
    commit(agent, "wait", ["cage", "lamp"], None)
    agent.sleep(cycles=3)
    assert lessons == [("learn_change", "press"), ("learn_outcome", "press")]
    agent.sleep(cycles=3)
    assert len(lessons) == 2
    commit(agent, "groom", ["cage"], None)  # now the last act of that day has its next context
    agent.sleep(cycles=1)
    assert lessons[2:] == [("learn_change", "wait")]


def test_a_changed_rating_is_a_new_lesson_about_the_outcome_only(monkeypatch):
    agent = build()
    lessons = count_lessons(agent, monkeypatch)
    commit(agent, "press", ["cage"], 1.0)
    commit(agent, "wait", ["cage"], None)
    agent.sleep(cycles=1)
    agent.apply_feedback_to_last_experience(-2, episode_id=agent.hippocampus.experiences[0].episode_id)
    agent.sleep(cycles=1)
    assert lessons[2:] == [("learn_outcome", "press")]


def test_a_night_that_broke_off_does_not_teach_twice(monkeypatch):
    agent = build()
    lamp_day(agent, rounds=2)
    lessons = count_lessons(agent, monkeypatch)
    with monkeypatch.context() as broken:
        broken.setattr(agent.sleep_manager, "sleep_cycle", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            agent.sleep(cycles=1)
    taught = len(lessons)
    assert taught == 11  # six outcomes and five transitions: nothing follows the last act yet
    agent.sleep(cycles=1)
    assert len(lessons) == taught


def test_an_error_in_one_lesson_is_reported_and_the_others_stay(monkeypatch):
    agent = build()
    lamp_day(agent, rounds=2)
    original = agent.forward_model.learn_change

    def fails_for_waiting(context, act, felt):
        if act == "wait":
            raise RuntimeError("lost")
        return original(context, act, felt)

    monkeypatch.setattr(agent.forward_model, "learn_change", fails_for_waiting)
    with pytest.raises(RuntimeError, match="lost"):
        agent.sleep(cycles=1)
    monkeypatch.setenv("NOWA_STRICT_ERRORS", "0")
    monkeypatch.setattr(error_guard, "_REPORTED", set())
    agent.sleep(cycles=1)
    assert ("Sleep forward model", RuntimeError) in error_guard._REPORTED
    assert {act for act, _cue in agent.forward_model.rows if act} >= {"press", "groom"}


def test_an_error_awake_leaves_the_step_whole(monkeypatch):
    agent = build()
    first = commit(agent, "press", ["cage"])
    monkeypatch.setattr(agent.forward_model, "attribution", lambda *a: 1 / 0)
    monkeypatch.setenv("NOWA_STRICT_ERRORS", "0")
    monkeypatch.setattr(error_guard, "_REPORTED", set())
    commit(agent, "wait", ["cage", "lamp"], 1.0)
    assert ("Agent self attribution", ZeroDivisionError) in error_guard._REPORTED
    assert agent.last_self_attribution == {}
    assert first.sensed_next_events == ["cage", "lamp"]
    assert agent.hippocampus.experiences[-1].td_outcome_committed


# --- saves ----------------------------------------------------------------------------------------------------------


def save(agent, folder, name="agent.nowa"):
    return AgentStorage(save_dir=str(folder)).save_agent(
        agent.hippocampus, agent.cortex, agent.selector, filename=name, agent=agent
    )


def load(path, agent):
    AgentStorage(save_dir=str(Path(path).parent)).load_agent(
        agent.hippocampus, agent.cortex, agent.selector, path, agent=agent
    )
    return agent


def test_a_saved_agent_goes_on_as_if_nothing_happened(tmp_path):
    agent = build()
    lamp_day(agent)
    agent.sleep(cycles=1)
    lamp_day(agent, rounds=2)
    twin = load(save(agent, tmp_path), build())
    assert stable_fingerprint(twin) == stable_fingerprint(agent)
    for life in (agent, twin):
        commit(life, "press", ["cage"])  # follows the last act before the save
        life.sleep(cycles=1)
    assert twin.forward_model.to_dict() == agent.forward_model.to_dict()
    assert twin.forward_model.last_met == agent.forward_model.last_met


def test_an_older_save_gives_an_empty_model(tmp_path):
    path = save(build(), tmp_path)
    state = read_agent_state(path)
    del state["forward_model"], state["awaited_episode_id"]
    write_agent_state(path, state)
    lived = build()
    lamp_day(lived)
    lived.sleep(cycles=1)
    load(path, lived)
    assert lived.forward_model.rows == {} and lived._awaited_episode_id is None
    lamp_day(lived)
    lived.sleep(cycles=1)
    assert lived.forward_model.rows
    with pytest.raises(WakingLearningError):
        lived.forward_model.close_night()


def test_an_agent_without_the_model_lives_sleeps_and_saves(tmp_path):
    agent = build()
    agent.forward_model = None
    lamp_day(agent)
    agent.sleep(cycles=1)
    path = save(agent, tmp_path)
    assert "forward_model" not in read_agent_state(path)
    load(path, agent)
    assert agent.forward_model is None and agent.last_self_attribution == {}


# --- own act or the world, on known causes -----------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1])
def test_shuffled_acts_give_no_attribution(seed, monkeypatch):
    for name in ("learn_change", "learn_outcome", "attribution"):
        monkeypatch.setattr(ForwardModel, name, getattr(ForwardModel, name))  # restored after the test
    bench.shuffle_efference_copy(seed)
    row = bench.room(seed)
    assert row["own"] < 0.2 and row["own_above_other"] < 0.6


@pytest.mark.parametrize("seed", [0, 1])
def test_own_changes_stand_out_from_those_of_the_world(seed):
    row = bench.room(seed)
    assert row["own"] > 0.5 and row["other"] < 0.25 and row["own_above_other"] > 0.9


@pytest.mark.parametrize("seed", [0, 1])
def test_thunder_is_not_ones_own_doing_and_a_trap_is(seed):
    row = bench.pain(seed)
    assert row["thunder"] < 0.05 and row["trap"] > 0.3
