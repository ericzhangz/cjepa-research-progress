from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from general_jepa.ant_hidden_policy import AntHiddenPolicy
from general_jepa import evaluate_standard_ant_activity as evaluation


@dataclass
class State:
    hidden: torch.Tensor
    anchor: torch.Tensor


@pytest.mark.parametrize("author", [False, True])
def test_shared_driver_issues_then_executes_then_commits_each_real_block(monkeypatch, author):
    events = []
    env = SimpleNamespace(raw=0, custom_renderer=None)
    wrapper = SimpleNamespace(env=env, close=lambda: events.append("close"))
    host = SimpleNamespace(device=torch.device("cpu"))
    host.model = SimpleNamespace(level=1, get_latent_action_queue=lambda: None,
                                 criterion=lambda info: info["predicted_embed_0"][:, :, -1].square().sum(-1))

    class Model:
        def __init__(self):
            self.host = host

        def initial(self, anchor):
            return State(torch.zeros(1, 2, 3), anchor)

        def prior(self, state, action, goal):
            events.append(("issue", env.raw, float(goal[0, 0])))
            return SimpleNamespace(hidden=state.hidden + 1, prediction=state.anchor + 1)

        def receive(self, pending, observed):
            events.append(("receive", env.raw, float(observed[0, 0])))
            return State(pending.hidden, observed)

        def rollout(self, root, actions, goal):
            events.append(("private", env.raw))
            return root.anchor[:, None, None].expand(1, actions.shape[1], actions.shape[2], -1)

    policy = AntHiddenPolicy(Model(), timing="late")

    class Planner:
        def __init__(self, host, model, seed, **options):
            self.model, self.records = model, []
            assert options == (dict(budget="author_default") if author else {})

        def solve(self, pixels, proprio, goal, raw):
            self.model.get_cost({}, torch.ones(1, 1, 2, 40))
            self.records.append(dict(seconds=.1))
            return dict(actions=np.ones((1, 2, 40), np.float32), raw_actions=np.ones((1, 10, 8), np.float32))

    pixels = np.zeros((64, 64, 3), np.uint8)
    goal = dict(pixels=pixels, proprio=np.full(27, 100., np.float32), xy=np.zeros(2))
    monkeypatch.setattr(evaluation.data, "DEADLINE", 20)
    monkeypatch.setattr(evaluation.data, "NativePlanner", Planner)
    monkeypatch.setattr(evaluation.data, "setup_task", lambda task, seed: (
        wrapper, env, goal, dict(initial_pixels=pixels, initial_proprio=np.zeros(27, np.float32))))
    def encode(host, rgb, body, **options):
        assert options == (dict(visual_layout="native_contiguous") if author else {})
        return torch.from_numpy(body[:, :1].copy()).expand(-1, 384).clone()

    monkeypatch.setattr(evaluation.data, "encode", encode)

    def execute(env, controls, goal):
        events.append(("execute", env.raw))
        assert policy.pending is not None
        env.raw += len(controls)
        return dict(pixels=pixels[None], proprio=np.full((1, 27), env.raw, np.float32),
                    xy=np.full((len(controls), 2), 2.), success=np.zeros(len(controls), bool), controls=controls)

    monkeypatch.setattr(evaluation.data, "execute_plan", execute)
    protocol = evaluation.data.protocol()
    if author:
        protocol["planner"] = evaluation.data.planner_config("author_default")
    row, trace = evaluation.run_episode({}, 8, 42, host, policy, protocol)
    assert [(event[0], event[1]) for event in events[:-1]] == [
        ("private", 0), ("issue", 0), ("execute", 0), ("receive", 5),
        ("issue", 5), ("execute", 5), ("receive", 10),
        ("private", 10), ("issue", 10), ("execute", 10), ("receive", 15),
        ("issue", 15), ("execute", 15), ("receive", 20)]
    # Late preparation sees the just-committed anchor; it never sees goal100.
    assert [event[2] for event in events if event[0] == "issue"] == [0., 5., 10., 15.]
    assert events[-1] == "close"
    assert row["hidden_receipts"] == 4 and row["private_public_checks"] == 2
    assert row["success"] is False and row["first_hit_raw"] == -1
    assert len(trace["receipts"]) == 4
    torch.testing.assert_close(policy.public.anchor, torch.full((1, 384), 20.))


def test_private_planner_writeback_is_rejected():
    policy = SimpleNamespace(public=State(torch.zeros(1, 2, 3), torch.zeros(1, 384)), pending=None)

    class BrokenPlanner:
        def solve(self):
            policy.public.hidden.add_(1)

    with pytest.raises(AssertionError, match="wrote back"):
        evaluation.PublicRootGuard(BrokenPlanner(), policy).solve()


def test_cli_matrix_and_episode_resume(tmp_path):
    checkpoint = tmp_path / "incremental_task_late.pt"
    torch.save(dict(schema=evaluation.SCHEMA, condition="incremental_task_late",
                    mechanism="incremental", goal_timing="late"), checkpoint)
    specs = evaluation.checkpoint_specs([tmp_path])
    assert [spec["timing"] for spec in specs] == [None, "late"]
    assert all(spec["training_goal_timing"] == "late" for spec in specs[1:])
    assert [spec["timing"] for spec in evaluation.checkpoint_specs([tmp_path], all_timings=True)] == [None, "early", "late"]
    parsed = evaluation.build_parser().parse_args([str(tmp_path), "--checkpoints", str(checkpoint), "--tasks", "8", "9"])
    assert parsed.device == "cpu" and parsed.tasks == [8, 9]
    for folder in ("episodes", "traces"):
        (tmp_path / folder).mkdir()
    row, row_file, trace_file = evaluation.read_completed(tmp_path, specs[1], 8, 42)
    assert row is None
    record = dict(condition=specs[1], source=8, seed=42, success=False)
    evaluation.save_episode(row_file, trace_file, record, dict(actual=True))
    assert evaluation.read_completed(tmp_path, specs[1], 8, 42)[0] == record
    trace_file.unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        evaluation.read_completed(tmp_path, specs[1], 8, 42)


def test_default_matrix_has_only_required_six_arms(tmp_path):
    for condition in ("incremental_task", "incremental_task_late", "incremental_physical", "recurrent_task"):
        torch.save(dict(schema=evaluation.SCHEMA, condition=condition,
                        mechanism="recurrent" if condition == "recurrent_task" else "incremental",
                        goal_timing="late" if condition == "incremental_task_late" else "early"),
                   tmp_path / f"{condition}.pt")
    assert [spec["name"] for spec in evaluation.checkpoint_specs([tmp_path])] == [
        "native", "incremental_task__early", "incremental_task__late",
        "incremental_task_late__late", "incremental_physical__early", "recurrent_task__early"]


def test_reserve_checkpoint_derives_reserve_ids_and_rejects_primary_ids(tmp_path):
    protocol = evaluation.data.protocol("early130")
    evaluation.data.write_json(tmp_path / "PROTOCOL.json", dict(
        schema="ant_standard_activity_training_v1", cohort="reserve_130", collection_complete=True,
        protocol=protocol))
    specs = [dict(checkpoint=str(tmp_path / "incremental_task.pt"))]
    sources, cohort, recorded, authority = evaluation.evaluation_sources(specs)
    assert sources == list(range(26, 32)) and cohort == "reserve_130"
    assert recorded == protocol and authority["kind"] == "recorded_protocol"
    assert evaluation.build_parser().parse_args([str(tmp_path)]).tasks is None
    with pytest.raises(ValueError, match="recorded held-out"):
        evaluation.evaluation_sources(specs, [8, 9])
    with pytest.raises(ValueError, match="PROTOCOL.json"):
        evaluation.evaluation_sources([dict(checkpoint=str(tmp_path / "missing" / "incremental_task.pt"))])


def test_source_cohort_mixing_and_implicit_native_default_are_rejected(tmp_path):
    native = [dict(checkpoint=None)]
    with pytest.raises(ValueError, match="explicit --tasks"):
        evaluation.evaluation_sources(native)
    assert evaluation.evaluation_sources(native, [26, 31])[:2] == ([26, 31], "reserve_130")
    assert evaluation.evaluation_sources(native, [8, 11])[:2] == ([8, 11], "primary_230")
    with pytest.raises(ValueError, match="wholly within"):
        evaluation.evaluation_sources(native, [8, 26])
    paths = []
    for case in ("late230", "early130"):
        folder = tmp_path / case
        folder.mkdir()
        evaluation.data.write_json(folder / "PROTOCOL.json", evaluation.data.protocol(case))
        paths.append(dict(checkpoint=str(folder / "model.pt")))
    with pytest.raises(ValueError, match="different source cohorts"):
        evaluation.evaluation_sources(paths)


def test_bound_author_budget_requires_native_layout_and_backend():
    protocol = evaluation.data.protocol()
    assert evaluation.planner_budget(protocol) == dict(num_samples=16, n_steps=5)
    protocol["planner"] = evaluation.data.planner_config("author_default")
    protocol["planner"].pop("visual_layout")
    with pytest.raises(ValueError, match="native_contiguous"):
        evaluation.planner_budget(protocol)
    protocol["planner"].update(visual_layout="native_contiguous", attention="math")
    assert evaluation.planner_budget(protocol) == dict(num_samples=100, n_steps=90)
    protocol["planner"]["num_samples"] = 32
    with pytest.raises(ValueError, match="planner budget"):
        evaluation.planner_budget(protocol)


def test_author_evaluation_uses_only_a_bound_shared_cohort(tmp_path, monkeypatch):
    from general_jepa import train_standard_ant_activity as training

    protocol = evaluation.data.protocol("early130")
    protocol["planner"] = evaluation.data.planner_config("author_default")
    path = tmp_path / "PROTOCOL.json"
    evaluation.data.write_json(path, protocol)
    specs = [dict(checkpoint=str(tmp_path / "incremental_task.pt"), training_planner_budget="author_default")]
    with pytest.raises(ValueError, match="predeclared"):
        evaluation.evaluation_sources(specs)
    # An in-memory fixture represents a future parent-frozen signature. It does
    # not add or authorize a real cohort in the application.
    monkeypatch.setitem(training.COHORTS, "fixture_author", training.COHORTS["reserve_130"])
    monkeypatch.setitem(training.COHORT_PLANNER_BUDGETS, "fixture_author", "author_default")
    monkeypatch.setitem(training.COHORT_TASKS, "fixture_author", "ant")
    assert evaluation.evaluation_sources(specs)[:2] == (list(range(26, 32)), "fixture_author")
    # Explicit native-only IDs retain the historical local16x5 dispatch even
    # when another recorded budget happens to use the same held IDs.
    assert evaluation.evaluation_sources([dict(checkpoint=None)], [26, 31])[1] == "reserve_130"
    specs[0]["training_planner_budget"] = "local_16x5"
    with pytest.raises(ValueError, match="training budget differs"):
        evaluation.evaluation_sources(specs)
