import copy
import json

import pytest
import torch

from general_jepa.train_standard_ant_activity import (
    SCHEMA, load_standard_archive, oracle_audit, published_horizon_map,
    resolve_cohort, validate_planner_budget, validate_standard_row,
)


PROTOCOL = dict(query_raw=230, stride=5, commit_raw=10, deadline_raw=350, decisions=2,
                actual_horizon_by_raw={"230": 6, "240": 6},
                planner=dict(num_samples=16, n_steps=5, optimizer="AdamW", lr=.3,
                             var_scale=1., action_noise=0., seed=42, native_history=1, device="cuda"))


def standard_row(source=0, split="fit", *, conflict=False, costs=(0., 1., 0., 1.), query=230, task="ant", horizons=None):
    width, action_width, deadline = (384, 40, 350) if task == "ant" else (192, 10, 210)
    def node(depth, offset=0):
        raw = query + depth * 10
        if depth == 2:
            return dict(raw_time=raw, terminal_cost=costs[offset], continuation_raw_start=raw,
                        continuation_actions=torch.zeros((deadline - raw) // 5, action_width),
                        continuation_observations=torch.zeros((deadline - raw) // 5, width))
        horizon = (6 if query == 230 else 11) if task == "ant" else ((9, 8) if horizons is None else horizons)[depth]
        actions = torch.zeros(2, horizon, action_width)
        actual = torch.zeros(2, horizon, width)
        # Native last2 oracle prefers success at each second decision. The
        # distinguishing target is proprio coordinate383, beyond vision256.
        actual[0 if conflict else 1, -2:, -1] = 2.
        children = []
        for index in range(2):
            child = node(depth + 1, offset + index * (2 if depth == 0 else 1))
            child.update(edge_actions=actions[index, :2], edge_observations=actual[index, :2])
            children.append(child)
        return dict(raw_time=raw, candidate_actions=actions, candidate_actual=actual,
                    candidate_nominal_scores=torch.tensor([1., 2.]),
                    candidate_observed=torch.ones(2, horizon, dtype=torch.bool), children=children)

    return dict(source=source, split=split, query_raw=query, goal=torch.zeros(width),
                history_latents=torch.zeros(query // 5 + 1, width),
                history_actions=torch.zeros(query // 5, action_width), root=node(0))


def test_standard_validation_keeps_true_prefix_and_rejects_fake_candidate_targets():
    row = standard_row()
    coverage = validate_standard_row(row, PROTOCOL)
    assert coverage["prefix_receipts"] == 46 and coverage["edge_receipts"] == 12
    assert coverage["candidate_target_blocks"] == 36
    assert coverage["has_choice_contrast"]
    row["root"]["raw_time"] = 231
    with pytest.raises(ValueError, match="clocks"):
        validate_standard_row(row, PROTOCOL)
    row["root"]["raw_time"] = 230
    row["root"]["candidate_observed"][0, -1] = False
    with pytest.raises(ValueError, match="complete action sequence"):
        validate_standard_row(row, PROTOCOL)


def test_oracle_reports_conflicts_for_explicit_diagnostic_and_preserves_every_source():
    rows = [standard_row(0), standard_row(1), standard_row(2, conflict=True),
            standard_row(3, "dev"), standard_row(4, costs=(1., 1., 1., 1.))]
    archive = dict(rows=rows)
    coverage = [validate_standard_row(row, PROTOCOL) for row in rows]
    audit = oracle_audit(archive, coverage)
    assert audit["task_learning_allowed"]
    assert audit["aligned_mixed_fit_sources"] == [0, 1]
    assert len(audit["rows"]) == len(rows)
    assert not rows[0]["root"]["oracle_conflict"]  # overlapping descendants: unknown sign
    assert not rows[0]["root"]["children"][0]["oracle_conflict"]
    assert rows[2]["root"]["children"][0]["oracle_conflict"]
    assert rows[2]["root"]["children"][0]["candidate_observed"].all()
    assert audit["rows"][0]["nodes"][1]["candidate_true_scores"] == [0., 8.]
    regret = audit["rows"][2]["nodes"][1]["fixed_native_continuation_regret"]
    assert regret["signed_prediction_induced_actual_regret"] == -1.
    assert regret["nonnegative_scoring_regret"] == 1.


def test_real_mixed_source_gate_does_not_require_native_oracle_agreement():
    rows = [standard_row(0, conflict=True), standard_row(1, conflict=True), standard_row(8, "dev", conflict=True)]
    coverage = [validate_standard_row(row, PROTOCOL) for row in rows]
    audit = oracle_audit(dict(rows=rows), coverage)
    assert audit["task_learning_allowed"] and not audit["aligned_mixed_fit_sources"]
    assert audit["fit_mixed_sources"] == [0, 1] and audit["dev_mixed_sources"] == [8]
    coverage[1]["source"] = 0
    assert not oracle_audit(dict(rows=rows), coverage)["task_learning_allowed"]


def test_all_flat_cohort_is_retained_and_blocks_meaningful_task_training():
    rows = [standard_row(0, costs=(1.,) * 4), standard_row(1, "dev", costs=(1.,) * 4)]
    coverage = [validate_standard_row(row, PROTOCOL) for row in rows]
    audit = oracle_audit(dict(rows=rows), coverage)
    assert not audit["task_learning_allowed"]
    assert len(audit["rows"]) == 2 and not audit["fit_mixed_sources"]


def test_success_at_first_commit_is_real_terminal_leaf_with_full_continuation():
    row = standard_row()
    previous = row["root"]["children"][0]
    row["root"]["children"][0] = dict(
        raw_time=240, terminal_cost=0., edge_actions=previous["edge_actions"],
        edge_observations=previous["edge_observations"], continuation_raw_start=240,
        continuation_actions=torch.zeros(22, 40), continuation_observations=torch.zeros(22, 384))
    coverage = validate_standard_row(row, PROTOCOL)
    assert coverage["decision_nodes"] == 2 and coverage["leaves"] == 3
    broken = copy.deepcopy(row)
    broken["root"]["children"][0]["terminal_cost"] = 1.
    with pytest.raises(ValueError, match="settled successes"):
        validate_standard_row(broken, PROTOCOL)


def test_only_predeclared_cohort_signatures_load_and_preserve_native_global_clock(tmp_path):
    for query, fit, dev, horizon, name in ((230, list(range(8)), list(range(8, 12)), 6, "primary_230"),
                                          (130, list(range(12, 26)), list(range(26, 32)), 11, "reserve_130")):
        protocol = dict(PROTOCOL, query_raw=query, fit_sources=fit, dev_sources=dev,
                        horizon=23, menu_size=2, cost_last_n=2,
                        actual_horizon_by_raw={str(query): horizon, str(query + 10): horizon})
        path = tmp_path / f"{query}.pt"
        packet = dict(schema=SCHEMA, protocol=protocol,
                      fit=[standard_row(fit[0], query=query)], dev=[standard_row(dev[0], "dev", query=query)])
        torch.save(packet, path)
        loaded, _ = load_standard_archive(path)
        assert loaded["cohort"] == name
        packet["protocol"]["actual_horizon_by_raw"][str(query)] = 23
        torch.save(packet, path)
        with pytest.raises(ValueError, match="global clock"):
            load_standard_archive(path)


def test_incomplete_collection_blocks_before_loading_any_training_host(tmp_path, monkeypatch):
    from general_jepa import train_standard_ant_activity as driver

    protocol = dict(PROTOCOL, fit_sources=list(range(8)), dev_sources=list(range(8, 12)),
                    horizon=23, menu_size=2, cost_last_n=2)
    data, output = tmp_path / "REAL_TREE_DATA.pt", tmp_path / "training"
    torch.save(dict(schema=SCHEMA, protocol=protocol,
                    fit=[standard_row(0), standard_row(1)], dev=[standard_row(8, "dev")]), data)
    (tmp_path / "COLLECTION.json").write_text(json.dumps(dict(status="running", by_source=[])))
    monkeypatch.setattr(driver, "load_host", lambda *args: pytest.fail("Training host loaded before collection gate"))
    monkeypatch.setattr("sys.argv", ["train", str(data), str(output), "--device", "cuda"])
    driver.main()
    report = json.loads((output / "REPORT.json").read_text())
    assert report["status"] == "activity_learning_blocked_by_coverage"
    assert report["oracle_audit"]["aligned_mixed_fit_sources"] == [0, 1]
    assert not report["collection_complete"] and not report["completed_conditions"]
    assert report["optimizer_updates"] == 0 and not report["training_started"]
    assert report["dev_task_coverage_status"] == "unrun" and report["unrun_dev_task_ids"] == [8, 9, 10, 11]


def test_planner_budget_metadata_preserves_history_and_rejects_silent_budget_changes():
    from general_jepa.ant_standard_activity_data import planner_config

    historical = copy.deepcopy(PROTOCOL)
    historical.update(fit_sources=list(range(8)), dev_sources=list(range(8, 12)))
    assert validate_planner_budget(historical) == "local_16x5"
    assert resolve_cohort(historical) == "primary_230"
    author = copy.deepcopy(historical)
    author["planner"] = planner_config("author_default")
    assert validate_planner_budget(author) == "author_default"
    with pytest.raises(ValueError, match="predeclared"):
        resolve_cohort(author)  # No author split/query has yet been authorized.
    for key, value in (("n_steps", 5), ("lr", .1), ("visual_layout", "sample_major"), ("attention", "flash"),
                       ("min_its", 0), ("early_stop_patience", 2), ("early_stop_rel_delta", .1)):
        altered = copy.deepcopy(author)
        altered["planner"][key] = value
        with pytest.raises(ValueError, match="planner|budget"):
            validate_planner_budget(altered)
    author["planner_budget"] = "local_16x5"
    with pytest.raises(ValueError, match="contradicts"):
        validate_planner_budget(author)


def test_fourroom_uses_same_tree_interface_with_own_native_dimensions_clock_and_budget(tmp_path):
    from general_jepa.ant_standard_activity_data import planner_config

    fit, dev = [0, 1, 3, 7, 8, 11], [25, 29, 30, 34]
    protocol = dict(PROTOCOL, task="fourroom", query_raw=130, deadline_raw=210,
                    latent_dim=192, action_dim=10, horizon=23, menu_size=2, cost_last_n=2,
                    fit_sources=fit, dev_sources=dev, actual_horizon_by_raw={"130": 9, "140": 8},
                    planner=planner_config("fourroom_author_default"),
                    solver_seed_by_task={str(source): 42 + source for source in fit + dev}, env_reset_seed=None)
    path = tmp_path / "fourroom.pt"
    packet = dict(schema=SCHEMA, task="fourroom", protocol=protocol,
                  fit=[standard_row(0, query=130, task="fourroom")],
                  dev=[standard_row(25, "dev", query=130, task="fourroom")])
    torch.save(packet, path)
    archive, coverage = load_standard_archive(path)
    assert archive["cohort"] == "fourroom_native130" and archive["task"] == "fourroom"
    assert archive["domain_spec"]["sensor_dim"] == archive["domain_spec"]["visual_dim"] == 192
    assert coverage[0]["candidate_target_blocks"] == 50
    assert coverage[0]["prefix_receipts"] == 26
    packet["protocol"]["solver_seed_by_task"]["25"] = 42
    torch.save(packet, path)
    with pytest.raises(ValueError, match="per-task solver"):
        load_standard_archive(path)


def test_only_frozen_author_ant230_split_and_official_seed_mapping_are_accepted(tmp_path):
    from general_jepa.ant_standard_activity_data import planner_config

    fit, dev = [0, 1, 2, 3], [4, 5, 6, 7]
    protocol = dict(PROTOCOL, task="ant", cohort="ant_author230", fit_sources=fit, dev_sources=dev,
                    sensor_dim=384, visual_dim=256, action_dim=40, horizon=23, menu_size=2, cost_last_n=2,
                    planner=planner_config("author_default"), env_reset_seed=None,
                    solver_seed_by_task={str(source): 42 + source for source in fit + dev})
    path = tmp_path / "ant_author.pt"
    packet = dict(schema=SCHEMA, task="ant", protocol=protocol,
                  fit=[standard_row(0)], dev=[standard_row(4, "dev")])
    torch.save(packet, path)
    archive, _ = load_standard_archive(path)
    assert archive["cohort"] == "ant_author230" and archive["planner_budget"] == "author_default"
    assert archive["domain_spec"]["sensor_dim"] == 384
    packet["protocol"]["solver_seed_by_task"]["4"] = 42
    torch.save(packet, path)
    with pytest.raises(ValueError, match="per-task solver"):
        load_standard_archive(path)


def event_protocol():
    from general_jepa.ant_standard_activity_data import planner_config

    fit, dev = [0, 1, 3, 7, 8, 11], [25, 29, 30, 34]
    events = {"0": 175, "1": None, "3": 141, "7": 150, "8": 201,
              "11": 130, "25": 188, "29": None, "30": 164, "34": 140}
    queries = {"0": 170, "1": 180, "3": 140, "7": 140, "8": 180,
               "11": None, "25": 180, "29": 180, "30": 160, "34": None}
    return dict(PROTOCOL, task="fourroom", cohort="fourroom_event50", query_raw=None, deadline_raw=210,
                latent_dim=192, action_dim=10, horizon=23, menu_size=2, cost_last_n=2,
                fit_sources=fit, dev_sources=dev, planner=planner_config("fourroom_author_default"),
                solver_seed_by_task={str(source): 42 + source for source in fit + dev}, env_reset_seed=None,
                candidate_pool_max=50,
                original_rank0_first_hit_raw_by_source=events, query_by_source=queries,
                decision_raw_by_source={source: [] if raw is None else [raw, raw + 10] for source, raw in queries.items()},
                actual_horizon_by_raw={"140": 8, "150": 7, "160": 6, "170": 5, "180": 4, "190": 3})


def test_event_recovery_uses_frozen_per_source_queries_and_published_clock(tmp_path):
    assert published_horizon_map({140, 150, 160, 170, 180, 190}, 210) == {
        "140": 8, "150": 7, "160": 6, "170": 5, "180": 4, "190": 3}
    protocol = event_protocol()
    path = tmp_path / "event.pt"
    packet = dict(schema=SCHEMA, task="fourroom", protocol=protocol,
                  fit=[standard_row(0, query=170, task="fourroom", horizons=(5, 4)),
                       standard_row(1, query=180, task="fourroom", horizons=(4, 3))],
                  dev=[standard_row(25, "dev", query=180, task="fourroom", horizons=(4, 3))])
    torch.save(packet, path)
    archive, coverage = load_standard_archive(path)
    assert archive["cohort"] == "fourroom_event50"
    assert [item["prefix_receipts"] for item in coverage] == [34, 36, 36]
    assert [item["candidate_target_blocks"] for item in coverage] == [26, 20, 20]
    packet["protocol"]["query_by_source"]["0"] = 160
    torch.save(packet, path)
    with pytest.raises(ValueError, match="frozen native-event rule"):
        load_standard_archive(path)
    with pytest.raises(ValueError, match="actual declared query"):
        validate_standard_row(standard_row(11, query=170, task="fourroom", horizons=(5, 4)), event_protocol())


def test_collapsed_event_bank_has_real_terminal_cost_without_fake_children():
    row = standard_row(0, query=170, task="fourroom", horizons=(5, 4))
    row["root"] = dict(raw_time=170, terminal_cost=1., continuation_raw_start=170,
                       continuation_actions=torch.zeros(8, 10), continuation_observations=torch.zeros(8, 192),
                       branch_reason="native_bank_has_no_second_distinct_commit")
    coverage = validate_standard_row(row, event_protocol())
    assert coverage["decision_nodes"] == 0 and coverage["leaves"] == 1
    assert not coverage["has_choice_contrast"] and coverage["prefix_receipts"] == 34


def test_complete_genuinely_mixed_cohort_routes_all_four_formal_conditions_despite_oracle_conflicts(tmp_path, monkeypatch):
    from general_jepa import train_standard_ant_activity as driver

    fit, dev = list(range(8)), list(range(8, 12))
    protocol = dict(PROTOCOL, fit_sources=fit, dev_sources=dev, horizon=23, menu_size=2, cost_last_n=2)
    rows = [standard_row(0, conflict=True), standard_row(1, conflict=True), standard_row(8, "dev", conflict=True)]
    data, output = tmp_path / "REAL_TREE_DATA.pt", tmp_path / "formal"
    torch.save(dict(schema=SCHEMA, protocol=protocol, fit=rows[:2], dev=rows[2:]), data)
    summaries = [dict(source=source, prefix_hit=source not in {0, 1, 8},
                      tree_collected=source in {0, 1, 8}, leaf_costs=[0., 1.] if source in {0, 1, 8} else [0.])
                 for source in fit + dev]
    (tmp_path / "COLLECTION.json").write_text(json.dumps(dict(status="complete", by_source=summaries)))
    calls = []

    def record_condition(archive, condition, mechanism, weight, timing, device, destination, *,
                         activity_gradient_mode, on_optimizer_update):
        calls.append((condition, mechanism, weight, timing, activity_gradient_mode,
                      [row["source"] for row in archive["fit"]]))
        on_optimizer_update(1)
        return dict(condition=condition, optimizer_steps=1)

    monkeypatch.setattr(driver, "train_condition", record_condition)
    monkeypatch.setattr("sys.argv", ["train", str(data), str(output)])
    driver.main()
    report = json.loads((output / "REPORT.json").read_text())
    assert report["status"] == "completed_one_frozen_pass"
    assert report["optimizer_updates"] == 4
    assert report["oracle_audit"]["task_learning_allowed"] and not report["oracle_audit"]["aligned_mixed_fit_sources"]
    assert report["dev_task_coverage_status"] == "complete" and not report["unrun_dev_task_ids"]
    assert [call[:4] for call in calls] == list(driver.CONDITIONS)
    assert all(call[4] == "full" and call[5] == [0, 1] for call in calls)


def test_failed_condition_reports_updates_already_committed(tmp_path, monkeypatch):
    from general_jepa import train_standard_ant_activity as driver

    fit, dev = list(range(8)), list(range(8, 12))
    protocol = dict(PROTOCOL, fit_sources=fit, dev_sources=dev, horizon=23, menu_size=2, cost_last_n=2)
    data, output = tmp_path / "REAL_TREE_DATA.pt", tmp_path / "failed"
    torch.save(dict(schema=SCHEMA, protocol=protocol, fit=[standard_row(0), standard_row(1)],
                    dev=[standard_row(8, "dev")]), data)
    summaries = [dict(source=source, prefix_hit=source not in {0, 1, 8},
                      tree_collected=source in {0, 1, 8}, leaf_costs=[0., 1.] if source in {0, 1, 8} else [0.])
                 for source in fit + dev]
    (tmp_path / "COLLECTION.json").write_text(json.dumps(dict(status="complete", by_source=summaries)))

    def fail_after_updates(*args, on_optimizer_update, **kwargs):
        on_optimizer_update(1)
        on_optimizer_update(2)
        raise RuntimeError("implementation test failure after two update events")

    monkeypatch.setattr(driver, "train_condition", fail_after_updates)
    monkeypatch.setattr("sys.argv", ["train", str(data), str(output)])
    with pytest.raises(RuntimeError, match="two update events"):
        driver.main()
    report = json.loads((output / "REPORT.json").read_text())
    assert report["status"] == "failed" and not report["completed_conditions"]
    assert report["optimizer_updates"] == report["active_condition_optimizer_updates"] == 2
