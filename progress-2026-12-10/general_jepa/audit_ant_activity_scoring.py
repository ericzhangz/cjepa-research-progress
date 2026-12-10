"""Audit saved Ant trees with the released scorer and actual binary outcomes.

This reads archived data and frozen weights only. A root's unobserved zero-filled
targets are never scored. The full raw60 truth is an offline scoring diagnostic,
not a deployable input or a new planning/training objective.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
AUTHOR = ROOT / "runs/prbd_lewm_tension_20261130/benchmark_runtime/H-JEPA"
SAVED = ROOT / "general_jepa/results/ant_incremental_20261210"
OUTPUT = ROOT / "general_jepa/results/ant_standard_activity_20261210/SAVED_TRUTH_SCORE.json"


def native_class():
    spec = importlib.util.spec_from_file_location("ant_audit_native_jepa", AUTHOR / "h_jepa/models/jepa.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.JEPA


def score_truth(node, goal, criterion):
    """Return no score unless every coordinate in both terminal blocks is real."""
    actual, mask = node["candidate_actual"], node["candidate_observed"]
    if actual.shape[-1] != 384 or mask.shape != actual.shape[:2]:
        raise ValueError("Expected native fused384 candidates and an explicit observation mask")
    if not bool(mask[:, -2:].all()):
        return None
    if not bool(actual[:, -2:].isfinite().all()):
        raise ValueError("Nonfinite genuinely observed terminal target")
    # JEPA.criterion expects a leading current state, which it removes itself.
    sequence = torch.cat((actual.new_zeros(len(actual), 1, 384), actual), dim=1)[None]
    score = criterion(None, dict(predicted_embed_0=sequence, goal_embed_0=goal[None, None, None],
                                 cost_last_n=2, intermediate_cost_weight=1.0))[0]
    manual = (actual[:, -2:] - goal).square().sum((-1, -2))
    torch.testing.assert_close(score, manual, rtol=0, atol=0)
    return score


def preference(scores, costs):
    values = np.asarray(scores, dtype=np.float64)
    truth = np.asarray(costs, dtype=np.float64)
    picked = int(values.argmin())
    mixed = bool(truth.min() != truth.max())
    margin = float(values[truth == 1].min() - values[truth == 0].min()) if mixed else None
    return dict(scores=values.tolist(), picked=picked, picked_terminal_cost=float(truth[picked]),
                exact_score_tie=bool(values[0] == values[1]), mixed_terminal_menu=mixed,
                success_margin=margin, correct_on_mixed=(bool(truth[picked] == 0) if mixed else None))


def prediction_record(scores, costs):
    return (preference(scores, costs) if costs is not None else
            dict(scores=np.asarray(scores).tolist(), picked=int(np.asarray(scores).argmin()),
                 exact_score_tie=bool(scores[0] == scores[1])))


def summary(menus):
    complete = [menu for menu in menus if menu["truth_score"] is not None]
    mixed = [menu for menu in complete if menu["truth_score"]["mixed_terminal_menu"]]
    return dict(menus=len(menus), truth_scored_menus=len(complete),
                mixed_complete_menus=len(mixed),
                truth_success_choices_on_mixed=sum(menu["truth_score"]["correct_on_mixed"] for menu in mixed),
                native_success_choices_on_mixed=sum(menu["native_prediction"]["correct_on_mixed"] for menu in mixed),
                truth_score_ties=sum(menu["truth_score"]["exact_score_tie"] for menu in complete),
                native_score_ties=sum(menu["native_prediction"]["exact_score_tie"] for menu in menus),
                native_truth_choice_mismatches=sum(menu["truth_score"]["picked"] !=
                                                  menu["native_prediction"]["picked"] for menu in complete),
                successful_actual_leaves=sum(menu["terminal_costs"].count(0.0) for menu in complete),
                actual_leaves=sum(len(menu["terminal_costs"]) for menu in complete))


def audit_tree(path, criterion, host=None):
    archive = torch.load(path / "REAL_TREE_DATA.pt", map_location="cpu", weights_only=True)
    protocol = archive["protocol"]
    from general_jepa.ant_activity_tree_data import planning_horizon, validate_raw
    from general_jepa.train_native_revision import native_attention

    menus, sources, checks = [], [], []
    for row in archive["fit"] + archive["dev"]:
        source = row["source"]
        with np.load(path / "raw" / f"source{source}.npz") as raw:
            raw_check = validate_raw(raw)
            torch.testing.assert_close(row["true_success"], torch.tensor(raw_check["success"]), rtol=0, atol=0)
            checks.append(dict(source=source, **raw_check))
            source_menus = []
            for branch, node in [(None, row["root"]), *enumerate(row["root"]["children"])]:
                raw_time = node["raw_time"]
                horizon = node["candidate_actions"].shape[1]
                if horizon != planning_horizon(raw_time):
                    raise ValueError("Saved candidate horizon differs from released adaptive schedule")
                mask = node["candidate_observed"]
                if branch is None:
                    native = raw["first_native_cost"]
                    costs = None  # The second decision has not been selected at this root.
                    anchor = row["history_latents"][-1]
                    image, body = raw["prefix_pixels"][-1], raw["prefix_proprio"][-1]
                else:
                    native = raw["second_native_cost"][branch]
                    costs = [float(leaf["terminal_cost"]) for leaf in node["children"]]
                    anchor = node["edge_observations"][-1]
                    image, body = raw["first_edge_pixels"][branch, -1], raw["first_edge_proprio"][branch, -1]
                    if costs != [float(not hit) for hit in raw_check["success"][branch]]:
                        raise ValueError("Saved binary leaf costs differ from actual post-control success")
                truth = score_truth(node, row["goal"], criterion)
                menu = dict(source=source, split=row["split"], raw=raw_time, first_branch=branch,
                            horizon_blocks=horizon, scored_raw=[raw_time + 5 * (horizon - 1), raw_time + 5 * horizon],
                            candidate_observed_blocks=int(mask.sum()), candidate_total_blocks=mask.numel(),
                            observation_coverage=f"{int(mask.sum())}/{mask.numel()}",
                            candidate0_equals_candidate1_actions=bool(torch.equal(node["candidate_actions"][0],
                                                                                 node["candidate_actions"][1])),
                            terminal_costs=costs, truth_score=None,
                            saved_native_cost=prediction_record(native, costs),
                            native_prediction=prediction_record(native, costs))
                if truth is not None:
                    menu["truth_score"] = preference(truth.numpy(), costs)
                    menu["native_truth_score_differences"] = (np.asarray(native) - truth.numpy()).tolist()
                else:
                    menu["truth_score_unavailable_reason"] = "Last2 targets are unobserved; zero padding is not truth"
                if host is not None:
                    with torch.no_grad(), native_attention("ant"):
                        encoded, _ = host.encode_rgb(image[None], body[None])
                        goal, _ = host.encode_rgb(raw["goal_pixels"][None], raw["goal_proprio"][None])
                        torch.testing.assert_close(encoded[0], anchor, atol=1e-5, rtol=1e-5)
                        torch.testing.assert_close(goal[0], row["goal"], atol=1e-5, rtol=1e-5)
                        proper, direct_last1, direct_last2 = [], [], []
                        for candidate in node["candidate_actions"]:
                            # Match the solver's explicit [batch,sample,time,...] expansion.
                            info = dict(pixels=host.preprocess_rgb(image[None])[:, None, None],
                                        embed_0=encoded[:, None, None], goal_embed_0=goal[:, None, None], cost_last_n=2)
                            result = host.model.rollout(info, candidate[None, None])
                            if result["predicted_embed_0"].shape[2] != horizon + 1:
                                raise ValueError("Proper native rollout did not retain every scheduled action block")
                            proper.append(float(host.model.criterion(result)[0, 0]))
                            # The collection's direct get_cost call lacks the sample
                            # dimension. Inspect it separately; never use it as native parity.
                            direct = host.model.rollout(dict(
                                pixels=host.preprocess_rgb(image[None])[:, None],
                                embed_0=encoded[:, None], goal_embed_0=goal[:, None]), candidate[None, None])
                            direct_last1.append(float(host.model.criterion(dict(direct, cost_last_n=1))[0, 0]))
                            direct_last2.append(float(host.model.criterion(dict(direct, cost_last_n=2))[0, 0]))
                    predicted = np.asarray(proper)
                    menu["native_prediction"] = prediction_record(predicted, costs)
                    menu["frozen_model_recompute"] = dict(
                        scores=predicted.tolist(), correct_input_layout="batch,sample,time,channels,height,width; history1",
                        scheduled_predicted_blocks=horizon,
                        max_abs_difference_from_saved=float(np.abs(predicted - native).max()),
                        direct_call_missing_sample_axis_last1=direct_last1,
                        direct_call_missing_sample_axis_last2=direct_last2,
                        direct_call_predicted_blocks=horizon - 2,
                        saved_vs_direct_last1_max_abs=float(np.abs(np.asarray(direct_last1) - native).max()),
                        saved_vs_direct_last2_max_abs=float(np.abs(np.asarray(direct_last2) - native).max()),
                        current_encoding_max_abs_difference=float((encoded[0] - anchor).abs().max()),
                        goal_encoding_max_abs_difference=float((goal[0] - row["goal"]).abs().max()))
                    if truth is not None:
                        menu["native_truth_score_differences"] = (predicted - truth.numpy()).tolist()
                menus.append(menu)
                source_menus.append(menu)
            first = source_menus[0]["native_prediction"]["picked"]
            second = source_menus[1 + first]["native_prediction"]["picked"]
            hits = row["true_success"]
            sources.append(dict(source=source, split=row["split"], actual_success=hits.tolist(),
                                native_greedy_path=[first, second], native_greedy_actual_success=bool(hits[first, second]),
                                fixed_candidate0_at_both_decisions_actual_success=bool(hits[0, 0]),
                                candidate0_second_choice_success_after_either_first=hits[:, 0].tolist(),
                                prefix_hit=row["prefix_hit"]))
    return dict(name=path.name, archive=str(path / "REAL_TREE_DATA.pt"),
                source_split=protocol["source_split"], goal_rule=protocol["goal_rule"],
                hindsight_goal=protocol.get("hindsight_goal", False),
                candidate_definition=protocol["candidate_definition"],
                post_second_policy=protocol["post_second_policy"],
                summary=summary(menus), by_split={split: summary([menu for menu in menus if menu["split"] == split])
                                                for split in ("fit", "dev")},
                raw_label_checks=checks, sources=sources, menus=menus)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--verify-native-model", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    sys.path.insert(0, str(ROOT))
    criterion = native_class().criterion
    host = None
    if args.verify_native_model:
        from general_jepa.train_native_revision import load_host

        host = load_host("ant", torch.device("cpu"))
    trees = [audit_tree(SAVED / name, criterion, host) for name in ("real_tree", "reference_tree")]
    report = dict(schema="ant_saved_native_truth_scoring_audit_v1", gpu_used=False, optimizer_steps=0,
                  native_model_recomputed=host is not None, scorer_source=str(AUTHOR / "h_jepa/models/jepa.py"),
                  native_prediction_source=("Frozen model, correctly expanded solver inputs and last2" if host is not None
                                            else "Saved cost fields only; current-native parity not established"),
                  scoring="Unmodified JEPA.criterion, full fused384, final2 scheduled blocks, SUM, intermediate weight1",
                  success="Real cumulative XY distance<=1m on post-control raw1..350; raw0 excluded",
                  scope="Saved two-decision hybrid trees only; truth scores are diagnostic, never online model input",
                  tie_rule="First index argmin, matching native selection; exact ties reported without perturbation",
                  margin_rule="Minimum failure score minus minimum success score; positive favors a success",
                  root_truth="Roots contain4/36 actual candidate blocks; all6 lack the terminal2 truth and are excluded",
                  child_truth="Each raw60 menu contains34/34 actual candidate blocks; all12 can be scored",
                  remaining_native_operation="Evidence-revised preparation must improve later native action choice in an independent full activity",
                  boundary="Even perfect local truth scoring would not establish learned preparation, faithful prediction, or closed-loop activity benefit",
                  trees=trees)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(output=str(args.output), summaries={tree["name"]: tree["summary"] for tree in trees})))


if __name__ == "__main__":
    main()
