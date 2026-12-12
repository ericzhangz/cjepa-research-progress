"""Aggregate the fixed FourRoom study. No fitting or new simulation."""
from collections import Counter
import json
from math import fsum, sqrt

import torch

from general_jepa.evaluate_native_activity import ARMS, DEV, MODES, NO_POST, STUDY
from general_jepa.train_standard_ant_activity import write_json


def load(name):
    return json.loads((STUDY/name).read_text(encoding="utf-8"))


def total(rows, field):
    return fsum(row[field] for row in rows)


def mean_by_block(rows, field, count):
    return total(rows, field) / total(rows, count)


def training(arm):
    fit = load(f"{arm}/fit.json")
    steps = fit["steps"]
    start, final = fit["initial"], fit["final"]
    rows = [r for batch in final["batches"] for r in batch["trajectories"]]
    assert len(steps) == 4 and len(rows) == 48
    assert len({(r["round"], r["source"], r["repeat"]) for r in rows}) == 48
    assert not set(DEV).intersection(r["source"] for r in rows)
    assert abs(total(rows, "contribution") / 4 - final["activity"]) < 1e-12
    counts = Counter((r["round"], r["source"]) for r in rows if not r["failed"])
    assert all(s["update_l2"] > 0 for s in steps)
    assert fit["parameters"] == 62784 and fit["max_weight_error_from_B"] < 2e-5
    return dict(parameters=fit["parameters"], base_error=fit["max_weight_error_from_B"],
                steps=len(steps), counts={k:int(total(steps, k)) for k in ("actual_count","probe_count","decisions","active")},
                hits_by_round_source={f"{i}/{j}": counts[i,j] for i,j in sorted({(r["round"],r["source"]) for r in rows})},
                weights_ess=final["ess"], max_weight=final["max_weight"], min_weight=final["min_weight"],
                initial=[start[k] for k in ("activity","actual","probes")],
                final=[final[k] for k in ("activity","actual","probes")],
                gradient=[s["activity_l2"] for s in steps], mix_activity=[s["mix_activity_l2"] for s in steps],
                physical=[s["grounding_l2"] for s in steps], delta=[s["update_l2"] for s in steps],
                per_round=[fsum(r["contribution"] for r in rows if r["round"]==k)/2 for k in (1,2)],
                seconds=fit["elapsed"], step_seconds=total(steps, "seconds"),
                peak_allocated_MiB=max(s["peak_bytes"] for s in steps)/2**20)


def deployment(rows):
    complete, candidates = total(rows,"complete"), total(rows,"probes")
    n, blocks = total(rows,"decisions"), total(rows,"blocks")
    return dict(actual_first_hit=[r["first_hit_raw"] for r in rows],
                success=sum(r["success"] for r in rows), actions=int(total(rows,"raw")),
                raw_first_diff=[r["first_different_action"] for r in rows],
                steps_different=int(total(rows,"different_steps")), common_steps=int(total(rows,"common_steps")),
                complete=int(complete), probes=int(candidates), decisions=int(n), blocks=int(blocks),
                actual_mse=total(rows,"actual_sse")/complete, probed_mse=total(rows,"probe_sse")/candidates,
                private_to_issued_rmse=sqrt(total(rows,"first_gap_sse")/n),
                private_ms=total(rows,"private_seconds")*1000/n, issue_ms=total(rows,"issue_seconds")*1000/blocks,
                submit_ms=total(rows,"submit_seconds")*1000/complete,
                solves=int(total(rows,"solves")), seconds=total(rows,"seconds"),
                response_ms=total(rows,"response_seconds")*1000/n,
                full_solve_ms=total(rows,"original_solve_seconds")*1000/n,
                full_response_ms=(total(rows,"response_seconds") - total(rows,"planner_seconds")
                                  + total(rows,"original_solve_seconds"))*1000/n)


def paired(rows):
    ds = [d for row in rows for d in row["decisions"]]
    pairs = [d for d in ds if "contrast_blocks" in d]
    ordered = [d for d in pairs if d["true_margin"] != 0]
    return dict(n=len(ds), top_changes=sum(d["top"] != d["observed_top"] for d in ds),
                choice_changes=sum(len(r["flips"]) for r in rows), flips=[r["flips"] for r in rows],
                mean_centered_rms=total(ds,"centered_rms")/len(ds), mean_tv=total(ds,"probability_tv")/len(ds),
                max_tv=max(d["probability_tv"] for d in ds),
                actual_mse=mean_by_block(rows,"actual_sse","complete"),
                complete=int(total(rows,"complete")), probes=int(total(ds,"probes")),
                probe_mse=mean_by_block(ds,"probe_sse","probes"),
                contrast_mse=mean_by_block(pairs,"contrast_sse","contrast_blocks") if pairs else None,
                contrast_blocks=int(total(pairs,"contrast_blocks")), pairs=len(pairs), ordered=len(ordered),
                sign_hits=sum(d["true_margin"]*d["estimated_margin"] > 0 for d in ordered))


def first_split(first, second):
    """Use two already executed probe branches only at the first different commitment."""
    def check_real_prefix(xs, ys):
        for u, v in zip(xs, ys, strict=True):
            for key in ("action", "actual_controls", "xy", "success"):
                assert torch.equal(u[key], v[key])
            if u["observed"] is None:
                assert v["observed"] is None and torch.equal(u["partial_observed"], v["partial_observed"])
            else:
                assert torch.equal(u["observed"], v["observed"])
            # FourRoom pads inactive distractor slots with pairs of NaNs.
            x, y = u["distractors"], v["distractors"]
            inactive = torch.isnan(x).all(-1)
            assert torch.isfinite(x[~inactive]).all()
            torch.testing.assert_close(x, y, rtol=0, atol=0, equal_nan=True)

    for key in ("initial_anchor", "goal"):
        assert torch.equal(first[key], second[key])
    for a, b in zip(first["decisions"], second["decisions"]):
        assert a["raw_start"] == b["raw_start"] and a["block_index"] == b["block_index"]
        for key in ("planner_sampler_before", "planner_sampler_after", "native_bank_actions",
                    "native_bank_costs", "candidates", "candidate_commands", "sampling_before"):
            assert torch.equal(a[key], b[key])
        assert torch.equal(a["probe_observations"][0], b["probe_observations"][0])
        i, j = a["selected_index"], b["selected_index"]
        if i == j:
            assert torch.equal(a["probe_observations"], b["probe_observations"])
            continue
        check_real_prefix(first["blocks"][:a["block_index"]], second["blocks"][:b["block_index"]])
        def value(d, k):
            pos = d["probe_indices"].tolist().index(k)
            z = d["probe_observations"][pos]
            return (z[-2:]-first["goal"]).square().sum().item()
        return dict(raw=a["raw_start"], horizon=len(a["candidates"][0]), indices=[i,j],
                    actual_score_diff=value(a,i)-value(b,j),
                    predicted_diffs=[float(d["scores"][i]-d["scores"][j]) for d in (a,b)],
                    native_diff=float(a["native_scores"][i]-a["native_scores"][j]),
                    first_hit=[first["first_hit_raw"],second["first_hit_raw"]])
    assert len(first["decisions"]) == len(second["decisions"])
    assert first["first_hit_raw"] == second["first_hit_raw"]
    check_real_prefix(first["blocks"],second["blocks"])
    return None


def all_splits(mode, pairs):
    splits = {pair:[] for pair in pairs}
    for source in DEV:
        traces = {}
        for arm in (*ARMS, NO_POST):
            path = STUDY/arm/mode/f"source{source:02d}.pt"
            if arm == NO_POST and not path.exists():
                traces[arm] = traces["shared"]
            else:
                saved = torch.load(path, map_location="cpu", weights_only=True)
                assert saved["arm"] == arm and saved["encoder_cudnn_tf32"]
                traces[arm] = saved["episode"]
        for pair in pairs:
            a,b = pair.split("/")
            splits[pair].append(first_split(traces[a],traces[b]))
    return splits


def main():
    train = {arm:training(arm) for arm in ARMS}
    actual = load("EVALUATION.json")
    replay = load("MATCHED.json")
    index = {(r["selection"],r["arm"],r["source"]):r for r in actual}
    fixed = {(r["selection"],r["arm"],r["source"]):r for r in replay}
    assert len(index)==len(actual) and len(fixed)==len(replay)==len(DEV)*len(MODES)*(len(ARMS)+1)
    report = dict(train=train, sources=DEV, closed_loops=len(actual), solves=int(total(actual,"solves")),
                  decisions=int(total(actual,"decisions")), seconds=total(actual,"seconds"))
    for mode in MODES:
        matched = {a:paired([fixed[mode,a,s] for s in DEV]) for a in (*ARMS, NO_POST)}
        online = {a:deployment([index[mode,a,s] for s in DEV]) for a in ARMS}
        assert not matched["shared"]["choice_changes"] and not matched["shared"]["max_tv"]
        for name in ("actual_mse","probe_mse"):
            base = online["shared"]["probed_mse" if name == "probe_mse" else name]
            assert abs(base - matched["shared"][name]) < 1e-6
        post_hits, intervention = [], []
        for s in DEV:
            key = mode,NO_POST,s
            ran = key in index
            assert ran == bool(fixed[key]["flips"])
            row = index[key] if ran else index[mode,"shared",s]
            post_hits.append(row["first_hit_raw"])
            intervention.append(dict(source=s,rerun=ran,first_different_action=row["first_different_action"]))
        hits = {a:online[a]["actual_first_hit"] for a in ARMS} | {NO_POST:post_hits}
        diffs = {}
        for a,b in (("shared","query"),("shared","static"),("shared","shared_phys"),
                    ("query","query_phys"), ("shared_phys","query_phys"),("shared",NO_POST)):
            labels = [(u>0,v>0) for u,v in zip(hits[a],hits[b],strict=True)]
            diffs[f"{a}/{b}"] = dict(wins=labels.count((True,False)), losses=labels.count((False,True)),
                                     both=labels.count((True,True)), neither=labels.count((False,False)))
        m = {a:v["success"] for a,v in online.items()}
        effect = ((m["shared"]-m["shared_phys"])-(m["query"]-m["query_phys"]))/len(DEV)
        report[mode] = dict(online=online, paired=matched, hits=hits, post_intervention=intervention,
                            first_split=all_splits(mode, diffs),
                            paired_success=diffs, observed_success_difference_of_differences=effect)
        print(mode, hits, "selection flips at fixed roots", {k:r["choice_changes"] for k,r in matched.items()})
    write_json(STUDY/"SUMMARY.json", report)


if __name__ == "__main__":
    main()
