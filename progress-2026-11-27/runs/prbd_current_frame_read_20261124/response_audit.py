"""Read-only model audit after the locked R1/R2 learning run has completed.

The final-arrival intervention fixes the recipient's real image, factual y,
executed action, and old native window. Only the old two-coordinate response
given to R1 changes. A donor response is an intervention, not a second observed
history with its own correct future for this image.
"""
import argparse
import json
import time

import numpy as np
import torch

import response_learning_archived_pca as experiment


HERE = experiment.HERE
OUTPUT = HERE / "response_learning_audit.json"
TENSORS = HERE / "response_learning_audit.pt"
CONDITIONS = ("own_response", "next_episode_response", "native_old_response")


def restore_reader(model, op, state):
    """Restore the fixed fit-only coordinates without refitting on any data."""
    reader = experiment.NativeResponses.__new__(experiment.NativeResponses)
    reader.model, reader.op = model, op
    device = next(model.predictor.parameters()).device
    for name in ("mean", "axes", "scale", "probe"):
        setattr(reader, name, state[name].to(device))
    reader.mask = experiment.goal_mask(device)
    reader.explained_fraction = state["explained_fraction"]
    if (reader.mean.shape != (384,) or reader.axes.shape != (384, 2)
            or reader.scale.shape != (2,) or reader.probe.shape != (1, 1, 10)
            or not bool((reader.scale > 0).all())):
        raise ValueError("The saved fit-only native response geometry changed")
    if not all(bool(torch.isfinite(getattr(reader, key)).all())
               for key in ("mean", "axes", "scale", "probe")):
        raise ValueError("Nonfinite saved native response coordinates")
    return reader


def difference(left, right):
    delta = left.detach().double() - right.detach().double()
    return dict(max_abs=float(delta.abs().max()), RMS=float(delta.square().mean().sqrt()),
                L2=float(delta.norm()), exactly_equal=torch.equal(left.detach(), right.detach()))


def score(prediction, actual, mask):
    error = (prediction[..., :384].detach().double() - actual[..., :384].double()).square()
    goal = error[:, :, mask].mean((0, 2, 3))
    visual = error.mean((0, 2, 3))
    return dict(goal_visual_MSE_by_H=goal.cpu().tolist(),
                mean_H1_H4_goal_visual_MSE=float(goal.mean()),
                visual_MSE_by_H=visual.cpu().tolist(),
                mean_H1_H4_visual_MSE=float(visual.mean()))


def directed_risk(own, alternative, actual, mask):
    """Positive reduction means own moves toward this recipient's real future.

    delta = own - alternative, correction = actual - alternative.
    MSE(alternative) - MSE(own) = 2 <correction, delta> - ||delta||^2.
    No donor future is used in this calculation.
    """
    own, alternative, actual = [value[..., :384].detach().double()
                                for value in (own, alternative, actual)]
    result = {}
    for name, selection in (("goal_region", mask), ("all_visual", slice(None))):
        delta = (own - alternative)[:, :, selection]
        correction = (actual - alternative)[:, :, selection]
        alignment = (correction * delta).mean((0, 2, 3))
        change = delta.square().mean((0, 2, 3))
        direct = ((alternative - actual).square() - (own - actual).square())[:, :, selection].mean((0, 2, 3))
        identity = 2 * alignment - change
        correction_norm = correction.square().mean((0, 2, 3)).sqrt()
        change_norm = change.sqrt()
        cosine = [float(a / (b * c)) if float(b * c) > 0 else None
                  for a, b, c in zip(alignment, correction_norm, change_norm)]
        result[name] = dict(
            twice_truth_alignment_by_H=(2 * alignment).cpu().tolist(),
            prediction_delta_MSE_by_H=change.cpu().tolist(),
            own_risk_reduction_by_H=direct.cpu().tolist(),
            mean_own_risk_reduction=float(direct.mean()),
            direction_cosine_to_own_truth_by_H=cosine,
            risk_identity_max_abs=float((identity - direct).abs().max()))
    return result


def final_arrival(reader, law, case, old_frames, old_response):
    """R1 plus one R2 solve, before consulting the actual future target."""
    t = 6
    with torch.no_grad():
        fact = reader.fact(case, t)
        target, numerator, denominator = law(old_response, case["commands"][:, t-1], fact)

    def response(u):
        submitted = reader.arrival(old_frames, case, t, u)
        return reader.chi(submitted, case["commands"][:, t-2:t])

    zero = old_frames.new_zeros(1, 6, 1, 64)
    write, solver = experiment.write(
        response, target, zero, steps=experiment.PROTOCOL["write_linearizations"], create_graph=False)
    with torch.no_grad():
        submitted = reader.arrival(old_frames, case, t, write)
        realized = reader.chi(submitted, case["commands"][:, t-2:t])
        prediction = reader.forecast(submitted, case["commands"][:, 4:6], case["commands"][:, 6:10])
    values = dict(old_response=old_response.detach(), fixed_fact=fact.detach(),
                  response_target=target.detach(), numerator=numerator.detach(),
                  denominator=denominator.detach(), write=write.detach(),
                  realized_chi=realized.detach(), submitted_frames=submitted.detach(),
                  prediction=prediction.detach())
    return values, solver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        print(json.dumps(dict(output=str(OUTPUT), conditions=CONDITIONS,
                              model_updates=0, final_arrival_raw=30,
                              scope="recipient-fixed final-arrival intervention and initial/final replay"), indent=2))
        return
    if OUTPUT.exists() or TENSORS.exists():
        raise FileExistsError("Completed audit artifacts cannot be overwritten")
    result_path = HERE / "response_learning_result.json"
    confirmation_path = HERE / "response_learning_confirmation.pt"
    final_path = HERE / "response_learning_checkpoint.pt"
    initial_path = HERE / "response_learning_initial.pt"
    for path in (result_path, confirmation_path, final_path, initial_path):
        if not path.is_file():
            raise FileNotFoundError("The locked learning run must finish first: " + str(path))
    result = json.loads(result_path.read_text(encoding="utf8"))
    final = torch.load(final_path, map_location="cpu", weights_only=True)
    initial = torch.load(initial_path, map_location="cpu", weights_only=True)
    saved = torch.load(confirmation_path, map_location="cpu", weights_only=True)
    if any(record["protocol"] != experiment.PROTOCOL for record in (result, final, initial)):
        raise ValueError("The completed experiment differs from the locked protocol")
    if final["updates_completed"] != experiment.PROTOCOL["updates"]:
        raise ValueError("The saved law has not completed the fixed update budget")
    expected = experiment.PROTOCOL["confirmation_ids"]
    if [row["episode"] for row in saved] != expected or len(saved) != 8:
        raise ValueError("The saved fresh confirmation cohort changed")
    reader_unchanged = {
        key: torch.equal(initial["reader"][key], final["reader"][key])
        for key in ("mean", "axes", "scale", "probe")}
    if not all(reader_unchanged.values()):
        raise ValueError("The fixed fit-only native reader changed during learning")
    torch.manual_seed(experiment.PROTOCOL["seed"])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.perf_counter()
    rows, tensors = [], []
    with experiment.wiring.public.offline_author_imports():
        model, bound, metadata = experiment.wiring.public.load_public_host()
        op = experiment.wiring.PublicVisualArrival(model)
        reader = restore_reader(model, op, final["reader"])
        cases = experiment.load_panel(model, op, bound, "fresh_prefix_panel", list(range(8)), expected)
        law = experiment.RationalLaw().cuda().requires_grad_(False)
        law.load_state_dict(final["law"])
        initial_law = experiment.RationalLaw().cuda().requires_grad_(False)
        initial_law.load_state_dict(initial["law"])
        for index, (case, stored) in enumerate(zip(cases, saved)):
            retained = stored["retained"][-1]
            donor = saved[(index + 1) % len(saved)]
            old_frames = retained["old_frames"].cuda()
            own_response = retained["old_response"].cuda()
            with torch.no_grad():
                native_response = reader.chi(case["frames"][:, 3:6], case["commands"][:, 3:5])
                recomputed_old_response = reader.chi(old_frames, case["commands"][:, 3:5])
                factual = reader.fact(case, 6)
                no_write_frames = reader.arrival(old_frames, case, 6, old_frames.new_zeros(1, 6, 1, 64))
                bare, _ = experiment.baseline(reader, case)
            old_responses = dict(
                own_response=own_response,
                next_episode_response=donor["retained"][-1]["old_response"].cuda(),
                native_old_response=native_response)
            outputs, condition_rows = {}, {}
            actual = case["frames"][:, 7:11]
            for condition in CONDITIONS:
                output, solver = final_arrival(reader, law, case, old_frames, old_responses[condition])
                outputs[condition] = output
                condition_rows[condition] = dict(
                    old_response=output["old_response"].cpu().tolist(),
                    fixed_fact=output["fixed_fact"].cpu().tolist(),
                    response_target=output["response_target"].cpu().tolist(),
                    numerator=output["numerator"].cpu().tolist(),
                    denominator=output["denominator"].cpu().tolist(),
                    write_shape=list(output["write"].shape),
                    write_flat=output["write"].flatten().cpu().tolist(),
                    realized_chi=output["realized_chi"].cpu().tolist(),
                    response_realization=difference(output["realized_chi"], output["response_target"]),
                    native_input_change_from_same_old_window_zero_write=difference(output["submitted_frames"], no_write_frames),
                    native_input_change_from_bare_window=difference(output["submitted_frames"], case["frames"][:, 4:7]),
                    actual_own_future_score=score(output["prediction"], actual, reader.mask), solver=solver)
            own = outputs["own_response"]
            replay_checks = dict(
                fixed_fact=difference(factual, retained["fact"].cuda()),
                old_response=difference(recomputed_old_response, own_response),
                write=difference(own["write"], retained["write"].cuda()),
                submitted_frames=difference(own["submitted_frames"], retained["submitted_frames"].cuda()),
                final_prediction=difference(own["prediction"], stored["real"].cuda()),
                actual_target=difference(actual, stored["target"].cuda()),
                bare_prediction=difference(bare, stored["bare"].cuda()))
            comparisons = {}
            for condition in CONDITIONS[1:]:
                other = outputs[condition]
                comparisons["own_vs_" + condition] = dict(
                    target_delta=(own["response_target"] - other["response_target"]).cpu().tolist(),
                    realized_chi_delta=(own["realized_chi"] - other["realized_chi"]).cpu().tolist(),
                    native_input_delta=difference(own["submitted_frames"], other["submitted_frames"]),
                    directed_actual_own_future_risk=directed_risk(own["prediction"], other["prediction"], actual, reader.mask))
            initial_loss, _, initial_receipts, initial_prediction, _ = experiment.replay(reader, initial_law, case)
            initial_score = score(initial_prediction, actual, reader.mask)
            native_score = score(bare, actual, reader.mask)
            own_score = condition_rows["own_response"]["actual_own_future_score"]
            initial_to_final = directed_risk(own["prediction"], initial_prediction, actual, reader.mask)
            row = dict(episode=case["episode"], donor_episode=donor["episode"],
                       fixed_arrival_raw=30, old_window_raw=[15, 20, 25], current_raw=30,
                       actual_future_raw=experiment.PROTOCOL["future_raw"],
                       replay_checks=replay_checks, conditions=condition_rows, comparisons=comparisons,
                       initial_full_causal_replay=dict(score=initial_score, receipts=initial_receipts),
                       native_score=native_score,
                       initialized_risk_increase_over_native=initial_score["mean_H1_H4_goal_visual_MSE"] - native_score["mean_H1_H4_goal_visual_MSE"],
                       learned_risk_reduction_from_initial=initial_score["mean_H1_H4_goal_visual_MSE"] - own_score["mean_H1_H4_goal_visual_MSE"],
                       initial_to_final_direction=initial_to_final)
            rows.append(row)
            tensors.append(dict(episode=case["episode"], donor_episode=donor["episode"],
                                fixed_old_frames=old_frames.cpu(), fixed_current_actual_frame=case["frames"][:, 6].cpu(),
                                actual_own_future=actual.cpu(), no_write_frames=no_write_frames.cpu(),
                                bare_prediction=bare.cpu(), initial_prediction=initial_prediction.detach().cpu(),
                                conditions={name: {key: value.cpu() for key, value in output.items()}
                                            for name, output in outputs.items()},
                                prediction_delta_own_minus_donor=(own["prediction"] - outputs["next_episode_response"]["prediction"]).cpu()))
            print("audit", case["episode"], "initial", initial_score["mean_H1_H4_goal_visual_MSE"],
                  "learned", own_score["mean_H1_H4_goal_visual_MSE"],
                  "replay max", replay_checks["final_prediction"]["max_abs"], flush=True)
            del outputs, initial_prediction, initial_loss
    summary = dict(
        native_mean_goal_MSE=float(np.mean([row["native_score"]["mean_H1_H4_goal_visual_MSE"] for row in rows])),
        initial_mean_goal_MSE=float(np.mean([row["initial_full_causal_replay"]["score"]["mean_H1_H4_goal_visual_MSE"] for row in rows])),
        learned_mean_goal_MSE=float(np.mean([row["conditions"]["own_response"]["actual_own_future_score"]["mean_H1_H4_goal_visual_MSE"] for row in rows])),
        final_prediction_replay_max_abs=max(row["replay_checks"]["final_prediction"]["max_abs"] for row in rows),
        final_prediction_replay_exact=all(row["replay_checks"]["final_prediction"]["exactly_equal"] for row in rows),
        all_replay_checks_exact=all(check["exactly_equal"] for row in rows for check in row["replay_checks"].values()),
        own_vs_donor_mean_goal_risk_reduction=float(np.mean([
            row["comparisons"]["own_vs_next_episode_response"]["directed_actual_own_future_risk"]["goal_region"]["mean_own_risk_reduction"] for row in rows])))
    report = dict(protocol=experiment.PROTOCOL, source_result=str(result_path),
                  final_checkpoint=str(final_path), initial_checkpoint=str(initial_path),
                  host=metadata, reader_unchanged=reader_unchanged, model_updates=0,
                  intervention="same recipient current o, y, executed action and old_frames; change old_s only",
                  conditions=CONDITIONS, rows=rows, summary=summary,
                  seconds=time.perf_counter()-start,
                  limitations=[
                      "The donor old_s is not a second true history with a known different correct future for this current image.",
                      "All risk and direction scores use only the recipient episode's actual future and executed actions.",
                      "The R1 response probe is fixed q with empty v; its counterfactual physical truth is not observed.",
                      "One local R2 solve reports realized residual; this is not full Q4 or global nonlinear minimum norm.",
                      "Fresh cohorts are receiver-held-out official host training data, not an official unseen-host benchmark."])
    with TENSORS.open("xb") as stream:
        torch.save(dict(protocol=experiment.PROTOCOL, rows=tensors), stream)
    with OUTPUT.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
