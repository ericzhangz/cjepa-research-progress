"""One predeclared unit learning step on public group-disjoint training clips.

Only raw15 writes state; that state reads raw30. This is a deletion intervention,
not an implemented continuous deployment. No coefficient or parameter search.
"""
import json
import sys
import time
from pathlib import Path

import public_pusht_visual_arrival as wiring
import torch
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.append(str(ROOT / "runs/prbd_janus_joint_step_20261123"))
from implicit import implicit_credit

PANEL = HERE / "public_prefix_panel.npz"
BINDING = HERE / "public_prefix_panel.json"
STEP = HERE / "public_visual_gain_learning_step.json"
RESULT = HERE / "public_visual_gain_learning_result.json"
EVIDENCE = HERE / "public_visual_gain_confirmation_tensors.pt"


def save(value, target):
    target.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf8")


def read_split(indices, binding, bound):
    from datasets.common import preprocess_rgb, normalize
    from datasets.pusht import PushTManifest, pusht_normalization
    manifest = PushTManifest(wiring.public.ASSETS / "pusht_manifest.json")
    normalization = pusht_normalization(manifest)
    with np.load(PANEL, allow_pickle=False) as archive:
        sampled = archive["sampled_raw_indices"]
        if not np.array_equal(sampled, np.arange(0, 56, 5)):
            raise ValueError("Require unchanged raw0:5:55 sampling")
        rgb = archive["rgb"][indices].copy()
        public = torch.from_numpy(archive["public_proprio_raw"][indices].copy()).float()
        absolute = torch.from_numpy(archive["executed_absolute_actions"][indices].copy()).float()
        recorded_public = archive["public_proprio_normalized"][indices].copy()
        packed = archive["normalized_action_blocks"][indices].copy()
        episodes = archive["episode_ids"][indices].copy()
        rows = archive["rgb_global_rows"][indices].copy()
    if public.shape != (8, 12, 4) or absolute.shape != (8, 55, 2):
        raise ValueError("Require all eight complete natural clips in each fixed split")
    expected = [binding["episodes"][i]["episode_id_in_shard"] for i in indices]
    if not np.array_equal(episodes, expected) or 7 in episodes:
        raise ValueError("Frozen split or known-root exclusion changed")
    if not torch.equal(public[..., 2:], torch.zeros_like(public[..., 2:])):
        raise ValueError("The released host requires raw zero-filled velocity")
    public = normalize(public, normalization["proprio_mean"], normalization["proprio_std"])
    commands = normalize(absolute, normalization["action_mean"], normalization["action_std"]).reshape(8, 11, 10)
    if not np.array_equal(public.numpy(), recorded_public) or not np.array_equal(commands.numpy(), packed):
        raise ArithmeticError("Panel normalization differs from the frozen author statistics")
    inputs = [{"visual": preprocess_rgb(rgb[i], int(bound.img_size))[None].cuda(),
               "proprio": public[i:i+1].cuda()} for i in range(8)]
    return inputs, commands.cuda(), episodes.tolist(), rows.tolist()


def encode_cases(model, op, inputs, commands):
    cases = []
    with torch.no_grad():
        for index, row in enumerate(inputs):
            # Keep source/current/native targets in the same one-image layout.
            observed = [model.encode_obs({key: value[:, t:t+1] for key, value in row.items()})
                        for t in range(11)]
            source_pixels = model.encoder_transform(row["visual"][:, 2].contiguous()).contiguous()
            current_pixels = model.encoder_transform(row["visual"][:, 6].contiguous()).contiguous()
            source_image = op.prepare_visual(model.encoder.base_model, source_pixels)
            current_image = op.prepare_visual(model.encoder.base_model, current_pixels)
            source_obs = {key: torch.cat([item[key] for item in observed[:3]], 1) for key in observed[0]}
            source_window = model.encode_precomputed_obs(source_obs, commands[index:index+1, :3])
            arrival = torch.cat((observed[3]["visual"][:, 0],
                                 observed[3]["proprio"][:, 0, None].expand(-1, op.patches, -1)), -1)
            previous = torch.cat((torch.cat([item["visual"] for item in observed[3:6]], 1),
                                  torch.cat([item["proprio"] for item in observed[3:6]], 1)[:, :, None].expand(-1, -1, op.patches, -1)), -1)
            past_commands = model.encode_act(commands[index:index+1, 3:6])
            target = torch.cat([item["visual"] for item in observed[7:11]], 1)
            cases.append(dict(source_image=source_image, current_image=current_image,
                              source_window=source_window, arrival=arrival, previous=previous,
                              current_native=observed[6]["visual"][:, 0],
                              current_proprio=observed[6]["proprio"][:, 0],
                              past_commands=past_commands, future_commands=commands[index:index+1, 6:10],
                              target=target))
    return cases


def forecast(model, case, visual):
    return wiring.follow_actual_commands(model, case["previous"], visual, case["current_proprio"],
                                         case["past_commands"], case["future_commands"])


def errors(prediction, case):
    per_h = (prediction[..., :384].double()-case["target"].double()).square().mean((0, 2, 3))
    return dict(visual_MSE_by_H=per_h.tolist(), mean_H1_H4_visual_MSE=float(per_h.mean()))


def receive(op, case, gain):
    source = wiring.PublicVisualSource(op, case["source_image"], visual_gain=gain)
    zero = case["source_window"].new_zeros(1, 6, 1, 64)
    state, diagnostic = wiring.write(source, case["source_window"], case["arrival"], zero, space="public")
    return source, zero, state, diagnostic


def fit_gradient(model, op, cases, theta, episode_ids):
    total = torch.zeros_like(theta)
    direct_total, implicit_total = torch.zeros_like(theta), torch.zeros_like(theta)
    records, states, initial_scores = [], [], []
    for i, case in enumerate(cases):
        began = wiring.stamp()
        source, zero, state, receipt = receive(op, case, theta)
        current = state.detach().requires_grad_(True)
        visual, _ = op.read_visual(case["current_image"], current, visual_gain=theta)
        prediction = forecast(model, case, visual)
        # One equal-weight mean over four times, every patch and visual channel.
        loss = (prediction[..., :384]-case["target"]).square().mean()
        direct, w = torch.autograd.grad(loss, (theta, current))
        prior, indirect, dual = implicit_credit(source, case["source_window"], case["arrival"], zero,
                                                state, w, theta, space="public")
        gradient = direct.detach()+indirect
        if not torch.isfinite(gradient).all():
            raise ArithmeticError(("nonfinite fixed fit gradient", episode_ids[i]))
        total += gradient/8
        direct_total += direct.detach()/8
        implicit_total += indirect/8
        initial_scores.append(errors(prediction.detach(), case))
        states.append(state.detach())
        records.append(dict(episode_id=episode_ids[i], loss=float(loss),
                            direct_gradient_L2=float(direct.norm()), receiver_gradient_L2=float(indirect.norm()),
                            total_gradient_L2=float(gradient.norm()), direct_gradient=direct.detach().cpu().tolist(),
                            receiver_gradient=indirect.cpu().tolist(), complete_gradient=gradient.cpu().tolist(),
                            incoming_zero_state_credit_L2=float(prior.norm()), source_receipt=receipt, adjoint=dual,
                            state_RMS=float(state.square().mean().sqrt()), seconds=wiring.stamp()-began))
        print("fit gradient", i+1, 8, "episode", episode_ids[i], "loss", float(loss),
              "CG", receipt["cg_steps"], "adjoint", dual["dual_iterations"], flush=True)
        del visual, current, prediction, loss
    return total, direct_total, implicit_total, records, states, initial_scores


def summarize(rows):
    names = ("native", "theta_zero_actual_state", "trained_actual_state", "trained_fit_mean_state")
    result = {name:dict(visual_MSE_by_H=np.mean([row["scores"][name]["visual_MSE_by_H"] for row in rows], axis=0).tolist(),
                        mean_H1_H4_visual_MSE=float(np.mean([row["scores"][name]["mean_H1_H4_visual_MSE"] for row in rows])))
              for name in names}
    for baseline in names[:2]+names[3:]:
        improvement = [row["scores"][baseline]["mean_H1_H4_visual_MSE"]
                       -row["scores"]["trained_actual_state"]["mean_H1_H4_visual_MSE"] for row in rows]
        result["trained_gain_vs_"+baseline] = dict(mean=float(np.mean(improvement)),
                                                    individual=improvement, positive_count=sum(value > 0 for value in improvement))
    return result


def main():
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not PANEL.is_file() or not BINDING.is_file():
        raise FileNotFoundError("Wait for the cohort agent's formally completed group panel")
    binding = json.loads(BINDING.read_text())
    if binding["fit_indices"] != list(range(8)) or binding["confirm_indices"] != list(range(8, 16)):
        raise ValueError("Require the frozen 8+8 group allocation")
    if binding["fit_group_ids"] != [5001, 5002] or binding["confirm_group_ids"] != [5003, 5004] or not binding["group_disjoint"]:
        raise ValueError("Require the pre-score physical-group split; never choose by model consequences")
    with wiring.public.offline_author_imports():
        model, bound, host = wiring.public.load_public_host()
        op = wiring.PublicVisualArrival(model)
        theta = next(model.parameters()).new_zeros(384, requires_grad=True)
        began = wiring.stamp()
        fit_inputs, fit_commands, fit_episodes, fit_rows = read_split(binding["fit_indices"], binding, bound)
        fit_cases = encode_cases(model, op, fit_inputs, fit_commands)
        encoding_fit_seconds = wiring.stamp()-began
        gradient, direct, receiver, gradient_rows, initial_states, initial_scores = fit_gradient(
            model, op, fit_cases, theta, fit_episodes)
        norm = gradient.norm()
        if not torch.isfinite(norm) or not float(norm) > 0:
            raise ArithmeticError("The prescribed unit direction is undefined for zero/nonfinite mean gradient")
        trained = -gradient/norm
        theta.requires_grad_(False)
        step = dict(selection_frozen_at_utc=binding["selection_frozen_at_utc"], fit_episodes=fit_episodes,
                    fit_groups=binding["fit_group_ids"], target="mean H1-H4 public visual MSE after raw30",
                    update="theta_after=-mean_gradient/||mean_gradient||_2, from theta_before=0; one fixed Euclidean unit step",
                    parameter_count=384, step_L2=float(trained.norm()), step_RMS=float(trained.square().mean().sqrt()),
                    prescribed_RMS=1/np.sqrt(384), mean_gradient_L2=float(norm),
                    mean_direct_gradient_L2=float(direct.norm()), mean_receiver_gradient_L2=float(receiver.norm()),
                    gradient=gradient.cpu().tolist(), direct_gradient=direct.cpu().tolist(), receiver_gradient=receiver.cpu().tolist(),
                    theta_before=[0.]*384, theta_after=trained.cpu().tolist(),
                    initial_mean_loss=float(np.mean([row["mean_H1_H4_visual_MSE"] for row in initial_scores])),
                    first_order_loss_change_prediction=-float(norm),
                    per_fit_gradient=gradient_rows,
                    derivative_scope="implicit normal-equation derivative evaluated at finite CG commits; not the exact gradient of CG stopping/iterations",
                    confirmation_encoded_or_scored=False, optimizer_steps=1, coefficient_search=False)
        save(step, STEP)
        print("fixed step saved", "gradient L2", float(norm), "theta L2", float(trained.norm()), flush=True)
        # Recompute each true fit receipt at the fixed new theta before forming
        # the sole history-disruption control. No confirmation value enters it.
        trained_fit_states, trained_fit_receipts = [], []
        for case in fit_cases:
            _, _, state, receipt = receive(op, case, trained)
            trained_fit_states.append(state)
            trained_fit_receipts.append(receipt)
        mean_state = torch.stack(trained_fit_states).mean(0)

        confirmation_evidence = dict(predicted_visual={name:[] for name in (
            "native", "theta_zero_actual_state", "trained_actual_state", "trained_fit_mean_state")})

        def evaluate(cases, episodes, group_indices, zero_states=None, trained_states=None, receipts=None, *, capture=False):
            rows = []
            for i, case in enumerate(cases):
                begin = wiring.stamp()
                if zero_states is None:
                    _, _, zero_state, zero_receipt = receive(op, case, theta)
                else:
                    zero_state, zero_receipt = zero_states[i], gradient_rows[i]["source_receipt"]
                if trained_states is None:
                    _, _, trained_state, trained_receipt = receive(op, case, trained)
                else:
                    trained_state, trained_receipt = trained_states[i], receipts[i]
                with torch.no_grad():
                    values = dict(native=case["current_native"],
                                  theta_zero_actual_state=op.read_visual(case["current_image"], zero_state, visual_gain=theta)[0],
                                  trained_actual_state=op.read_visual(case["current_image"], trained_state, visual_gain=trained)[0],
                                  trained_fit_mean_state=op.read_visual(case["current_image"], mean_state, visual_gain=trained)[0])
                    scores = {}
                    for name, value in values.items():
                        prediction = forecast(model, case, value)
                        scores[name] = errors(prediction, case)
                        if capture:
                            confirmation_evidence["predicted_visual"][name].append(prediction[..., :384].detach().cpu().float())
                row = dict(episode_id=episodes[i], group_for_split_only=binding["episodes"][group_indices[i]]["group_id_for_split_only"],
                           scores=scores, zero_receipt=zero_receipt, trained_receipt=trained_receipt,
                           zero_state_RMS=float(zero_state.square().mean().sqrt()),
                           trained_state_RMS=float(trained_state.square().mean().sqrt()),
                           zero_state=zero_state.flatten().cpu().tolist(), trained_state=trained_state.flatten().cpu().tolist(),
                           seconds=wiring.stamp()-begin)
                rows.append(row)
                print("evaluate", episodes[i], {name:round(score["mean_H1_H4_visual_MSE"], 7) for name, score in scores.items()}, flush=True)
            return dict(summary=summarize(rows), rows=rows)

        fit_result = evaluate(fit_cases, fit_episodes, binding["fit_indices"], initial_states,
                              trained_fit_states, trained_fit_receipts)
        # The parameter update is fixed on disk and the fit-only mean state is
        # formed before confirmation inputs are encoded or scored.
        began = wiring.stamp()
        confirm_inputs, confirm_commands, confirm_episodes, confirm_rows = read_split(binding["confirm_indices"], binding, bound)
        confirm_cases = encode_cases(model, op, confirm_inputs, confirm_commands)
        encoding_confirm_seconds = wiring.stamp()-began
        confirm_result = evaluate(confirm_cases, confirm_episodes, binding["confirm_indices"], capture=True)
        confirmation_evidence["predicted_visual"] = {name:torch.cat(values) for name, values
                                                      in confirmation_evidence["predicted_visual"].items()}
        confirmation_evidence.update(target_visual=torch.cat([case["target"].detach().cpu().float() for case in confirm_cases]),
                                     episode_ids=torch.tensor(confirm_episodes),
                                     group_ids=torch.tensor([binding["episodes"][index]["group_id_for_split_only"]
                                                             for index in binding["confirm_indices"]]),
                                     sampled_global_rows=torch.tensor(confirm_rows), target_raw_frames=[35, 40, 45, 50],
                                     fit_step_file=str(STEP), comparison="fixed scores; evidence saved after the sole training step")
        torch.save(confirmation_evidence, EVIDENCE)
        result = dict(host=host, binding=str(BINDING), panel=str(PANEL),
                      selection_frozen_at_utc=binding["selection_frozen_at_utc"], fit_groups=binding["fit_group_ids"],
                      confirm_groups=binding["confirm_group_ids"], official_split="public training shard00; host may have seen these data",
                      scientific_scope="single predefined learning-direction diagnostic, not a training/capacity upper bound or official validation benchmark",
                      mechanism="one real raw10 issuance->raw15 receipt, retained state reads raw30; raw20/25 native; bare predictor H1-H4",
                      deletion_intervention="only raw15 supplies state evidence; no raw20/25/30 state receipts; not an implemented deployment",
                      source_raw_frames=[0, 5, 10], arrival_raw_frame=15, read_raw_frames=[20, 25, 30], target_raw_frames=[35, 40, 45, 50],
                      objective="equal mean visual-only MSE over H1-H4, all196 patches and384 channels; fixed native targets",
                      receiver="unchanged unit damping and state-scale1; full458 public-channel source residual",
                      mean_state_control="trained-theta fit8 mean state, shared by all cases at the same evidence age; history disruption, not strict same-window common-error control",
                      fit_mean_trained_state=mean_state.flatten().cpu().tolist(),
                      fit_mean_trained_state_RMS=float(mean_state.square().mean().sqrt()), step=step,
                      fit8=fit_result, confirm8=confirm_result,
                      confirmation_visual_tensor_evidence=str(EVIDENCE),
                      input_global_sampled_rows=dict(fit=fit_rows, confirm=confirm_rows),
                      timings=dict(fit_encoding_seconds=encoding_fit_seconds, confirm_encoding_seconds=encoding_confirm_seconds,
                                   total_seconds=time.perf_counter()-started),
                      source_solver_convergence_reported_per_case=True, dropped_rows=0, parameter_search=False,
                      host_parameters_frozen=not any(p.requires_grad for p in model.parameters()))
        save(result, RESULT)
        print("saved", RESULT, "seconds", result["timings"]["total_seconds"], flush=True)


if __name__ == "__main__":
    main()
