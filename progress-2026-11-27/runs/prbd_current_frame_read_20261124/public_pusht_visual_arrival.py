"""Native visual arrival and committed-state use on the 468-wide PushT host.

The historical main remains the fixed root1079 diagnostic. CommittedDINO and
the full task/future readouts bind the same visual path to the author rollout;
they do not define or train a new preparation law. No author source is edited.
"""
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import public_pusht_host as public
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.append(str(ROOT / "research/p1a"))
sys.path.append(str(ROOT / "runs/prbd_janus_finite_write_20261123"))
from prbd_dino_arrival_native_probe import NativeArrival
from native_write import write


def maximum(left, right):
    return float((left - right).abs().max())


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


class PublicVisualArrival(NativeArrival):
    """Thin host adapter: preserve every public feature at every patch."""

    def __init__(self, model):
        super().__init__(model, state_path="affinity")
        self.visual_dim = model.encoder.emb_dim
        self.proprio_dim = model.proprio_dim
        self.public_dim = self.visual_dim + self.proprio_dim
        self.patches = model.predictor.pos_embedding.shape[1] // model.num_hist
        attention = model.encoder.base_model.blocks[-1].attn
        self.visual_heads = attention.num_heads
        self.visual_head_dim = self.visual_dim // self.visual_heads

    def canonical_obs(self, prediction):
        # The old 404 host selected 384:394 at its first patch. The author 468
        # host carries all 74 proprio features at every patch during recurrence.
        return prediction[..., :self.public_dim]

    def issue(self, *args, **kwargs):
        raise RuntimeError("This check uses only the visual state; predictor-state issue is retired here")


class CommittedDINO:
    """Bind factual public tokens to the author's unchanged rollout computation.

    This is an input binding, not a second world model or a learned receiver.
    The author candidate scorer can use this object in place of ``model``.
    Goals still use the author's independent encoder. Imagined branches replace
    only action channels and never commit to ``frames``. The original host is
    neither monkey-patched nor copied; its actual rollout function is reused.
    """

    def __init__(self, model, frames, *, prediction_trace=None):
        # Prefix-context/privileged variants have additional factual inputs.
        # Refuse those interfaces rather than silently discard their context.
        if type(model).__name__ != "VWorldModel" or model.condition_dim != 0:
            raise TypeError("This binding implements the released Vanilla DINO host only")
        public_dim = model.encoder.emb_dim + model.proprio_dim
        patches = model.predictor.pos_embedding.shape[1] // model.num_hist
        if (frames.ndim != 4 or not 1 <= frames.shape[1] <= model.num_hist
                or frames.shape[2:] != (patches, public_dim)
                or not torch.isfinite(frames).all()):
            raise ValueError("Require finite committed [batch,history,patch,visual+proprio] tokens")
        self.host = model
        self.frames = frames.clone()  # Preserve learning gradients and isolate callers.
        if prediction_trace is not None and not isinstance(prediction_trace, list):
            raise TypeError("prediction_trace must be a per-call list of raw native predictions")
        self.prediction_trace = prediction_trace

    def __getattr__(self, name):
        return getattr(self.host, name)

    def _rollout_encode(self, observation, actions, condition):
        if condition is not None or observation["visual"].shape[1] != self.frames.shape[1]:
            raise ValueError("The requested history differs from the committed history")
        count = actions.shape[0]
        if self.frames.shape[0] not in (1, count) or actions.shape[1] != self.frames.shape[1]:
            raise ValueError("Candidate batches must share the same complete factual history")
        frames = self.frames.expand(count, -1, -1, -1)
        encoded = self.host.encode_act(actions)[:, :, None].expand(-1, -1, frames.shape[2], -1)
        return torch.cat((frames, encoded), -1)

    def rollout(self, observation, actions, rollout_history_size=None):
        if actions.ndim != 3 or actions.shape[1] < self.frames.shape[1]:
            raise ValueError("Supply H-1 factual connecting actions and at least one future action")
        # Use the author's function, including private predicted proprio at every
        # patch, action replacement, final prediction and output separation.
        return type(self.host).rollout(self, observation, actions, rollout_history_size)

    def _rollout_prediction(self, window, condition):
        # The author clones nonterminal predictions before replacing their
        # outgoing action slots. Retain the actual predictor activation first.
        prediction = self.host._rollout_prediction(window, condition)
        if self.prediction_trace is not None:
            self.prediction_trace.append(prediction)
        return prediction


def forecast_from_committed(model, frames, history_actions, future_actions, *, prediction_trace=None):
    """Same native rollout for offline future supervision and planner queries."""
    history = frames.shape[1]
    if (history_actions.ndim != 3 or history_actions.shape[1] != history - 1
            or future_actions.ndim != 3 or not future_actions.shape[1]
            or history_actions.shape[-1] != future_actions.shape[-1]):
        raise ValueError("Real history must have exactly H-1 connecting action blocks")
    count = future_actions.shape[0]
    if history_actions.shape[0] not in (1, count):
        raise ValueError("History actions must match or broadcast over future candidates")
    actions = torch.cat((history_actions.expand(count, -1, -1), future_actions), 1)
    # rollout reads only time shape before _rollout_encode; this is intentionally
    # latent data, never presented as a fresh RGB observation to an encoder.
    observation = {"visual": frames[..., :model.encoder.emb_dim]}
    return CommittedDINO(model, frames, prediction_trace=prediction_trace).rollout(observation, actions)


def task_responses(model, frames, history_actions, future_actions, goal, alpha):
    """Native goal responses at each horizon, using all official modalities.

    ``goal`` is the episode's provided observation, not a hand-written region.
    These are empty-event native scores, not a learned conditional-response
    closure or proof that a fixed menu suffices for future evidence. Goal only
    changes the readout: the factual input and physical rollout are unchanged.
    """
    from planning.candidates import latent_goal_cost
    if goal["visual"].shape[:2] != (1, 1):
        raise ValueError("Provide one episode goal observation, known before the query")
    with torch.no_grad():
        encoded_goal = model.encode_obs(goal)
    trajectory, tokens = forecast_from_committed(model, frames, history_actions, future_actions)
    start = frames.shape[1]
    by_horizon = [latent_goal_cost({key: value[:, start+h:start+h+1]
                                   for key, value in trajectory.items()}, encoded_goal, alpha)
                  for h in range(future_actions.shape[1])]
    scores = {key: torch.stack([row[key] for row in by_horizon], 1) for key in by_horizon[0]}
    return scores, trajectory, tokens


def actual_future_loss(model, frames, history_actions, future_actions, actual_future):
    """Author full visual/proprio objective through the same committed rollout.

    Actual future observations are detached labels. They are never passed to
    the predictor or substituted into its private recurrence. No task mask/PCA.
    This supplies supervision, not a new definition of what prepares reception.
    """
    if actual_future["visual"].shape[:2] != future_actions.shape[:2]:
        raise ValueError("Actual labels must align with every executed future block")
    _, tokens = forecast_from_committed(model, frames, history_actions, future_actions)
    with torch.no_grad():
        target = model.encode_obs(actual_future)
        pieces = [target["visual"]]
        if model.proprio_dim:
            pieces.append(target["proprio"][:, :, None].expand(-1, -1, tokens.shape[2], -1))
        target = torch.cat(pieces, -1)
    return model.latent_loss(tokens[:, frames.shape[1]:], target)


class PublicVisualSource:
    """The same VisualSource dependency as visual_arrival.py, with public dims."""

    def __init__(self, op, prepared_previous, *, visual_gain=None):
        self.op, self.previous_image = op, prepared_previous
        self.visual_gain = visual_gain
        self.patches = op.patches
        self.calls = 0

    def canonical_obs(self, prediction):
        return self.op.canonical_obs(prediction)

    def issue(self, window, state):
        expected = (1, self.op.visual_heads)
        if (state.shape[:2] != expected or state.shape[-1] != self.op.visual_head_dim
                or state.shape[-2] not in (1, window.shape[1] * self.patches)
                or (state.shape[-2] != 1 and state.stride(-2) != 0)):
            raise ValueError("Require the one global visual state or its broadcast view")
        encoded, _ = self.op.read_visual(self.previous_image, state[:, :, :1], visual_gain=self.visual_gain)
        source = window.clone()
        source[:, -1, :, :self.op.visual_dim] = encoded
        self.calls += 1
        return self.op.host.predict(source)[:, -1], {}


class PublicPredictorArrival(PublicVisualArrival):
    """Public feature convention on the existing native predictor-state path.

    This is the old affinity computation, not a newly claimed operator.  The
    visual-only class keeps its fail-fast boundary for archived experiments.
    """

    issue = NativeArrival.issue


def follow_actual_commands(model, previous, current_visual, current_proprio,
                           past_encoded_commands, future_commands, *,
                           predictor_op=None, predictor_state=None):
    """Author recurrence; optionally read one fixed state at each native step.

    Default arguments preserve the archived one-frame visual experiment.
    Private imagined arrivals never update the factual predictor_state.
    """
    if (predictor_op is None) != (predictor_state is None):
        raise ValueError("The conditional path requires both operator and state")
    patches = previous.shape[2]
    current = torch.cat((current_visual, current_proprio[:, None].expand(-1, patches, -1)), -1)
    observation = torch.cat((previous[:, 1:], current[:, None]), 1)
    first_outgoing = model.encode_act(future_commands[:, :1])
    encoded_commands = torch.cat((past_encoded_commands[:, 1:], first_outgoing), 1)
    window = torch.cat((observation, encoded_commands[:, :, None].expand(-1, -1, patches, -1)), -1)
    predictions = []
    for step in range(future_commands.shape[1]):
        if predictor_op is None:
            prediction = model.predict(window)[:, -1:]
        else:
            prediction = predictor_op.issue(window, predictor_state)[0][:, None]
        predictions.append(prediction[:, 0])
        if step + 1 < future_commands.shape[1]:
            # This is the actual author's replacement: retain all predicted
            # patch-wise proprio features and replace only the action channels.
            next_frame = model.replace_actions_from_z(
                prediction.clone(), future_commands[:, step + 1:step + 2])
            window = torch.cat((window, next_frame), 1)[:, -model.num_hist:]
    return torch.stack(predictions, 1)


def metrics(prediction, truth, visual_dim, public_dim):
    error = prediction[..., :public_dim] - truth
    return {
        "visual_MSE_by_H": error[..., :visual_dim].square().mean((0, 2, 3)).cpu().tolist(),
        "proprio_MSE_all_patches_by_H": error[..., visual_dim:public_dim].square().mean((0, 2, 3)).cpu().tolist(),
        "proprio_MSE_first_patch_by_H": error[:, :, 0, visual_dim:public_dim].square().mean((0, 2)).cpu().tolist(),
        "public_MSE_all_features_by_H": error.square().mean((0, 2, 3)).cpu().tolist()}


def source_errors(prediction, truth, op):
    difference = op.canonical_obs(prediction) - truth
    return {"visual_MSE": float(difference[..., :op.visual_dim].double().square().mean()),
            "proprio_MSE_all_patches": float(difference[..., op.visual_dim:].double().square().mean()),
            "public_MSE": float(difference.double().square().mean())}


def main():
    total_started = time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with public.offline_author_imports():
        model, bound, host_metadata = public.load_public_host()
        inputs, commands, input_metadata = public.real_public_inputs(bound)
        inputs = {name: value.cuda() for name, value in inputs.items()}
        commands = commands.cuda()
        if input_metadata["rgb_global_rows"] != [1064, 1069, 1074, 1079, 1084, 1089, 1094, 1099]:
            raise ValueError("This is only the fixed public root1079 migration")
        op = PublicVisualArrival(model)
        vision = model.encoder.base_model
        calls, stage = [], ["encoding_source_and_arrival"]
        hook = model.predictor.register_forward_hook(
            lambda module, arguments, output: calls.append({"stage": stage[0],
                "input_shape": list(arguments[0].shape), "output_shape": list(output.shape),
                "grad_enabled": torch.is_grad_enabled()}))
        started = stamp()
        with torch.no_grad():
            # Preserve visual_arrival.py's one-real-frame-per-encoding layout;
            # batch-size drift must not be conflated with zero-state parity.
            observed = [model.encode_obs({name: value[:, index:index + 1] for name, value in inputs.items()})
                        for index in range(4)]
            prior = {name: torch.cat([frame[name] for frame in observed[:3]], 1) for name in observed[0]}
            arrived = observed[3]
            pixels = model.encoder_transform(inputs["visual"][:, 2:4].flatten(0, 1)).contiguous()
            prepared_previous = op.prepare_visual(vision, pixels[:1])
            prepared_arrival = op.prepare_visual(vision, pixels[1:2])
            zero = pixels.new_zeros(1, op.visual_heads, 1, op.visual_head_dim)
            previous_zero, _ = op.read_visual(prepared_previous, zero)
            arrival_zero, _ = op.read_visual(prepared_arrival, zero)
            previous = torch.cat((prior["visual"], prior["proprio"][:, :, None].expand(-1, -1, op.patches, -1)), -1)
            previous[:, -1, :, :op.visual_dim] = previous_zero
            actual = torch.cat((arrived["visual"][:, 0], arrived["proprio"][:, 0, None].expand(-1, op.patches, -1)), -1)
            past_encoded = model.encode_act(commands[:, :3])
            source_window = torch.cat((previous, past_encoded[:, :, None].expand(-1, -1, op.patches, -1)), -1)
            native_source_window = model.encode_precomputed_obs(prior, commands[:, :3])
        encoding_seconds = stamp() - started
        before_window, before_zero = source_window.clone(), zero.clone()
        source = PublicVisualSource(op, prepared_previous)
        stage[0] = "source_derivative_check"
        started = stamp()
        current = zero.clone().requires_grad_(True)
        issued = source.canonical_obs(source.issue(source_window, current)[0])
        cotangent = torch.zeros_like(issued, requires_grad=True)
        reverse = torch.autograd.grad(issued, current, cotangent, create_graph=True, retain_graph=True)[0]
        direction = torch.sin(torch.arange(zero.numel(), device=zero.device)).reshape_as(zero)
        direction = direction / direction.norm()
        jvp = torch.autograd.grad(reverse, cotangent, direction, retain_graph=True)[0].detach()
        with torch.no_grad():
            plus = source.canonical_obs(source.issue(source_window, .01 * direction)[0])
            minus = source.canonical_obs(source.issue(source_window, -.01 * direction)[0])
            finite_difference = (plus - minus) / .02
        derivative = {"epsilon": .01, "direction": "Same normalized sin(arange(state.numel())) as visual_arrival.py",
                      "JVP_L2": float(jvp.double().norm()),
                      "finite_difference_L2": float(finite_difference.double().norm()),
                      "relative_error": float((jvp - finite_difference).double().norm() / jvp.double().norm()),
                      "seconds": stamp() - started}
        del current, issued, cotangent, reverse
        stage[0] = "one_unit_GN_factual_receipt"
        started = stamp()
        committed_state, receipt = write(source, source_window, actual, zero, space="public")
        receipt_seconds = stamp() - started
        with torch.no_grad():
            prediction_before = source.issue(source_window, zero)[0]
            prediction_after = source.issue(source_window, committed_state)[0]
            native_source_prediction = model.predict(native_source_window)[:, -1]
        started = stamp()
        with torch.no_grad():
            formed_frame, visual_cache = op.read_visual(prepared_arrival, committed_state)
        formation_seconds = stamp() - started
        public_snapshots = (committed_state.clone(), formed_frame.clone(), source_window.clone(), zero.clone())

        # Future commands/targets are consumed only after the actual 1079 frame
        # has been formed. They are all genuinely recorded, never fabricated.
        stage[0] = "actual_H1_to_H4_after_formation"
        started = stamp()
        with torch.no_grad():
            future_commands = commands[:, 3:]
            updated = follow_actual_commands(model, previous, formed_frame, arrived["proprio"][:, 0], past_encoded, future_commands)
            zero_forecast = follow_actual_commands(model, previous, arrival_zero, arrived["proprio"][:, 0], past_encoded, future_commands)
        forecast_seconds = stamp() - started
        stage[0] = "unmodified_author_baseline"
        with torch.no_grad():
            native_root = {name: value[:, 1:4] for name, value in inputs.items()}
            _, native_tokens = model.rollout(native_root, commands[:, 1:])
            native_forecast = native_tokens[:, 3:]
            target = model.encode_obs({name: value[:, 4:] for name, value in inputs.items()})
            truth = torch.cat((target["visual"], target["proprio"][:, :, None].expand(-1, -1, op.patches, -1)), -1)
        stage[0] = "delete_work_state_return_to_author_path"
        with patch.object(op, "read_visual", wraps=op.read_visual) as state_reads:
            with torch.no_grad():
                _, deleted_tokens = model.rollout(native_root, commands[:, 1:])
            deletion_state_reads = state_reads.call_count
        hook.remove()
        if not calls or any(call["input_shape"] != [1, model.num_hist * op.patches, model.emb_dim] for call in calls):
            raise AssertionError("A source/forecast failed to use the real 468-wide author predictor")
        old_parity = maximum(previous_zero, prior["visual"][:, -1])
        arrival_parity = maximum(arrival_zero, arrived["visual"][:, 0])
        group = visual_cache["a"][:, :, 1:, 1:]
        original = visual_cache["native_a"]
        group_mass_error = maximum(group.sum(-1), original[:, :, 1:, 1:].sum(-1))
        outside_error = max(maximum(visual_cache["a"][:, :, 1:, :1], original[:, :, 1:, :1]),
                            maximum(visual_cache["a"][:, :, :1], original[:, :, :1]))
        unchanged = [maximum(before, after) for before, after in zip(public_snapshots, (committed_state, formed_frame, source_window, zero))]
        deletion_error = maximum(deleted_tokens, native_tokens)
        if max(old_parity, arrival_parity, group_mass_error) >= 3e-5 or outside_error != 0:
            raise ArithmeticError(("The original visual parity/mass contract failed",
                                   {"old_parity": old_parity, "arrival_parity": arrival_parity,
                                    "group_mass_error": group_mass_error, "outside_error": outside_error}))
        if derivative["relative_error"] >= .05 or receipt["normal_relative_residual"] >= 1e-3:
            raise ArithmeticError("The original visual derivative/normal-residual contract failed")
        if max(unchanged) != 0 or maximum(before_window, source_window) != 0 or maximum(before_zero, zero) != 0:
            raise ArithmeticError("Private prediction or receipt changed fixed public inputs")
        if deletion_error != 0 or deletion_state_reads != 0:
            raise ArithmeticError("Deleting the state did not restore the actual author path")

        forecasts = {"official_native": native_forecast, "zero_visual_state": zero_forecast,
                     "one_factual_visual_receipt": updated, "deleted_work_state_official_path": deleted_tokens[:, 3:]}
        result = {
            "cohort": "One prelocked official training shard00 episode7 root1079; migration diagnostic only",
            "host": host_metadata, "public_input": input_metadata,
            "source_global_frames": [1064, 1069, 1074], "source_last_executed_commands_half_open": [1074, 1079],
            "arrived_global_frame": 1079, "target_global_frames": [1084, 1089, 1094, 1099],
            "dimensions": {"visual": op.visual_dim, "proprio_each_patch": op.proprio_dim,
                           "public_each_patch": op.public_dim, "action": model.action_dim,
                           "patches": op.patches, "visual_state": list(zero.shape)},
            "mechanism": {"implementation": "Unchanged NativeArrival.prepare_visual/read_visual and native_write.write(space=public)",
                          "gain": None, "damping": 1, "state_scale_after_solve": 1,
                          "normal_equation": "(I+G.T@G)d=G.T@e with summed Frobenius residual; no division by features or patches",
                          "target": "Unmodified current actual author visual encoding and all74 actual proprio features broadcast over196 patches",
                          "source_encoding_layout": "One real frame per native encoding, as in original visual_arrival.py; the separate official rollout retains the author's three-frame root batch",
                          "thin_adapter": "Replace old384:394 first-patch canonicalization by all raw public channels :458; retain every predicted patch proprio channel in private recurrence; use changing real commands via author replacement",
                          "source_state_location": "Only source1074 last real visual block; earlier1064/1069 frame encodings stay fixed",
                          "arrival_state_location": "Only actual1079 image final visual block; then formed frame shared by state-free author predictor",
                          "learned_parameters": 0, "parameter_updates": 0, "simulator_steps": 0},
            "source_receipt": receipt,
            "source_errors": {"before": source_errors(prediction_before, actual, op),
                              "finite_after": source_errors(prediction_after, actual, op),
                              "official_native": source_errors(native_source_prediction, actual, op)},
            "future_errors": {name: metrics(value, truth, op.visual_dim, op.public_dim) for name, value in forecasts.items()},
            "parity": {"source1074_zero_visual_vs_author_max_abs": old_parity,
                       "arrival1079_zero_visual_vs_author_max_abs": arrival_parity,
                       "source_zero_prediction_vs_author_public_max_abs": maximum(prediction_before[..., :op.public_dim], native_source_prediction[..., :op.public_dim]),
                       "zero_future_vs_author_visual_max_abs_by_H": (zero_forecast[..., :op.visual_dim] - native_forecast[..., :op.visual_dim]).abs().amax((0, 2, 3)).cpu().tolist(),
                       "zero_future_vs_author_proprio_max_abs_by_H": (zero_forecast[..., op.visual_dim:op.public_dim] - native_forecast[..., op.visual_dim:op.public_dim]).abs().amax((0, 2, 3)).cpu().tolist(),
                       "deleted_work_state_vs_author_full_tokens_max_abs": deletion_error,
                       "deleted_path_visual_state_reads": deletion_state_reads,
                       "all_public_snapshots_change_max_abs": unchanged},
            "visual_attention": {"group_mass_max_abs": group_mass_error, "outside_attention_max_abs": outside_error,
                                 "row_mass_max_abs": float((visual_cache["a"].sum(-1) - 1).abs().max()),
                                 "response_key_uses_bias": False,
                                 "formed_frame_change_RMS": float((formed_frame - arrival_zero).double().square().mean().sqrt())},
            "state_RMS": float(committed_state.double().square().mean().sqrt()),
            "state_L2": float(committed_state.double().norm()), "state": committed_state.cpu().flatten().tolist(),
            "source_derivative": derivative, "actual_author_predictor_calls": calls,
            "timings_seconds": {"source_and_arrival_encode": encoding_seconds, "receipt": receipt_seconds,
                                "form_current_image": formation_seconds, "updated_and_zero_H4": forecast_seconds,
                                "total": time.perf_counter() - total_started},
            "metric_units": "Dimensionless frozen visual/proprio embedding squared errors; means per feature and patch; first-patch proprio is additionally listed to match author separate_emb and prior bare-host check",
            "limits": "One frozen public training clip. Source residual reduction, finite visual interpretation, and future accuracy are separately reported; no training, generalization, originality or task-success claim."}
        tensors = {"source_window": source_window.cpu(), "source_actual_public": actual.cpu(),
                   "source_prediction_before": prediction_before.cpu(), "source_prediction_finite_after": prediction_after.cpu(),
                   "source_official_prediction": native_source_prediction.cpu(), "state": committed_state.cpu(),
                   "formed_frame": formed_frame.cpu(), "future_actual_public": truth.cpu(),
                   **{name: value.cpu() for name, value in forecasts.items()}}
        tensor_path = HERE / "public_pusht_visual_arrival_tensors.pt"
        torch.save(tensors, tensor_path)
        result["raw_tensors"] = str(tensor_path)
        output = HERE / "public_pusht_visual_arrival_result.json"
        output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({"output": str(output), "source": result["source_errors"],
                          "future": result["future_errors"], "parity": result["parity"],
                          "receipt": receipt, "timings_seconds": result["timings_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
