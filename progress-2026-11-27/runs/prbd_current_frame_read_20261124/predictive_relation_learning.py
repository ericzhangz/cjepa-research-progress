"""One locked formation-learning comparison on actual public PushT trajectories.

The frozen affinity operator is old. The experimental change is amortizing
future-defined native coefficients from factual history, with a context-only
control. Offline fitted coefficients are targets, never test-time oracles.
Two fixed output metrics test a task-region expression interface, not planning.
See PRBD_RESEARCH_LOG.md, 2026-11-25 running protocol, before using these results.
"""
import json
from pathlib import Path
import time

import public_pusht_visual_arrival as wiring
import public_visual_gain_learning as old_data
import numpy as np
import torch
from predictive_relation_receiver import ConditionalResidualizer, DualRidge, FactualScoreState, check_identities


HERE = Path(__file__).resolve().parent
PREFIX = "predictive_relation"
STEPS = 64
LR = .01
FIT_IDS = [0, 1, 2, 3, 101, 102, 103, 104]
TEST_IDS = [405, 406, 407, 409, 410, 411, 412, 413]
PROTOCOL = {
    "fit_episodes": FIT_IDS, "confirmation_episodes": TEST_IDS,
    "updates": STEPS, "Adam_lr": LR, "seed": 0, "ridge": 1.,
    "kernel": "mean standardized feature inner product; training statistics only",
    "source_arrivals_raw": [15, 20, 25, 30], "read_raw": 30,
    "future_raw": [35, 40, 45, 50],
    "goals": ["all_scene", "fixed_PushT_goal_region"],
    "host_updates": 0, "native_reader": "existing NativeArrival affinity",
    "teacher": "fit-only finite H1-H4 native coefficient optimization",
    "test_receiver": "context ridge plus residual-history ridge; no test future argument",
    "scope": "receiver-held-out official training shard; no closed loop or benchmark claim",
}


def save(value, name):
    (HERE / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def goal_mask(device):
    # Public PushT goal geometry, not object ground truth or future RGB.
    # Inverse transform pixel-grid centers into the fixed T's local coordinates.
    axis = (torch.arange(14, dtype=torch.float64) + .5) * 512 / 14
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    dx, dy = xx - 256, yy - 256
    local_x = (dx + dy) / np.sqrt(2.)
    local_y = (-dx + dy) / np.sqrt(2.)
    bar = (local_x.abs() <= 60) & (local_y >= 0) & (local_y <= 30)
    stem = (local_x.abs() <= 15) & (local_y >= 30) & (local_y <= 120)
    mask = (bar | stem).reshape(-1).to(device)
    if not mask.any() or mask.all():
        raise ValueError("Fixed public task region is empty or covers the full scene")
    return mask


def load_cases(model, op, bound, panel_name, indices, expected_ids):
    binding = json.loads((HERE / panel_name).with_suffix(".json").read_text(encoding="utf8"))
    saved_panel = old_data.PANEL
    try:
        old_data.PANEL = (HERE / panel_name).with_suffix(".npz")
        inputs, commands, ids, rows = old_data.read_split(indices, binding, bound)
    finally:
        old_data.PANEL = saved_panel
    if ids != expected_ids:
        raise ValueError(("Locked cohort changed", ids, expected_ids))
    cases = []
    with torch.no_grad():
        for i, image_row in enumerate(inputs):
            observed = [model.encode_obs({key: value[:, t:t+1] for key, value in image_row.items()})
                        for t in range(11)]
            def obs(a, b):
                return {key: torch.cat([item[key] for item in observed[a:b]], 1) for key in observed[0]}
            public = torch.cat((torch.cat([item["visual"] for item in observed], 1),
                                torch.cat([item["proprio"] for item in observed], 1)[:, :, None]
                                .expand(-1, -1, op.patches, -1)), -1)
            source_windows = [model.encode_precomputed_obs(obs(j-3, j), commands[i:i+1, j-3:j])
                              for j in range(3, 7)]
            # Current frames raw20/25/30 and commands already executed at20/25.
            # No future command, no target, no physical metadata in context X.
            context = torch.cat((public[:, 4:7].flatten(1), commands[i:i+1, 4:6].flatten(1)), 1)
            cases.append(dict(episode=ids[i], source_windows=source_windows,
                              source_actual=[public[:, j] for j in range(3, 7)],
                              context=context.detach().cpu().double(),
                              previous=public[:, 3:6], current_native=observed[6]["visual"][:, 0],
                              current_proprio=observed[6]["proprio"][:, 0],
                              past_commands=model.encode_act(commands[i:i+1, 3:6]),
                              future_commands=commands[i:i+1, 6:10], target=public[:, 7:11],
                              current_window=model.encode_precomputed_obs(obs(4, 7), commands[i:i+1, 4:7])))
            print("encoded", panel_name, ids[i], flush=True)
    return cases


def forecast(model, op, case, state=None):
    # Only the recorded commands are read; case['target'] is never consulted.
    return wiring.follow_actual_commands(model, case["previous"], case["current_native"],
                                         case["current_proprio"], case["past_commands"], case["future_commands"],
                                         predictor_op=op if state is not None else None,
                                         predictor_state=state)


def factual_features(op, cases):
    features, records = [], []
    for case in cases:
        per_arrival, errors = [], []
        for window, actual in zip(case["source_windows"], case["source_actual"]):
            state = window.new_zeros(1, op.attn.heads, 1, 64, requires_grad=True)
            prediction = op.canonical_obs(op.issue(window, state)[0])
            error = actual - prediction
            # Score, not an accepted state update; later outcomes teach its use.
            score, = torch.autograd.grad(-.5 * error.square().sum(), state)
            per_arrival.append(score.detach().flatten().cpu().double())
            errors.append(float(error.detach().double().square().mean()))
        scores = torch.stack(per_arrival)
        features.append(scores)
        records.append(dict(episode=case["episode"], source_public_MSE=errors,
                            source_score_L2=scores.norm(dim=1).tolist(),
                            accumulated_score_L2=[float(scores[:j+1].mean(0).norm()) for j in range(4)]))
        print("factual feature", case["episode"], flush=True)
    return torch.stack(features), records


def score(prediction, target, mask):
    error = (prediction[..., :458].double() - target.double()).square()
    return dict(visual_MSE_by_H=error[..., :384].mean((0, 2, 3)).tolist(),
                proprio_MSE_by_H=error[..., 384:].mean((0, 2, 3)).tolist(),
                public_MSE_by_H=error.mean((0, 2, 3)).tolist(),
                goal_visual_MSE_by_H=error[:, :, mask, :384].mean((0, 2, 3)).tolist(),
                goal_public_MSE_by_H=error[:, :, mask].mean((0, 2, 3)).tolist())


def teacher_loss(prediction, target, mask, goal_index):
    error = (prediction[..., :458] - target).square()
    return error.mean() if goal_index == 0 else error[:, :, mask].mean()


def fit_targets(model, op, cases, mask):
    states = torch.zeros(len(cases), 2, op.attn.heads, 1, 64, device="cuda", requires_grad=True)
    optimizer = torch.optim.Adam([states], lr=LR)
    trace = []
    # Exactly 64 full-batch updates. Reporting step64 does not update again.
    for step in range(STEPS + 1):
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for i, case in enumerate(cases):
            row = []
            for g in range(2):
                with torch.set_grad_enabled(step < STEPS):
                    prediction = forecast(model, op, case, states[i:i+1, g])
                    loss = teacher_loss(prediction, case["target"], mask, g)
                    if not torch.isfinite(loss):
                        raise ArithmeticError("Nonfinite fixed teacher objective; no automatic retry")
                    row.append(float(loss.detach()))
                    if step < STEPS:
                        (loss / (2 * len(cases))).backward()
                del prediction, loss
            losses.append(row)
        trace.append(dict(step=step, per_episode_goal_loss=losses,
                          mean_by_goal=np.mean(losses, axis=0).tolist(),
                          state_RMS_by_goal=states.detach().square().mean((0, 2, 3, 4)).sqrt().tolist(),
                          gradient_L2=float(states.grad.norm()) if states.grad is not None else None,
                          seconds=time.perf_counter() - start))
        save(trace, PREFIX + "_training_trace.json")
        print("teacher", step, trace[-1]["mean_by_goal"], "sec", trace[-1]["seconds"], flush=True)
        if step < STEPS:
            optimizer.step()
    return states.detach().cpu().double().flatten(2), trace


class LearnedFormation:
    """Fit-only future coefficients; deployment receives context and actual scores.

    This conditional-regression baseline has two explicit output uses. Calling
    express never mutates a factual cache and has no future-label argument.
    """
    def fit(self, x, scores, targets):
        formed = form(scores).formed()
        self.residualizer = ConditionalResidualizer().fit(
            x, formed, targets,
            target_description="fit-only 64-step H1-H4 native coefficients, all_scene and known goal region")
        history = self.residualizer.history(x, formed)
        self.relation = DualRidge().fit(history, self.residualizer.training_target_residual)
        return self

    def express(self, context, factual_state, goal_index, *, context_only=False):
        if goal_index not in (0, 1) or not isinstance(factual_state, FactualScoreState):
            raise ValueError("Require a known readout and a factual state")
        formed = factual_state.formed()
        common = self.residualizer.context(context)
        if context_only:
            result = common
        else:
            history = self.residualizer.history(context, formed)
            result = common + self.relation.predict(history)
        return result[:, goal_index].reshape(len(context), 16, 1, 64).float().cuda()

    def state_dict(self):
        return dict(version=1, residualizer=self.residualizer.state_dict(), relation=self.relation.state_dict())

    def load_state_dict(self, state):
        if state.get("version") != 1:
            raise ValueError("Unknown receiver state format")
        self.residualizer = ConditionalResidualizer().load_state_dict(state["residualizer"])
        self.relation = DualRidge().load_state_dict(state["relation"])
        return self


def form(arrived_scores):
    """Replay actual arrivals into the deployed constant-size sufficient cache.

    The full sequence is kept only in experiment artifacts for deletions.
    """
    if arrived_scores.ndim != 3 or arrived_scores.shape[1] < 1:
        raise ValueError("Require nonempty [batch, arrivals, features]")
    state = FactualScoreState(arrived_scores.shape[0], arrived_scores.shape[2], device=arrived_scores.device)
    for score_at_arrival in arrived_scores.unbind(1):
        state.append(score_at_arrival)
    return state


def main():
    started = time.perf_counter()
    if (HERE / (PREFIX + "_result.json")).exists():
        raise FileExistsError("Completed protocol cannot be silently rerun/overwritten")
    protocol_path = HERE / (PREFIX + "_protocol.json")
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf8")) != PROTOCOL:
        raise ValueError("Locked protocol differs")
    save(PROTOCOL, protocol_path.name)
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checks = check_identities()
    with wiring.public.offline_author_imports():
        model, bound, host_info = wiring.public.load_public_host()
        op = wiring.PublicPredictorArrival(model)
        mask = goal_mask("cuda")
        fit = load_cases(model, op, bound, "public_prefix_panel", list(range(8)), FIT_IDS)
        confirm = load_cases(model, op, bound, "fresh_prefix_panel", list(range(8)), TEST_IDS)
        zero = torch.zeros(1, 16, 1, 64, device="cuda")
        with torch.no_grad():
            direct = model.predict(fit[0]["current_window"])[:, -1]
            conditional = op.issue(fit[0]["current_window"], zero)[0]
            checks["zero_native_one_step_max_abs"] = float((direct - conditional).abs().max())
            native = forecast(model, op, fit[0])
            zero_forecast = forecast(model, op, fit[0], zero)
            checks["zero_native_H4_max_abs"] = float((native - zero_forecast).abs().max())
        if max(checks["zero_native_one_step_max_abs"], checks["zero_native_H4_max_abs"]) > 3e-5:
            raise ArithmeticError(("Zero state parity failed", checks))
        train_s, train_source = factual_features(op, fit)
        test_s, test_source = factual_features(op, confirm)
        train_x = torch.cat([case["context"] for case in fit])
        test_x = torch.cat([case["context"] for case in confirm])
        torch.save(dict(train_X=train_x, train_scores=train_s, confirm_X=test_x,
                        confirm_scores=test_s, source_records=train_source+test_source, checks=checks),
                   HERE / (PREFIX + "_factual_features.pt"))
        targets, trace = fit_targets(model, op, fit, mask)
        learned = LearnedFormation().fit(train_x, train_s, targets)
        torch.save(dict(teacher_targets=targets, receiver=learned.state_dict(), protocol=PROTOCOL),
                   HERE / (PREFIX + "_receiver_state.pt"))
        fit_scores = []
        with torch.no_grad():
            for i, case in enumerate(fit):
                record = dict(episode=case["episode"], scores={})
                for g, label in enumerate(PROTOCOL["goals"]):
                    for label2, state in (("teacher", targets[i:i+1, g].reshape_as(zero).float().cuda()),
                                          ("amortized", learned.express(train_x[i:i+1], form(train_s[i:i+1]), g))):
                        record["scores"][label+"_"+label2] = score(forecast(model, op, case, state), case["target"], mask)
                fit_scores.append(record)
        rows, saved = [], []
        test_s_before = test_s.clone()
        for i, case in enumerate(confirm):
            row_start = time.perf_counter()
            gn, receipts = zero.clone(), []
            for window, actual in zip(case["source_windows"], case["source_actual"]):
                gn, receipt = wiring.write(op, window, actual, gn, space="public")
                receipts.append(receipt)
            row = dict(episode=case["episode"], scores={}, old_GN_receipts=receipts, state_L2={})
            predictions, states = {}, {}
            with torch.no_grad():
                predictions["native"] = forecast(model, op, case)
                predictions["old_GN"] = forecast(model, op, case, gn)
                for g, label in enumerate(PROTOCOL["goals"]):
                    for name, evidence, common_only in (
                            ("context", test_s[i:i+1], True),
                            ("actual_history", test_s[i:i+1], False),
                            ("cyclic_history", test_s[(i+1) % 8:(i+1) % 8 + 1], False),
                            ("first_only", test_s[i:i+1, :1], False),
                            ("omit_first", test_s[i:i+1, 1:], False)):
                        key = label + "_" + name
                        state = learned.express(test_x[i:i+1], form(evidence), g, context_only=common_only)
                        states[key] = state.cpu()
                        row["state_L2"][key] = float(state.norm())
                        predictions[key] = forecast(model, op, case, state)
                row["scores"] = {key: score(value, case["target"], mask) for key, value in predictions.items()}
                row["task_change_native_output_RMS"] = float((predictions["all_scene_actual_history"]
                    - predictions["fixed_PushT_goal_region_actual_history"]).square().mean().sqrt())
            row["seconds"] = time.perf_counter() - row_start
            rows.append(row)
            saved.append(dict(episode=case["episode"], actual_future=case["target"].cpu(),
                              states=states, old_GN_state=gn.cpu(),
                              predictions={key: value.cpu() for key, value in predictions.items()}))
            save(rows, PREFIX + "_confirmation_progress.json")
            print("confirmed", case["episode"], row["seconds"], flush=True)
        checks["expression_did_not_mutate_factual_cache"] = torch.equal(test_s, test_s_before)
        if not checks["expression_did_not_mutate_factual_cache"]:
            raise AssertionError("Expression altered public formation cache")
        summary = {arm: {metric: np.mean([row["scores"][arm][metric] for row in rows], 0).tolist()
                         for metric in rows[0]["scores"][arm]} for arm in rows[0]["scores"]}
        differences = {}
        for label in PROTOCOL["goals"]:
            for control in ("context", "cyclic_history", "first_only", "omit_first"):
                gain = [float(np.mean(row["scores"][label+"_"+control]["public_MSE_by_H"]))
                        - float(np.mean(row["scores"][label+"_actual_history"]["public_MSE_by_H"])) for row in rows]
                differences[label+"_actual_gain_vs_"+control] = dict(mean=np.mean(gain), per_episode=gain,
                                                                   positive_count=sum(x > 0 for x in gain))
        torch.save(saved, HERE / (PREFIX + "_confirmation_tensors.pt"))
        result = dict(protocol=PROTOCOL, host=host_info, checks=checks,
                      goal_patch_indices=mask.nonzero().flatten().cpu().tolist(),
                      training_source=train_source, confirmation_source=test_source,
                      teacher_initial=trace[0], teacher_final=trace[-1], fit_scores=fit_scores,
                      confirmation=rows, summary=summary, differences=differences,
                      seconds=time.perf_counter()-started,
                      limits=["Small receiver-held-out cohort from host training shard, not official test set.",
                              "Native affinity is old; regression/amortization are borrowed, not a new claimed core.",
                              "Future-trained coefficients are finite targets with possible coordinate nonidentifiability.",
                              "Conditional residualization is estimated; eight trajectories do not identify exact conditional means.",
                              "Mean score cache loses ordering and does not implement condition-change reasoning.",
                              "Goal-region accuracy is a precision surrogate, not task success or active preparation.",
                              "Actual recorded futures give no counterfactual or closed-loop guarantee."])
        save(result, PREFIX + "_result.json")
        print(json.dumps(dict(checks=checks, summary=summary, differences=differences), indent=2), flush=True)


if __name__ == "__main__":
    main()
