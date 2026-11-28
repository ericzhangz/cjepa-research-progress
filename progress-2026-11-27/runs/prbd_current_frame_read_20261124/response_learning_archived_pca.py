"""Locked R1/R2 learning pilot on the existing ordinary public PushT clips.

Archived fixed-proxy pilot: its two PCA responses and fixed region/probe are
not the activity-preparation model. This implements only the empty-future-event
native response subpath, not full Q4. There are no counterfactual future labels.
"""
import argparse
import json
from pathlib import Path
import time
import types

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

import public_pusht_visual_arrival as wiring
import public_visual_gain_learning as data
from predictive_relation_learning import goal_mask
from response_write import write, self_check

HERE = Path(__file__).resolve().parent
PREFIX = "response_learning"
PROTOCOL = dict(
    fit_ids=[0, 1, 2, 3, 101, 102, 103, 104],
    confirmation_ids=[405, 406, 407, 409, 410, 411, 412, 413],
    arrivals_raw=[15, 20, 25, 30], future_raw=[35, 40, 45, 50],
    response_dimension=2, response_query="five absolute controls at public goal centre (256,256)",
    response="tanh of two fit-only PCA coordinates of native H1 goal-region visual mean",
    event_condition="empty v only; not full Q4", write_linearizations=1,
    numerator_features="1,s(2),tanh(executed action)(10),fixed y(4),s*y(8)",
    denominator="1+c.r; c=v/(1+L1(v)); bounded r; no epsilon or clipping",
    initialization="fit-only minimum-norm least squares to bare-native next responses, d=1",
    optimizer="Adam", learning_rate=.001, updates=16, seed=0,
    batch="all 8 episodes, sequential microbatches, no prefix detach",
    loss="mean actual H1-H4 fixed-goal-region visual latent MSE at raw30",
    host_trainable_parameters=0, rank_rule="dimension times native precision epsilon",
    scope="receiver-held-out official host training shard; no matched-history truth; no closed loop",
)


def save(value, suffix):
    (HERE / (PREFIX + suffix)).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def checkpoint_native_blocks(model):
    # Same native operations and weights; recomputation is only a memory policy.
    transformer = model.predictor.transformer
    original = transformer.forward

    def forward(this, x):
        if not torch.is_grad_enabled():
            return original(x)
        for attention, feedforward in this.layers:
            def block(value, attn=attention, ff=feedforward):
                value = attn(value) + value
                return ff(value) + value
            x = checkpoint(block, x, use_reentrant=False)
        return this.norm(x)

    transformer.forward = types.MethodType(forward, transformer)
    return original


def load_panel(model, op, bound, name, indices, expected):
    binding = json.loads((HERE / (name + ".json")).read_text(encoding="utf8"))
    old = data.PANEL
    try:
        data.PANEL = HERE / (name + ".npz")
        inputs, commands, ids, _ = data.read_split(indices, binding, bound)
    finally:
        data.PANEL = old
    if ids != expected:
        raise ValueError("Locked episode split changed")
    cases = []
    with torch.no_grad():
        for i, row in enumerate(inputs):
            frames, prepared = [], []
            for t in range(11):
                encoded = model.encode_obs({key: value[:, t:t+1] for key, value in row.items()})
                frames.append(torch.cat((encoded["visual"][:, 0],
                                         encoded["proprio"][:, 0, None].expand(-1, 196, -1)), -1))
                if 3 <= t <= 6:
                    pixels = model.encoder_transform(row["visual"][:, t].contiguous()).contiguous()
                    prepared.append(op.prepare_visual(model.encoder.base_model, pixels))
            cases.append(dict(episode=ids[i], frames=torch.stack(frames, 1),
                              prepared=prepared, commands=commands[i:i+1],
                              public_proprio=row["proprio"]))
            print("encoded", ids[i], flush=True)
    return cases


class NativeResponses:
    """No learned answer head: the same native predictor produces every chi."""
    def __init__(self, model, op, fit_cases, probe):
        self.model, self.op, self.probe = model, op, probe
        self.mask = goal_mask(probe.device)
        samples = torch.cat([case["frames"][:, 2:11, self.mask, :384].mean(2).reshape(-1, 384)
                             for case in fit_cases]).double()
        self.mean = samples.mean(0).float()
        _, singular, vh = torch.linalg.svd(samples - samples.mean(0), full_matrices=False)
        self.axes = vh[:2].T.float()
        self.scale = (singular[:2] / np.sqrt(len(samples) - 1)).float()
        if not bool((self.scale > 0).all()):
            raise ArithmeticError("Rank-two empirical observable basis does not exist")
        self.explained_fraction = float(singular[:2].square().sum() / singular.square().sum())

    def read(self, visual):
        pooled = visual[..., self.mask, :384].mean(-2)
        return torch.tanh(((pooled - self.mean) @ self.axes) / self.scale)

    def forecast(self, frames, past_commands, future_commands):
        commands = torch.cat((past_commands, future_commands[:, :1]), 1)
        act = self.model.encode_act(commands)[:, :, None].expand(-1, -1, 196, -1)
        window = torch.cat((frames, act), -1)
        result = []
        for h in range(future_commands.shape[1]):
            output = self.model.predict(window)[:, -1:]
            result.append(output[:, 0])
            if h + 1 < future_commands.shape[1]:
                next_frame = self.model.replace_actions_from_z(output.clone(), future_commands[:, h+1:h+2])
                window = torch.cat((window, next_frame), 1)[:, -3:]
        return torch.stack(result, 1)

    def chi(self, frames, past_commands):
        return self.read(self.forecast(frames, past_commands, self.probe)[:, 0]).flatten()

    def fact(self, case, t):
        # These are independently encoded factual features, never revised z+.
        return torch.cat((self.read(case["frames"][:, t]).flatten(),
                          case["public_proprio"][:, t, :2].tanh().flatten()))

    def arrival(self, old_frames, case, t, u):
        visual, _ = self.op.read_visual(case["prepared"][t-3], u)
        current = torch.cat((visual, case["frames"][:, t, :, 384:]), -1)
        return torch.cat((old_frames[:, 1:], current[:, None]), 1)

    def state_dict(self):
        return dict(mean=self.mean.cpu(), axes=self.axes.cpu(), scale=self.scale.cpu(),
                    probe=self.probe.cpu(), explained_fraction=self.explained_fraction)


class RationalLaw(torch.nn.Module):
    """One globally nonzero local rational chart; not inferred physical K."""
    def __init__(self):
        super().__init__()
        self.numerator = torch.nn.Parameter(torch.zeros(2, 25))
        self.denominator = torch.nn.Parameter(torch.zeros(2, 16))

    @staticmethod
    def features(s, a, y):
        r = torch.cat((s, a.flatten().tanh(), y))
        return r, torch.cat((r.new_ones(1), r, (s[:, None] * y[None]).flatten()))

    def forward(self, s, a, y):
        r, phi = self.features(s, a, y)
        c = self.denominator / (1 + self.denominator.abs().sum(1, keepdim=True))
        p = self.numerator @ phi
        d = 1 + c @ r
        if not bool(torch.isfinite(d).all()) or not bool((d > 0).all()):
            raise ArithmeticError("The fixed rational chart lost its positive denominator")
        return p / d, p, d


def initialize(law, reader, cases):
    features, targets, rows = [], [], []
    with torch.no_grad():
        for case in cases:
            for t in range(3, 7):
                s = reader.chi(case["frames"][:, t-3:t], case["commands"][:, t-3:t-1])
                target = reader.chi(case["frames"][:, t-2:t+1], case["commands"][:, t-2:t])
                _, phi = law.features(s, case["commands"][:, t-1], reader.fact(case, t))
                features.append(phi.cpu().double())
                targets.append(target.cpu().double())
                rows.append(dict(episode=case["episode"], arrival_raw=5*t,
                                 before=s.cpu().tolist(), bare_after=target.cpu().tolist()))
        x, y = torch.stack(features), torch.stack(targets)
        solution = torch.linalg.lstsq(x, y, driver="gelsd")
        law.numerator.copy_(solution.solution.T.to(law.numerator))
    return dict(samples=len(x), design_rank=int(solution.rank),
                singular_values=solution.singular_values.tolist(),
                native_initialization_response_MSE=float((x @ solution.solution-y).square().mean()),
                rows=rows)


def replay(reader, law, case, *, learn=False, reset=False, audit=False):
    frames = case["frames"][:, :3]
    s = reader.chi(frames, case["commands"][:, :2])
    receipts, retained = [], []
    for t in range(3, 7):
        if reset:
            s = reader.chi(case["frames"][:, t-3:t], case["commands"][:, t-3:t-1])
        y = reader.fact(case, t)
        target, p, d = law(s, case["commands"][:, t-1], y)
        # Capture the old factual window once: the callback must not use a later commit.
        old_frames = frames
        def response(u, old=old_frames, index=t):
            return reader.chi(reader.arrival(old, case, index, u), case["commands"][:, index-2:index])
        zero = frames.new_zeros(1, 6, 1, 64)
        u, receipt = write(response, target, zero, steps=PROTOCOL["write_linearizations"], create_graph=learn)
        frames = reader.arrival(old_frames, case, t, u)
        s_after = reader.chi(frames, case["commands"][:, t-2:t])
        receipts.append(dict(arrival_raw=t*5, old_response=s.detach().cpu().tolist(),
                             fixed_fact=y.cpu().tolist(), target=target.detach().cpu().tolist(),
                             numerator=p.detach().cpu().tolist(), denominator=d.detach().cpu().tolist(),
                             submitted_response=s_after.detach().cpu().tolist(), solver=receipt))
        if audit:
            retained.append(dict(old_frames=old_frames.detach(), old_response=s.detach(),
                                 submitted_frames=frames.detach(), write=u.detach(), fact=y.detach()))
        s = s_after  # The response actually realized by the shared host, not the target.
        if not learn:
            s, frames = s.detach(), frames.detach()
    prediction = reader.forecast(frames, case["commands"][:, 4:6], case["commands"][:, 6:10])
    error = (prediction[..., :384] - case["frames"][:, 7:11, :, :384]).square()
    loss = error[:, :, reader.mask].mean()
    metrics = dict(goal_visual_MSE_by_H=error[:, :, reader.mask].detach().double().mean((0, 2, 3)).cpu().tolist(),
                   visual_MSE_by_H=error.detach().double().mean((0, 2, 3)).cpu().tolist())
    return loss, metrics, receipts, prediction, retained


def baseline(reader, case):
    with torch.no_grad():
        prediction = reader.forecast(case["frames"][:, 4:7], case["commands"][:, 4:6], case["commands"][:, 6:10])
        error = (prediction[..., :384] - case["frames"][:, 7:11, :, :384]).double().square()
        return prediction, dict(goal_visual_MSE_by_H=error[:, :, reader.mask].mean((0, 2, 3)).cpu().tolist(),
                                visual_MSE_by_H=error.mean((0, 2, 3)).cpu().tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        print(json.dumps(PROTOCOL, indent=2)); return
    if (HERE / (PREFIX + "_result.json")).exists():
        raise FileExistsError("A completed locked experiment cannot be overwritten")
    protocol_file = HERE / (PREFIX + "_protocol.json")
    if protocol_file.exists() and json.loads(protocol_file.read_text(encoding="utf8")) != PROTOCOL:
        raise ValueError("Frozen protocol changed")
    save(PROTOCOL, "_protocol.json")
    save(self_check(), "_solver_check.json")
    torch.manual_seed(0)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    start = time.perf_counter()
    with wiring.public.offline_author_imports():
        from datasets.pusht import PushTManifest, pusht_normalization
        from datasets.common import normalize
        model, bound, metadata = wiring.public.load_public_host()
        op = wiring.PublicVisualArrival(model)
        fit = load_panel(model, op, bound, "public_prefix_panel", list(range(8)), PROTOCOL["fit_ids"])
        test = load_panel(model, op, bound, "fresh_prefix_panel", list(range(8)), PROTOCOL["confirmation_ids"])
        normal = pusht_normalization(PushTManifest(wiring.public.ASSETS / "pusht_manifest.json"))
        probe = normalize(torch.full((1, 5, 2), 256.), normal["action_mean"], normal["action_std"]).reshape(1, 1, 10).cuda()
        reader = NativeResponses(model, op, fit, probe)
        original_forward = model.predictor.transformer.forward
        with torch.no_grad():
            check_before = reader.chi(fit[0]["frames"][:, :3], fit[0]["commands"][:, :2])
        checkpoint_native_blocks(model)
        parity_input = fit[0]["frames"][:, :3].detach().requires_grad_(True)
        check_after = reader.chi(parity_input, fit[0]["commands"][:, :2])
        torch.testing.assert_close(check_before, check_after, rtol=0, atol=0)
        parity_error = float((check_before-check_after).detach().abs().max())
        del check_after, parity_input
        law = RationalLaw().cuda()
        initialization = initialize(law, reader, fit)
        save(initialization, "_initialization.json")
        torch.save(dict(protocol=PROTOCOL, reader=reader.state_dict(), law=law.state_dict()), HERE / (PREFIX + "_initial.pt"))
        # Anchor the actual encoded arrival and native query at the same interface.
        with torch.no_grad():
            zero_visual, _ = op.read_visual(fit[0]["prepared"][0], torch.zeros(1,6,1,64,device="cuda"))
            zero_error = float((zero_visual-fit[0]["frames"][:,3,:,:384]).abs().max())
            # Existing selective_expression_probe.json declares 3e-5 for this
            # explicit-softmax vs author attention path, before this experiment.
            torch.testing.assert_close(zero_visual, fit[0]["frames"][:,3,:,:384], rtol=0, atol=3e-5)
        save(dict(zero_visual_max_error=zero_error, checkpoint_forward_max_error=parity_error,
                  empirical_basis_variance=reader.explained_fraction, metadata=metadata), "_host_check.json")
        trace = []
        optimizer = torch.optim.Adam(law.parameters(), lr=PROTOCOL["learning_rate"])
        for step in range(PROTOCOL["updates"] + 1):
            begun = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            losses, summaries = [], []
            for case in fit:
                loss, metrics, receipts, prediction, _ = replay(reader, law, case, learn=step < PROTOCOL["updates"])
                if not torch.isfinite(loss):
                    raise ArithmeticError("Nonfinite real-future loss; no coefficient or solver retry")
                losses.append(float(loss.detach()))
                summaries.append(dict(episode=case["episode"], metrics=metrics, receipts=receipts))
                if step < PROTOCOL["updates"]:
                    (loss / len(fit)).backward()
                del prediction, loss
            grad = {name: float(p.grad.norm()) if p.grad is not None else None for name,p in law.named_parameters()}
            record = dict(step=step, loss=float(np.mean(losses)), per_episode_loss=losses, gradient_norm=grad,
                          elapsed=time.perf_counter()-begun, max_gpu_allocated=torch.cuda.max_memory_allocated())
            trace.append(record); save(trace, "_trace.json")
            save(summaries, "_latest_fit.json")
            print("fit", record, flush=True)
            if step < PROTOCOL["updates"]:
                optimizer.step()
            torch.save(dict(protocol=PROTOCOL, reader=reader.state_dict(), law=law.state_dict(),
                            updates_completed=min(step+1, PROTOCOL["updates"])), HERE/(PREFIX+"_checkpoint.pt"))
        rows, tensors = [], []
        for case in test:
            bare, bare_score = baseline(reader, case)
            loss, score, receipts, prediction, retained = replay(reader, law, case, audit=True)
            _, reset_score, _, reset_prediction, _ = replay(reader, law, case, reset=True)
            rows.append(dict(episode=case["episode"], bare=bare_score, real=score,
                             reset_old_response=reset_score, receipts=receipts,
                             final_native_input_RMS=float((retained[-1]["submitted_frames"]-case["frames"][:,4:7]).square().mean().sqrt()),
                             final_output_change_by_H=(prediction.detach()-bare).double().square().mean((0,2,3)).sqrt().cpu().tolist()))
            tensors.append(dict(episode=case["episode"], real=prediction.detach().cpu(), bare=bare.cpu(),
                                reset=reset_prediction.detach().cpu(), target=case["frames"][:,7:11].cpu(),
                                retained=[{k:v.cpu() for k,v in item.items()} for item in retained]))
            print("confirm", case["episode"], score, flush=True)
            del loss, prediction, reset_prediction, retained
        result = dict(protocol=PROTOCOL, initialization=initialization, trace=trace, confirmation=rows,
                      seconds=time.perf_counter()-start,
                      limitations=["empty-v native responses only; future evidence closure not implemented",
                                   "fixed q probe lacks matched physical counterfactual supervision",
                                   "no paired same-input historical truth; history intervention is not correctness",
                                   "one local solve; realized response residual must be reported, not assumed zero"])
        save(result, "_result.json")
        torch.save(tensors, HERE/(PREFIX+"_confirmation.pt"))
        model.predictor.transformer.forward = original_forward
        print("complete", result["seconds"], flush=True)


if __name__ == "__main__":
    main()
