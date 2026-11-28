"""No-update native finite-unroll gradient check on the original fit episode 0.

Use the completed checkpoint, unchanged R1/R2 replay and two prescribed finite
differences. This tests the implemented finite local solve, not an exact
nonlinear constrained optimum or an implicit optimum derivative.
"""
import argparse
import json
import time

import torch

import response_learning_archived_pca as experiment
from response_audit import difference, restore_reader


HERE = experiment.HERE
OUTPUT = HERE / "response_native_gradient_check.json"
CHECKPOINT = HERE / "response_learning_checkpoint.pt"
EPSILONS = (1e-3, 1e-4)
PARAMETERS = ("numerator", "denominator")


def receipt_summary(receipts):
    return [dict(arrival_raw=row["arrival_raw"], denominator=row["denominator"],
                 jacobian_ranks=[step["jacobian_rank"] for step in row["solver"]["steps"]],
                 response_realization_residual_L2=row["solver"]["final_residual_L2"])
            for row in receipts]


def native_checkpoint_parity(model, case):
    """Compare the same one-root native output and a full-output input VJP."""
    with torch.no_grad():
        actions = model.encode_act(case["commands"][:, :3])
        window = torch.cat((case["frames"][:, :3],
                            actions[:, :, None].expand(-1, -1, 196, -1)), -1)
    original_input = window.detach().requires_grad_(True)
    original_output = model.predict(original_input)
    cotangent = torch.sin(torch.arange(original_output.numel(), device=window.device,
                                       dtype=window.dtype)).reshape_as(original_output)
    cotangent = cotangent / cotangent.norm()
    original_gradient, = torch.autograd.grad((original_output * cotangent).sum(), original_input)
    original_output_cpu = original_output.detach().cpu()
    original_gradient_cpu = original_gradient.detach().cpu()
    del original_output, original_gradient, original_input

    experiment.checkpoint_native_blocks(model)
    checkpoint_input = window.detach().requires_grad_(True)
    checkpoint_output = model.predict(checkpoint_input)
    checkpoint_gradient, = torch.autograd.grad((checkpoint_output * cotangent).sum(), checkpoint_input)
    return dict(root_raw=[0, 5, 10], outgoing_action_raw_half_open=[0, 15],
                input_shape=list(window.shape), output_shape=list(checkpoint_output.shape),
                grad_enabled=True, cotangent="unit-L2 sin(arange(full native output numel))",
                output=difference(original_output_cpu, checkpoint_output.detach().cpu()),
                input_gradient=difference(original_gradient_cpu, checkpoint_gradient.detach().cpu()),
                original_input_gradient_L2=float(original_gradient_cpu.double().norm()),
                checkpoint_input_gradient_L2=float(checkpoint_gradient.detach().double().norm()))


def finite_loss(reader, law, case):
    # The same finite solver is used. No higher-order graph is needed merely to
    # evaluate its loss; the solver still enables its native response Jacobian.
    with torch.no_grad():
        loss, _, receipts, prediction, _ = experiment.replay(reader, law, case, learn=False)
    value = float(loss)
    if not torch.isfinite(loss):
        raise ArithmeticError("Nonfinite prescribed finite-difference replay")
    summary = receipt_summary(receipts)
    del prediction, loss
    return value, summary


def run():
    if OUTPUT.exists():
        raise FileExistsError("Completed native gradient checks cannot be overwritten")
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if state["protocol"] != experiment.PROTOCOL:
        raise ValueError("The completed checkpoint differs from the fixed protocol")
    if state["updates_completed"] != experiment.PROTOCOL["updates"]:
        raise ValueError("The prescribed training budget has not completed")
    torch.manual_seed(experiment.PROTOCOL["seed"])
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    started = time.perf_counter()

    with experiment.wiring.public.offline_author_imports():
        model, bound, metadata = experiment.wiring.public.load_public_host()
        op = experiment.wiring.PublicVisualArrival(model)
        reader = restore_reader(model, op, state["reader"])
        # Reuse the strict eight-case panel loader unchanged; only episode 0 is
        # evaluated. No confirmation data or new coordinate fitting are read.
        cases = experiment.load_panel(model, op, bound, "public_prefix_panel",
                                      list(range(8)), experiment.PROTOCOL["fit_ids"])
        case = cases[0]
        if case["episode"] != 0:
            raise ValueError("The prescribed original fit episode changed")
        del cases
        parity = native_checkpoint_parity(model, case)
        print("native checkpoint parity", parity, flush=True)

        law = experiment.RationalLaw().cuda()
        law.load_state_dict(state["law"])
        law.zero_grad(set_to_none=True)
        loss, _, receipts, prediction, _ = experiment.replay(reader, law, case, learn=True)
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite native differentiable replay")
        base_loss = float(loss.detach())
        differentiable_receipts = receipt_summary(receipts)
        loss.backward()
        gradients = {}
        for name in PARAMETERS:
            gradient = getattr(law, name).grad
            if gradient is None or not bool(torch.isfinite(gradient).all()):
                raise ArithmeticError("Missing/nonfinite native finite-unroll gradient: " + name)
            gradients[name] = dict(value=float(gradient[0, 0]), full_parameter_gradient_L2=float(gradient.norm()))
        del loss, prediction, receipts
        law.zero_grad(set_to_none=True)
        law.requires_grad_(False)
        center_loss, center_receipts = finite_loss(reader, law, case)
        print("analytic", base_loss, gradients, "finite-forward center", center_loss, flush=True)

        checks = []
        for name in PARAMETERS:
            parameter = getattr(law, name)
            original = parameter[0, 0].detach().clone()
            for epsilon in EPSILONS:
                started_check = time.perf_counter()
                try:
                    with torch.no_grad():
                        parameter[0, 0].copy_(original + epsilon)
                    plus_parameter = float(parameter[0, 0])
                    plus_loss, plus_receipts = finite_loss(reader, law, case)
                    with torch.no_grad():
                        parameter[0, 0].copy_(original - epsilon)
                    minus_parameter = float(parameter[0, 0])
                    minus_loss, minus_receipts = finite_loss(reader, law, case)
                finally:
                    with torch.no_grad():
                        parameter[0, 0].copy_(original)
                derivative = (plus_loss - minus_loss) / (2 * epsilon)
                actual_gap_derivative = (plus_loss - minus_loss) / (plus_parameter - minus_parameter)
                analytic = gradients[name]["value"]
                absolute_error = abs(derivative - analytic)
                scale = max(abs(analytic), abs(derivative))
                row = dict(parameter=name, index=[0, 0], epsilon=epsilon,
                           original_parameter=float(original), plus_parameter=plus_parameter,
                           minus_parameter=minus_parameter, plus_loss=plus_loss, minus_loss=minus_loss,
                           analytic_gradient=analytic, central_finite_difference=derivative,
                           finite_difference_using_actual_float_parameter_gap=actual_gap_derivative,
                           absolute_error=absolute_error,
                           relative_error=absolute_error / scale if scale else 0.,
                           sign_matches=(analytic * derivative > 0) or analytic == derivative == 0,
                           plus_receipts=plus_receipts, minus_receipts=minus_receipts,
                           parameter_reset_exact=torch.equal(parameter[0, 0], original),
                           seconds=time.perf_counter() - started_check)
                checks.append(row)
                print("finite difference", name, epsilon, derivative, "analytic", analytic,
                      "relative error", row["relative_error"], flush=True)

        unchanged = {name: torch.equal(value.detach().cpu(), state["law"][name])
                     for name, value in law.named_parameters()}
        if not all(unchanged.values()):
            raise ArithmeticError("A finite-difference perturbation changed the saved law values")
        report = dict(status="complete", checkpoint=str(CHECKPOINT), episode=0,
                      protocol=experiment.PROTOCOL, host=metadata,
                      optimizer_steps=0, parameters_restored_exact=unchanged,
                      host_parameters_frozen=not any(p.requires_grad for p in model.parameters()),
                      checkpoint_parity=parity, differentiable_replay_loss=base_loss,
                      finite_forward_center_loss=center_loss,
                      center_forward_absolute_difference=abs(base_loss - center_loss),
                      differentiable_receipts=differentiable_receipts,
                      finite_forward_center_receipts=center_receipts,
                      gradients=gradients, finite_difference_checks=checks,
                      epsilons=list(EPSILONS), finite_difference_evaluations=8,
                      max_gpu_allocated=torch.cuda.max_memory_allocated(),
                      seconds=time.perf_counter() - started,
                      scope="actual finite-unroll derivative of the unchanged one-linearization R2 replay",
                      limitations=["One original fit episode and two selected parameter coordinates.",
                                   "Native float32 loss differences have finite numerical resolution.",
                                   "This does not test an exact nonlinear optimum or full conditional-response closure."])
    with OUTPUT.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print("saved", OUTPUT, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        print(json.dumps(dict(checkpoint=str(CHECKPOINT), episode=0, parameters=PARAMETERS,
                              epsilons=EPSILONS, optimizer_steps=0, output=str(OUTPUT)), indent=2))
    else:
        try:
            run()
        except torch.cuda.OutOfMemoryError as error:
            failure = dict(status="gpu_out_of_memory", error=str(error), checkpoint=str(CHECKPOINT),
                           episode=0, optimizer_steps=0, configuration_changed=False,
                           retry=False, max_gpu_allocated=torch.cuda.max_memory_allocated())
            if not OUTPUT.exists():
                with OUTPUT.open("x", encoding="utf8") as stream:
                    json.dump(failure, stream, indent=2, allow_nan=False)
                    stream.write("\n")
            print(json.dumps(failure, indent=2), flush=True)
            raise
