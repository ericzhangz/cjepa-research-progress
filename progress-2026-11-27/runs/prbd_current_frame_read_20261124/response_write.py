"""Finite local response-constrained native writes, with no damping or scaling.

Each linearization minimizes the *total* write norm under its affine response
constraint. Three such solves are only a local approximation to the nonlinear
constraint; they are not a global minimum-norm solver. A rank-deficient Jacobian
uses its pseudoinverse and reports the locally unreachable response component.
That component does not establish finite nonlinear unreachability.
"""
import torch


def write(response, target, zero, *, steps=3, create_graph=False):
    """Return ``(u, diagnostics)`` for one fixed target and zero initial write.

    ``response(u)`` must return a finite 1-D tensor in the native dtype/device.
    ``zero`` specifies the native write shape and must be exactly zero. Native
    forwards/Jacobians retain float32 or float64; small linear solves use double.
    Numerical rank uses the standard dimension-times-epsilon relative threshold
    at the native Jacobian precision, without a fitted rank cutoff.

    ``create_graph=True`` differentiates the actual finite unrolled calculation,
    including its Jacobians. The callback must support second derivatives. The
    target remains the same tensor throughout, retaining its parameter gradient;
    it is never recomputed from intermediate writes. Gradients hold the selected
    numerical-rank branch fixed and need not be stable across rank changes.

    A target already equal to response(0) produces an exactly zero write without
    skipping the differentiable solve. A literal zero target need not do so if
    response(0) is nonzero.
    """
    if type(steps) is not int or not 1 <= steps <= 3:
        raise ValueError("Require one to three fixed linearizations")
    if zero.dtype not in (torch.float32, torch.float64) or zero.numel() == 0:
        raise ValueError("Require a nonempty float32/float64 native write tensor")
    if not bool(torch.isfinite(zero).all()) or bool(torch.count_nonzero(zero)):
        raise ValueError("The initial native write must be finite and exactly zero")
    if (target.ndim != 1 or not target.numel() or target.dtype != zero.dtype
            or target.device != zero.device or not bool(torch.isfinite(target).all())):
        raise ValueError("Require a finite 1-D target in the native dtype/device")

    fixed_target = target.clone() if create_graph else target.detach().clone()
    rows = []

    def evaluate(u):
        value = response(u)
        if (not isinstance(value, torch.Tensor) or value.shape != fixed_target.shape
                or value.dtype != zero.dtype or value.device != zero.device
                or not bool(torch.isfinite(value).all())):
            raise ValueError("The response must match the finite native 1-D target")
        return value

    def norm(value):
        return float(value.detach().double().norm())

    with torch.enable_grad():
        u = zero.detach().clone().requires_grad_(True)
        for iteration in range(steps):
            value = evaluate(u)
            derivatives = []
            for coordinate in value:
                derivative = None
                if coordinate.requires_grad:
                    derivative, = torch.autograd.grad(
                        coordinate, u, retain_graph=True, create_graph=create_graph,
                        allow_unused=True)
                if derivative is None:
                    derivative = torch.zeros_like(u)
                derivatives.append(derivative.reshape(-1))
            jacobian = torch.stack(derivatives).double()
            if not bool(torch.isfinite(jacobian).all()):
                raise ArithmeticError("Nonfinite native response Jacobian")

            singular = torch.linalg.svdvals(jacobian.detach())
            rank_rtol = max(jacobian.shape) * torch.finfo(zero.dtype).eps
            rank_tolerance = rank_rtol * float(singular[0])
            rank = int((singular > rank_tolerance).sum())
            delta = fixed_target.double() - value.double()
            # J u_next = target - response(u) + J u: closest total write to zero,
            # rather than the minimum increment added to a previous nullspace.
            rhs = delta + jacobian @ u.reshape(-1).double()
            if rank == jacobian.shape[0]:
                gram = jacobian @ jacobian.T
                next_double = jacobian.T @ torch.linalg.solve(gram, rhs)
                linear_solver = "full_row_rank_gram_solve"
            else:
                # Direct J pseudoinversion avoids squaring its condition number.
                next_double = torch.linalg.pinv(jacobian, rtol=rank_rtol) @ rhs
                linear_solver = "rank_deficient_jacobian_pinv"
            if not bool(torch.isfinite(next_double).all()):
                raise ArithmeticError("Nonfinite local constrained write")
            unreachable = rhs - jacobian @ next_double
            next_u = next_double.to(dtype=zero.dtype).reshape_as(zero)
            native_linear_residual = rhs - jacobian @ next_u.reshape(-1).double()
            with torch.no_grad():
                actual_after = fixed_target - evaluate(next_u)
            rows.append(dict(
                iteration=iteration + 1, jacobian_shape=list(jacobian.shape),
                jacobian_rank=rank, singular_values=singular.cpu().tolist(),
                rank_relative_tolerance=rank_rtol, rank_tolerance=rank_tolerance,
                linear_solver=linear_solver,
                actual_residual_before=delta.detach().cpu().tolist(),
                actual_residual_before_L2=norm(delta),
                projection_unreachable=unreachable.detach().cpu().tolist(),
                projection_unreachable_L2=norm(unreachable),
                linear_residual_after_native_cast_L2=norm(native_linear_residual),
                actual_residual_after=actual_after.cpu().tolist(),
                actual_residual_after_L2=norm(actual_after),
                write_L2=norm(next_u), increment_L2=norm(next_u - u),
                exact_target_after=bool(torch.count_nonzero(actual_after) == 0)))
            u = next_u if create_graph else next_u.detach().requires_grad_(True)

    diagnostic = dict(
        requested_steps=steps, completed_steps=len(rows), create_graph=create_graph,
        target_fixed_across_steps=True, native_dtype=str(zero.dtype),
        linear_algebra_dtype="torch.float64", steps=rows,
        initial_residual_L2=rows[0]["actual_residual_before_L2"],
        final_residual_L2=rows[-1]["actual_residual_after_L2"],
        final_write_L2=norm(u), exact_target=rows[-1]["exact_target_after"],
        scope="finite local affine-constraint solves; not a global minimum-norm nonlinear solution",
        projection_scope="first-order at each iterate only; not finite nonlinear unreachability")
    return (u if create_graph else u.detach()), diagnostic


def self_check():
    """CPU checks of the linear solution, rank deficiency, and unrolled gradient."""
    dtype = torch.float64
    matrix = torch.tensor([[1., 2., 0.], [0., 1., 2.]], dtype=dtype)
    target = torch.tensor([.7, -.3], dtype=dtype)
    expected = matrix.T @ torch.linalg.solve(matrix @ matrix.T, target)
    solved, full = write(lambda u: matrix @ u, target, torch.zeros(3, dtype=dtype))
    torch.testing.assert_close(solved, expected, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(matrix @ solved, target, rtol=1e-12, atol=1e-12)

    deficient = torch.tensor([[1., 0., 0.], [2., 0., 0.]], dtype=dtype)
    impossible = torch.tensor([1., 0.], dtype=dtype)
    solved, low_rank = write(lambda u: deficient @ u, impossible,
                             torch.zeros(3, dtype=dtype))
    torch.testing.assert_close(solved, torch.tensor([.2, 0., 0.], dtype=dtype))
    assert all(row["jacobian_rank"] == 1 for row in low_rank["steps"])
    assert low_rank["final_residual_L2"] > .8

    zero_target = torch.zeros(2, dtype=dtype, requires_grad=True)
    solved, no_write = write(lambda u: matrix @ u, zero_target,
                             torch.zeros(3, dtype=dtype), create_graph=True)
    assert torch.equal(solved, torch.zeros_like(solved))
    zero_credit, = torch.autograd.grad(solved.sum(), zero_target)
    torch.testing.assert_close(zero_credit, torch.linalg.pinv(matrix).sum(0))

    def objective(theta, differentiable):
        row0 = torch.stack((1 + theta, theta * 0 + 2, theta * 0))
        row1 = torch.stack((theta * 0, theta * 0 + 1, 2 - theta))
        active_matrix = torch.stack((row0, row1))
        offset = torch.stack((.1 * theta, -.2 * theta))
        fixed = torch.stack((theta + .5, .3 - .2 * theta))
        u, _ = write(lambda v: active_matrix @ v + offset, fixed,
                     torch.zeros(3, dtype=dtype), create_graph=differentiable)
        return .5 * (u.square() * u.new_tensor([1., 2., 3.])).sum()

    theta = torch.tensor(.4, dtype=dtype, requires_grad=True)
    gradient, = torch.autograd.grad(objective(theta, True), theta)
    epsilon = 1e-6
    finite_difference = (objective(theta.detach() + epsilon, False)
                         - objective(theta.detach() - epsilon, False)) / (2 * epsilon)
    torch.testing.assert_close(gradient, finite_difference, rtol=1e-7, atol=1e-9)
    return dict(full_rank_residual_L2=full["final_residual_L2"],
                rank_deficient_residual_L2=low_rank["final_residual_L2"],
                rank_deficient_projection_L2=low_rank["steps"][0]["projection_unreachable_L2"],
                exact_zero_write=torch.equal(solved, torch.zeros_like(solved)),
                unrolled_gradient=float(gradient), finite_difference=float(finite_difference),
                gradient_absolute_error=float((gradient - finite_difference).abs()))


if __name__ == "__main__":
    import json
    print(json.dumps(self_check(), indent=2, allow_nan=False))
