"""Exact finite reference for the Q1--Q4 candidate in PRBD_RESEARCH_LOG.md.

This is an algebraic mechanism check, not a learned JEPA or a benchmark.
All partitions and closure ranks use rational arithmetic, with no tolerance.
Run: python research_probes/prbd_observation_equivalence.py
Direct response receiver and all regressions: append --response-coordinates.
Observed-future learning credit and all regressions: append --learning-credit.
Local rational-chart/write audit and all regressions: append --rational-audit.
"""

import argparse
from collections import deque
from fractions import Fraction as Q
from itertools import combinations, product
import json
from math import exp, log
from pathlib import Path
from time import perf_counter


def dot(x, y):
    return sum((a * b for a, b in zip(x, y)), Q(0))


def transpose(a):
    return [list(col) for col in zip(*a)]


def mv(a, x):
    return [dot(row, x) for row in a]


def mm(a, b):
    return [[dot(row, col) for col in zip(*b)] for row in a]


def zeros(n):
    return [[Q(0) for _ in range(n)] for _ in range(n)]


def normalize(x):
    mass = sum(x)
    if mass <= 0:
        raise ValueError("Cannot condition on a zero-probability event")
    return [v / mass for v in x]


def add_vectors(xs):
    return [sum(values) for values in zip(*xs)]


def add_matrices(xs):
    return [add_vectors(rows) for rows in zip(*xs)]


def wedge(f):
    return [[a - b for b in f] for a in f]


def response_wedge(pair):
    a, c = pair
    return [[a[i] * c[j] - c[i] * a[j] for j in range(len(a))] for i in range(len(a))]


def upper(a):
    return [a[i][j] for i in range(len(a)) for j in range(i + 1, len(a))]


def closure(seeds, transforms, coordinates):
    """Incremental exact Gaussian elimination, retaining original objects."""
    echelon, basis, queue = {}, [], deque(seeds)
    while queue:
        item = queue.popleft()
        residual = list(coordinates(item))
        for pivot in sorted(echelon):
            weight = residual[pivot]
            if weight:
                residual = [x - weight * y for x, y in zip(residual, echelon[pivot])]
        pivot = next((i for i, x in enumerate(residual) if x), None)
        if pivot is None:
            continue
        scale = residual[pivot]
        echelon[pivot] = [x / scale for x in residual]
        basis.append(item)
        queue.extend(fn(item) for fn in transforms)
    return basis


def compile_response_basis(kernels, goal):
    n = len(goal)
    transitions = []
    all_k = []
    for events in kernels.values():
        p = add_matrices(list(events.values()))
        if any(x < 0 for k in events.values() for row in k for x in row):
            raise ValueError("Negative probability")
        if any(sum(col) != 1 for col in zip(*p)):
            raise ValueError("Action transition must be column stochastic")
        transitions.append(p)
        all_k.extend(events.values())
    f_basis = closure([goal], [lambda f, p=p: mv(transpose(p), f) for p in transitions], list)
    pairs = closure(
        [(f, [Q(1)] * n) for f in f_basis],
        [lambda pair, k=k: (mv(transpose(k), pair[0]), mv(transpose(k), pair[1])) for k in all_k],
        lambda pair: upper(response_wedge(pair)),
    )
    assert len(f_basis) <= n and len(pairs) <= n * (n - 1) // 2
    for pair in pairs:
        a = response_wedge(pair)
        assert all(a[i][j] == -a[j][i] for i in range(n) for j in range(n))
    return f_basis, pairs


def compile_basis(kernels, goal):
    f_basis, pairs = compile_response_basis(kernels, goal)
    return f_basis, [response_wedge(pair) for pair in pairs]


def response_state(belief, pairs):
    """Q3: initialization/reference only; the online receiver never calls this."""
    denominators = [dot(c, belief) for _, c in pairs]
    if any(mass <= 0 for mass in denominators):
        raise ValueError("A conditional response test has zero probability")
    return [dot(a, belief) / mass for (a, _), mass in zip(pairs, denominators)]


def compile_response_actions(kernels, pairs):
    """Offline finite reference: retain only one-event shifted test rows."""
    return {action: {y: [(mv(transpose(k), a), mv(transpose(k), c)) for a, c in pairs]
                     for y, k in events.items()} for action, events in kernels.items()}


def solve_response(rows, a_next, c_next):
    """Solve [R.T, c_next] (lambda, t) = a_next exactly, returning unique t.

    The proof requires jointly realizable responses and positive current and
    shifted test denominators; the representative belief may be on a boundary.
    There is no approximate fallback or online realizability certification.
    Lambda need not be unique; a nonunique t is an explicit error.
    """
    n_lambda = len(rows)
    n_unknown = n_lambda + 1
    matrix = [[row[i] for row in rows] + [c_next[i], a_next[i]] for i in range(len(a_next))]
    pivots, next_row = {}, 0
    for col in range(n_unknown):
        pivot = next((i for i in range(next_row, len(matrix)) if matrix[i][col]), None)
        if pivot is None:
            continue
        matrix[next_row], matrix[pivot] = matrix[pivot], matrix[next_row]
        scale = matrix[next_row][col]
        matrix[next_row] = [value / scale for value in matrix[next_row]]
        for i in range(len(matrix)):
            if i != next_row and matrix[i][col]:
                weight = matrix[i][col]
                matrix[i] = [x - weight * y for x, y in zip(matrix[i], matrix[next_row])]
        pivots[col] = next_row
        next_row += 1
        if next_row == len(matrix):
            break
    if any(not any(row[:n_unknown]) and row[-1] for row in matrix):
        raise ValueError("Conditional response coefficients are not closed: inconsistent system")
    free = set(range(n_unknown)) - set(pivots)
    if n_lambda not in pivots or any(matrix[pivots[n_lambda]][j] for j in free):
        raise ValueError("Next conditional response is not uniquely determined")
    return matrix[pivots[n_lambda]][-1]


def prepare_response(state, pairs, action_coefficients):
    """Prepare every possible next response before the actual y is known.

    Inputs contain neither a physical posterior nor event probabilities.
    This exact implementation assumes common support and realizable coordinates.
    """
    if len(state) != len(pairs):
        raise ValueError("Response coordinate count does not match the compiled tests")
    rows = [[x - value * y for x, y in zip(a, c)] for value, (a, c) in zip(state, pairs)]
    issued = {y: [solve_response(rows, a, c) for a, c in shifted]
              for y, shifted in action_coefficients.items()}
    groups = []
    for y, values in issued.items():
        group = next((c for c in groups if issued[c[0]] == values), None)
        if group is None:
            groups.append([y])
        else:
            group.append(y)
    return issued, groups


def receive_response(prepared, observed):
    issued, groups = prepared
    group = next((c for c in groups if observed in c), None)
    if group is None:
        raise ValueError("Observed event is absent from the compiled action")
    # Q2's class mixture has this same response, irrespective of member masses.
    return list(issued[group[0]])


def equivalent(u, v, basis):
    return all(dot(u, mv(a, v)) == 0 for a in basis)


def prepare(belief, events, basis):
    """Q1 runs without knowing which observation will actually arrive.

    Common-support validity is an assumption of these specified models, not
    inferred by this routine. The pairwise clique check does not prove it.
    """
    issued = {y: mv(k, belief) for y, k in events.items()}
    groups = []
    for y, u in issued.items():
        if sum(u) == 0:
            continue
        group = next((c for c in groups if equivalent(u, issued[c[0]], basis)), None)
        if group is None:
            groups.append([y])
        else:
            group.append(y)
    for c in groups:
        assert all(equivalent(issued[y], issued[z], basis) for y in c for z in c)
    return issued, groups


def receive(prepared, observed):
    """Q2 consumes an already formed partition and one actual event."""
    issued, groups = prepared
    c = next((c for c in groups if observed in c), None)
    if c is None:
        raise ValueError("Observed event has zero model probability")
    return normalize(add_vectors([issued[y] for y in c]))


def four_states(include_flip=False, include_swap=False):
    states = list(product((-1, 1), repeat=2))
    kernels = {}
    for name, response in (("coupling", lambda u, v: u * v), ("vertical", lambda u, v: v)):
        events = {}
        for sign in (-1, 1):
            k = zeros(4)
            for j, (u, v) in enumerate(states):
                k[j][j] = (1 + Q(4, 5) * sign * response(u, v)) / 2
            events[str(sign)] = k
        kernels[name] = events
    for enabled, name, transform in (
        (include_flip, "flip_u", lambda u, v: (-u, v)),
        (include_swap, "swap", lambda u, v: (v, u)),
    ):
        if enabled:
            k = zeros(4)
            for j, state in enumerate(states):
                k[states.index(transform(*state))][j] = Q(1)
            kernels[name] = {"quiet": k}
    goals = {"U": [Q(u) for u, _ in states], "V": [Q(v) for _, v in states]}
    return kernels, goals, [Q(1, 4)] * 4


def first_observation_checks():
    kernels, goals, prior = four_states()
    answer = {}
    for name, goal in goals.items():
        f_basis, a_basis = compile_basis(kernels, goal)
        prepared = prepare(prior, kernels["coupling"], a_basis)
        rows = []
        for s in ("-1", "1"):
            b = receive(prepared, s)
            next_prepared = prepare(b, kernels["vertical"], a_basis)
            out = receive(next_prepared, "1")
            rows.append({"first_s": s, "after_s": dot(goal, b), "after_y_plus": dot(goal, out)})
        assert len(a_basis) == {"U": 4, "V": 3}[name]
        assert len(prepared[1]) == {"U": 2, "V": 1}[name]
        assert [r["after_y_plus"] for r in rows] == ({"U": [Q(-16, 25), Q(16, 25)], "V": [Q(4, 5)] * 2}[name])
        answer[name] = {"f_rank": len(f_basis), "a_rank": len(a_basis), "first_partition": prepared[1], "readouts": rows}

    # A predefined deletion control: retain current-readout equality only.
    immediate_basis = [wedge(goals["U"])]
    b = receive(prepare(prior, kernels["coupling"], immediate_basis), "1")
    out = receive(prepare(b, kernels["vertical"], immediate_basis), "1")
    assert dot(goals["U"], out) == 0
    answer["without_evidence_closure"] = {
        "first_partition": prepare(prior, kernels["coupling"], immediate_basis)[1],
        "after_s_plus_y_plus": dot(goals["U"], out),
        "squared_error_to_full_conditional_mean": Q(16, 25) ** 2,
    }
    return answer


def repeated_arrivals():
    kernels, goals, prior = four_states(include_flip=True)
    answer = {}
    flip = kernels["flip_u"]["quiet"]
    for name, goal in goals.items():
        f_basis, a_basis = compile_basis(kernels, goal)
        rows, different, query_checks = [], 0, 0

        def visit(history, full, stored, depth):
            nonlocal different, query_checks
            if depth == 4:
                return
            for action, events in kernels.items():
                prepared = prepare(stored, events, a_basis)
                for y, k in events.items():
                    full_next = normalize(mv(k, full))
                    stored_next = receive(prepared, y)
                    assert equivalent(full_next, stored_next, a_basis)
                    for q in (None, flip):
                        full_read = dot(goal, full_next if q is None else mv(q, full_next))
                        stored_read = dot(goal, stored_next if q is None else mv(q, stored_next))
                        assert full_read == stored_read
                        query_checks += 1
                    different += full_next != stored_next
                    path = history + [[action, y]]
                    rows.append({"history": path, "prepared_partition": prepared[1], "full": full_next,
                                 "stored": stored_next, "task_readout": dot(goal, stored_next)})
                    visit(path, full_next, stored_next, depth + 1)

        visit([], prior, prior, 0)
        assert len(rows) == sum(5 ** h for h in range(1, 5))
        # Six quiet action steps move the physical state but bring no new evidence.
        sequence = [("coupling", "1")] + [("flip_u", "quiet")] * 6 + [
            ("vertical", "1"), ("coupling", "-1"), ("coupling", "-1")]
        full, stored, timeline = prior, prior, []
        for step, (action, y) in enumerate(sequence, 1):
            prepared = prepare(stored, kernels[action], a_basis)
            full = normalize(mv(kernels[action][y], full))
            stored = receive(prepared, y)
            assert equivalent(full, stored, a_basis)
            timeline.append({"step": step, "action": action, "observation": y, "partition": prepared[1],
                             "full": full, "stored": stored, "task_readout": dot(goal, stored)})
        if name == "U":
            assert timeline[7]["task_readout"] == Q(16, 25)
            assert timeline[8]["task_readout"] == 0
            assert timeline[9]["task_readout"] == Q(-16, 25)
        answer[name] = {"f_rank": len(f_basis), "a_rank": len(a_basis), "prefixes_checked": len(rows),
                        "query_checks": query_checks, "different_full_and_stored": different,
                        "max_conditional_readout_difference": Q(0), "timeline": timeline, "prefixes": rows}
    return answer


def action_family_check():
    kernels, goals, prior = four_states(include_flip=True, include_swap=True)
    f_basis, a_basis = compile_basis(kernels, goals["V"])
    prepared = prepare(prior, kernels["coupling"], a_basis)
    assert len(prepared[1]) == 2
    rows = []
    for s in ("-1", "1"):
        b = receive(prepared, s)
        b = receive(prepare(b, kernels["vertical"], a_basis), "1")
        rows.append(dot(goals["V"], mv(kernels["swap"]["quiet"], b)))
    assert rows == [Q(-16, 25), Q(16, 25)]
    return {"f_rank": len(f_basis), "a_rank": len(a_basis), "first_partition": prepared[1],
            "V_after_y_plus_then_swap": rows}


def feedback_boundary():
    # n0,n1,c0,cm,c1,t0,t1. Every action/observation has positive mass at every state.
    n = 7
    kernels = {a: {y: zeros(n) for y in ("left", "middle", "right")} for a in ("sense", "A", "B")}
    distributions = ([Q(2, 5), Q(1, 5), Q(2, 5)], [Q(1, 10), Q(4, 5), Q(1, 10)])
    for j in range(n):
        if j < 5:
            probs = distributions[j] if j < 2 else [Q(1, 3)] * 3
            for i, y in enumerate(("left", "middle", "right")):
                kernels["sense"][y][i + 2][j] = probs[i]
        else:
            for k in kernels["sense"].values():
                k[j][j] = Q(1, 3)
        for action in ("A", "B"):
            for k in kernels[action].values():
                if j >= 5:
                    k[j][j] = Q(1, 3)
                else:
                    success = Q(1, 2) if j < 2 else [Q(0), Q(1, 2), Q(1)][j - 2]
                    if action == "B":
                        success = 1 - success
                    k[6][j], k[5][j] = success / 3, (1 - success) / 3
    assert all(sum(k[i][j] for i in range(n)) > 0 for events in kernels.values() for k in events.values() for j in range(n))
    goal = [Q(0)] * 6 + [Q(1)]
    roots = [[Q(int(i == j)) for i in range(n)] for j in (0, 1)]
    f_basis, a_basis = compile_basis(kernels, goal)
    assert equivalent(*roots, a_basis)
    transitions = {a: add_matrices(list(events.values())) for a, events in kernels.items()}
    policy_vector = [Q(0)] * n
    for y, action in (("left", "B"), ("middle", "A"), ("right", "A")):
        policy_vector = add_vectors([policy_vector, mv(transpose(kernels["sense"][y]), mv(transpose(transitions[action]), goal))])
    values = [dot(policy_vector, b) for b in roots]
    assert values == [Q(9, 10), Q(3, 5)]
    fixed_values = [dot(goal, mv(mm(transitions["A"], transitions["sense"]), b)) for b in roots]
    assert fixed_values == [Q(1, 2)] * 2
    return {"f_rank": len(f_basis), "a_rank": len(a_basis), "roots_equivalent": True,
            "sense_then_fixed_A_success": fixed_values, "sense_then_feedback_success": values,
            "guarantee": "conditional fixed-query means, not feedback policy values"}


def response_coordinate_checks():
    kernels, goals, prior = four_states(include_flip=True)
    answer = {}
    for name, goal in goals.items():
        f_basis, pairs = compile_response_basis(kernels, goal)
        a_basis = [response_wedge(pair) for pair in pairs]
        # Regression against the original matrix-only compilation, not just its ranks.
        original_a = closure(
            [wedge(f) for f in f_basis],
            [lambda a, k=k: mm(mm(transpose(k), a), k)
             for events in kernels.values() for k in events.values()], upper,
        )
        assert a_basis == original_a
        assert pairs[0] == (goal, [Q(1)] * 4)
        coefficients = compile_response_actions(kernels, pairs)
        initial = response_state(prior, pairs)
        prefixes, query_checks, differing_posteriors = [], 0, 0

        def visit(history, full, coarse, state, depth):
            nonlocal query_checks, differing_posteriors
            if depth == 4:
                return
            for action, events in kernels.items():
                reference_prepared = prepare(coarse, events, a_basis)
                # No reference belief or current observation enters this call.
                prepared = prepare_response(state, pairs, coefficients[action])
                assert prepared[1] == reference_prepared[1]
                for y, k in events.items():
                    next_state = receive_response(prepared, y)
                    next_full = normalize(mv(k, full))
                    next_coarse = receive(reference_prepared, y)
                    assert next_state == response_state(next_full, pairs)
                    assert next_state == response_state(next_coarse, pairs)
                    assert next_state[0] == dot(goal, next_full)
                    flipped = receive_response(prepare_response(next_state, pairs, coefficients["flip_u"]), "quiet")
                    assert flipped[0] == dot(goal, mv(kernels["flip_u"]["quiet"], next_full))
                    query_checks += 2
                    differing_posteriors += next_full != next_coarse
                    path = history + [[action, y]]
                    prefixes.append({"history": path, "partition_before_arrival": prepared[1],
                                     "state": next_state, "full_reference": next_full,
                                     "coarse_reference": next_coarse, "task_readout": next_state[0]})
                    visit(path, next_full, next_coarse, next_state, depth + 1)

        visit([], prior, prior, initial, 0)
        assert len(prefixes) == 780 and query_checks == 1560
        assert differing_posteriors == {"U": 0, "V": 526}[name]
        sequence = [("coupling", "1")] + [("flip_u", "quiet")] * 6 + [
            ("vertical", "1"), ("coupling", "-1"), ("coupling", "-1")]
        state, full, timeline = initial, prior, []
        for step, (action, y) in enumerate(sequence, 1):
            prepared = prepare_response(state, pairs, coefficients[action])
            state = receive_response(prepared, y)
            full = normalize(mv(kernels[action][y], full))
            assert state == response_state(full, pairs)
            timeline.append({"step": step, "action": action, "observation": y,
                             "partition_before_arrival": prepared[1], "state": state,
                             "task_readout": state[0]})
        assert [row["task_readout"] for row in timeline[7:]] == {
            "U": [Q(16, 25), Q(0), Q(-16, 25)], "V": [Q(4, 5)] * 3}[name]
        answer[name] = {"coordinates": len(pairs), "normalized_belief_degrees_of_freedom": 3,
                        "tests": [{"a": a, "c": c} for a, c in pairs],
                        "one_event_coefficients": coefficients,
                        "prefixes_checked": len(prefixes), "query_checks": query_checks,
                        "different_full_and_coarse": differing_posteriors,
                        "max_response_difference": Q(0), "timeline": timeline, "prefixes": prefixes}

    # Equal task response states need not encode equal future event probabilities.
    _, pairs = compile_response_basis(kernels, goals["V"])
    full_plus = normalize(mv(kernels["coupling"]["1"], prior))
    full_minus = normalize(mv(kernels["coupling"]["-1"], prior))
    state_plus, state_minus = response_state(full_plus, pairs), response_state(full_minus, pairs)
    assert state_plus == state_minus
    probabilities = [sum(mv(kernels["coupling"]["1"], b)) for b in (full_plus, full_minus)]
    assert probabilities == [Q(41, 50), Q(9, 50)]
    answer["same_response_different_event_probability"] = {
        "goal": "V", "response_after_s_plus": state_plus, "response_after_s_minus": state_minus,
        "next_s_plus_probability": probabilities,
    }

    # Unique t with redundant lambda; inconsistent and unidentifiable systems fail.
    assert solve_response([[Q(1), Q(-1)]] * 2, [Q(2), Q(4)], [Q(1), Q(1)]) == 3
    rejected = []
    for label, rows, a, c in (
        ("not_closed", [], [Q(2), Q(3)], [Q(1), Q(1)]),
        ("not_identified", [[Q(1), Q(0)]], [Q(1), Q(0)], [Q(1), Q(0)]),
    ):
        try:
            solve_response(rows, a, c)
        except ValueError as exc:
            rejected.append({"case": label, "error": str(exc)})
        else:
            raise AssertionError(f"Invalid response system silently accepted: {label}")
    answer["solver_boundaries"] = {"redundant_lambda_unique_t": Q(3), "rejected": rejected}
    return answer


def response_realizability_checks():
    """Fixed audit requested after Q4's direct closure proof; no fitting."""
    kernels, goals, _ = four_states(include_flip=True)
    result = {}
    for name, goal in goals.items():
        _, pairs = compile_response_basis(kernels, goal)
        coefficients = compile_response_actions(kernels, pairs)
        rows = []
        for size in (1, 2, 3):
            for support in combinations(range(4), size):
                belief = [Q(1, size) if i in support else Q(0) for i in range(4)]
                state = response_state(belief, pairs)
                for action, events in kernels.items():
                    prepared = prepare_response(state, pairs, coefficients[action])
                    for y, k in events.items():
                        actual = receive_response(prepared, y)
                        expected = response_state(normalize(mv(k, belief)), pairs)
                        assert actual == expected
                        rows.append({"support": list(support), "belief": belief, "state": state,
                                     "action": action, "event": y, "next_response": actual})
        assert len(rows) == 70
        result[name] = {"boundary_beliefs": 14, "event_checks": len(rows),
                        "coordinate_checks": len(rows) * len(pairs),
                        "max_difference": Q(0), "rows": rows}

    _, pairs = compile_response_basis(kernels, goals["U"])
    epsilon = Q(1, 10 ** 8)
    state = [epsilon, Q(0), Q(0), Q(0)]
    # a_2 + a_3 = a_1. Responses 2,3 equal zero require a_1.T b=0,
    # while response 1=epsilon and c_1=1 require a_1.T b=epsilon.
    assert add_vectors([pairs[1][0], pairs[2][0]]) == pairs[0][0]
    assert pairs[0][1] == [Q(1)] * 4
    try:
        prepare_response(state, pairs, compile_response_actions(kernels, pairs)["vertical"])
    except ValueError as exc:
        assert str(exc) == "Next conditional response is not uniquely determined"
        result["independent_coordinate_perturbation"] = {
            "epsilon": epsilon, "state": state, "error": str(exc),
            "algebraic_conflict": "a2+a3=a1, sigma2=sigma3=0 but sigma1=epsilon and c1=1",
        }
    else:
        raise AssertionError("The specified nonrealizable perturbation was silently accepted")

    # A unique solution alone does not certify a physical response state.
    # Two-state identity transition and f=(0,1) preserve sigma=2 algebraically,
    # although the attainable conditional mean lies in [0,1].
    a, c, value = [Q(0), Q(1)], [Q(1), Q(1)], Q(2)
    rows = [[x - value * y for x, y in zip(a, c)]]
    received = solve_response(rows, a, c)
    assert received == 2
    result["unique_does_not_certify_realizable"] = {
        "state": value, "received": received, "physical_range": [Q(0), Q(1)],
    }
    return result


def conditional_credit_checks():
    """Exact observed-future credit in the existing four-state reference.

    The reference kernel generates observation-word masses. Losses consume
    only s,y,S2,Y2, never the hidden U,V used to enumerate those masses.
    alpha parameterizes a feasible post-s relation, not a trained JEPA.
    """
    kernels, goals, prior = four_states(include_flip=True)
    eta = Q(4, 5)
    actions = ("coupling", "vertical", "coupling", "vertical")
    words = []
    for word in product((-1, 1), repeat=4):
        unnormalized = prior
        for action, event in zip(actions, word):
            unnormalized = mv(kernels[action][str(event)], unnormalized)
        words.append((word, sum(unnormalized)))
    assert sum(mass for _, mass in words) == 1

    _, pairs = compile_response_basis(kernels, goals["U"])
    coefficients = compile_response_actions(kernels, pairs)
    states = list(product((-1, 1), repeat=2))
    gradient_rows, receiver_rows = [], []
    attention_rows = []

    def attention_arrival(belief, events, group):
        # N0 uses the two diagonal sensing actions, not the flip transition.
        assert all(k[i][j] == 0 for k in events.values()
                   for i in range(4) for j in range(4) if i != j)
        masses = [sum((events[e][i][i] for e in group), Q(0)) for i in range(4)]
        weights = normalize([b * mass for b, mass in zip(belief, masses)])
        values = [(Q(u), Q(v), Q(u * v)) for u, v in states]
        z = [sum((weight * row[j] for weight, row in zip(weights, values)), Q(0))
             for j in range(3)]
        reconstructed = [(1 + z[0] * u + z[1] * v + z[2] * u * v) / 4 for u, v in states]
        assert reconstructed == weights
        # Numerical standard attention: identity keys, log-event-mass query,
        # log-belief source bias, and the same three value columns.
        logits = [log(float(b)) + log(float(mass)) for b, mass in zip(belief, masses)]
        unnormalized = [exp(value - max(logits)) for value in logits]
        softmax = [value / sum(unnormalized) for value in unnormalized]
        numerical_z = [sum(weight * float(row[j]) for weight, row in zip(softmax, values))
                       for j in range(3)]
        error = max(abs(actual - float(expected)) for actual, expected in zip(numerical_z, z))
        assert error < 1e-12  # floating implementation check, not a scientific cutoff
        attention_rows.append({"class": list(group), "weights": weights, "z_plus": z,
                               "numerical_softmax_max_error": error})
        return z, reconstructed
    # These are algebraic sign checks, not an optimizer or parameter search.
    for alpha in (-eta, Q(0), eta):
        nll_gradient = squared_gradient = squared_risk = Q(0)
        for (s, y, s2, y2), mass in words:
            observed_product = s2 * y2
            mean_product = eta ** 3 * alpha * s * y
            model_probability = (1 + observed_product * mean_product) / 2
            assert model_probability > 0
            nll_gradient += mass * (-observed_product * eta ** 3 * s * y) / (
                1 + observed_product * mean_product)
            prediction = eta * alpha * s * y
            observed_proxy = Q(observed_product) / eta ** 2
            squared_gradient += mass * (prediction - observed_proxy) * eta * s * y
            squared_risk += mass * (prediction - observed_proxy) ** 2 / 2
        expected_nll_gradient = eta ** 6 * (alpha - eta) / (1 - eta ** 6 * alpha ** 2)
        assert nll_gradient == expected_nll_gradient
        assert squared_gradient == eta ** 2 * (alpha - eta)
        gradient_rows.append({"alpha": alpha, "observed_future_nll_gradient": nll_gradient,
                              "observed_proxy_squared_gradient": squared_gradient,
                              "observed_proxy_squared_risk": squared_risk,
                              "current_U_mean_gradient": Q(0)})
        for s in (-1, 1):
            belief = [(1 + alpha * s * u * v) / 4 for u, v in states]
            assert min(belief) >= 0 and sum(belief) == 1
            assert dot(goals["U"], belief) == dot(goals["V"], belief) == 0
            assert dot([Q(u * v) for u, v in states], belief) == alpha * s
            sigma = response_state(belief, pairs)
            prepared = prepare_response(sigma, pairs, coefficients["vertical"])
            for y in (-1, 1):
                received = receive_response(prepared, str(y))
                actual = normalize(mv(kernels["vertical"][str(y)], belief))
                assert received == response_state(actual, pairs)
                assert received[0] == eta * alpha * s * y
                group = next(c for c in prepared[1] if str(y) in c)
                z_plus, from_native_values = attention_arrival(belief, kernels["vertical"], group)
                assert z_plus == [eta * alpha * s * y, eta * y, alpha * s]
                assert response_state(from_native_values, pairs) == received
                # Repeated vertical observations alone cannot identify alpha.
                next_vertical_plus = sum(mv(kernels["vertical"]["1"], actual))
                assert next_vertical_plus == (1 + eta ** 2 * y) / 2
                receiver_rows.append({"alpha": alpha, "s": s, "y": y,
                                      "belief": belief, "sigma": sigma,
                                      "received": received, "U_after_y": received[0],
                                      "next_vertical_plus": next_vertical_plus})
    best_risk = gradient_rows[-1]["observed_proxy_squared_risk"]
    for row in gradient_rows:
        excess = row["observed_proxy_squared_risk"] - best_risk
        assert excess == eta ** 2 * (row["alpha"] - eta) ** 2 / 2
        row["squared_risk_excess"] = excess
    assert len(receiver_rows) == 12

    # Q1 changes the event class consumed by the same attention, not the
    # fixed observation meaning or the value columns.
    task_rows = []
    for name, goal in goals.items():
        _, task_pairs = compile_response_basis(kernels, goal)
        task_coefficients = compile_response_actions(kernels, task_pairs)
        issued = prepare_response(response_state(prior, task_pairs), task_pairs,
                                  task_coefficients["coupling"])
        for s in (-1, 1):
            group = next(c for c in issued[1] if str(s) in c)
            first_z, next_b = attention_arrival(prior, kernels["coupling"], group)
            assert first_z == [Q(0), Q(0), eta * s if name == "U" else Q(0)]
            next_sigma = receive_response(issued, str(s))
            assert response_state(next_b, task_pairs) == next_sigma
            second = prepare_response(next_sigma, task_pairs, task_coefficients["vertical"])
            next_group = next(c for c in second[1] if "1" in c)
            second_z, final_b = attention_arrival(next_b, kernels["vertical"], next_group)
            assert response_state(final_b, task_pairs) == receive_response(second, "1")
            task_rows.append({"goal": name, "s": s, "same_later_y": 1,
                              "first_z": first_z, "second_z": second_z})
    assert len(attention_rows) == 20

    # Q1 allows positive mixing within an equivalence class, not atom
    # substitution inside a mixture with a third, inequivalent component.
    event_plus = [[Q(3, 4), Q(0), Q(0)], [Q(0), Q(1, 4), Q(0)],
                  [Q(0), Q(0), Q(1, 2)]]
    event_minus = [[Q(1, 4), Q(0), Q(0)], [Q(0), Q(3, 4), Q(0)],
                   [Q(0), Q(0), Q(1, 2)]]
    goal = [Q(0), Q(0), Q(1)]
    _, basis = compile_basis({"observe": {"+": event_plus, "-": event_minus}}, goal)
    b1, b2, c = [Q(1), Q(0), Q(0)], [Q(0), Q(1), Q(0)], goal
    assert equivalent(b1, b2, basis)
    same_class_mix = [(x + y) / 2 for x, y in zip(b1, b2)]
    assert equivalent(b1, same_class_mix, basis)
    mixtures = [[(x + y) / 2 for x, y in zip(b, c)] for b in (b1, b2)]
    assert not equivalent(*mixtures, basis)
    values = [dot(goal, normalize(mv(event_plus, b))) for b in mixtures]
    assert values == [Q(2, 5), Q(2, 3)]
    return {"observation_words": [{"word": w, "probability": p} for w, p in words],
            "learning_target": "actual observed S2*Y2; no U,V labels in loss",
            "gradient_rows": gradient_rows, "receiver_rows": receiver_rows,
            "receiver_checks": len(receiver_rows), "coordinate_checks": len(receiver_rows) * len(pairs),
            "max_response_difference": Q(0),
            "attention_reference": {"scope": "standard softmax/value algebra, not a DINO checkpoint",
                                    "rows": attention_rows, "task_rows": task_rows,
                                    "max_numerical_error": max(row["numerical_softmax_max_error"]
                                                               for row in attention_rows)},
            "mean_before_nonlinearity": {"marginal_means": [Q(0), Q(0)],
                                         "product_of_means": Q(0),
                                         "joint_products_after_s_plus_minus": [eta, -eta]},
            "atom_substitution": {"atoms_equivalent": True, "class_mix_equivalent": True,
                                  "external_mixtures_equivalent": False,
                                  "same_event_readouts": values}}


def rational_write_checks():
    """User-proposed Q4 elimination/write audit; no neural fitting or N0 extension."""
    import sympy as sp

    s1, s2, s3 = sp.symbols("s1 s2 s3")
    pairs = [([Q(0), Q(1), Q(0)], [Q(1)] * 3),
             ([Q(0), Q(1), Q(0)], [Q(1), Q(1), Q(2)]),
             ([Q(0), Q(0), Q(1)], [Q(1)] * 3)]
    r = [sp.Matrix(a) - s * sp.Matrix(c) for (a, c), s in zip(pairs, (s1, s2, s3))]
    k = sp.diag(sp.Rational(1, 2), sp.Rational(1, 2), 1)
    a_next, c_next = k * sp.Matrix(pairs[0][0]), k * sp.Matrix(pairs[0][1])
    charts = []
    for first, second in ((0, 1), (0, 2)):
        d = sp.factor(sp.Matrix.hstack(r[first], r[second], c_next).det())
        p = sp.factor(sp.Matrix.hstack(r[first], r[second], a_next).det())
        assert all(sp.diff(poly, symbol, 2) == 0
                   for poly in (p, d) for symbol in (s1, s2, s3))
        charts.append((p, d))
    expected_charts = [(-s1 * s2 / 2, -s1 / 2), (s1 / 2, (s3 + 1) / 2)]
    assert all(sp.expand(actual - expected) == 0
               for chart, expected_chart in zip(charts, expected_charts)
               for actual, expected in zip(chart, expected_chart))

    rows = []
    # Fixed rational grid includes vertices, edges, and interior; not a data task.
    for n2 in range(5):
        for n3 in range(5 - n2):
            b = [Q(4 - n2 - n3, 4), Q(n2, 4), Q(n3, 4)]
            state = response_state(b, pairs)
            subs = dict(zip((s1, s2, s3), map(sp.Rational, state)))
            assert sp.Matrix.hstack(*r).subs(subs).rank() == 2
            next_b = normalize([b[0] / 2, b[1] / 2, b[2]])
            target = response_state(next_b, pairs)
            explicit = [state[0] / (1 + state[2]), state[0] / (1 + 3 * state[2]),
                        2 * state[2] / (1 + state[2])]
            assert target == explicit
            p12, d12 = [Q(str(poly.subs(subs))) for poly in charts[0]]
            p13, d13 = [Q(str(poly.subs(subs))) for poly in charts[1]]
            assert d13 > 0 and p13 / d13 == target[0]
            if d12:
                assert p12 / d12 == target[0]
            else:
                assert p12 == 0 and b[1] == 0
            # Exact reachable-coordinate lift for the three-state reference.
            z2, z3 = explicit[0], explicit[2]
            assert z2 >= 0 and z3 >= 0 and z2 + z3 <= 1
            lifted = [z2, z2 / (1 + z3), z3]
            assert lifted == target
            rows.append({"belief": b, "state": state, "rank_R": 2,
                         "d12": d12, "p12": p12, "d13": d13, "p13": p13,
                         "event_probability": b[0] / 2 + b[1] / 2 + b[2],
                         "target": target, "lifted": lifted})
    assert len(rows) == 15 and sum(row["d12"] == 0 for row in rows) == 5

    invalid = {s1: sp.Rational(1, 2), s2: 0, s3: 0}
    invalid_rank = sp.Matrix.hstack(*r).subs(invalid).rank()
    assert invalid_rank == 3  # arbitrary t can be absorbed by lambda

    u = sp.symbols("u")
    unscaled = u ** 2 + (u - 1) ** 2
    scaled = 100 * u ** 2 + (u - 1) ** 2
    solution = sp.solve(sp.diff(unscaled, u), u)[0]
    scaled_solution = sp.solve(sp.diff(scaled, u), u)[0]
    assert solution == sp.Rational(1, 2) and scaled_solution == sp.Rational(1, 101)
    assert sp.diff(unscaled, u, 2) > 0 and sp.diff(scaled, u, 2) > 0
    assert sp.diff(u ** 2, u).subs(u, 0) == 0
    assert sp.solve(sp.Eq(u ** 2, 1), u) == [-1, 1]
    probability = Q(41, 50)
    nll_gap = float(probability) * log(2 * float(probability)) + float(1 - probability) * log(
        2 * float(1 - probability))
    return {"scope": "finite algebra/source audit; not a DINO or LeWM checkpoint test",
            "charts": [{"p": str(p), "d": str(d)} for p, d in charts],
            "rows": rows, "constant_rank_grid": len(rows), "failed_first_chart": 5,
            "exact_reachable_lifts": len(rows),
            "incompatible_state": {"state": [Q(1, 2), Q(0), Q(0)], "rank_R": int(invalid_rank)},
            "projective_scale_counterexample": {"target": [Q(0), Q(1)],
                "cross_multiplied_minimizer": Q(str(solution)),
                "rescaled_same_law_minimizer": Q(str(scaled_solution)),
                "response_unit_minimizer_both_scales": Q(1, 2)},
            "first_order_not_global": {"map": "u**2", "J_at_zero": 0,
                                       "target": 1, "finite_exact_solutions": [-1, 1]},
            "fine_event_nll_gap_nats": nll_gap}


def serializable(obj):
    if isinstance(obj, Q):
        return {"exact": str(obj), "value": float(obj)}
    if isinstance(obj, dict):
        return {k: serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [serializable(x) for x in obj]
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--response-coordinates", action="store_true",
                        help="Run Q3/Q4 checks plus original regressions; preserve the original result archive")
    parser.add_argument("--realizability-audit", action="store_true",
                        help="Also check boundary beliefs and the specified nonrealizable perturbation")
    parser.add_argument("--learning-credit", action="store_true",
                        help="Audit ordinary-observation learning credit and run all prior regressions")
    parser.add_argument("--rational-audit", action="store_true",
                        help="Audit local Q4 rational charts/native-lift requirements; run prior regressions")
    args = parser.parse_args()
    start = perf_counter()
    results = {"scope": "exact finite reference only; no JEPA training, native inference, or task benchmark"}
    for name, check in (("first_observation", first_observation_checks), ("repeated_arrivals", repeated_arrivals),
                        ("action_family", action_family_check), ("feedback_boundary", feedback_boundary)):
        results[name] = check()
        print(f"{name}: exact assertions passed", flush=True)
    if args.response_coordinates or args.realizability_audit or args.learning_credit or args.rational_audit:
        results["response_coordinates"] = response_coordinate_checks()
        print("response_coordinates: exact assertions passed", flush=True)
    if args.realizability_audit or args.learning_credit or args.rational_audit:
        results["response_realizability"] = response_realizability_checks()
        print("response_realizability: exact assertions passed", flush=True)
    if args.learning_credit or args.rational_audit:
        results["conditional_credit"] = conditional_credit_checks()
        print("conditional_credit: exact assertions passed", flush=True)
    if args.rational_audit:
        results["rational_write"] = rational_write_checks()
        print("rational_write: exact assertions passed", flush=True)
    results["elapsed_seconds"] = perf_counter() - start
    filename = "prbd_observation_equivalence_continuation.json" if args.response_coordinates else "prbd_observation_equivalence.json"
    if args.realizability_audit:
        filename = "prbd_observation_equivalence_realizability.json"
    if args.learning_credit:
        filename = "prbd_observation_equivalence_learning_credit.json"
    if args.rational_audit:
        filename = "prbd_observation_equivalence_rational_audit.json"
    output = Path(__file__).resolve().parent / "results" / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(serializable(results), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {output}; elapsed={results['elapsed_seconds']:.3f}s", flush=True)


if __name__ == "__main__":
    main()
