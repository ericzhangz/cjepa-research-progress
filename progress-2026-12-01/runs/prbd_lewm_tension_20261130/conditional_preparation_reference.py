"""Fixed exact conditional-preparation reference; no learning or benchmark.

The branch prior and observation kernels are known theory. Enumerated ordinary
observation/target tuples demonstrate a statistical identification target, not
a learned model. Every case below is fixed before execution.
"""
from __future__ import annotations

import argparse
from fractions import Fraction as Q
from itertools import product
import json
from pathlib import Path


SIGNS = (-1, 1)
STATES = tuple(product(SIGNS, repeat=2))  # (U, V)
RELIABILITY = Q(9, 10)
PRIOR = {state: Q(1, 4) for state in STATES}
FIXED_COUNTEREVIDENCE = (1, -1, -1, -1)
SAME_LATER_Y = 1


def kernel(observed: int, truth: int) -> Q:
    return RELIABILITY if observed == truth else 1 - RELIABILITY


def update(prior, channel: str, observed: int):
    if channel not in ("s", "y") or observed not in SIGNS:
        raise ValueError("Unsupported factual observation")
    weighted = {}
    for (u, v), probability in prior.items():
        truth = u * v if channel == "s" else v
        weighted[u, v] = probability * kernel(observed, truth)
    evidence = sum(weighted.values(), Q(0))
    if evidence <= 0:
        raise ValueError("Zero-probability evidence")
    return {state: weight / evidence for state, weight in weighted.items()}, evidence


def moment(prior, function) -> Q:
    return sum((p * function(*state) for state, p in prior.items()), Q(0))


def posterior_rows(prior):
    return [{"U": u, "V": v, "probability": prior[u, v]} for u, v in STATES]


def enumerate_joint():
    return [dict(U=u, V=v, s=s, y=y,
                 probability=PRIOR[u, v] * kernel(s, u*v) * kernel(y, v))
            for u, v, s, y in product(SIGNS, repeat=4)]


def bayes_risk(joint, target: str, cues: tuple[str, ...]):
    groups = {}
    for row in joint:
        key = tuple(row[cue] for cue in cues)
        groups.setdefault(key, []).append(row)
    risk, summaries = Q(0), []
    for key, rows in sorted(groups.items()):
        mass = sum((row["probability"] for row in rows), Q(0))
        mean = sum((row["probability"] * row[target] for row in rows), Q(0)) / mass
        conditional = sum((row["probability"] * (row[target]-mean)**2
                           for row in rows), Q(0)) / mass
        risk += mass * conditional
        summaries.append(dict(observed=dict(zip(cues, key)), probability=mass,
                              conditional_mean=mean, conditional_risk=conditional))
    return dict(target=target, cues=list(cues), risk=risk, groups=summaries)


def future_response(prior, y: int) -> Q:
    posterior, _ = update(prior, "y", y)
    return moment(posterior, lambda u, v: u)


def future_risk(prior, target: str):
    index = 0 if target == "U" else 1
    before_mean = moment(prior, lambda u, v: (u, v)[index])
    before = moment(prior, lambda u, v: ((u, v)[index]-before_mean)**2)
    after, rows = Q(0), []
    for y in SIGNS:
        posterior, mass = update(prior, "y", y)
        mean = moment(posterior, lambda u, v: (u, v)[index])
        risk = moment(posterior, lambda u, v: ((u, v)[index]-mean)**2)
        after += mass * risk
        rows.append(dict(y=y, probability=mass, conditional_mean=mean,
                         conditional_risk=risk))
    return dict(before_y_risk=before, after_y_expected_risk=after,
                risk_reduction_from_y=before-after, future_responses=rows)


def correlation_prior(c: Q):
    if not -1 <= c <= 1:
        raise ValueError("Invalid correlation")
    return {(u, v): (1+c*u*v)/4 for u, v in STATES}


def exact_response_geometry():
    left, right = correlation_prior(Q(-1)), correlation_prior(Q(1))
    marginal_gradient = (moment(right, lambda u, v: u)
                         - moment(left, lambda u, v: u)) / 2
    jacobians = []
    gram = Q(0)
    for y in SIGNS:
        slope = (future_response(right, y)-future_response(left, y))/2
        _, y_mass = update(PRIOR, "y", y)
        gram += y_mass*slope**2
        jacobians.append(dict(y=y, probability=y_mass, response_jacobian=slope,
                              outer_gram=slope**2))
    cue_c = []
    for s in SIGNS:
        posterior, mass = update(PRIOR, "s", s)
        cue_c.append(dict(s=s, probability=mass,
                          c=moment(posterior, lambda u, v: u*v)))
    c_mean = sum((row["probability"]*row["c"] for row in cue_c), Q(0))
    c_variance = sum((row["probability"]*(row["c"]-c_mean)**2
                      for row in cue_c), Q(0))
    return dict(state_meaning="c=E[U*V | arrived s observations]",
                current_marginal_response="E[U|c]=0",
                current_marginal_value_gradient=marginal_gradient,
                causal_response="E[U|c,y]=(4/5)*c*y",
                jacobians=jacobians, causal_response_gram=gram,
                current_cue_c_values=cue_c, current_cue_c_variance=c_variance,
                conditional_risk_gain_from_gram=gram*c_variance)


def revision_path():
    prior, prefix_mass = PRIOR, Q(1)
    rows = []
    for step, s in enumerate(FIXED_COUNTEREVIDENCE, 1):
        prior, arrival_probability = update(prior, "s", s)
        prefix_mass *= arrival_probability
        u_risk = future_risk(prior, "U")
        rows.append(dict(step=step, arrived_s=s,
                         arrived_prefix=list(FIXED_COUNTEREVIDENCE[:step]),
                         conditional_arrival_probability=arrival_probability,
                         prefix_probability=prefix_mass,
                         posterior=posterior_rows(prior),
                         current_U_mean=moment(prior, lambda u, v: u),
                         correlation_c=moment(prior, lambda u, v: u*v),
                         same_later_y=SAME_LATER_Y,
                         response_to_same_y=future_response(prior, SAME_LATER_Y),
                         U_risk=u_risk, V_risk=future_risk(prior, "V")))
    return dict(fixed_arrivals=list(FIXED_COUNTEREVIDENCE),
                kernel="Each s independently reports U*V with probability 9/10",
                posterior_updates="Bayes update from the same kernel at every arrival",
                release_claim=False,
                zero_response_interpretation="Conflicting evidence cancels the correlation; it is not an activity-settlement flag.",
                rows=rows)


def serialize(value):
    if isinstance(value, Q):
        return dict(fraction=str(value), decimal=float(value))
    if isinstance(value, dict):
        return {key: serialize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serialize(item) for item in value]
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    checks = []

    def require(condition, name):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    joint = enumerate_joint()
    require(sum((row["probability"] for row in joint), Q(0)) == 1,
            "complete U,V,s,y probability law sums to one")
    target_triples = []
    for s, y, u in product(SIGNS, repeat=3):
        mass = sum((row["probability"] for row in joint
                    if (row["s"], row["y"], row["U"]) == (s, y, u)), Q(0))
        target_triples.append(dict(s=s, y=y, target_U=u, probability=mass))
    require(len(target_triples) == 8 and sum(
        (row["probability"] for row in target_triples), Q(0)) == 1,
        "complete observed s,y,target_U triples")
    cue_cases = ((), ("s",), ("y",), ("s", "y"))
    risks = {target: {"+".join(cues) or "none": bayes_risk(joint, target, cues)
                      for cues in cue_cases} for target in ("U", "V")}
    require([risks["U"][key]["risk"] for key in ("none", "s", "y", "s+y")]
            == [Q(1), Q(1), Q(1), Q(369, 625)],
            "U risks: none/s/y one; s+y 369/625")
    require([risks["V"][key]["risk"] for key in ("none", "s", "y", "s+y")]
            == [Q(1), Q(1), Q(9, 25), Q(9, 25)],
            "for goal V, s adds no risk reduction before or after y")
    conditional_gain = risks["U"]["y"]["risk"]-risks["U"]["s+y"]["risk"]
    require(conditional_gain == Q(256, 625), "future conditional gain is 256/625")
    same_y = []
    for s in SIGNS:
        posterior, _ = update(PRIOR, "s", s)
        same_y.append(dict(old_s=s, same_actual_y=SAME_LATER_Y,
                           U_response=future_response(posterior, SAME_LATER_Y)))
    require([row["U_response"] for row in same_y] == [Q(-16, 25), Q(16, 25)],
            "same y has opposite U responses under opposite old s")
    for s, y in product(SIGNS, repeat=2):
        with_s, _ = update(PRIOR, "s", s)
        with_s_y, _ = update(with_s, "y", y)
        without_s, _ = update(PRIOR, "y", y)
        require(moment(with_s_y, lambda u, v: v)
                == moment(without_s, lambda u, v: v) == Q(4, 5)*y,
                f"s redundant for V given fixed y: s={s}, y={y}")
    geometry = exact_response_geometry()
    require(geometry["current_marginal_value_gradient"] == 0,
            "current marginal U-value gradient is exactly zero")
    require([row["response_jacobian"] for row in geometry["jacobians"]]
            == [Q(-4, 5), Q(4, 5)], "causal response Jacobian is (4/5)y")
    require(geometry["causal_response_gram"] == Q(16, 25),
            "causal response outer Gram is 16/25")
    require(geometry["conditional_risk_gain_from_gram"] == conditional_gain,
            "response Gram times correlation variance gives 256/625")
    revision = revision_path()
    require([row["correlation_c"] for row in revision["rows"]]
            == [Q(4, 5), Q(0), Q(-4, 5), Q(-40, 41)],
            "repeated kernel evidence revises correlation through zero to opposite sign")
    require([row["response_to_same_y"] for row in revision["rows"]]
            == [Q(16, 25), Q(0), Q(-16, 25), Q(-32, 41)],
            "same later y response reverses from arrived counterevidence")
    result = dict(kind="fixed_exact_conditional_preparation_reference",
                  theory_prior_known=True, learned_model=False, optimizer=False,
                  benchmark=False, parameter_search=False,
                  formula="U,V iid uniform +/-1; s noisy U*V; y noisy V; both reliability 9/10",
                  numeric_convention="Each rational quantity includes exact fraction and decimal.",
                  prior=posterior_rows(PRIOR), reliability=RELIABILITY,
                  complete_joint=joint, complete_observed_target_U_triples=target_triples,
                  bayes_risks=risks, conditional_U_risk_gain=conditional_gain,
                  same_actual_y_opposite_old_s=same_y,
                  exact_response_geometry=geometry, actual_evidence_revision=revision,
                  checks=dict(all_passed=True, count=len(checks), names=checks),
                  scope="Exact known-kernel statistical reference. No model learning, native-host validation, task-release demonstration or benchmark result.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(serialize(result), ensure_ascii=False, indent=2)
                           + "\n", encoding="utf-8")
    print(json.dumps(dict(all_passed=True, checks=len(checks),
                          output=str(args.output.resolve()),
                          U_risks=["1", "1", "1", "369/625"],
                          V_risks=["1", "1", "9/25", "9/25"],
                          conditional_gain="256/625 = 0.4096",
                          same_y_responses=["-16/25", "16/25"],
                          revision_responses=["16/25", "0", "-16/25", "-32/41"]),
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
