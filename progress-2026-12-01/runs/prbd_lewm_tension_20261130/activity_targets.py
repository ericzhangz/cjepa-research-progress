"""Task consequences from a recorded real Ant path; no model or simulator.

The released SWM Ant evaluator uses an inclusive XY radius of 1.0 and ORs
post-action success over the declared activity budget. Raw positions are label
side only. A goal must be declared independently of the queried future before
calling this function; this helper does not invent the behavior policy's goal.
"""
from dataclasses import dataclass
from math import hypot, isfinite
from numbers import Integral
from typing import Optional, Sequence, Tuple


XY = Tuple[float, float]
ANT_GOAL_TOL = 1.0


@dataclass(frozen=True)
class ActivityOutcome:
    # None means unknown, not a negative training example.
    success: Optional[bool]
    first_observed_hit_raw: Optional[int]
    first_hit_raw_exact: Optional[int]
    settled_before_query: Optional[bool]
    complete_budget_record: bool
    missing_raw_steps: Tuple[int, ...]

    @property
    def eligible_for_complete_record_risk(self):
        """Early observed positives alone must not select the training set."""
        return self.complete_budget_record


def _xy(value, name):
    if len(value) != 2 or not all(isfinite(float(x)) for x in value):
        raise ValueError(f"{name} must contain two finite coordinates")
    return float(value[0]), float(value[1])


def ant_activity_outcome(
    raw_xy: Sequence[Optional[XY]], goal_xy: XY, *, budget_raw: int, query_raw: int
) -> ActivityOutcome:
    """Evaluate the same declared activity at a later query, without relabeling.

    raw_xy[j] is the actual post-j-control position. Index0 is the initial
    observation, not an executed transition. None denotes an unrecorded raw
    step; stride-five observations cannot certify the intervening non-events.
    The activity starts at raw0 and ends at budget_raw. query_raw only changes
    whether an observed success has already settled this activity; it does not
    move the goal, the deadline, or the task's initial time.

    Success may be known even for a censored path. Such positives are exposed
    for auditing but are NOT eligible by themselves for a complete-record
    training risk: selecting only known outcomes would select on the outcome.
    Use fixed-budget, dense training records selected before goal/outcome
    inspection, or separately derive the actual censoring model.
    """
    if (isinstance(budget_raw, bool) or not isinstance(budget_raw, Integral)
            or budget_raw < 1):
        raise ValueError("budget_raw must be a positive raw-control count")
    if (isinstance(query_raw, bool) or not isinstance(query_raw, Integral)
            or not 0 <= query_raw <= budget_raw):
        raise ValueError("query_raw must lie within the original activity")
    goal = _xy(goal_xy, "goal_xy")
    missing, hits = [], []
    for step in range(1, budget_raw + 1):
        if step >= len(raw_xy) or raw_xy[step] is None:
            missing.append(step)
            continue
        point = _xy(raw_xy[step], f"raw_xy[{step}]")
        if hypot(point[0] - goal[0], point[1] - goal[1]) <= ANT_GOAL_TOL:
            hits.append(step)
    first = hits[0] if hits else None
    success = True if hits else (None if missing else False)
    exact = first if first is not None and not any(j < first for j in missing) else None
    if first is not None and first <= query_raw:
        settled = True
    elif any(j <= query_raw for j in missing):
        settled = None
    else:
        settled = False
    return ActivityOutcome(success, first, exact, settled, not missing, tuple(missing))
