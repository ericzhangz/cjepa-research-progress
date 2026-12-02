"""Explicit matched-checkpoint entry to the existing real planning consumer.

Load with learn_matched_reception.load_matched, then pass this consumer to the
original GradientSolver and make_world_model_policy. Diagnostic interventions
continue to use AntPlanningConsumer directly, without this formal-arm contract.
"""
from learn_factual import MATCHED_HISTORY_ARMS
from planning_consumer import AntPlanningConsumer


def make_matched_consumer(pilot, *, arm):
    """Use the loaded arm's complete reception program and trained task score."""
    if arm not in MATCHED_HISTORY_ARMS:
        raise ValueError('Choose matched_early or matched_late for formal matched planning')
    if getattr(pilot, 'matched_reception_arm', None) != arm:
        raise ValueError('The loaded matched-reception checkpoint must match the planning arm')
    if getattr(pilot, 'matched_query_state', None) != 'committed':
        raise ValueError('Matched-reception planning requires the checkpoint committed query state')
    return AntPlanningConsumer(pilot, arm=arm, score_mode='first_arrival')
