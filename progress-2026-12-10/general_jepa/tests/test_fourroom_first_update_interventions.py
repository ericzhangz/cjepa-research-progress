from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from general_jepa.fourroom_first_update_interventions import compare_interventions, first_update_interventions
from general_jepa.stateful_jepa import HiddenContinuationJEPA
from general_jepa.tests.test_stateful_jepa import Host


def test_one_receipt_ablation_is_carried_through_later_fixed_queries():
    generator = torch.Generator().manual_seed(211)
    model = HiddenContinuationJEPA(Host(), visual_dim=4).double().eval()
    episodes = {}
    for source in (7, 11):
        initial, goal = torch.randn(2, 6, generator=generator, dtype=torch.double)
        blocks = [dict(action=torch.randn(2, generator=generator, dtype=torch.double),
                       observed=torch.randn(6, generator=generator, dtype=torch.double), raw_end=5 * (i + 1))
                  for i in range(4)]
        decisions = [dict(block_index=i, raw_start=5 * i, native_index=0, selected_index=2,
                          selected_probability=0.1, candidates=torch.randn(3, 2, 2, generator=generator, dtype=torch.double),
                          probe_indices=torch.tensor([0, 2]),
                          probe_observations=torch.randn(2, 2, 6, generator=generator, dtype=torch.double))
                     for i in range(5)]
        episodes[source] = dict(source=source, repeat=0, timing="early", initial_anchor=initial,
                                goal=goal, blocks=blocks, decisions=decisions)

    with (sdpa_kernel(SDPBackend.MATH), patch.object(model, "prior", wraps=model.prior) as prior,
          patch.object(model, "receive", wraps=model.receive) as receive):
        report = first_update_interventions(model, episodes)

    # Each source uses two preparations at block 0, three factual solves at block 1,
    # and four factual solves per later block. The omitted arm uses full's cached prior.
    assert receive.call_count == prior.call_count == 26
    for offset, (source, donor) in enumerate(((7, 11), (11, 7))):
        episode, record = episodes[source], report["records"][source]
        assert record["intervention_receipt_raw"] == 10
        assert record["full_receipt_write_l2"] > 0
        assert [row["receipts_after_intervention"] for row in record["queries"].values()] == [0, 1, 2]
        trace = prior.call_args_list[offset * 13:(offset + 1) * 13]
        torch.testing.assert_close(trace[1].args[2], episodes[donor]["goal"][None])
        for call in trace[2:]:
            torch.testing.assert_close(call.args[2], episode["goal"][None])
        for label, i in zip(("early", "mid", "late"), (2, 3, 4), strict=True):
            row, decision = record["queries"][label], episode["decisions"][i]
            assert row["probe_indices"] == [0, 2]
            assert row["probe_true_scores"] == (decision["probe_observations"] - episode["goal"]).square().sum((-1, -2)).tolist()
            assert row["arms"]["omit_receipt_correction"]["pairwise_change_vs_full"] != [0., 0., 0.]

    no_update = compare_interventions(report, report, report)[7]["mid"]["omit_receipt_correction"]
    assert all(delta["pairwise_margins"] == [0., 0., 0.] for delta in no_update.values())
