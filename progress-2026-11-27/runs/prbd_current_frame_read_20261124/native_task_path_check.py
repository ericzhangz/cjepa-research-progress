"""Fixed recorded-input regression of the real native train/planner path.

No optimizer, simulator, candidate search or task-success evaluation. The two
goal fixtures are recorded public observations, not official replayed targets.
Archived failed writes test consumption, not a new learned preparation claim.
"""
import json
from pathlib import Path
import time

import torch

import response_learning_archived_pca as pilot
import public_pusht_visual_arrival as wiring


HERE = Path(__file__).resolve().parent


def difference(a, b):
    return float((a.detach().double() - b.detach().double()).abs().max())


def check():
    output = HERE / "native_task_path_check.json"
    if output.exists():
        raise FileExistsError(output)
    start = time.perf_counter()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    with wiring.public.offline_author_imports():
        from planning.candidates import rollout_candidates
        from planning.mpc import append_feedback
        model, bound, metadata = wiring.public.load_public_host()
        op = wiring.PublicVisualArrival(model)
        old_panel = pilot.data.PANEL
        try:
            pilot.data.PANEL = HERE / "fresh_prefix_panel.npz"
            binding = json.loads((HERE / "fresh_prefix_panel.json").read_text(encoding="utf8"))
            rows, commands, ids, _ = pilot.data.read_split(list(range(8)), binding, bound)
        finally:
            pilot.data.PANEL = old_panel
        row = rows[0]
        current = {key: value[:, 4:7] for key, value in row.items()}
        goal = {key: value[:, 10:11] for key, value in row.items()}
        other_goal = {key: value[:, 10:11] for key, value in rows[1].items()}
        history = commands[:1, 4:6]
        candidates = commands[:2, 6:10].clone()
        alpha = float(model.proprio_loss_weight)
        with torch.no_grad():
            encoded = model.encode_obs(current)
            frames = torch.cat((encoded["visual"], encoded["proprio"][:, :, None].expand(-1,-1,196,-1)), -1)
        committed = wiring.CommittedDINO(model, frames)
        before = committed.frames.clone()
        official, official_cost = rollout_candidates(model, current, goal, candidates, alpha, history)
        consumed, consumed_cost = rollout_candidates(committed, current, goal, candidates, alpha, history)
        trajectory_error = {key:difference(official[key], consumed[key]) for key in official}
        cost_error = {key:difference(official_cost[key], consumed_cost[key]) for key in official_cost}
        # The official scorer re-encodes N identical RGB histories in one batch.
        # A single committed encoding uses a different CUDA attention batch.
        # Check computational parity with the exact same encoding batch, and
        # report the real single-encoding discrepancy separately, not as a win.
        with torch.inference_mode():
            batch_encoded = model.encode_obs({key:value.expand(2,*value.shape[1:]) for key,value in current.items()})
            batch_frames = torch.cat((batch_encoded["visual"],batch_encoded["proprio"][:,:,None].expand(-1,-1,196,-1)),-1)
        parity, parity_cost = rollout_candidates(wiring.CommittedDINO(model,batch_frames),current,goal,candidates,alpha,history)
        for key in official:
            torch.testing.assert_close(official[key], parity[key], rtol=0, atol=0)
        for key in official_cost:
            torch.testing.assert_close(official_cost[key], parity_cost[key], rtol=0, atol=0)

        archived = torch.load(HERE / "response_learning_confirmation.pt", map_location="cpu", weights_only=True)[0]
        assert archived["episode"] == ids[0] == 405
        old = archived["retained"][-1]
        formed = old["submitted_frames"].cuda()
        query_state = wiring.CommittedDINO(model, formed)
        query_before = query_state.frames.clone()
        changed, changed_cost = rollout_candidates(query_state, current, goal, candidates, alpha, history)
        with torch.no_grad():
            _, archived_tokens = wiring.forecast_from_committed(model, formed, history, candidates[:1])
        # The old diagnostic stores *predicted* action channels; official
        # rollout stores overwritten requested actions. Only visual/proprio
        # channels are future observations or prediction targets.
        public_dim = op.public_dim
        archived_error = difference(archived_tokens[:, 3:, :, :public_dim], archived["real"].cuda()[..., :public_dim])
        torch.testing.assert_close(archived_tokens[:, 3:, :, :public_dim], archived["real"].cuda()[..., :public_dim], rtol=0, atol=0)
        assert difference(query_state.frames, query_before) == 0
        assert difference(committed.frames, before) == 0
        assert difference(changed["visual"], consumed["visual"]) > 0

        with torch.no_grad():
            full_scores, prediction1, _ = wiring.task_responses(model, formed, history, candidates, goal, alpha)
            other_scores, prediction2, _ = wiring.task_responses(model, formed, history, candidates, other_goal, alpha)
        torch.testing.assert_close(prediction1["visual"], prediction2["visual"], rtol=0, atol=0)
        for key in changed_cost:
            torch.testing.assert_close(full_scores[key][:,-1], changed_cost[key], rtol=0, atol=0)
        assert difference(full_scores["total"], other_scores["total"]) > 0

        # The original official batch append loses no frames when equivalent
        # causal callbacks see one frame at a time and keep connecting actions.
        initial = {key:value[:,:1] for key,value in row.items()}
        feedback = {key:value[0,1:6] for key,value in row.items()}
        taken = commands[:1,:5]
        batch_obs,batch_actions = append_feedback(initial,None,feedback,taken,model.num_hist)
        seq_obs,seq_actions = initial,None
        for t in range(5):
            seq_obs,seq_actions = append_feedback(seq_obs,seq_actions,
                {key:value[t:t+1] for key,value in feedback.items()},taken[:,t:t+1],model.num_hist)
        assert all(difference(seq_obs[key],batch_obs[key]) == 0 for key in batch_obs)
        assert difference(seq_actions,batch_actions) == 0

        # The already recorded u is used without adjustment; it receives credit
        # from the full native objective, not from a 2-D answer or six-patch mask.
        u = old["write"].cuda().requires_grad_(True)
        pixels = model.encoder_transform(row["visual"][:,6].contiguous()).contiguous()
        prepared = op.prepare_visual(model.encoder.base_model,pixels)
        visual,_ = op.read_visual(prepared,u)
        with torch.no_grad():
            public = model.encode_proprio(row["proprio"][:,6:7])[:,0,None].expand(-1,196,-1)
        arrived = torch.cat((visual,public),-1)
        differentiable_frames = torch.cat((old["old_frames"].cuda()[:,1:],arrived[:,None]),1)
        actual = {key:value[:,7:11] for key,value in row.items()}
        losses = wiring.actual_future_loss(model,differentiable_frames,history,candidates[:1],actual)
        grad, = torch.autograd.grad(losses["z_loss"],u)
        assert torch.isfinite(grad).all() and grad.norm() > 0
        result = dict(scope="real-input interface and gradient regression; no new mechanism learning",
            host=metadata,episode=ids[0],goal_fixtures="recorded raw50 frames from405 and406; not official task goals",
            candidates="two fixed recorded H4 action tensors; no physical success labels",
            modalities=dict(visual=[196,384],proprio=74),
            same_encoding_batch_trajectory_max_abs={key:difference(official[key],parity[key]) for key in official},
            same_encoding_batch_cost_max_abs={key:difference(official_cost[key],parity_cost[key]) for key in official_cost},
            single_encode_vs_candidate_batch_trajectory_max_abs=trajectory_error,
            single_encode_vs_candidate_batch_cost_max_abs=cost_error,
            archived_finite_write_public_channels_replay_max_abs=archived_error,
            written_candidate_output_RMS=float((changed["visual"]-consumed["visual"]).double().square().mean().sqrt()),
            native_goal_costs=consumed_cost["total"].cpu().tolist(),written_goal_costs=changed_cost["total"].cpu().tolist(),
            goal_changes_readout_max_abs=difference(full_scores["total"],other_scores["total"]),
            goal_changes_physical_prediction_max_abs=difference(prediction1["visual"],prediction2["visual"]),
            score_shape=list(full_scores["total"].shape),public_state_change_max_abs=difference(query_state.frames,query_before),
            sequential_vs_batch_feedback_max_abs=difference(seq_actions,batch_actions),
            full_future_losses={key:float(value.detach()) for key,value in losses.items()},
            native_visual_write_gradient_L2=float(grad.norm()),optimizer_steps=0,simulator_steps=0,
            seconds=time.perf_counter()-start,
            limits=["This does not learn a goal-conditioned prepare/read law.",
                    "No nonempty-event closure, correct same-cue interpretation or release was tested.",
                    "Official candidate scorer was called; CEM and MPC were not run."])
        output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
        print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    check()
