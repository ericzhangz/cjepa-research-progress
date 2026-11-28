"""Read-only arithmetic verification of the released JSON summary."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs/prbd_current_frame_read_20261124"


def main():
    read = lambda path: json.loads(path.read_text(encoding="utf8"))
    r = read(RUN / "response_learning_result.json")
    a = read(RUN / "response_learning_audit.json")
    g = read(RUN / "response_native_gradient_check.json")
    expected = read(ROOT / "SUMMARY.json")
    mean = lambda values: sum(values)/len(values)
    rows = [z for item in r["confirmation"] for z in item["receipts"]]
    actual = dict(
        training_updates=r["protocol"]["updates"], trainable_scalars=82,
        fit_loss_initial=r["trace"][0]["loss"], fit_loss_final=r["trace"][-1]["loss"],
        confirmation_episodes=len(a["rows"]),
        native_goal_MSE=a["summary"]["native_mean_goal_MSE"],
        initialized_goal_MSE=a["summary"]["initial_mean_goal_MSE"],
        learned_goal_MSE=a["summary"]["learned_mean_goal_MSE"],
        reset_each_arrival_goal_MSE=mean([mean(x["reset_old_response"]["goal_visual_MSE_by_H"]) for x in r["confirmation"]]),
        native_visual_MSE=mean([mean(x["bare"]["visual_MSE_by_H"]) for x in r["confirmation"]]),
        learned_visual_MSE=mean([mean(x["real"]["visual_MSE_by_H"]) for x in r["confirmation"]]),
        total_writes=len(rows), targets_outside_tanh_box=sum(any(abs(v)>=1 for v in x["target"]) for x in rows),
        jacobian_ranks=sorted(set(x["solver"]["steps"][0]["jacobian_rank"] for x in rows)),
        realized_residual_mean=mean([x["solver"]["final_residual_L2"] for x in rows]),
        realized_residual_max=max(x["solver"]["final_residual_L2"] for x in rows),
        exact_targets=sum(x["solver"]["exact_target"] for x in rows),
        own_vs_donor_goal_MSE_reduction=a["summary"]["own_vs_donor_mean_goal_risk_reduction"],
        exact_prediction_replay=a["summary"]["final_prediction_replay_exact"],
        native_gradient_check_status=g["status"],
    )
    if actual != expected:
        raise ArithmeticError({key:(actual[key],expected.get(key)) for key in actual if actual[key]!=expected.get(key)})
    n = read(RUN / "response_learning_checkpoint_parameters.json")["law"]
    count = sum(len(row) for item in n.values() for row in item["values"])
    if count != actual["trainable_scalars"]:
        raise ArithmeticError("Parameter export count differs from reported count")
    print(json.dumps(dict(summary_equal=True, recorded_experiment_rerun=False, summary=actual), indent=2))


if __name__ == "__main__":
    main()
