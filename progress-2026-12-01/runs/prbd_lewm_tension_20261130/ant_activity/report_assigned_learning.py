"""Report the locked held-out action and reception contrasts per physical activity."""
import json
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
OUT = HERE/"assignment_learning"


def summarize(rows, arm):
    brier, common, contrast, physical, settled_gap = [], [], [], [], []
    mixed = correct = tied = changed = 0
    for row in rows:
        entry = row["predictions"][arm]
        physical.append(entry["factual_mse"])
        if arm == "F0":
            continue
        p, q = entry["probability"]
        y, z = (int(v) for v in row["outcomes"])
        brier.append(((p-y)**2+(q-z)**2)/2)
        common.append(((p+q-y-z)/2)**2)
        contrast.append(((p-q-y+z)/2)**2)
        if abs(brier[-1]-common[-1]-contrast[-1]) > 1e-12:
            raise ArithmeticError("Paired risk identity")
        if row["settled"]:
            settled_gap.append(abs(p-q))
        f,s = row["predictions"]["full"]["probability"]
        changed += ((p>q)-(p<q)) != ((f>s)-(f<s))
        if y != z:
            correct += (p-q)*(y-z) > 0
            tied += p == q
            mixed += 1
    stats = dict(rows=len(rows), factual_native_mse=fmean(physical))
    if brier:
        stats.update(brier=fmean(brier), common=fmean(common), contrast=fmean(contrast),
                     settled=len(settled_gap), settled_action_gap=fmean(settled_gap) if settled_gap else None,
                     mixed=mixed, mixed_correct=correct, mixed_tied=tied,
                     mixed_accuracy=correct/mixed if mixed else None, changed_preference_vs_full=changed)
    return stats


def summarize_goal_reads(rows):
    """Keep each scoring goal and action fixed while changing only the saved submission.

    load_pairs used adjacent targets throughout a physical prefix. full is the
    submission for the scored goal; swapped_goal is its partner's submission.
    Keep the original goal bank, actions and equal physical-episode weighting.
    """
    per_episode = {}
    for episode in sorted({i for i, _ in rows}):
        risks = {arm: [] for arm in ('own', 'always_first', 'always_second', 'swapped')}
        for first in range(10, 42, 2):
            for goal in (first, first + 1):
                row = rows[episode, goal]
                y = row['outcomes']
                scores = row['predictions']
                own = scores['full']['probability']
                partner = scores['swapped_goal']['probability']
                if len(y) != 2 or len(own) != 2 or len(partner) != 2:
                    raise ValueError('Expected both original action outcomes and scores')
                first_read, second_read = (own, partner) if goal == first else (partner, own)
                for arm, p in (('own', own), ('always_first', first_read),
                               ('always_second', second_read), ('swapped', partner)):
                    risks[arm].append(fmean((v - t)**2 for v, t in zip(p, y)))
        per_episode[episode] = {arm: fmean(values) for arm, values in risks.items()}
    overall = {arm: fmean(row[arm] for row in per_episode.values()) for arm in
               ('own', 'always_first', 'always_second', 'swapped')}
    return dict(overall=overall, per_episode=per_episode)


def main(*, goal_reads=False):
    run = json.loads((OUT/"run.json").read_text())
    held = [json.loads(s) for s in (OUT/"heldout.jsonl").read_text().splitlines()]
    grouped = {kind:{(r["episode"],r["goal"]):r for r in held if r["checkpoint"] == kind}
               for kind in ("before","after")}
    expected = {(i,g) for i in run["eligible_dev"] for g in range(10,42)}
    if not expected or len(held) != 2*len(expected) or any(set(rs) != expected for rs in grouped.values()):
        raise ValueError("Incomplete held-out paired checkpoint results")
    for k in expected:
        old, new = (rs[k] for rs in grouped.values())
        for field in ("outcomes","settled","declared"):
            if old[field] != new[field]:
                raise AssertionError(field)
        for arm in ("F0","no_prep"):
            if old["predictions"][arm] != new["predictions"][arm]:
                raise AssertionError(f"Fixed reference drifted: {arm}")
        for r in (old,new):
            if r["predictions"]["full"] != r["predictions"]["exact_late"]:
                raise AssertionError("Identical input replay changed output")
    if goal_reads:
        print(json.dumps({k: summarize_goal_reads(v) for k, v in grouped.items()},
                         indent=2, allow_nan=False))
        return
    output = {}
    for label, rs in grouped.items():
        groups = dict(all=list(rs.values()), declared=[r for r in rs.values() if r["declared"]])
        groups.update({f"episode_{i}":[r for (j,_),r in rs.items() if j==i] for i in run["eligible_dev"]})
        for name, rr in groups.items():
            output.setdefault(label,{})[name] = {
                arm:summarize(rr,arm) for arm in rr[0]["predictions"]}
    (OUT/"summary.json").write_text(json.dumps(output, indent=2,allow_nan=False),encoding="utf-8")
    for label in output:
        print(label)
        for arm in ("full","no_prep","swapped_old_state","F0"):
            print(arm,output[label]["all"][arm])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--goal-reads', action='store_true',
                        help='Print the crossed goal-read audit without writing archive files')
    main(goal_reads=parser.parse_args().goal_reads)
