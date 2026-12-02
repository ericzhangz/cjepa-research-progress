"""Locked original-goal two-menu replay; separate light physics and CPU model stages."""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import json
import math
from pathlib import Path
import sys
import time

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ACTIVITY = HERE.parent
OUT = HERE / "paired_first_arrival_replay"
DATA = HERE / "goal_activity_learning.h5"
EPISODES = (1571, 1572, 1573, 1574)
ROOTS = (*range(0, 66, 5), 69)
ARMS = ("full", "no_prep", "clear_old_state", "swapped_goal")
MATCHED_ARMS = ("matched_early", "matched_late", "early_mask_current_gain", "zero_write")
PROTOCOL = dict(schema="original_goal_paired_first_arrival_replay", locked_before_execution=True,
    episodes=list(EPISODES), physical_episodes=4, roots_raw=[5*j for j in ROOTS], roots_total=60,
    horizon="min(23,(350-raw)/5)", stride=5, activity_deadline=350,
    paired_donors={"1571":1572,"1572":1571,"1573":1574,"1574":1573},
    candidates=dict(A="own recorded future controls",B="paired episode controls at identical raw clock"),
    goal="root episode original public reset RGB; donor goal never relabels the physical task",
    receiver_order="commit chronological real prefix before exposing either action menu",
    arms=list(ARMS), swapped_goal="paired heldout goal only during this reception; read uses original goal",
    factual_A_is_offline_feedback_not_deployable_expert=True,
    candidate_inputs="actions only, no source identity, future image, state, success or goal",
    physics="replay_candidate.make_physics/integration_state/run_path; same full canonical state for A/B",
    unavailable_source_warmstart="mj_resetData, recorded qpos/qvel and raw*dt; no inferred burn-in or tuning",
    gate=dict(complete_controls=True,root_qpos_qvel_max_abs=1e-12,max_dense_xy_l2_m=.05,
              all_post_control_original_success_events_equal=True),
    qpos_qvel_future_errors="recorded diagnostics, not extra selection thresholds",
    event="distance<=1.0 after each control; factual raw1..root prefix OR each branch's own future",
    candidate_choice="maximum terminal CDF; exact numeric tie counted separately and as 0.5 correct",
    prefix_choice="same rule at every native prefix including root; only unequal outcomes informative",
    aggregation="equal weight per root, report episode and past-settled/unsettled; repeated roots not independent",
    restrictions="fixed weights, no fitting/training/solver/GPU/network/rendering/new roots or replacements",
    threads=1, model_source="ant_activity.learn_first_arrival load_deployed/public_episode/committed/predictions/read",
    checkpoint="original_goal_data/first_arrival_learning/trained.pt")


def serial(value):
    if isinstance(value, np.ndarray): return serial(value.tolist())
    if isinstance(value, np.generic): return serial(value.item())
    if isinstance(value, dict): return {str(k):serial(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)): return [serial(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value): return None
    return value


def write(path, value):
    path.write_text(json.dumps(serial(value),ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def lock():
    OUT.mkdir(exist_ok=True)
    path = OUT / "protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != PROTOCOL:
            raise ValueError("Previously locked protocol differs")
    else:
        write(path, PROTOCOL)
        (OUT/"PROTOCOL.md").write_text(
            "# 固定原目标双菜单回放\n\n"
            "1571–1574 全部保留，每回合 raw0、25、…、325、345，共60根。"
            "H=min(23,(350-raw)/5)。A为本回合后续原控制，B为相邻持出回合同钟控制；"
            "菜单只含动作。目标、真实前缀与接收时钟完全相同，先提交接收再给菜单。\n\n"
            "每根用原训练 MuJoCo、记录 qpos/qvel 和清零的未知 warmstart 建立同一完整起点，"
            "A/B各自实走。原前缀 raw1..root 的累计命中共享；未来命中仅来自各自物理路径。"
            "事实A必须完整、根态误差≤1e-12、最大逐步XY误差≤0.05米，且每步原成功事件一致。"
            "缺失warmstart不补拟合，不改门槛，不补根；不合格根留在总分母并排除预测比较。\n\n"
            "固定修正后权重，原 load_deployed/committed/predictions/read；full/no_prep/"
            "本笔前清旧S/仅本笔换相邻目标四臂，最终读出均用当前原目标。"
            "报告两菜单从根到H各截止CDF、真实首达、逐前缀Brier和分类NLL；"
            "实际结果不同的根比较终端选择，精确平局另列并计半。"
            "区分根前已完成与未决，按物理回合列分母；重复根不作独立样本。\n\n"
            "A属于真实导师后续反馈，只供离线核验，不能算部署可用专家。"
            "此为固定菜单的原任务反事实结果核验，不能代表自由规划或总体泛化。"
            "CPU单线程；轻量物理先行，等其他host退出后串行载入CPU模型。\n",encoding="utf-8")


def material():
    result = {}
    with h5py.File(DATA,"r") as data:
        if not data.attrs["complete"]: raise ValueError("Incomplete source")
        for e in EPISODES:
            g=data[f"episodes/{e}"]
            np.testing.assert_array_equal(g["raw_source_step_idx"][:].reshape(-1),np.arange(351))
            np.testing.assert_array_equal(g["raw_source_ep_idx"][:].reshape(-1),np.full(351,e))
            np.testing.assert_array_equal(g["raw_indices"][:],np.arange(0,351,5))
            actions=g["raw_actions"][:]
            np.testing.assert_array_equal(actions,g["actions"][:].reshape(350,8))
            xy,goal=g["raw_xy"][:],g["goal_xy"][:]
            success=g["raw_success"][:].reshape(-1)>0
            np.testing.assert_array_equal(success[1:],np.linalg.norm(xy[1:]-goal,axis=-1)<=1)
            qpos,qvel=g["qpos"][:],g["qvel"][:]
            np.testing.assert_array_equal(qpos[:,:2],xy[::5])
            if not all(np.isfinite(x).all() for x in (actions,xy,qpos,qvel,goal)):
                raise ValueError("Nonfinite source")
            if np.max(np.abs(actions))>1: raise ValueError("Controls must not be clipped")
            result[e]=dict(actions=actions,xy=xy,goal=goal,success=success,qpos=qpos,qvel=qvel,
                           source_offset=int(g.attrs["source_offset"]))
    return result


def branch_outcome(prefix_success, branch_xy, goal, raw, h):
    prior=np.flatnonzero(prefix_success[1:raw+1])+1
    future=np.flatnonzero(np.linalg.norm(branch_xy[1:]-goal,axis=-1)<=1)+raw+1
    first=int(prior[0]) if len(prior) else (int(future[0]) if len(future) else None)
    deadlines=raw+5*np.arange(h+1)
    target=np.zeros(h+1,dtype=int) if first is None else (deadlines>=first).astype(int)
    category=0 if len(prior) else ((first-raw+4)//5 if first is not None else h+1)
    return dict(first_hit_raw=first,first_future_hit_raw=int(future[0]) if len(future) else None,
                category=category,cumulative_target=target,deadlines_raw=deadlines,
                complete_window_success=bool(target[-1]),settled_at_root=bool(len(prior)))


def physics():
    sys.path.insert(0,str(ACTIVITY))
    import mujoco
    from replay_candidate import make_physics, integration_state, run_path
    import psutil
    records=material()
    started=time.perf_counter()
    env=make_physics()
    try:
        for e in EPISODES:
            donor=PROTOCOL["paired_donors"][str(e)]
            r=records[e]
            for j in ROOTS:
                path=OUT/f"physics_ep{e}_raw{5*j:03d}.json"
                if path.exists(): raise FileExistsError(f"Preserve existing replay: {path}")
                raw,h=5*j,min(23,70-j)
                mujoco.mj_resetData(env.model,env.data)
                env.data.time=raw*env.dt
                env.set_state(r["qpos"][j],r["qvel"][j])
                canonical=integration_state(env)
                branches={}
                for name,source in (("A",e),("B",donor)):
                    controls=records[source]["actions"][raw:raw+5*h]
                    p=run_path(env,canonical,controls)
                    if p["error"] is not None or p["completed_controls"]!=5*h:
                        raise RuntimeError(f"Physical path incomplete at {e}/{raw}/{name}: {p['error']}")
                    branches[name]=dict(action_source_episode=source,actions=controls,path=p,
                        outcome=branch_outcome(r["success"],p["xy"],r["goal"],raw,h))
                np.testing.assert_array_equal(branches["A"]["path"]["initial_integration_state"],
                                              branches["B"]["path"]["initial_integration_state"])
                a=branches["A"]["path"]
                xyerr=np.linalg.norm(a["xy"]-r["xy"][raw:raw+5*h+1],axis=-1)
                qperr=np.max(np.abs(a["qpos"][::5]-r["qpos"][j:j+h+1]),axis=-1)
                qverr=np.max(np.abs(a["qvel"][::5]-r["qvel"][j:j+h+1]),axis=-1)
                source_events=r["success"][raw+1:raw+5*h+1]
                actual_events=np.linalg.norm(a["xy"][1:]-r["goal"],axis=-1)<=1
                root_error=max(float(qperr[0]),float(qverr[0]),float(xyerr[0]))
                passed=bool(root_error<=1e-12 and xyerr.max()<=.05 and np.array_equal(source_events,actual_events))
                value=dict(episode=e,donor_episode=donor,raw=raw,horizon=h,goal_xy=r["goal"],
                    source_root_row=r["source_offset"]+raw,canonical_integration_state=canonical,
                    unavailable_source_warmstart=True,branches=branches,
                    reproduction=dict(passed=passed,root_max_abs=root_error,max_dense_xy_l2=float(xyerr.max()),
                        all_post_control_original_success_events_equal=bool(np.array_equal(source_events,actual_events)),
                        mismatching_success_raw=(np.flatnonzero(source_events!=actual_events)+raw+1),
                        dense_xy_l2_errors=xyerr,native_qpos_max_abs_errors=qperr,native_qvel_max_abs_errors=qverr),
                    torch_imported="torch" in sys.modules,rendering=False)
                write(path,value)
                print(json.dumps(dict(episode=e,raw=raw,passed=passed,xy=float(xyerr.max()),
                    A=branches['A']['outcome']['first_hit_raw'],B=branches['B']['outcome']['first_hit_raw'])),flush=True)
    finally:
        env.close()
        write(OUT/"physics_resources.json",dict(seconds=time.perf_counter()-started,
            process_memory=psutil.Process().memory_info()._asdict(),torch_imported="torch" in sys.modules,
            model_loaded=False,rendering=False))


def model():
    output=OUT/"predictions.jsonl"
    if output.exists(): raise FileExistsError("Preserve fixed predictions")
    sys.path.insert(0,str(ACTIVITY))
    import psutil
    import torch
    from torch.nn.attention import SDPBackend,sdpa_kernel
    import learn_first_arrival as source
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if tuple(source.ROOTS)!=ROOTS: raise ValueError("Deployment roots changed")
    started=time.perf_counter()
    pilot=source.load_deployed("cpu")
    if any(p.device.type!="cpu" or p.requires_grad for p in pilot.parameters()):
        raise ValueError("Require the frozen CPU deployment")
    if not source.OUT.samefile(ACTIVITY/PROTOCOL["checkpoint"].rsplit("/",1)[0]):
        raise ValueError("Deployment checkpoint directory changed")
    old_versions={k:v._version for k,v in pilot.state_dict(keep_vars=True).items()}
    with h5py.File(DATA,"r") as data,torch.no_grad(),sdpa_kernel(SDPBackend.MATH):
        for e in EPISODES:
            donor=PROTOCOL["paired_donors"][str(e)]
            ep=source.public_episode(pilot.host,data[f"episodes/{e}"])
            # The donor supplies only a reset public goal for the specified deletion,
            # and an action menu. No donor frame/proprio is encoded.
            other=pilot.host.encode_visual_goal(data[f"episodes/{donor}/goal_rgb"][:][None])
            roots,deleted,swapped,_,gains=source.committed(pilot,ep,controls=True,other_goal=other)
            arms=dict(full=roots,no_prep={j:ep["src"][j].base for j in ROOTS},
                      clear_old_state=deleted,swapped_goal=swapped)
            donor_packed=pilot.host.pack_actions(data[f"episodes/{donor}/raw_actions"][:][None])
            predictions={}
            for candidate,packed in (("A",ep["packed"]),("B",donor_packed)):
                candidate_ep=dict(ep,packed=packed)
                for arm,start in arms.items():
                    paths=source.predictions(pilot,candidate_ep,start)
                    for j,(trajectory,_) in paths.items():
                        d=source.read(pilot.first_arrival_head,trajectory,ep,j)
                        if j==0 and not bool((d.cdf[...,0]==0).all()):
                            raise AssertionError("Reset cumulative event must be exactly empty")
                        predictions[candidate,arm,j]=dict(cdf=d.cdf.flatten().tolist(),
                            logits=d.logits.flatten().tolist(),
                            terminal_survival=d.terminal_survival.item())
            for j in ROOTS:
                with output.open("a",encoding="utf-8") as stream:
                    print(json.dumps(dict(episode=e,raw=5*j,horizon=source.horizon(j),
                        reception_committed_before_menu=True,goal_readout_episode=e,
                        gain_norm=gains[j].norm().item() if j else 0,
                        candidates={c:{a:predictions[c,a,j] for a in ARMS} for c in ("A","B")}),allow_nan=False),file=stream)
            print(f"CPU prediction complete episode {e}",flush=True)
    changed=[k for k,v in pilot.state_dict(keep_vars=True).items() if v._version!=old_versions[k]]
    if changed or any(p.grad is not None for p in pilot.parameters()):
        raise AssertionError("Evaluation modified deployed model")
    write(OUT/"model_resources.json",dict(seconds=time.perf_counter()-started,
        process_memory=psutil.Process().memory_info()._asdict(),device="cpu",threads=1,
        changed_parameter_or_buffer_versions=changed,all_gradients_none=True,
        source_module=str(Path(source.__file__).resolve()),checkpoint=str(source.OUT/"trained.pt"),
        raw0_cdf_exact_zero_verified=True))


def matched_model():
    """Compare the trained programs and delete only the current early-reception edge."""
    output = OUT / "matched_predictions.jsonl"
    if output.exists():
        raise FileExistsError(output)
    for episode in EPISODES:
        for root in ROOTS:
            if not (OUT / f"physics_ep{episode}_raw{5*root:03d}.json").is_file():
                raise FileNotFoundError("Complete the fixed physics panel before model scoring")
    matched_protocol = dict(
        fit_episodes=list(range(1559, 1571)),
        checkpoints="original_goal_data/matched_reception_learning",
        roots_raw=PROTOCOL["roots_raw"],
        episodes=list(EPISODES),
        arms=list(MATCHED_ARMS),
        same_weight_removal="At each nonreset root, keep the entire early prefix and mask only old S in current gain.",
        late_query="Both trained programs and the deletion read the just-committed state before each candidate.",
        zero_write="Objective embedding on the same adapted predictor and fixed task head.",
        head="Original first-arrival distribution at every available candidate deadline.",
        device="cpu",
    )
    path = OUT / "matched_protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != matched_protocol:
            raise ValueError("The matched replay protocol changed")
    else:
        write(path, matched_protocol)
    sys.path.insert(0, str(ACTIVITY))
    import gc
    import psutil
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from learn_first_arrival import predictions, public_episode, read
    from learn_matched_reception import load_matched

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    forecast_rows = {
        (e, 5 * j): dict(episode=e, raw=5 * j, horizon=min(23, 70 - j),
                         candidates={key: {} for key in ("A", "B")})
        for e in EPISODES for j in ROOTS
    }
    checkpoints = ACTIVITY / matched_protocol["checkpoints"]
    with h5py.File(DATA, "r") as data, torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        for arm in MATCHED_ARMS[:2]:
            pilot = load_matched("cpu", arm, output_dir=checkpoints)
            if (pilot.matched_query_state != "committed"
                    or any(parameter.requires_grad for parameter in pilot.parameters())):
                raise ValueError("Expected a frozen fitted model with committed readout")
            versions = {key: tensor._version for key, tensor in pilot.state_dict(keep_vars=True).items()}
            for e in EPISODES:
                ep = public_episode(pilot.host, data[f"episodes/{e}"])
                ordinary = {j: ep["src"][j].base for j in ROOTS}
                committed_roots = {0: ordinary[0]}
                masked_roots = {0: ordinary[0]}
                state = pilot.receiver.initial(1, pilot.host.device)
                for j in range(1, ROOTS[-1] + 1):
                    previous = state
                    state, received, _ = pilot.commit(previous, ep, j, ep["goal"], arm=arm)
                    if j not in ordinary:
                        continue
                    committed_roots[j] = pilot.matched_query_root(received, previous, state)
                    if arm == "matched_early":
                        masked, ordinary_receive, _ = pilot.commit(previous, ep, j, ep["goal"], arm="matched_late")
                        masked_roots[j] = pilot.matched_query_root(ordinary_receive, previous, masked)
                programs = {arm: committed_roots}
                if arm == "matched_early":
                    programs.update(early_mask_current_gain=masked_roots, zero_write=ordinary)
                donor = PROTOCOL["paired_donors"][str(e)]
                donor_actions = data[f"episodes/{donor}/raw_actions"][:][None]
                candidates = {"A": ep["packed"], "B": pilot.host.pack_actions(donor_actions)}
                for candidate, actions in candidates.items():
                    for program, roots in programs.items():
                        for j, (path, _) in predictions(pilot, dict(ep, packed=actions), roots).items():
                            result = read(pilot.first_arrival_head, path, ep, j)
                            if j == 0 and not torch.all(result.cdf[..., 0] == 0):
                                raise ValueError("Reset must assert no preexisting success")
                            forecast_rows[e, 5 * j]["candidates"][candidate][program] = dict(
                                cdf=result.cdf.flatten().tolist(), log_probs=serial(result.log_probs.flatten().tolist()))
                print(f"Matched frozen prediction complete: {arm}, episode {e}", flush=True)
            if (any(tensor._version != versions[key] for key, tensor in pilot.state_dict(keep_vars=True).items())
                    or any(parameter.grad is not None for parameter in pilot.parameters())):
                raise ValueError("The model changed during frozen scoring")
            del pilot
            gc.collect()
    for row in forecast_rows.values():
        for entries in row["candidates"].values():
            if set(entries) != set(MATCHED_ARMS):
                raise ValueError("Incomplete candidate forecasts")
            if row["raw"] == 0 and any(entries[arm]["cdf"] != entries[MATCHED_ARMS[0]]["cdf"] for arm in MATCHED_ARMS):
                raise ValueError("Same reset token and head must yield the same forecasts")
    with output.open("x", encoding="utf-8") as stream:
        for row in forecast_rows.values():
            print(json.dumps(row, allow_nan=False), file=stream)
    write(OUT / "matched_model_resources.json", dict(
        seconds=time.perf_counter()-started, process_memory=psutil.Process().memory_info()._asdict(),
        device="cpu", threads=1, model_state_unchanged=True))


def first_arrival_probabilities(cdf):
    c=np.asarray(cdf,dtype=np.float64)
    return np.concatenate((c[:1],np.diff(c),1-c[-1:]))


def aggregate(rows, arms=ARMS):
    result=dict(roots=len(rows),physical_episodes=len({r["episode"] for r in rows}),arms={})
    for arm in arms:
        informative=[r for r in rows if r["terminal_outcomes_differ"]]
        prefix=[x for r in rows for x in r["arms"][arm]["prefix_choices"] if x["outcomes_differ"]]
        result["arms"][arm]=dict(
            mean_root_candidate_prefix_brier=float(np.mean([r["arms"][arm]["brier"] for r in rows])) if rows else None,
            mean_root_candidate_nll=float(np.mean([r["arms"][arm]["nll"] for r in rows])) if rows else None,
            terminal_informative_roots=len(informative),
            terminal_correct=sum(r["arms"][arm]["correct"]==1 for r in informative),
            terminal_wrong=sum(r["arms"][arm]["correct"]==0 for r in informative),
            terminal_ties=sum(r["arms"][arm]["correct"]==.5 for r in informative),
            terminal_accuracy_half_ties=float(np.mean([r["arms"][arm]["correct"] for r in informative])) if informative else None,
            informative_prefix_deadlines=len(prefix),
            prefix_accuracy_half_ties=float(np.mean([x["correct"] for x in prefix])) if prefix else None,
            mean_terminal_probability_difference_B_minus_A=float(np.mean([r["arms"][arm]["terminal_B_minus_A"] for r in rows])) if rows else None)
    return result


def report(*, matched=False):
    arms = MATCHED_ARMS if matched else ARMS
    predictions_path = OUT/("matched_predictions.jsonl" if matched else "predictions.jsonl")
    if matched and not predictions_path.exists():
        raise FileNotFoundError(predictions_path)
    predictions={(r["episode"],r["raw"]):r for r in map(json.loads,predictions_path.read_text().splitlines())} if predictions_path.exists() else {}
    all_roots=[]
    for e in EPISODES:
        for j in ROOTS:
            p=json.loads((OUT/f"physics_ep{e}_raw{5*j:03d}.json").read_text())
            r=dict(episode=e,raw=5*j,horizon=p["horizon"],reproduction=p["reproduction"],
                settled_at_root=p["branches"]["A"]["outcome"]["settled_at_root"],
                outcomes={c:p["branches"][c]["outcome"] for c in ("A","B")},arms={})
            r["terminal_outcomes_differ"]=r["outcomes"]["A"]["complete_window_success"]!=r["outcomes"]["B"]["complete_window_success"]
            if p["reproduction"]["passed"] and (e,5*j) in predictions:
                pred=predictions[e,5*j]
                for arm in arms:
                    ca=np.asarray(pred["candidates"]["A"][arm]["cdf"])
                    cb=np.asarray(pred["candidates"]["B"][arm]["cdf"])
                    ya=np.asarray(r["outcomes"]["A"]["cumulative_target"])
                    yb=np.asarray(r["outcomes"]["B"]["cumulative_target"])
                    prefix=[]
                    for k,(pa,pb,a,b) in enumerate(zip(ca,cb,ya,yb)):
                        correct=.5 if pa==pb else float((pb>pa)==(b>a))
                        prefix.append(dict(raw=5*(j+k),outcomes_differ=bool(a!=b),
                            chosen="tie" if pa==pb else ("B" if pb>pa else "A"),
                            correct=correct if a!=b else None))
                    probs=[first_arrival_probabilities(c) for c in (ca,cb)]
                    if matched:
                        log_event = [pred["candidates"][c][arm]["log_probs"][r["outcomes"][c]["category"]]
                                     for c in ("A", "B")]
                        nll = [-value if value is not None else math.inf for value in log_event]
                    else:
                        eventp = [float(v[r["outcomes"][c]["category"]]) for v,c in zip(probs,("A","B"))]
                        nll = [-math.log(v) if v>0 else math.inf for v in eventp]
                    r["arms"][arm]=dict(brier=float(((ca-ya)**2+(cb-yb)**2).mean()/2),
                        nll=float(np.mean(nll)),category_probabilities=dict(A=probs[0],B=probs[1]),
                        terminal_B_minus_A=float(cb[-1]-ca[-1]),correct=prefix[-1]["correct"],prefix_choices=prefix)
            all_roots.append(r)
    qualified=[r for r in all_roots if r["reproduction"]["passed"]]
    scored=[r for r in qualified if r["arms"]]
    if matched and len(scored) != len(qualified):
        raise ValueError("Some physics-qualified roots have no forecasts")
    def summarize(values):
        return aggregate(values, arms)

    result=dict(protocol=PROTOCOL,roots_total=60,physics_roots=len(all_roots),
        qualified_roots=len(qualified),failed_roots=60-len(qualified),scored_roots=len(scored),
        failed_root_keys=[[r["episode"],r["raw"]] for r in all_roots if not r["reproduction"]["passed"]],
        denominator_by_episode={str(e):dict(total=15,qualified=sum(r["episode"]==e for r in qualified),
            scored=sum(r["episode"]==e for r in scored)) for e in EPISODES},
        all=summarize(scored),unsettled=summarize([r for r in scored if not r["settled_at_root"]]),
        settled=summarize([r for r in scored if r["settled_at_root"]]),
        by_episode={str(e):summarize([r for r in scored if r["episode"]==e]) for e in EPISODES},roots=all_roots)
    if matched:
        result["matched_protocol"] = json.loads((OUT / "matched_protocol.json").read_text(encoding="utf-8"))
        after_feedback = [r for r in scored if r["raw"] > 0 and not r["settled_at_root"]]
        result["unsettled_after_feedback"] = summarize(after_feedback)
        contrasts = [r for r in after_feedback if r["terminal_outcomes_differ"]]
        results = [(r["arms"]["matched_early"], r["arms"]["early_mask_current_gain"]) for r in contrasts]
        result["current_gain_deletion"] = dict(
            informative_roots=len(contrasts),
            terminal_choices_changed=sum(a["prefix_choices"][-1]["chosen"] != b["prefix_choices"][-1]["chosen"] for a,b in results),
            chosen_correct_delta=sum(a["correct"]-b["correct"] for a,b in results),
            mean_abs_terminal_contrast_change=float(np.mean(
                [abs(a["terminal_B_minus_A"]-b["terminal_B_minus_A"]) for a,b in results])) if results else None)
        write(OUT / "matched_results.json", result)
        print(json.dumps(serial({k: result[k] for k in (
            "qualified_roots", "scored_roots", "unsettled_after_feedback", "current_gain_deletion")})), flush=True)
        return
    write(OUT/"results.json",result)
    lines=["# 原目标固定双菜单回放结果","",f"固定60根 / 4个物理回合；事实重现合格 {len(qualified)}/60，已读出 {len(scored)}/60。",
        "A为本回合记录的导师后续反馈，只用于离线核验；B为相邻回合同钟原控制。两个菜单均从同一完整物理起点实走，使用本回合原目标。",
        "源solver warmstart缺失；仅合格事实重现根进入比较。未换根、扩样、训练或调参。","",
        "|集合|根数|独立回合|终端有辨识力根|full正确/错/平|no_prep正确/错/平|","|---|---:|---:|---:|---|---|"]
    for name,s in [("全部",result["all"]),("根前未决",result["unsettled"]),("根前已完成",result["settled"])]+[(f"ep{e}",s) for e,s in result["by_episode"].items()]:
        a,b=s["arms"]["full"],s["arms"]["no_prep"]
        fmt=lambda x:f"{x['terminal_correct']}/{x['terminal_wrong']}/{x['terminal_ties']}"
        lines.append(f"|{name}|{s['roots']}|{s['physical_episodes']}|{a['terminal_informative_roots']}|{fmt(a)}|{fmt(b)}|")
    lines += ["","|臂|每根等权、两菜单各截止Brier|首达分类NLL|有辨识力截止点数|截止选择准确率（平局半分）|","|---|---:|---:|---:|---:|"]
    for arm,s in result["all"]["arms"].items():
        lines.append(f"|{arm}|{s['mean_root_candidate_prefix_brier']}|{s['mean_root_candidate_nll']}|{s['informative_prefix_deadlines']}|{s['prefix_accuracy_half_ties']}|")
    lines += ["","逐根结果、失败根、分母与全部截止真值见 results.json；未经筛选的四臂两菜单CDF见 predictions.jsonl；完整实际状态、控制与逐步误差见 physics_ep*_raw*.json。",
        "重复根、截止点和两菜单不是独立物理回合。结果只核验固定菜单的候选后果与读出；A不能算部署可用专家，也不等于自由规划闭环。"]
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(json.dumps(serial({k:result[k] for k in ("roots_total","qualified_roots","failed_roots","scored_roots","all","unsettled","settled")})),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("lock","physics","model","report","matched_model","matched_report"))
    args=parser.parse_args()
    lock()
    if args.stage=="physics": physics()
    elif args.stage=="model": model()
    elif args.stage=="report": report()
    elif args.stage=="matched_model": matched_model()
    elif args.stage=="matched_report": report(matched=True)
