"""Refresh the Stage 3 table from completed, atomically written episode records."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean


PANEL = {"pusht": (32, (5, 15, 25)), "fourroom": (50, (10,))}
ARMS = ("native_terminal", "euclidean_path", "euclidean_path_warm", "memoryless_field",
        "full_tension_armA", "full_tension_armB", "shuffled_context_armA", "shuffled_context_armB")
HEADING = "## Stage 3 闭环数据"


def mean_present(values):
    values = [value for value in values if value is not None]
    return mean(values) if values else None


def read_suite(base, task, *, local=False):
    directory = base / "fourroom_local_smoke" if local else base / task / "closed_loop"
    n_expected, hs = (4, (10,)) if local else PANEL[task]
    expected_arms = [arm for arm in ARMS if task == "pusht" or arm != "euclidean_path_warm"]
    grouped = defaultdict(list)
    for record in (directory / "cases").glob("*.json"):
        row = json.loads(record.read_text(encoding="utf-8"))
        grouped[row["h"], row["arm"]].append(row)
    report = []
    for h in hs:
        for arm in expected_arms:
            rows = grouped[h, arm]
            if not rows:
                continue
            if len({r["episode"] for r in rows}) != len(rows) or len(rows) > n_expected:
                raise ValueError("Duplicate or out-of-scope Stage 3 records")
            plans = [p for row in rows for p in row["plans"]]
            receipts = [p for row in rows for p in row["receipts"]]
            n = len(rows)
            report.append(dict(
                h=h, arm=arm, n=n, n_expected=n_expected, first=sum(row["first_hit"] for row in rows),
                final=sum(row["final_success"] for row in rows),
                never_hit=sum(row["never_hit"] for row in rows),
                hit_final_out=sum(row["hit_final_out"] for row in rows),
                mean_dwell_given_hit=mean_present(row["dwell_ratio_after_first"] for row in rows),
                mean_basis_rank=mean_present(t["basis_rank"] for t in receipts),
                mean_offset_rms=mean_present(t["offset_rms"] for t in plans),
                mean_innovation_rms=mean_present(t["innovation_rms"] for t in receipts),
            ))
    target = n_expected * len(expected_arms) * len(hs)
    completed = sum(row["n"] for row in report)
    summary = directory / "SUMMARY.json"
    comparisons = (json.loads(summary.read_text(encoding="utf-8"))["paired_closed_loop_comparisons"]
                   if summary.exists() else [])
    suite = dict(task=task, completed=completed, expected=target, complete=completed == target,
                 summary=report, paired_summary_available=summary.is_file(),
                 paired_closed_loop_comparisons=comparisons)
    pause_path = base / "FOURROOM_PAUSE.json"
    if task == "fourroom" and not local and pause_path.is_file():
        note = json.loads(pause_path.read_text(encoding="utf-8-sig"))
        if (note.get("status") == "paused_after_record"
                and note.get("completed") == completed and completed < target):
            suite["pause"] = note
    return suite


def render(rows, *, local=False):
    heading = "## 实测进度" if local else HEADING
    lines = [heading, "", "进度按已写入的完整回合统计。部分行只给出当前完成数。", ""]
    for item in rows:
        name = "PushT" if item["task"] == "pusht" else "FourRoomDistractors"
        lines += [f"### {name} · {item['completed']}/{item['expected']} 臂×回合", ""]
        if item.get("pause"):
            lines += ["全量评估已在完整回合边界暂停。", ""]
        if not item["summary"]:
            lines += ["等待首条完整回合记录。", ""]
            continue
        lines += ["| h | 对照臂 | 完成 | 首达 | 末态 | 首达后驻留 | A 类失败 | B 类失败 | 秩 | 偏移 RMS | 事实创新 RMS |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in item["summary"]:
            n = row["n"]
            final = n == row["n_expected"]
            first_stat, final_stat, never_stat, left_stat = (
                f"{row[k] / n:.1%} ({row[k]}/{n})" if final else f"{row[k]}/{n}"
                for k in ("first", "final", "never_hit", "hit_final_out")
            )
            dwell = row["mean_dwell_given_hit"]
            dwell_stat = "—" if dwell is None else f"{dwell:.1%}"
            metrics = ["—" if row[k] is None else f"{row[k]:.5f}"
                       for k in ("mean_basis_rank", "mean_offset_rms", "mean_innovation_rms")]
            lines.append(f"| {row['h']} | {row['arm']} | {n}/{row['n_expected']} | {first_stat} | {final_stat} | "
                         f"{dwell_stat} | {never_stat} | {left_stat} | "
                         f"{' | '.join(metrics)} |")
        relative_dir = "." if local else f"{item['task']}/closed_loop"
        links = f"[逐回合记录]({relative_dir}/cases)"
        if item["paired_summary_available"]:
            links += f" · [配对动作与代价统计]({relative_dir}/SUMMARY.json)"
        lines += ["", links, ""]
    lines += ["配对统计记录同回合完整与置零、错配控制的首次动作分歧、执行动作 RMS 差"
              "及共同重规划时点的标准化预测代价差。不同臂从各自实际经历出发，"
              "该闭环差异同时反映当步评分和既往行动的影响。逐回合记录另保存相同事实窗、"
              "相同选中动作下的工作态替换代价差。"]
    return "\n".join(lines) + "\n"


def refresh(base):
    rows = [read_suite(base, task) for task in PANEL]
    results = dict(stage3_complete=all(item["complete"] for item in rows), tasks=rows)
    report_path = base / "REPORT.md"
    template = report_path.read_text(encoding="utf-8").split(HEADING, 1)[0]
    main_text = template + render(rows)
    files = []
    mini_report = base / "fourroom_local_smoke" / "REPORT.md"
    if mini_report.is_file():
        local = read_suite(base, "fourroom", local=True)
        results["fourroom_local_smoke"] = local
        local_prefix = mini_report.read_text(encoding="utf-8").split("## 实测进度", 1)[0]
        files.append((mini_report, local_prefix + render([local], local=True)))
        main_text += (f"\nFourRoom 本地小测已完成 {local['completed']}/{local['expected']} 条。"
                      " [独立小测报告](fourroom_local_smoke/REPORT.md)\n")
    files += [(base / "RESULTS.json", json.dumps(results, indent=2, allow_nan=False) + "\n"),
              (report_path, main_text)]
    for path, output in files:
        temporary = path.with_suffix(path.suffix + ".pending")
        temporary.write_text(output, encoding="utf-8")
        temporary.replace(path)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    args = parser.parse_args()
    result = refresh(args.base)
    print(json.dumps({row["task"]: [row["completed"], row["expected"]] for row in result["tasks"]}))
