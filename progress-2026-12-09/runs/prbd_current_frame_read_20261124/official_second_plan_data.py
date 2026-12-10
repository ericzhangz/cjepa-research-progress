"""Published PushT targets and paired second-plan simulator measurements.

The model-facing objects contain RGB/proprio and normalized executed controls
only. CoG, raw poses and simulator internals remain evaluation metadata. Every
candidate starts by rebuilding the official simulator and replaying the same
executed prefix; resetting to a copied terminal pose is deliberately unsupported.
"""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ASSETS = HERE / "public_assets"
AUTHOR = ASSETS / "physical-world-release"
DEFAULT_MANIFEST = ASSETS / "pusht_manifest.json"
PUBLISHED_TARGETS = AUTHOR / "reproduce/pusht/targets.json"
ENV_SOURCE = ASSETS / "official_environment/env/pusht.py"
DATA_URL = ("https://huggingface.co/datasets/physical-world/"
            "physical-world-dataset-release/resolve/main/tar/pusht/rollouts")
CEM_SETTINGS = dict(horizon=5, action_dim=10, num_samples=300, topk=30,
                    var_scale=1.0, opt_steps=30)
FROZEN_TARGET_INDICES = tuple(range(8))


def materialize_official_environment():
    """Copy the published simulator from Git's object store, without checkout edits."""
    source = subprocess.run(
        ["git", "-C", str(AUTHOR), "show", "HEAD:env/pusht.py"],
        check=True, capture_output=True,
    ).stdout
    ENV_SOURCE.parent.mkdir(parents=True, exist_ok=True)
    if ENV_SOURCE.exists() and ENV_SOURCE.read_bytes() != source:
        raise RuntimeError("Existing official simulator asset differs from the author source")
    if not ENV_SOURCE.exists():
        ENV_SOURCE.write_bytes(source)
    return ENV_SOURCE


def official_env_factory():
    """Import the unmodified official asset; pygame uses offscreen Surfaces."""
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    if not ENV_SOURCE.exists():
        raise FileNotFoundError("Call materialize_official_environment before using the simulator")
    name = "prbd_official_pusht_environment"
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, ENV_SOURCE)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return module.PushTEnv(render_size=224)


class _TarArrays:
    """Read actual Zarr members from a complete tar or an explicit member cache.

    A missing cached member raises FileNotFoundError. Zarr fill values are never
    used to stand in for numerical data that have not been downloaded.
    """

    def __init__(self, path, shard_name):
        self.path = Path(path)
        self.archive = None if self.path.is_dir() else tarfile.open(path, "r:")
        self.members = (None if self.archive is None else
                        {member.name: member for member in self.archive.getmembers()})
        self.prefix = shard_name + ".zarr/"
        self.metadata = {}
        self.chunks = {}

    def _read_member(self, name):
        if self.archive is None:
            return (self.path / name).read_bytes()
        return self.archive.extractfile(self.members[name]).read()

    def rows(self, field, rows):
        from numcodecs import get_codec
        rows = np.asarray(rows, dtype=np.int64)
        prefix = self.prefix + field + "/"
        if field not in self.metadata:
            self.metadata[field] = json.loads(self._read_member(prefix + ".zarray"))
        metadata = self.metadata[field]
        if metadata.get("filters") or metadata.get("order", "C") != "C":
            raise ValueError("Unsupported released Zarr filters/order")
        if rows.ndim != 1 or np.any(rows < 0) or np.any(rows >= metadata["shape"][0]):
            raise IndexError("Requested rows exceed the released array")
        if metadata["chunks"][1:] != metadata["shape"][1:]:
            raise ValueError("Expected complete feature dimensions in each released chunk")
        output = np.empty((len(rows), *metadata["shape"][1:]), dtype=metadata["dtype"])
        chunk_rows = metadata["chunks"][0]
        for chunk_id in np.unique(rows // chunk_rows):
            key = (field, int(chunk_id))
            if key not in self.chunks:
                suffix = ".".join([str(int(chunk_id)), *("0" for _ in metadata["chunks"][1:])])
                payload = self._read_member(prefix + suffix)
                if metadata["compressor"]:
                    payload = get_codec(metadata["compressor"]).decode(payload)
                self.chunks[key] = np.frombuffer(payload, dtype=metadata["dtype"]).reshape(metadata["chunks"])
            take = rows // chunk_rows == chunk_id
            output[take] = self.chunks[key][rows[take] % chunk_rows]
        return output

    def all_rows(self, field):
        prefix = self.prefix + field + "/"
        if field not in self.metadata:
            self.metadata[field] = json.loads(self._read_member(prefix + ".zarray"))
        return self.rows(field, np.arange(self.metadata[field]["shape"][0]))

    def close(self):
        if self.archive is not None:
            self.archive.close()


def _fingerprint(env):
    """Double-precision body/space state, in addition to full reset/replay checks.

    Hidden collision caches are recreated by the identical reset-and-replay,
    rather than claimed to be captured by a seven-coordinate pose observation.
    """
    values = [env.sim_hz, env.control_hz, env.k_p, env.k_v,
              *env.space.gravity, env.space.damping, env.space.iterations,
              env.space.collision_slop, env.space.collision_bias,
              env.space.collision_persistence, env.space.current_time_step]
    for body in env.space.bodies:
        values.extend([body.body_type, *body.position, body.angle, *body.velocity,
                       body.angular_velocity, *body.force, body.torque,
                       *body.center_of_gravity, body.mass, body.moment])
    return np.asarray(values, dtype=np.float64)


@dataclass
class OfficialTarget:
    index: int
    identity: dict
    episode_id: int
    initial: np.ndarray
    simulator_parameters: dict
    goal_rgb: np.ndarray
    goal_state: np.ndarray
    goal: dict[str, torch.Tensor]
    replay_absolute_actions: np.ndarray
    initial_rgb: np.ndarray
    initial_state: np.ndarray
    initial_observation: dict[str, torch.Tensor]


@dataclass
class ExecutedPrefix:
    target: OfficialTarget
    execution: torch.Tensor
    absolute_actions: np.ndarray
    rgb: np.ndarray
    states: np.ndarray
    observation: dict[str, torch.Tensor]
    simulator_fingerprint: np.ndarray
    first_outcome: dict

    @property
    def needs_second_plan(self):
        return not self.first_outcome["final"]["joint_success"]


@dataclass
class CandidateBank:
    """The last official population followed by its official elite-mean choice."""
    execution: torch.Tensor
    final_population_cost: torch.Tensor
    official_mean_index: int
    trace: list[dict]


@dataclass
class CandidateTruth:
    endpoint_observation: dict[str, torch.Tensor]
    endpoint_rgb: np.ndarray
    endpoint_states: np.ndarray
    metrics: dict[str, np.ndarray]
    ever_joint_success: np.ndarray
    replay_verified: np.ndarray
    seconds: float


def collect_cem_bank(score_execution, converter, anchor, generator, device, active=True):
    """Run the author's exact CEM update; expose candidates only after commit.

    score_execution accepts normalized (N,5,10) controls and returns the original
    official final-frame latent objective. It must close over a frozen model
    state; this function neither updates a model nor changes the objective.
    """
    return collect_cem_banks([score_execution], converter, [anchor], generator,
                             device, active=[active])[0]


@torch.inference_mode()
def collect_cem_banks(scores_execution, converter, anchors, generator, device,
                      *, active=None, progress=None):
    """Canonical iteration-major/target-major draws, including inactive slots."""
    from planning.cem import cem_target_iterations
    if len(scores_execution) != len(anchors) or not scores_execution:
        raise ValueError("Provide one anchor for each nonempty target score list")
    active = [True] * len(anchors) if active is None else list(active)
    if len(active) != len(anchors):
        raise ValueError("Active-target flags must match the target slots")
    scores = [lambda proposals, score=score, anchor=anchor:
              score(converter.proposal_to_execution(proposals, anchor))
              for score, anchor in zip(scores_execution, anchors)]
    traces = [[] for _ in anchors]
    for updates in cem_target_iterations(scores, **CEM_SETTINGS, device=device,
                                          generator=generator, active=active):
        for trace, update, is_active in zip(traces, updates, active):
            trace.append(dict(iteration=update["iteration"],
                              minimum_cost=None if not is_active else float(update["costs"].min()),
                              mean_std=float(update["next_std"].mean())))
        if progress is not None:
            progress(updates[0]["iteration"], CEM_SETTINGS["opt_steps"])
    banks = []
    for update, anchor, trace, is_active in zip(updates, anchors, traces, active):
        if not is_active:
            banks.append(None)
            continue
        proposals = torch.cat((update["proposals"], update["next_mean"][None]), dim=0)
        execution = converter.proposal_to_execution(proposals, anchor).detach().cpu()
        if execution.shape != (301, 5, 10) or not torch.isfinite(execution).all():
            raise ArithmeticError("Invalid final official CEM candidate bank")
        banks.append(CandidateBank(execution, update["costs"].detach().cpu(), 300, trace))
    return banks


class OfficialSecondPlanData:
    """Select fixed published targets, collect actual receipts and fork by replay."""

    def __init__(self, data_root, *, data_manifest=DEFAULT_MANIFEST,
                 targets=PUBLISHED_TARGETS, env_factory=official_env_factory):
        from datasets.pusht import PushTManifest, pusht_normalization
        from planning.actions import PushTActionConverter, pusht_proposal_statistics
        self.data_root = Path(data_root)
        self.manifest = PushTManifest(data_manifest)
        self.targets_path = Path(targets)
        self.targets = json.loads(self.targets_path.read_text(encoding="utf-8"))
        protocol = self.targets.get("protocol", self.targets)
        if len(self.targets["targets"]) != 75 or (protocol["frameskip"], protocol["goal_H"]) != (5, 3):
            raise ValueError("Require the published 75-task PushT manifest with the bound goal geometry")
        self.normalization = pusht_normalization(self.manifest)
        relative_mean, relative_std = pusht_proposal_statistics(self.manifest, 100.0)
        self.converter = PushTActionConverter(5, 100.0, relative_mean, relative_std,
                                             self.normalization["action_mean"],
                                             self.normalization["action_std"])
        self.env_factory = env_factory
        self._arrays = {}

    def _location(self, index):
        if not 0 <= index < 75:
            raise IndexError("Published target index must be in [0,75)")
        identity = self.targets["targets"][index]
        validation = self.manifest.split_episode_ids()["validation"]
        episode_id = validation[identity["source_episode"]]
        path, local_id = self.manifest.locate(episode_id)
        return identity, episode_id, path.stem, local_id

    def required_archives(self, indices=FROZEN_TARGET_INDICES):
        return sorted({self._location(index)[2] + ".tar" for index in indices})

    def download_required_numerics(self, indices=FROZEN_TARGET_INDICES):
        """Extract exact numerical members using verified sparse tar windows.

        Window bounds locate actual tar headers, never inferred chunk offsets.
        Only actual matching headers and their complete payloads are retained.
        The original first-eight task selection and array metadata stay fixed.
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import requests

        fields = ("meta/episode_ends", "data/state", "data/action",
                  "data/cog_seed", "data/cog_local_normed")
        self.data_root.mkdir(parents=True, exist_ok=True)
        ranges_root = self.data_root / "numeric_tar_ranges"
        ranges_root.mkdir(exist_ok=True)
        progress_path = self.data_root / "numeric_download_progress.json"
        totals, requests_to_make, spans = {}, [], {}
        window_size = 65536

        def exact_range(name, start, stop, total=None):
            origin = DATA_URL + "/" + name + ".tar"
            cache = ranges_root / name / f"{start}_{stop}.bin"
            receipt = cache.with_suffix(".json")
            if cache.is_file() and receipt.is_file():
                record = json.loads(receipt.read_text())
                data = cache.read_bytes()
                if (record["source"], record["start"], record["stop"]) != (origin, start, stop):
                    raise RuntimeError("Cached range receipt disagrees with its requested source")
                if len(data) != stop - start or (total is not None and record["total"] != total):
                    raise RuntimeError("Cached range byte count disagrees with its receipt")
                return data, record["total"]
            partial = self.data_root / (name + ".tar.part")
            if total is not None and partial.is_file() and partial.stat().st_size >= stop:
                with partial.open("rb") as stream:
                    stream.seek(start)
                    return stream.read(stop - start), total
            for attempt in range(3):
                try:
                    response = requests.get(origin, headers={"Range": f"bytes={start}-{stop - 1}"},
                                            timeout=(20, 30))
                    break
                except (requests.ConnectionError, requests.Timeout):
                    if attempt == 2:
                        raise
            with response:
                response.raise_for_status()
                match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                     response.headers.get("Content-Range", ""))
                if response.status_code != 206 or match is None:
                    raise RuntimeError("Sparse numeric request did not return a bounded tar range")
                actual_start, last, actual_total = map(int, match.groups())
                if (actual_start, last + 1) != (start, stop) or (total is not None and total != actual_total):
                    raise RuntimeError("Sparse numeric request returned another source range/length")
                data = response.content
                if len(data) != stop - start:
                    raise EOFError("Incomplete sparse numerical tar range")
            cache.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache.with_suffix(".part")
            temporary.write_bytes(data)
            temporary.replace(cache)
            receipt.write_text(json.dumps(dict(source=origin, start=start, stop=stop,
                                               total=actual_total), indent=2) + "\n")
            return data, actual_total

        names = [Path(name).stem for name in self.required_archives(indices)]
        for name in names:
            _, total = exact_range(name, 0, 1024)
            totals[name] = total
            # Public numerical groups precede RGB and occupy the archive tail.
            # These are search bounds only: every retained member needs a real header.
            tail_start = ((total - 6 * 1024 * 1024) // window_size) * window_size
            spans[name] = [(0, 3 * 1024 * 1024), (tail_start, total)]
            for first, stop in spans[name]:
                requests_to_make.extend((name, start, min(start + window_size, stop))
                                        for start in range(first, stop, window_size))
        completed, windows, started = 0, {}, time.monotonic()

        def report(status):
            record = dict(status=status, completed_windows=completed,
                          requested_windows=len(requests_to_make), archive_bytes=totals,
                          updated_unix=time.time(), elapsed_seconds=time.monotonic() - started)
            progress_path.write_text(json.dumps(record, indent=2) + "\n")
            print(json.dumps(record), flush=True)

        def fetch(job):
            name, first, stop = job
            return job, exact_range(name, first, stop, totals[name])[0]

        report("fetching_numeric_windows")
        try:
            with ThreadPoolExecutor(max_workers=24) as executor:
                futures = [executor.submit(fetch, job) for job in requests_to_make]
                for future in as_completed(futures):
                    job, data = future.result()
                    windows[job] = data
                    completed += 1
                    if completed % 12 == 0 or completed == len(requests_to_make):
                        report("fetching_numeric_windows")
        except Exception:
            report("failed")
            raise

        for name in names:
            destination = self.data_root / (name + ".numeric")
            members = {}
            prefixes = tuple(name + ".zarr/" + field + "/" for field in fields)
            for first, stop in spans[name]:
                data = b"".join(windows[(name, start, min(start + window_size, stop))]
                                for start in range(first, stop, window_size))
                for relative in range(0, len(data) - 511, 512):
                    header = data[relative:relative + 512]
                    if header[257:262] != b"ustar":
                        continue
                    member = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
                    if not member.isfile() or not member.name.startswith(prefixes):
                        continue
                    suffix = member.name.rsplit("/", 1)[-1]
                    if suffix != ".zarray" and not re.fullmatch(r"\d+(?:\.\d+)*", suffix):
                        continue
                    payload_start = relative + 512
                    payload_stop = payload_start + member.size
                    if payload_stop > len(data):
                        payload, _ = exact_range(name, first + payload_start,
                                                 first + payload_stop, totals[name])
                    else:
                        payload = data[payload_start:payload_stop]
                    path = destination / member.name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(payload)
                    members[member.name] = dict(source=DATA_URL + "/" + name + ".tar",
                                                tar_header_byte=first + relative,
                                                payload_byte=first + payload_start,
                                                payload_bytes=member.size,
                                                search_window=[first, stop])
            metadata = {}
            for field in fields:
                metadata[field] = json.loads((destination / (name + ".zarr") / field / ".zarray").read_bytes())
            (destination / "numeric_members.json").write_text(
                json.dumps(dict(source=DATA_URL + "/" + name + ".tar", archive_bytes=totals[name],
                                fields=metadata, members=members), indent=2) + "\n")
        report("extracted_numeric_members")
        return [self.data_root / (name + ".numeric") for name in names]

    def _shard(self, name):
        if name not in self._arrays:
            path = self.data_root / (name + ".tar")
            if not path.is_file():
                path = self.data_root / (name + ".numeric")
            if not path.exists():
                raise FileNotFoundError(f"Missing numerical members for {name}; call download_required_numerics explicitly")
            self._arrays[name] = _TarArrays(path, name)
        return self._arrays[name]

    def _observe(self, rgb, states):
        from datasets.pusht import pusht_observation
        observed, _ = pusht_observation(rgb, torch.from_numpy(states[:, :5]).float(),
                                        224, self.normalization)
        return observed

    def target(self, index):
        """Official start and goal: reset recorded pose, replay offset..offset+15."""
        identity, episode_id, name, local_id = self._location(index)
        shard = self._shard(name)
        ends = shard.all_rows("meta/episode_ends")
        begin = 0 if local_id == 0 else int(ends[local_id - 1])
        end = int(ends[local_id])
        start = begin + int(identity["offset"])
        if start < begin or start + 15 >= end:
            raise IndexError("Published start/goal exceeds its recorded episode")
        initial = np.concatenate((shard.rows("data/state", [start])[0], np.zeros(2, dtype=np.float32)))
        if initial.shape != (7,):
            raise ValueError("Expected the released five-coordinate recorded state")
        seed = int(shard.rows("data/cog_seed", [start])[0])
        if seed != identity["cog_seed"]:
            raise ValueError("Published task disagrees with recorded CoG seed")
        physical = dict(cog_seed=seed, cog_local_normed=shard.rows("data/cog_local_normed", [start])[0])
        actions = shard.rows("data/action", np.arange(start, start + 15)).astype(np.float32)
        env = self.env_factory()
        rgb, states = env.rollout(initial, actions, **physical)
        goal = self._observe(rgb[-1:], states[-1:])
        initial_rgb, initial_state = env.reset(initial, **physical)
        return OfficialTarget(index, dict(identity), episode_id, initial, physical,
                              rgb[-1], states[-1], goal, actions, initial_rgb,
                              initial_state, self._observe(initial_rgb[None], initial_state[None]))

    def execute_first(self, target, execution):
        """Execute exactly five blocks of five raw controls, retaining raw0..25."""
        from planning.metrics import pusht_budget_results
        execution = torch.as_tensor(execution).detach().cpu()
        if execution.shape == (5, 10):
            execution = execution[None]
        if execution.shape != (1, 5, 10) or not torch.isfinite(execution).all():
            raise ValueError("First official plan must have shape (1,5,10)")
        absolute = self.converter.execution_to_absolute(execution)[0].numpy()
        env = self.env_factory()
        rgb, states = env.rollout(target.initial, absolute, **target.simulator_parameters)
        outcome = pusht_budget_results(states, target.goal_state, budgets=(0, 25))
        if len(states) != 26:
            raise ArithmeticError("First official round did not execute exactly 25 controls")
        return ExecutedPrefix(target, execution, absolute, rgb, states,
                              self._observe(rgb, states), _fingerprint(env), outcome)

    def candidate_truth(self, prefix, execution, *, progress=None):
        """Measure one sealed common bank at the identical complete replay state.

        No candidate endpoint is exposed to a model until every model's current
        state has already been committed by the caller. This routine is an
        offline measurement, not training evidence from ordinary single paths.
        """
        from planning.metrics import pusht_state_metrics
        execution = torch.as_tensor(execution).detach().cpu()
        if (execution.ndim != 3 or execution.shape[0] < 1 or execution.shape[1:] != (5, 10)
                or not torch.isfinite(execution).all()):
            raise ValueError("Candidate bank must contain finite (N,5,10) normalized actions")
        if not prefix.needs_second_plan:
            raise ValueError("Official MPC stops completed targets before a second planning round")
        absolute = self.converter.execution_to_absolute(execution).numpy()
        endpoint_rgb, endpoint_states, ever, verified = [], [], [], []
        started = time.monotonic()
        env = self.env_factory()
        for index, actions in enumerate(absolute):
            rgb, states = env.rollout(prefix.target.initial, prefix.absolute_actions,
                                      **prefix.target.simulator_parameters)
            np.testing.assert_array_equal(states, prefix.states,
                                          err_msg="Candidate prefix differs from the common executed history")
            np.testing.assert_array_equal(rgb, prefix.rgb,
                                          err_msg="Candidate prefix RGB differs from the common executed history")
            np.testing.assert_array_equal(_fingerprint(env), prefix.simulator_fingerprint,
                                          err_msg="Candidate did not reach the identical internal body/space state")
            verified.append(True)
            candidate_states = [states[-1]]
            for action in actions:
                image, state = env.step(action)
                candidate_states.append(state)
            endpoint_rgb.append(image)
            endpoint_states.append(state)
            candidate_metrics = pusht_state_metrics(prefix.target.goal_state, np.stack(candidate_states))
            ever.append(bool(candidate_metrics["joint_success"].any()))
            if progress is not None:
                progress(index + 1, len(absolute), time.monotonic() - started)
        endpoint_rgb, endpoint_states = np.stack(endpoint_rgb), np.stack(endpoint_states)
        return CandidateTruth(self._observe(endpoint_rgb, endpoint_states), endpoint_rgb,
                              endpoint_states, pusht_state_metrics(prefix.target.goal_state, endpoint_states),
                              np.asarray(ever), np.asarray(verified), time.monotonic() - started)

    def close(self):
        for arrays in self._arrays.values():
            arrays.close()
