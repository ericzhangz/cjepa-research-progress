"""Full-public factual caches for the frozen native-response pilot cohorts.

These are ordinary actual observations and packed executed controls. All stored
facts use the independent zero-write encoder. A cache retains only a shared
vision reference and that image's frozen pre-final-block tokens; it is not a
learned state. No receiver or conditional-predictor computation happens here.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


@dataclass(frozen=True)
class DeviceCase:
    episode: int
    role: str
    facts: torch.Tensor
    commands: torch.Tensor
    visual_caches: tuple
    global_rows: tuple

    def case_to(self, device):
        """Copy one case's tensors, keeping the existing shared vision object."""
        caches = tuple(dict(vision=cache["vision"], tokens=cache["tokens"].to(device),
                            patch_start=cache["patch_start"]) for cache in self.visual_caches)
        return DeviceCase(self.episode, self.role, self.facts.to(device),
                          self.commands.to(device), caches, self.global_rows)

    def public_labels(self, indices):
        """Read actual labels in the host's visual / patch-0 proprio convention."""
        facts = self.facts[:, indices]
        if facts.ndim != 4:
            raise ValueError("Use a slice or a list of time indices to retain the time axis")
        return dict(visual=facts[..., :384], proprio=facts[:, :, 0, 384:])


def _path(value):
    value = Path(value)
    return value if value.is_absolute() else ROOT / value


def _cpu_cache(prepared, vision):
    if (set(prepared) != {"vision", "tokens", "patch_start"}
            or prepared["vision"] is not vision
            or prepared["tokens"].shape != (1, 197, 384)
            or prepared["patch_start"] != 1):
        raise ValueError("Require the original full-view DINO pre-final-block visual cache")
    return dict(vision=vision, tokens=prepared["tokens"].detach().cpu(), patch_start=1)


def _encode_frame(model, op, observation):
    """One actual image, zero native write, all actual proprio features."""
    vision = model.encoder.base_model
    device = vision.blocks[-1].attn.qkv.weight.device
    observation = {name: value.to(device) for name, value in observation.items()}
    if (observation["visual"].shape[:2] != (1, 1)
            or observation["proprio"].shape != (1, 1, 4)):
        raise ValueError("Encode one actual complete RGB/proprio observation at a time")
    pixels = model.encoder_transform(observation["visual"][:, 0].contiguous()).contiguous()
    prepared = op.prepare_visual(vision, pixels)
    zero = prepared["tokens"].new_zeros(1, 6, 1, 64)
    visual, _ = op.read_visual(prepared, zero)
    proprio = model.encode_proprio(observation["proprio"])[:, 0]
    if visual.shape != (1, 196, 384) or proprio.shape != (1, 74):
        raise ValueError("Zero-write factual encoding changed the original public geometry")
    fact = torch.cat((visual, proprio[:, None].expand(-1, 196, -1)), -1)
    if not torch.isfinite(fact).all():
        raise FloatingPointError("Nonfinite actual zero-write public observation")
    return fact.detach().cpu(), _cpu_cache(prepared, vision)


def _load_split(model, op, bound, specification, role, *, check_anchor):
    import public_visual_gain_learning as data

    panel = _path(specification["panel"])
    indices = specification["indices"]
    expected_ids = specification["episode_ids"]
    if indices != list(range(8)) or len(expected_ids) != 8:
        raise ValueError("The frozen pilot uses exactly the eight original ordered cases per split")
    binding = json.loads(panel.with_suffix(".json").read_text(encoding="utf8"))
    saved_panel = data.PANEL
    try:
        data.PANEL = panel
        inputs, commands, ids, rows = data.read_split(indices, binding, bound)
    finally:
        data.PANEL = saved_panel
    if ids != expected_ids or len(set(ids)) != 8:
        raise ValueError(("Frozen episode membership/order changed", role, ids, expected_ids))
    if len(inputs) != 8 or commands.shape != (8, 11, 10):
        raise ValueError("Require eight complete 12-frame / 11-action-block ordinary tracks")
    # The existing reader returns CUDA tensors. Release those full RGB panels
    # before encoding and keep only one actual frame on the host device below.
    inputs = [{name: value.detach().cpu() for name, value in row.items()} for row in inputs]
    commands = commands.detach().cpu()
    cases, parity = [], None
    with torch.no_grad():
        for index, row in enumerate(inputs):
            if (row["visual"].shape[:2] != (1, 12)
                    or row["proprio"].shape != (1, 12, 4)
                    or len(rows[index]) != 12
                    or any(b - a != 5 for a, b in zip(rows[index], rows[index][1:]))):
                raise ValueError("Require unchanged full raw0:5:55 frame/action alignment")
            facts, caches = [], []
            for time_index in range(12):
                observation = {name: value[:, time_index:time_index + 1] for name, value in row.items()}
                fact, cache = _encode_frame(model, op, observation)
                facts.append(fact)
                caches.append(cache)
                if check_anchor and parity is None:
                    device = model.encoder.base_model.blocks[-1].attn.qkv.weight.device
                    native = model.encode_obs({name: value.to(device) for name, value in observation.items()})
                    visual_error = float((fact[..., :384] - native["visual"][:, 0].cpu()).abs().max())
                    proprio_error = float((fact[:, 0, 384:] - native["proprio"][:, 0].cpu()).abs().max())
                    if max(visual_error, proprio_error) > 3e-5:
                        raise ArithmeticError(("Zero-write vs original encode_obs parity failed",
                                               visual_error, proprio_error))
                    parity = dict(episode=ids[index], sampled_index=time_index,
                                  global_row=rows[index][time_index],
                                  visual_max_abs=visual_error, proprio_max_abs=proprio_error,
                                  absolute_tolerance=3e-5)
            facts = torch.stack(facts, 1)
            if facts.shape != (1, 12, 196, 458) or len(caches) != 12:
                raise ValueError("Each complete factual case must retain all twelve full public frames")
            cases.append(DeviceCase(int(ids[index]), role, facts, commands[index:index + 1],
                                    tuple(caches), tuple(int(value) for value in rows[index])))
            print("encoded full zero-write case", role, ids[index], flush=True)
    return cases, parity


def _load_goals(model, op, bound, protocol, recipient_ids):
    import public_pusht_host as public

    specification = protocol["goals"]
    source = _path(specification["source"])
    observation, _, metadata = public.real_public_inputs(bound, history=source,
                                                         binding=source.with_suffix(".json"))
    episode = metadata["source_episode"]
    if (episode != specification["source_episode_id_in_shard"] or episode != 7
            or episode in recipient_ids or specification["saved_clip_indices"] != [0, 35]):
        raise ValueError("Goals must be the two fixed independent observations from excluded episode 7")
    if (observation["visual"].shape[:2] != (1, 8)
            or observation["proprio"].shape != (1, 8, 4)):
        raise ValueError("The public goal source must retain its original eight sampled observations")
    selected = [0, 7]  # real_public_inputs samples saved clip frames 0,5,...,35.
    global_rows = [metadata["rgb_global_rows"][index] for index in selected]
    if global_rows != specification["corresponding_global_rows"]:
        raise ValueError("The frozen independent goal rows changed")
    goals = []
    with torch.no_grad():
        for index in selected:
            goal, _ = _encode_frame(model, op, {name: value[:, index:index + 1]
                                               for name, value in observation.items()})
            goals.append(goal)
    return tuple(goals), dict(source=str(source), episode=episode,
                              saved_clip_indices=specification["saved_clip_indices"],
                              episode_raw_frames=specification["corresponding_episode_raw_frames"],
                              global_rows=global_rows, definition=specification["definition"],
                              boundary=specification["boundary"],
                              shape_per_goal=[1, 196, 458], encoding="independent frozen zero native write")


def load_cases(model, op, bound, protocol):
    """Return (fit, evaluation, two CPU goals, metadata); do not train or score.

    Must be called inside public.offline_author_imports after the real host is
    loaded. The caller moves one DeviceCase and the chosen goal to the host
    device for a replay. CPU cases remain fixed independent factual labels.
    """
    if (model.encoder.emb_dim, model.proprio_dim, model.action_dim, model.num_hist,
            op.patches) != (384, 74, 10, 3, 196):
        raise ValueError("Data helper is bound to the original full-public DINO PushT host")
    vision = model.encoder.base_model
    if (any(module.training for module in vision.modules())
            or any(parameter.requires_grad for parameter in vision.parameters())
            or any(parameter.requires_grad for parameter in model.proprio_encoder.parameters())):
        raise ValueError("Zero-write facts require the frozen eval encoder and frozen factual proprio encoder")
    data = protocol["data"]
    if data["sampled_episode_raw_frames"] != list(range(0, 56, 5)):
        raise ValueError("Do not alter the original complete track sampling")
    fit, parity = _load_split(model, op, bound,
                              dict(panel=data["fit_panel"], indices=data["fit_panel_indices"],
                                   episode_ids=data["fit_episode_ids_in_shard"]), "fit", check_anchor=True)
    evaluation, _ = _load_split(model, op, bound,
                                dict(panel=data["evaluation_panel"], indices=data["evaluation_panel_indices"],
                                     episode_ids=data["evaluation_episode_ids_in_shard"]),
                                "evaluation", check_anchor=False)
    fit_ids, evaluation_ids = [case.episode for case in fit], [case.episode for case in evaluation]
    if set(fit_ids) & set(evaluation_ids):
        raise ValueError("Fit and evaluation recipient episodes must remain disjoint")
    goals, goal_metadata = _load_goals(model, op, bound, protocol, set(fit_ids + evaluation_ids))
    metadata = dict(fit_episode_ids=fit_ids, evaluation_episode_ids=evaluation_ids,
                    facts_shape_per_case=[1, 12, 196, 458], commands_shape_per_case=[1, 11, 10],
                    visual_cache_shape_per_frame=[1, 197, 384], sampled_episode_raw_frames=list(range(0, 56, 5)),
                    zero_write_native_parity=parity, goals=goal_metadata,
                    storage="CPU facts, actual controls and frozen first-11-block tokens; shared vision reference only",
                    evaluation_status=data["evaluation_status"])
    return fit, evaluation, goals, metadata
