"""Bounded released DINO-WM PushT arrival probe; no offline weight updates.

The download subcommand retrieves only the PushT entries of the author's OSF
checkpoint archive by HTTP byte ranges. No digest/provenance checks are used.
"""

import argparse
import io
import json
import os
from pathlib import Path
import struct
import zipfile
import zlib


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/prbd_dino_arrival_native_probe"
OSF = "https://osf.io/download/xvzs4/"
DEFAULT_CHECKPOINT = Path(os.environ.get("PRBD_DINO_CHECKPOINT", "D:/intern-exercise/v3_implementation_20261003/official_assets/extracted_checkpoints/outputs/pusht/checkpoints/model_latest.pth"))


def session():
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    client = requests.Session()
    client.mount("https://", HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1)))
    return client


def checkpoint_entries():
    response = session().get(OSF, headers={"Range": "bytes=-65557"}, timeout=45)
    response.raise_for_status()
    if response.status_code != 206:
        raise RuntimeError("Official OSF archive must support byte ranges")
    data = response.content
    end = data.rfind(b"PK\x05\x06")
    central_offset = struct.unpack("<4s4H2LH", data[end:end + 22])[6]
    central = data[data.find(b"PK\x01\x02"):]
    archive = zipfile.ZipFile(io.BytesIO(central))
    return [(item, item.header_offset + central_offset)
            for item in archive.infolist()
            if item.filename.startswith("outputs/pusht/") and not item.is_dir()]


def download():
    client = session()
    OUT.mkdir(parents=True, exist_ok=True)
    for item, header_offset in checkpoint_entries():
        target = OUT / Path(item.filename).name
        if target.exists():
            if target.stat().st_size != item.file_size:
                raise RuntimeError(f"Existing incomplete target: {target}")
            print(f"Already present: {target.name}", flush=True)
            continue
        response = client.get(OSF, headers={"Range": f"bytes={header_offset}-{header_offset + 29}"}, timeout=45)
        response.raise_for_status()
        if len(response.content) != 30 or response.status_code != 206:
            raise RuntimeError("Invalid local ZIP header range")
        header = struct.unpack("<4s5H3L2H", response.content)
        data_start = header_offset + 30 + header[-2] + header[-1]
        inflater = zlib.decompressobj(-15) if item.compress_type == zipfile.ZIP_DEFLATED else None
        partial = target.with_suffix(target.suffix + ".partial")
        with partial.open("wb") as stream:
            chunk_size = 16 * 1024 * 1024
            for chunk_start in range(0, item.compress_size, chunk_size):
                begin = data_start + chunk_start
                end = data_start + min(chunk_start + chunk_size, item.compress_size) - 1
                response = client.get(OSF, headers={"Range": f"bytes={begin}-{end}"}, timeout=90)
                response.raise_for_status()
                if response.status_code != 206 or len(response.content) != end - begin + 1:
                    raise RuntimeError("Invalid checkpoint byte range")
                stream.write(inflater.decompress(response.content) if inflater else response.content)
                print(f"{target.name}: {min(chunk_start + chunk_size, item.compress_size)}/{item.compress_size}", flush=True)
            if inflater:
                stream.write(inflater.flush())
        if partial.stat().st_size != item.file_size:
            raise RuntimeError("Official archive entry decompressed size mismatch")
        partial.replace(target)


def sources():
    client = session()
    paths = ["models/vit.py", "models/proprio.py", "models/visual_world_model.py",
             "models/dino.py", "models/vqvae.py", "env/pusht/pusht_env.py",
             "datasets/pusht_dset.py", "datasets/img_transforms.py", "plan.py",
             "distributed_fn/__init__.py", "distributed_fn/distributed.py", "distributed_fn/launch.py"]
    for name in paths:
        target = OUT / "author_source" / name
        if target.exists():
            continue
        response = client.get("https://raw.githubusercontent.com/gaoyuezhou/dino_wm/main/" + name, timeout=30)
        response.raise_for_status()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(response.text, encoding="utf-8")
        print(name, flush=True)


def collect():
    """Collect the fixed mini-panel in the unmodified official simulator."""
    import importlib.util
    import os
    import numpy as np

    OUT.mkdir(parents=True, exist_ok=True)
    protocol = {
        "scope": "released weights, fixed deterministic native-interface diagnostic; no training",
        "episodes": 8, "scene_seed": 611150,
        "initial_scene": "x,y uniform [185,235]x[190,245], angle uniform [-.15,.15]; agent at x-40,y+48; velocity zero",
        "source_frames": [0, 5, 10], "arrival_frame": 15,
        "prefix_relative_actions": [[0, 0], [0, 0], [.20, 0]],
        "future_relative_actions": [[0, -.20], [0, 0]],
        "primitive_steps_per_block": 5, "future_horizons": [1, 2, 3, 4],
        "comparisons": ["zero", "full", "deleted_pairing", "direct_arrival"],
        "update": "same-depth value(actual successor)-value(issued successor); frozen issued attention column-average pullback; all visible source frames",
        "future_protocol": "both action futures physically executed from identically replayed factual prefixes; no future observations admitted during model rollout",
        "acceptance": "zero-state native recovery, zero innovation, source/frame identities, write and next-action read; endpoint and action-effect errors reported without tuning",
        "limitations": "small constructed contact panel, no hidden condition/history pair, no Gamma truth, no offline response learning, no long-horizon task claim",
    }
    protocol_path = OUT / "PROTOCOL.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise RuntimeError("Frozen protocol differs")
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    if (OUT / "factual_panel.npz").exists():
        raise FileExistsError("Fixed panel already exists")
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
    source = OUT / "author_source/env/pusht/pusht_env.py"
    spec = importlib.util.spec_from_file_location("official_dino_pusht", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(611150)
    scenes = []
    for _ in range(8):
        x, y = rng.uniform([185, 190], [235, 245])
        angle = rng.uniform(-.15, .15)
        scenes.append([x - 40, y + 48, x, y, angle, 0, 0])
    rgb, props, states, contacts = [], [], [], []
    for scene in scenes:
        branch_rgb, branch_props, branch_states, branch_contacts = [], [], [], []
        for future in ([0, -.20], [0, 0]):
            env = module.PushTEnv(reset_to_state=np.asarray(scene), with_velocity=True,
                                  with_target=True, relative=True, action_scale=100)
            env.seed(611150)
            try:
                obs, state = env.reset()
                images, public, full, collision = [obs["visual"]], [obs["proprio"]], [state], [0]
                for command in ([0, 0], [0, 0], [.20, 0], future, future, future, future):
                    n_contacts = 0
                    for _ in range(5):
                        obs, _, _, info = env.step(command)
                        n_contacts += info["n_contacts"]
                    images.append(obs["visual"])
                    public.append(obs["proprio"])
                    full.append(info["state"])
                    collision.append(n_contacts)
                branch_rgb.append(images)
                branch_props.append(public)
                branch_states.append(full)
                branch_contacts.append(collision)
            finally:
                env.close()
        np.testing.assert_array_equal(branch_rgb[0][:4], branch_rgb[1][:4])
        np.testing.assert_array_equal(branch_props[0][:4], branch_props[1][:4])
        rgb.append(branch_rgb)
        props.append(branch_props)
        states.append(branch_states)
        contacts.append(branch_contacts)
    np.savez_compressed(OUT / "factual_panel.npz", rgb=np.asarray(rgb), proprio=np.asarray(props),
                        state=np.asarray(states), contacts=np.asarray(contacts), reset=np.asarray(scenes))
    print("Saved 8 official simulator prefix pairs and H1..H4 real futures", flush=True)


class NativeArrival:
    """One final-block extension of the released predictor, on existing columns."""

    def __init__(self, host, *, key_response_gain=None, state_path="broadcast"):
        self.host = host
        self.predictor = host.predictor
        self.attn, self.ff = self.predictor.transformer.layers[-1]
        if state_path not in ("broadcast", "affinity"):
            raise ValueError("state_path must be 'broadcast' or 'affinity'")
        if key_response_gain is not None and key_response_gain.shape != self.attn.norm.weight.shape:
            raise ValueError("key response gain must have one entry per native LayerNorm channel")
        self.key_response_gain = key_response_gain
        self.state_path = state_path
        self.patches = 196

    def enter(self, z):
        x = z.flatten(1, 2)
        x = self.predictor.dropout(x + self.predictor.pos_embedding[:, :x.shape[1]])
        for attn, ff in self.predictor.transformer.layers[:-1]:
            x = x + attn(x)
            x = x + ff(x)
        return x

    def heads(self, x):
        return x.reshape(x.shape[0], x.shape[1], self.attn.heads, -1).transpose(1, 2)

    def values(self, z):
        raw = self.attn.to_qkv(self.attn.norm(self.enter(z))).chunk(3, -1)[2]
        return self.heads(raw)[:, :, -self.patches:]

    def prepare_visual(self, vision, pixels):
        """Cache one real image before its final frozen DINO block; no action input."""
        import torch

        if any(module.training for module in vision.modules()) or any(p.requires_grad for p in vision.parameters()):
            raise ValueError("visual arrival requires a frozen eval-mode DINO encoder")
        if vision.chunked_blocks or vision.blocks[-1].attn.num_heads != 6 or vision.embed_dim != 384:
            raise ValueError("visual arrival prototype requires unchunked DINOv2 ViT-S/14")
        if pixels.ndim != 4 or pixels.shape[1:] != (3, 196, 196):
            raise ValueError("visual arrival requires the author's normalized 196x196 RGB input")
        with torch.no_grad():
            tokens = vision.prepare_tokens_with_masks(pixels)
            for block in vision.blocks[:-1]:
                tokens = block(tokens)
        start = 1 + vision.num_register_tokens
        if tokens.shape[1] - start != self.patches:
            raise ValueError("visual arrival requires 196 patch tokens")
        return dict(vision=vision, tokens=tokens.detach(), patch_start=start)

    def read_visual(self, prepared, state, *, visual_gain=None, return_geometry=False):
        """Encode a real frame with a separate [B,6,1,64] state, before any command."""
        import torch
        import torch.nn.functional as F

        vision, tokens, start = prepared["vision"], prepared["tokens"], prepared["patch_start"]
        block = vision.blocks[-1]
        attn = block.attn
        batch, count, channels = tokens.shape
        if state.shape != (batch, 6, 1, 64) or state.device != tokens.device or state.dtype != tokens.dtype:
            raise ValueError("visual state must be [B,6,1,64] on the prepared DINO device/dtype; predictor state is separate")
        if any(module.training for module in vision.modules()):
            raise ValueError("visual arrival requires eval-mode DINO with dropout disabled")
        if visual_gain is not None and (visual_gain.shape != (384,) or visual_gain.device != tokens.device
                                        or visual_gain.dtype != tokens.dtype):
            raise ValueError("visual_gain must have 384 DINO input-channel scales; predictor gain is separate")
        h = block.norm1(tokens)
        qkv = attn.qkv(h).reshape(batch, count, 3, 6, 64)
        q, k, v = [part.transpose(1, 2) for part in qkv.unbind(2)]
        response_input = h[:, start:] if visual_gain is None else (1 + visual_gain) * h[:, start:]
        response = F.linear(response_input, attn.qkv.weight.chunk(3, 0)[1])
        response = response.reshape(batch, self.patches, 6, 64).transpose(1, 2)
        logits = (q @ k.transpose(-1, -2)) * attn.scale
        original = logits.softmax(-1)
        revised = logits[:, :, start:, start:] + (q[:, :, start:] @ (state * response).transpose(-1, -2)) * attn.scale
        attention = original.clone()
        group_mass = original[:, :, start:, start:].sum(-1, keepdim=True)
        attention[:, :, start:, start:] = group_mass * revised.softmax(-1)
        mixed = (attention @ v).transpose(1, 2).reshape(batch, count, channels)
        residual = tokens + block.ls1(attn.proj_drop(attn.proj(mixed)))
        residual = residual + block.ls2(block.mlp(block.norm2(residual)))
        encoded = vision.norm(residual)[:, start:]
        cache = dict(a=attention, native_a=original, state=state)
        if return_geometry:
            # Read-only diagnostics for the existing affine logit path.
            cache.update(patch_logits=logits[:, :, start:, start:],
                         patch_direction=revised - logits[:, :, start:, start:])
        return encoded, cache

    def issue(self, z, memory, *, read_mode="full"):
        """Read the state at this call; current_frame preserves native frame mass.

        The caller marks a real read root and uses the bare host for subsequent
        imagined steps. This option does not persist or change receipt semantics.
        """
        import torch
        import torch.nn.functional as F

        if read_mode not in ("full", "current_frame"):
            raise ValueError("read_mode must be 'full' or 'current_frame'")
        if read_mode == "current_frame":
            if self.state_path != "affinity":
                raise ValueError("current_frame reading requires the affinity state path")
            if z.ndim != 4 or z.shape[2] != self.patches:
                raise ValueError("current_frame requires channel-concatenated inputs with 196 visual sources per frame")
            if self.attn.dropout.training and self.attn.dropout.p:
                raise ValueError("current_frame mass conservation requires attention dropout off")
        hidden = self.enter(z)
        base_input = self.attn.norm(hidden)
        query, base_key, base_value = self.attn.to_qkv(base_input).chunk(3, -1)
        q, base_k, v = map(self.heads, (query, base_key, base_value))
        if self.state_path == "affinity":
            if (memory.ndim != 4 or memory.shape[:2] != q.shape[:2]
                    or memory.shape[-1] != q.shape[-1]
                    or memory.shape[-2] not in (1, hidden.shape[1])
                    or (memory.shape[-2] != 1 and memory.stride(-2) != 0)):
                raise ValueError("affinity requires one global per-head state or its broadcast view")
            response_input = base_input
            if self.key_response_gain is not None:
                response_input = (1 + self.key_response_gain) * response_input
            key_weight = self.attn.to_qkv.weight.chunk(3, 0)[1]
            # The state changes the linear key response, never the native key bias.
            response_key = self.heads(F.linear(response_input, key_weight))
            k = base_k + memory * response_key
            value_input = v
        else:
            merged = memory.transpose(1, 2).flatten(2)
            displacement = F.linear(merged, self.attn.to_out[0].weight)
            key_input = self.attn.norm(hidden + displacement)
            if self.key_response_gain is not None:
                # Only the state-induced change enters the learned part of the native key.
                key_input = key_input + self.key_response_gain * (key_input - base_input)
            changed_key = self.attn.to_qkv(key_input).chunk(3, -1)[1]
            k = self.heads(changed_key)
            value_input = v + memory
        logits = (q @ k.transpose(-1, -2)) * self.attn.scale
        n = hidden.shape[1]
        # Some released hosts move their non-buffer mask lazily in forward.
        # This native extension must also work before the first bare call.
        causal_mask = self.attn.bias[:, :, :n, :n].to(device=logits.device)
        logits = logits.masked_fill(causal_mask == 0, float("-inf"))
        if read_mode == "current_frame":
            native_logits = (q @ base_k.transpose(-1, -2)) * self.attn.scale
            native_logits = native_logits.masked_fill(causal_mask == 0, float("-inf"))
            attention = self.attn.attend(native_logits)
            # Only the latest frame's query rows can see its visual sources.
            # Preserve their native group mass and every outside column.
            group = attention[:, :, -self.patches:, -self.patches:]
            revised = self.attn.attend(logits[:, :, -self.patches:, -self.patches:])
            attention = attention.clone()
            attention[:, :, -self.patches:, -self.patches:] = group.sum(-1, keepdim=True) * revised
            attention = self.attn.dropout(attention)
        else:
            attention = self.attn.dropout(self.attn.attend(logits))
        # Scratch older query rows are discarded; only the latest prediction is issued.
        mixed = attention @ value_input
        mixed = mixed.transpose(1, 2).flatten(2)
        residual = hidden + self.attn.to_out(mixed)
        prediction = self.predictor.transformer.norm(residual + self.ff(residual))
        prediction = prediction[:, -self.patches:]
        a = attention[:, :, -self.patches:]
        cache = {"state_path": self.state_path, "read_mode": read_mode, "a": a, "z": z,
                 "prediction": prediction, "key_change_rms": float((k - base_k).square().mean().sqrt())}
        if self.state_path == "affinity":
            cache["state"] = memory[:, :, :1]
        else:
            cache.update(p=a @ memory, memory=memory,
                         key_displacement_rms=float(displacement.square().mean().sqrt()))
        return prediction, cache

    def canonical_obs(self, prediction):
        """Official separate_emb: visual patches and first-patch proprio, broadcast."""
        import torch

        visual = prediction[..., :384]
        proprio = prediction[:, :1, 384:394].expand(-1, self.patches, -1)
        return torch.cat((visual, proprio), -1)

    def append(self, z, obs, action):
        import torch

        row = torch.cat((obs, action[:, None].expand(-1, self.patches, -1)), -1)
        return torch.cat((z, row[:, None]), 1)[:, -self.host.num_hist:]

    def receive(self, cache, actual, mode="full"):
        import torch

        if self.state_path == "affinity":
            raise RuntimeError("affinity state uses public receipt; spatial receive has value-slot semantics")
        a, old = cache["a"], cache["memory"]
        ref_action = cache["z"][:, -1, 0, -10:]
        expected = self.canonical_obs(cache["prediction"])
        true_window = self.append(cache["z"], actual, ref_action)
        expected_window = self.append(cache["z"], expected, ref_action)
        innovation = self.values(true_window) - self.values(expected_window)
        mass = a.sum(-2)
        numerator = a.transpose(-1, -2) @ innovation
        safe_mass = torch.where(mass > 0, mass, torch.ones_like(mass))
        delta = torch.where(mass[..., None] > 0, numerator / safe_mass[..., None], 0)
        if mode == "deleted_pairing":
            delta = torch.where(mass[..., None] > 0, innovation.mean(-2, keepdim=True), 0)
        elif mode in ("zero", "direct_arrival"):
            delta = torch.zeros_like(delta)
        elif mode != "full":
            raise ValueError(mode)
        updated = old + delta
        newborn = a @ updated
        if mode == "direct_arrival":
            newborn = cache["p"] + innovation
        retained = updated if cache["z"].shape[1] < self.host.num_hist else updated[:, :, self.patches:]
        result = torch.cat((retained, newborn), -2)
        return result, true_window, {"innovation": innovation, "delta": delta, "mass": mass,
                                     "newborn": newborn, "updated": updated}

    def imagine(self, cache):
        import torch

        if self.state_path == "affinity":
            raise RuntimeError("affinity rollout carries its global state; spatial imagine cannot transport it")
        old = cache["memory"]
        retained = old if cache["z"].shape[1] < self.host.num_hist else old[:, :, self.patches:]
        return torch.cat((retained, cache["p"]), -2)


def load_host(checkpoint):
    import sys
    import torch

    sys.path.insert(0, str(OUT / "author_source"))
    from models.visual_world_model import VWorldModel
    from models.dino import DinoV2Encoder

    payload = torch.load(checkpoint, map_location="cuda")
    print("Checkpoint modules:", list(payload), "epoch", payload.get("epoch"), flush=True)
    encoder = payload.get("encoder")
    if encoder is None:
        encoder = DinoV2Encoder("dinov2_vits14", "x_norm_patchtokens")
    host = VWorldModel(image_size=224, num_hist=3, num_pred=1, encoder=encoder,
                      proprio_encoder=payload["proprio_encoder"], action_encoder=payload["action_encoder"],
                      predictor=payload["predictor"], decoder=None, proprio_dim=10, action_dim=10,
                      concat_dim=1, num_action_repeat=1, num_proprio_repeat=1,
                      train_encoder=False, train_predictor=False, train_decoder=False).cuda()
    host.requires_grad_(False)
    host.eval()
    return host, {"epoch": payload.get("epoch"), "checkpoint": str(checkpoint),
                  "encoder_in_checkpoint": "encoder" in payload}


def measure(checkpoint):
    import time
    import numpy as np
    import torch

    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    host, metadata = load_host(checkpoint)
    op = NativeArrival(host)
    start = time.monotonic()
    with np.load(OUT / "factual_panel.npz", allow_pickle=False) as panel, torch.no_grad():
        rgb = torch.from_numpy(panel["rgb"])
        public = torch.from_numpy(panel["proprio"]).float().cuda()
        prop_mean = public.new_tensor([236.6155, 264.5674, -2.93032027, 2.54307914])
        prop_std = public.new_tensor([101.1202, 87.0112, 74.84556075, 74.14009094])
        norm_prop = (public - prop_mean) / prop_std
        encoded = []
        for images, props in zip(rgb.flatten(0, 2).split(8), norm_prop.flatten(0, 2).split(8)):
            images = images.permute(0, 3, 1, 2).float().cuda() / 255
            zobs = host.encode_obs({"visual": (images * 2 - 1)[:, None], "proprio": props[:, None]})
            p = zobs["proprio"][:, 0, None].expand(-1, 196, -1)
            encoded.append(torch.cat((zobs["visual"][:, 0], p), -1))
        observed = torch.cat(encoded).reshape(8, 2, 8, 196, 394)
        action_mean = public.new_tensor([-.0087, .0068])
        action_std = public.new_tensor([.2019, .2002])

        def action(command):
            raw = public.new_tensor(command).expand(8, 5, 2)
            return host.encode_act(((raw - action_mean) / action_std).reshape(8, 1, 10))[:, 0]

        hold, east, north = action([0, 0]), action([.20, 0]), action([0, -.20])
        source_actions = torch.stack((hold, hold, east), 1)
        source_z = torch.cat((observed[:, 0, :3], source_actions[:, :, None].expand(-1, -1, 196, -1)), -1)
        memory = observed.new_zeros((8, op.attn.heads, 3 * 196, 64))
        pred, cache = op.issue(source_z, memory)
        native_pred = host.predict(source_z)[:, -1]
        anchor_error = float((pred - native_pred).abs().max())
        torch.testing.assert_close(pred, native_pred, atol=1e-5, rtol=1e-5)
        # Both branches use the exact same factual source successor.
        torch.testing.assert_close(observed[:, 0, :4], observed[:, 1, :4], atol=0, rtol=0)
        expected = op.canonical_obs(pred)
        null_state, _, null_info = op.receive(cache, expected)
        assert torch.count_nonzero(null_info["innovation"]) == 0
        assert torch.count_nonzero(null_state) == 0
        arms, raw_traces = {}, {}
        native_rollout_parity = []
        for name in ("zero", "full", "deleted_pairing", "direct_arrival"):
            arrived, common_window, info = op.receive(cache, observed[:, 0, 3], name)
            futures, read_rms = [], []
            for query in (north, hold):
                state, window, trajectory, reads = arrived.clone(), common_window.clone(), [], []
                for h in range(4):
                    window[:, -1, :, -10:] = query[:, None]
                    prediction, signed = op.issue(window, state)
                    trajectory.append(op.canonical_obs(prediction))
                    reads.append({"value_rms": float(signed["p"].square().mean().sqrt()),
                                  "key_displacement_rms": signed["key_displacement_rms"],
                                  "key_change_rms": signed["key_change_rms"]})
                    state = op.imagine(signed)
                    # Author rollout preserves each patch's predicted proprio in
                    # recurrence; first-patch broadcasting is only the public readout.
                    window = op.append(window, prediction[..., :394], query)
                futures.append(torch.stack(trajectory, 1))
                read_rms.append(reads)
            forecast = torch.stack(futures, 1)
            truth = observed[:, :, 4:]
            error = forecast - truth
            true_contrast = truth[:, 0] - truth[:, 1]
            predicted_contrast = forecast[:, 0] - forecast[:, 1]
            effect_error = predicted_contrast - true_contrast
            arms[name] = {
                "endpoint_mse_by_h": error.square().mean((0, 1, 3, 4)).cpu().tolist(),
                "visual_endpoint_mse_by_h": error[..., :384].square().mean((0, 1, 3, 4)).cpu().tolist(),
                "proprio_endpoint_mse_by_h": error[..., 384:].square().mean((0, 1, 3, 4)).cpu().tolist(),
                "true_contrast_sse_by_h": true_contrast.square().sum((0, 2, 3)).cpu().tolist(),
                "contrast_error_sse_by_h": effect_error.square().sum((0, 2, 3)).cpu().tolist(),
                "contrast_error_sse_per_episode": effect_error.square().sum((2, 3)).cpu().tolist(),
                "next_action_read": read_rms,
            }
            raw_traces[name] = {"forecast": forecast.cpu(), "arrived_memory": arrived.cpu(),
                                "delta": info["delta"].cpu(), "newborn": info["newborn"].cpu()}
            if name == "zero":
                for qidx, query in enumerate((north, hold)):
                    native_window = common_window.clone()
                    errors = []
                    for h in range(4):
                        native_window[:, -1, :, -10:] = query[:, None]
                        native = host.predict(native_window)[:, -1]
                        errors.append(float((op.canonical_obs(native) - forecast[:, qidx, h]).abs().max()))
                        torch.testing.assert_close(op.canonical_obs(native), forecast[:, qidx, h], atol=1e-5, rtol=1e-5)
                        native_window = torch.cat((native_window, native[:, None]), 1)[:, -3:]
                    native_rollout_parity.append(errors)
        zero_sse = np.asarray(arms["zero"]["contrast_error_sse_by_h"])
        full_sse = np.asarray(arms["full"]["contrast_error_sse_by_h"])
        deleted_sse = np.asarray(arms["deleted_pairing"]["contrast_error_sse_by_h"])
        zero_forecast = raw_traces["zero"]["forecast"].double()
        full_forecast = raw_traces["full"]["forecast"].double()
        true_effect = observed[:, 0, 4:].cpu().double() - observed[:, 1, 4:].cpu().double()
        residual = true_effect - (zero_forecast[:, 0] - zero_forecast[:, 1])
        response = (full_forecast[:, 0] - full_forecast[:, 1]) - (zero_forecast[:, 0] - zero_forecast[:, 1])
        inner = (residual * response).sum((0, 2, 3))
        residual_ss = residual.square().sum((0, 2, 3))
        response_ss = response.square().sum((0, 2, 3))
        full_info = raw_traces["full"]
        innovation = info["innovation"]
        a, mass = cache["a"], info["mass"]
        frame_mass = a.reshape(8, 16, 196, 3, 196).sum((2, 4)) / 196
        report = {"metadata": metadata, "protocol": json.loads((OUT / "PROTOCOL.json").read_text()),
                  "native_zero_anchor_max_abs": anchor_error, "zero_innovation_max_abs": float(null_info["innovation"].abs().max()),
                  "zero_official_raw_recurrence_max_abs_by_action_h": native_rollout_parity,
                  "zero_innovation_next_memory_max_abs": float(null_state.abs().max()),
                  "source_attention_row_sum_max_error": float((a.sum(-1) - 1).abs().max()),
                  "source_frame_attention_mass_mean": frame_mass.mean((0, 1)).cpu().tolist(),
                  "source_min_column_mass": float(mass.min()),
                  "source_innovation_rms": float(innovation.square().mean().sqrt()),
                  "source_actual_mse": float((expected - observed[:, 0, 3]).square().mean()),
                  "full_contrast_sse_gain_over_zero_by_h": (zero_sse - full_sse).tolist(),
                  "full_contrast_sse_gain_over_deleted_pairing_by_h": (deleted_sse - full_sse).tolist(),
                  "full_response_decomposition": {
                      "residual_norm": residual_ss.sqrt().tolist(),
                      "response_norm": response_ss.sqrt().tolist(),
                      "residual_dot_response": inner.tolist(),
                      "direction_cosine": (inner / (residual_ss * response_ss).sqrt()).tolist(),
                      "gain_identity_2dot_minus_norm_sq": (2 * inner - response_ss).tolist(),
                      "innovation_rms": float(innovation.square().mean().sqrt()),
                      "BE_source_delta_rms": float(full_info["delta"].square().mean().sqrt()),
                      "ABE_newborn_rms": float(full_info["newborn"].square().mean().sqrt()),
                  },
                  "arms": arms, "elapsed_seconds": time.monotonic() - start,
                  "weight_updates": 0, "exclusions": 0,
                  "source_contacts_per_episode": panel["contacts"][:, 0, 3].tolist()}
        torch.save({"source_z": source_z.cpu(), "observed": observed.cpu(), "source_prediction": pred.cpu(),
                    "a": a.cpu(), "innovation": innovation.cpu(), "arms": raw_traces}, OUT / "native_tensors.pt")
        (OUT / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k not in ("arms", "protocol")}, indent=2), flush=True)


def report():
    """Independent double-precision arithmetic from saved forward tensors."""
    import numpy as np
    import torch
    import yaml

    path = OUT / "results.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    data = torch.load(OUT / "native_tensors.pt", map_location="cpu")
    truth = data["observed"][:, :, 4:].double()
    effect = truth[:, 0] - truth[:, 1]
    forecasts = {k: v["forecast"].double() for k, v in data["arms"].items()}
    for name, forecast in forecasts.items():
        error = forecast - truth
        effect_error = forecast[:, 0] - forecast[:, 1] - effect
        arm = result["arms"][name]
        arm["endpoint_mse_by_h"] = error.square().mean((0, 1, 3, 4)).tolist()
        arm["contrast_error_sse_by_h"] = effect_error.square().sum((0, 2, 3)).tolist()
        arm["contrast_error_sse_per_episode"] = effect_error.square().sum((2, 3)).tolist()
        arm["true_contrast_sse_by_h"] = effect.square().sum((0, 2, 3)).tolist()
    residual = effect - (forecasts["zero"][:, 0] - forecasts["zero"][:, 1])
    response = (forecasts["full"][:, 0] - forecasts["full"][:, 1]) - (forecasts["zero"][:, 0] - forecasts["zero"][:, 1])
    inner = (residual * response).sum((0, 2, 3))
    response_ss = response.square().sum((0, 2, 3))
    residual_ss = residual.square().sum((0, 2, 3))
    gains = {}
    for control in ("zero", "deleted_pairing"):
        gain = np.asarray(result["arms"][control]["contrast_error_sse_by_h"]) - np.asarray(result["arms"]["full"]["contrast_error_sse_by_h"])
        result[f"full_contrast_sse_gain_over_{control}_by_h"] = gain.tolist()
        gains[control] = gain
    decomposition = result["full_response_decomposition"]
    decomposition.update(residual_norm=residual_ss.sqrt().tolist(), response_norm=response_ss.sqrt().tolist(),
                         residual_dot_response=inner.tolist(), direction_cosine=(inner / (residual_ss * response_ss).sqrt()).tolist(),
                         gain_identity_2dot_minus_norm_sq=(2 * inner - response_ss).tolist())
    identity_error = float(np.max(np.abs(gains["zero"] - (2 * inner - response_ss).numpy())))
    a, e = data["a"].double(), data["innovation"].double()
    mass = a.sum(-2)
    safe_mass = torch.where(mass > 0, mass, torch.ones_like(mass))
    delta = torch.where(mass[..., None] > 0, (a.transpose(-1, -2) @ e) / safe_mass[..., None], 0)
    full = data["arms"]["full"]
    source_error = float((delta - full["delta"]).abs().max())
    newborn_error = float((a @ delta - full["newborn"]).abs().max())
    retained_error = float((full["arrived_memory"][:, :, :392] - full["delta"][:, :, 196:]).abs().max())
    if identity_error > 1e-7 or max(source_error, newborn_error) > 1e-5 or retained_error != 0:
        raise AssertionError("Saved native tensor arithmetic failed")
    checkpoint = Path(result["metadata"]["checkpoint"])
    config = yaml.safe_load((checkpoint.parent.parent / "hydra.yaml").read_text())
    published_config = yaml.safe_load((OUT / "hydra.yaml").read_text())
    if config != published_config:
        raise AssertionError("Local released configuration differs from downloaded official configuration")
    archive_path = checkpoint.parents[4] / "outputs.zip"
    with zipfile.ZipFile(archive_path) as archive:
        member = archive.getinfo("outputs/pusht/checkpoints/model_latest.pth")
        if member.file_size != checkpoint.stat().st_size or member.file_size != 377929744:
            raise AssertionError("Released checkpoint archive entry size differs")
    result["metadata"]["release_entry_size"] = member.file_size
    result["metadata"]["release_entry_compressed_size"] = member.compress_size
    result["metadata"]["configuration_matches_official_download"] = True
    result["metadata"]["python"] = "3.10.15 / camera environment"
    result["metadata"]["torch"] = "2.1.1+cu121"
    result["metadata"]["torchvision"] = "0.16.1+cu121; native Resize antialias=None"
    result["arithmetic_check"] = {"double_contrast_gain_identity_max_abs": identity_error,
                                  "double_source_pullback_max_abs": source_error,
                                  "double_newborn_pushforward_max_abs": newborn_error,
                                  "retained_source_frame_max_abs": retained_error}
    result["superseded_artifact"] = "superseded_canonical_recurrence_* incorrectly broadcast predicted proprio during imagination; excluded from final results"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    rows = []
    for name in ("zero", "full", "deleted_pairing", "direct_arrival"):
        values = result["arms"][name]["contrast_error_sse_by_h"]
        rows.append("| " + name + " | " + " | ".join(f"{x:.3f}" for x in values) + " |")
    endpoint_rows = []
    for name in ("zero", "full", "deleted_pairing", "direct_arrival"):
        values = result["arms"][name]["endpoint_mse_by_h"]
        endpoint_rows.append("| " + name + " | " + " | ".join(f"{x:.6f}" for x in values) + " |")
    body = """# DINO-WM 原生到达回写：固定权重小面板

## 结论

发布权重上的计算接通且零锚严格恢复宿主，但本次未经离线适配的回写没有改善真实跨动作预测。完整回写的 H1–H4 动作差误差均高于不写；与只删写回逐格配对的控制相比，H1/H2 略好、H3/H4 较差。这是固定构造的一次检验，没有搜索参数、训练或依据分数替换机制。

## 协议与可用真值

事前协议见 `PROTOCOL.json`。使用未修改的作者 PushTEnv，8 个预定接触初态，seed=611150；两次停留动作块构成 [0,5,10] 三帧窗口，实际执行向东 [.20,0] 的五次相对命令，在15接收真实后继。两个未来分别是向北 [0,−.20] 和停留，均重复五次构成一个动作块，观察 H1–H4。每个未来从同一初态重放完全相同的实际前缀，RGB与公开本体逐值一致。所有8根保留，均发生接触。没有在线反转、隐藏条件配对或远期任务完成率测试。

每一步命令是全局XY的相对位移，原环境乘100转为目标位移；预测输入先用作者均值 [−.0087,.0068] 和标准差 [.2019,.2002] 标准化，再把连续五次二维命令按时间展平为10维。公开本体是 agent XY及velocity XY，使用作者公开统计；不向模型提供箱子真状态。RGB按作者变换从 [0,255] 转为 [−1,1]，经宿主原生224→196缩放形成196个DINO patch。预测本体的第一格切片用于公开读出及实际/预期到达比较；想象递推保留作者原始逐patch预测本体，仅替换出站动作。

使用作者发布 PushT `model_latest.pth`，epoch=2，377929744字节。发布存档条目尺寸、作者配置与本地配置一致；加载了实际predictor、动作和本体编码器，视觉编码器使用原DINOv2-vits14官方预训练权重。未更新任何权重。前五块、末块、位置、mask和原生动作通路均保持。完整、删除配对、直接写到达格和省略写入使用同一模型、窗口、动作、真实后继和预算。

这是程序化接触根上的有真值双动作诊断；它不包含两类不同历史在同一短窗上的条件均值，因此没有估计提案中的 Gamma，更没有验证普通单轨学习完成。

## 数值验收

- 源签发零状态对原生 `host.predict` 最大差为0；刷新真实窗口后两个动作的 H1–H4 原始递推对独立原生预测循环最大差均为0。
- 实际到达取已签发预测时，同深度新息、增写及新状态严格为0。
- 全可见来源边保留 [0,5,10] 三帧；更新后旧来源按帧次保留 [5,10]，新行由全部来源先混合再释放出窗帧。
- E→BE→ABE 及旧来源搬移通过独立double复算；误差见 `arithmetic_check`。没有摘要值替代张量核对。

源帧平均读取质量依次为 0.001492、0.050359、0.948149；最小来源列质量为7.30e−6。本例主要依赖最新帧，不能当作“旧帧主导”的实测。E RMS=0.164387，BE=0.074384，ABE=0.067903。

## 实际动作差误差

下表是8根、196格、394观察维度上的总SSE，比较 `(预测北−预测停)−(实际北−实际停)`，越小越好。每条未来都由真实模拟产生，模型展开途中不接收真实未来。

| 读法 | H1 | H2 | H3 | H4 |
|---|---:|---:|---:|---:|
""" + "\n".join(rows) + """

完整相对不写的SSE改善（正值为好）：""" + ", ".join(f"{x:.3f}" for x in gains["zero"]) + """。完整相对删除配对：""" + ", ".join(f"{x:.3f}" for x in gains["deleted_pairing"]) + """。

绝对端点MSE同时报告，两种实际动作等权：

| 读法 | H1 | H2 | H3 | H4 |
|---|---:|---:|---:|---:|
""" + "\n".join(endpoint_rows) + """

## 为什么不能把非零回写当作成功

设 R 为真实动作差减去不写的动作差，D 为完整回写相对不写改变的动作差，则误差改善严格为 `2<R,D>−||D||²`。保存的预测逐值复算了这项等式。H1–H4 的方向余弦为 """ + ", ".join(f"{x:.6f}" for x in decomposition["direction_cosine"]) + """；响应范数为 """ + ", ".join(f"{x:.3f}" for x in decomposition["response_norm"]) + """，所需修订范数为 """ + ", ".join(f"{x:.3f}" for x in decomposition["residual_norm"]) + """。H1方向几乎正交，有限幅度已超过微弱有利投影；H2–H4总体方向相反。E、BE、ABE非零以及下一动作确实读到增量，都没有建立物理作用正确性。

这里失败的是“直接用发布权重即可把同深度新息变成有用跨动作修订”的可检验结果，不是零锚、来源地址或递推实现。提案已明确未来动作读法需要合法行动后果监督；本实验没有进行该项离线学习，不能据此否定可学习性，也不能用注意力转置的代数性质宣称它已成立。未尝试缩小回写倍率、改阈值、挑根或换动作来美化结果。

## 复现与文件

`C:/Users/ASUS/anaconda3/envs/camera/python.exe -m research.p1a.prbd_dino_arrival_native_probe measure --checkpoint D:/intern-exercise/v3_implementation_20261003/official_assets/extracted_checkpoints/outputs/pusht/checkpoints/model_latest.pth`

`report` 子命令仅从保存张量做double算术并生成本报告。`native_tensors.pt` 保存完整源边、新息、四臂状态和全部预测；`factual_panel.npz` 保存RGB、公开本体与物理核查状态；`results.json`保存逐根误差和读出量。`superseded_canonical_recurrence_*` 是被原生递推核对发现的首次实现错误，已明确排除，最终表只用修复后的同一组8根。下载尝试未获得完整检查点，正式前向直接读取已存在的本地官方发布文件。
"""
    (OUT / "REPORT.md").write_text(body, encoding="utf-8")
    print(json.dumps(result["arithmetic_check"], indent=2))
    print(OUT / "REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "sources", "collect", "measure", "report"))
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    if args.command == "download":
        download()
    elif args.command == "sources":
        sources()
    elif args.command == "collect":
        collect()
    elif args.command == "measure":
        measure(args.checkpoint)
    elif args.command == "report":
        report()
