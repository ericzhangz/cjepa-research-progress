"""Deterministic actor mean from the released OGBench Ant SAC checkpoint."""
from pathlib import Path
import json
import subprocess
import sys

import numpy as np


EXPERT = (Path(__file__).resolve().parents[1] / "benchmark_assets" / "hjepa"
          / "ogbench_experts" / "ant")
WIDTHS = (29, 256, 256, 8)


def serve_actor():
    """Serve the temperature-zero actor in the existing JAX interpreter."""
    import pickle
    import jax
    import jax.numpy as jnp

    config = json.loads((EXPERT / "flags.json").read_text(encoding="utf-8"))["agent"]
    if config["actor_hidden_dims"] != [256, 256] or not config["tanh_squash"]:
        raise ValueError("Unexpected released actor architecture")
    with (EXPERT / "params_400000.pkl").open("rb") as stream:
        actor = pickle.load(stream)["agent"]["network"]["params"]["modules_actor"]
    dense = [actor["actor_net"][f"Dense_{i}"] for i in range(2)] + [actor["mean_net"]]
    layers = [(layer["kernel"], layer["bias"]) for layer in dense]
    for (kernel, bias), before, after in zip(layers, WIDTHS, WIDTHS[1:]):
        if kernel.shape != (before, after) or bias.shape != (after,):
            raise ValueError("Unexpected actor layer shape")
    @jax.jit
    def mean(x):
        for kernel, bias in layers[:-1]:
            x = jax.nn.gelu(x @ kernel + bias)
        kernel, bias = layers[-1]
        return jnp.tanh(x @ kernel + bias)

    mean(jnp.zeros(WIDTHS[0], dtype=jnp.float32)).block_until_ready()
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    sink.write(b"ready")
    sink.flush()
    while data := source.read(4*WIDTHS[0]):
        observation = np.frombuffer(data, dtype="<f4")
        if observation.shape != (WIDTHS[0],):
            raise ValueError("Incomplete teacher observation")
        sink.write(np.asarray(mean(observation), dtype="<f4").tobytes())
        sink.flush()


class DirectionalAntTeacher:
    """Reuse the machine's JAX environment without adding it to LeWM's env."""

    def __init__(self, python):
        self.process = subprocess.Popen([str(python), "-B", str(Path(__file__).resolve())],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if self.process.stdout.read(5) != b"ready":
            self.close()
            raise RuntimeError("Directional Ant teacher did not start")

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()

    def close(self):
        self.process.stdin.close()
        try:
            status = self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            raise
        finally:
            self.process.stdout.close()
        if status:
            raise RuntimeError(f"Directional Ant teacher exited {status}")

    def __call__(self, observation):
        x = np.asarray(observation, dtype="<f4")
        if x.shape != (WIDTHS[0],) or not np.isfinite(x).all():
            raise ValueError("Unexpected physical observation for directional teacher")
        self.process.stdin.write(x.tobytes())
        self.process.stdin.flush()
        result = np.frombuffer(self.process.stdout.read(4*WIDTHS[-1]), dtype="<f4")
        if result.shape != (WIDTHS[-1],) or not np.isfinite(result).all():
            raise RuntimeError("Directional Ant teacher did not produce a valid action")
        return result.copy()


def feedback_action(env, goal, actor, rng, *, quarter_turn=0):
    """Use only the collector's current physical state, goal and RNG."""
    xy = env.get_xy()
    subgoal, _ = env.get_oracle_subgoal(xy, goal)
    displacement = subgoal - xy
    direction = (displacement / (np.linalg.norm(displacement) + 1e-6)).astype(np.float32)
    if quarter_turn:
        if quarter_turn not in (-1, 1):
            raise ValueError("Expected a left or right quarter turn")
        direction = direction[::-1] * np.array([-quarter_turn, quarter_turn], dtype=np.float32)
    observation = np.concatenate((env.get_ob(ob_type="states")[2:], direction))
    action = actor(observation)
    action += rng.normal(0, 0.2, action.shape).astype(np.float32)
    return np.clip(action, -1, 1)


if __name__ == "__main__":
    serve_actor()
