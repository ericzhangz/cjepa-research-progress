from types import SimpleNamespace

import numpy as np

from general_jepa import ant_standard_activity_data as data


class Planner:
    def solve(self, pixels, proprio, goal, raw):
        horizon = 2 if raw == 330 else 1
        controls = np.full((1, horizon * 5, 8), (raw + 1) / 1000., dtype=np.float32)
        return dict(actions=controls.reshape(1, horizon, 40), raw_actions=controls)


def execute(env, controls, goal):
    positions, pixels, body = [], [], []
    for index, command in enumerate(controls, 1):
        env.raw += 1
        env.position += float(command[0])
        positions.append([env.position, 0.])
        if index % 5 == 0:
            pixels.append(np.full((64, 64, 3), env.raw % 256, dtype=np.uint8))
            body.append(np.full(27, env.position, dtype=np.float32))
    return dict(xy=np.asarray(positions), pixels=np.asarray(pixels), proprio=np.asarray(body),
                success=np.zeros(len(controls), dtype=bool), controls=controls.copy())


def test_receipt_hooks_preserve_native_commit_path_and_issue_before_physical_block(monkeypatch):
    monkeypatch.setattr(data, "execute_plan", execute)
    pixels, body = np.zeros((64, 64, 3), dtype=np.uint8), np.zeros(27, dtype=np.float32)
    plain_env = SimpleNamespace(raw=330, position=0.)
    plain = data.closedloop(plain_env, Planner(), {}, 330, pixels, body)
    hooked_env = SimpleNamespace(raw=330, position=0.)
    events = []

    def issue(raw, packed):
        assert hooked_env.raw == raw
        events.append(("issue", raw))

    def receive(raw, packed, rgb, proprio):
        assert hooked_env.raw == raw
        assert rgb[0, 0, 0] == raw % 256
        np.testing.assert_array_equal(proprio, np.full(27, hooked_env.position, dtype=np.float32))
        events.append(("receive", raw))

    hooked = data.closedloop(hooked_env, Planner(), {}, 330, pixels, body,
                             before_block_hook=issue, receipt_hook=receive)
    for key in plain:
        np.testing.assert_array_equal(hooked[key], plain[key])
    assert events == [("issue", 330), ("receive", 335), ("issue", 335), ("receive", 340),
                      ("issue", 340), ("receive", 345), ("issue", 345), ("receive", 350)]
    assert plain_env.raw == hooked_env.raw == 350
