import sys
import types

import pytest

from pufferlib.external import ExternalGPUVec


class FakeDType:
    def __init__(self, name):
        self.__name__ = name


class FakeWarpArray:
    def __init__(self, ptr, shape, dtype="float32", device="cuda:0"):
        self.ptr = ptr
        self.shape = shape
        self.dtype = FakeDType(dtype)
        self.device = device


def test_external_gpu_vec_wraps_warp_like_buffers():
    calls = []
    vec = ExternalGPUVec.from_warp(
        observations=FakeWarpArray(1000, (8, 3, 4)),
        rewards=FakeWarpArray(2000, (8,)),
        terminals=FakeWarpArray(3000, (8,)),
        num_atns=2,
        act_sizes=[1, 1],
        step_callback=lambda actions_ptr: calls.append(("step", actions_ptr)),
        reset_callback=lambda: calls.append(("reset", None)),
        log_callback=lambda: {"episode_return": 12.5},
        render_callback=lambda env_id: calls.append(("render", env_id)),
        close_callback=lambda: calls.append(("close", None)),
    )

    assert vec.gpu
    assert vec.total_agents == 8
    assert vec.obs_size == 12
    assert vec.num_atns == 2
    assert vec.obs_dtype == "FloatTensor"
    assert vec.gpu_obs_ptr == 1000
    assert vec.gpu_rewards_ptr == 2000
    assert vec.gpu_terminals_ptr == 3000
    assert vec.log() == {"episode_return": 12.5}

    vec.reset()
    vec.gpu_step(9000)
    vec.render(3)
    vec.close()

    assert calls == [("reset", None), ("step", 9000), ("render", 3), ("close", None)]


def test_external_gpu_vec_rejects_cpu_buffers():
    with pytest.raises(ValueError, match="observations must live on a CUDA device"):
        ExternalGPUVec.from_warp(
            observations=FakeWarpArray(1000, (4, 2), device="cpu"),
            rewards=FakeWarpArray(2000, (4,)),
            terminals=FakeWarpArray(3000, (4,)),
            num_atns=1,
        )


def test_external_gpu_vec_validates_reward_shape():
    with pytest.raises(ValueError, match="rewards must have shape"):
        ExternalGPUVec.from_warp(
            observations=FakeWarpArray(1000, (4, 2)),
            rewards=FakeWarpArray(2000, (5,)),
            terminals=FakeWarpArray(3000, (4,)),
            num_atns=1,
        )


def test_external_gpu_vec_retains_buffer_references_and_validates_action_mask():
    observations = FakeWarpArray(1000, (4, 2))
    rewards = FakeWarpArray(2000, (4,))
    terminals = FakeWarpArray(3000, (4,))
    action_mask = FakeWarpArray(4000, (4, 3), dtype="uint8")

    vec = ExternalGPUVec.from_warp(
        observations=observations,
        rewards=rewards,
        terminals=terminals,
        action_mask=action_mask,
        num_atns=1,
        act_sizes=[3],
    )

    assert vec._observations_ref is observations
    assert vec._rewards_ref is rewards
    assert vec._terminals_ref is terminals
    assert vec._action_mask_ref is action_mask
    assert vec.gpu_action_mask_ptr == 4000
    assert vec.action_mask_size == 3

    with pytest.raises(ValueError, match="action_mask first dimension"):
        ExternalGPUVec.from_warp(
            observations=observations,
            rewards=rewards,
            terminals=terminals,
            action_mask=FakeWarpArray(5000, (5, 3), dtype="uint8"),
            num_atns=1,
            act_sizes=[3],
        )


def test_external_gpu_vec_native_helpers_route_to_compiled_backend(monkeypatch):
    calls = []
    fake_c = types.SimpleNamespace(
        create_external_pufferl=lambda args, vec: calls.append(("create", args, vec)) or "native-pufferl",
        external_rollouts=lambda pufferl, callback: calls.append(("rollouts", pufferl, callback)) or callback(1234),
    )
    monkeypatch.setitem(sys.modules, "pufferlib._C", fake_c)

    vec = ExternalGPUVec.from_warp(
        observations=FakeWarpArray(1000, (4, 2)),
        rewards=FakeWarpArray(2000, (4,)),
        terminals=FakeWarpArray(3000, (4,)),
        num_atns=1,
        step_callback=lambda actions_ptr: calls.append(("step", actions_ptr)),
    )
    args = {"env_name": "external_test"}

    pufferl = vec.create_native_pufferl(args)
    vec.native_rollouts(pufferl)

    assert pufferl == "native-pufferl"
    assert calls == [
        ("create", args, vec),
        ("rollouts", "native-pufferl", vec.gpu_step),
        ("step", 1234),
    ]
