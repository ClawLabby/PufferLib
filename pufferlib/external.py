"""External vector buffers for PufferLib's Python training backend.

This module lets callers wrap observations, rewards, and terminals owned by an
external CUDA producer such as Warp. The resulting object implements the VecEnv
surface consumed by :class:`pufferlib.torch_pufferl.PuffeRL` without forcing the
environment to be created by an Ocean module.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from typing import Any

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - exercised by lightweight installs
    torch = None


def _torch_dtype_map() -> dict[Any, str]:
    if torch is None:
        return {}
    return {
        torch.float32: "FloatTensor",
        torch.uint8: "ByteTensor",
    }


def _is_torch_tensor(value: Any) -> bool:
    return torch is not None and isinstance(value, torch.Tensor)


def _as_shape(value: Any) -> tuple[int, ...]:
    shape = getattr(value, "shape", None)
    if shape is None:
        raise TypeError(f"External buffer {type(value)!r} does not expose a shape")
    return tuple(int(dim) for dim in shape)


def _as_ptr(value: Any) -> int:
    data_ptr = getattr(value, "data_ptr", None)
    if callable(data_ptr):
        return int(data_ptr())

    ptr = getattr(value, "ptr", None)
    if ptr is not None:
        return int(ptr)

    cuda_array_interface = getattr(value, "__cuda_array_interface__", None)
    if isinstance(cuda_array_interface, dict) and "data" in cuda_array_interface:
        return int(cuda_array_interface["data"][0])

    raise TypeError(f"External buffer {type(value)!r} does not expose a GPU pointer")


def _is_cuda_buffer(value: Any) -> bool:
    if _is_torch_tensor(value):
        return value.is_cuda

    device = getattr(value, "device", None)
    if device is None:
        cuda_array_interface = getattr(value, "__cuda_array_interface__", None)
        return isinstance(cuda_array_interface, dict)

    device_type = getattr(device, "type", None)
    if device_type is not None:
        return device_type == "cuda"

    return str(device).startswith("cuda")


def _dtype_name(dtype: Any) -> str:
    dtype_map = _torch_dtype_map()
    if dtype in dtype_map:
        return dtype_map[dtype]

    name = getattr(dtype, "__name__", None)
    if name is None:
        name = getattr(dtype, "name", None)
    if name is None:
        name = str(dtype)

    lowered = str(name).lower()
    if "float32" in lowered or lowered in {"float", "fp32", "f32"}:
        return "FloatTensor"
    if "uint8" in lowered or "byte" in lowered or lowered in {"u8", "uchar"}:
        return "ByteTensor"

    raise TypeError(f"Unsupported external observation dtype {dtype!r}")


def _require_contiguous(value: Any, name: str) -> None:
    if _is_torch_tensor(value) and not value.is_contiguous():
        raise ValueError(f"{name} must be contiguous so PufferLib can treat its pointer as packed memory")


@dataclass(frozen=True)
class ExternalBuffer:
    """Raw pointer metadata for an external CUDA buffer."""

    ptr: int
    shape: tuple[int, ...]
    dtype: Any

    @classmethod
    def from_buffer(cls, value: Any, *, name: str) -> "ExternalBuffer":
        """Create metadata from a Torch, Warp, or CUDA-array-interface object."""

        if not _is_cuda_buffer(value):
            raise ValueError(f"{name} must live on a CUDA device")
        _require_contiguous(value, name)
        return cls(ptr=_as_ptr(value), shape=_as_shape(value), dtype=getattr(value, "dtype", None))


class ExternalGPUVec:
    """VecEnv adapter around externally-owned CUDA buffers.

    Parameters mirror the buffer protocol used by PufferLib's Ocean VecEnv
    bindings. ``step_callback`` is called with the raw CUDA pointer produced by
    PufferLib for the current action batch; the external environment is
    responsible for consuming that pointer and updating the wrapped observation,
    reward, and terminal buffers in-place.
    """

    def __init__(
        self,
        *,
        observations: Any,
        rewards: Any,
        terminals: Any,
        num_atns: int,
        act_sizes: list[int] | tuple[int, ...] | None = None,
        step_callback: Callable[[int], Any] | None = None,
        reset_callback: Callable[[], Any] | None = None,
        log_callback: Callable[[], dict[str, float] | None] | None = None,
        render_callback: Callable[[int], Any] | None = None,
        close_callback: Callable[[], Any] | None = None,
        action_mask: Any | None = None,
    ) -> None:
        self._observations_ref = observations
        self._rewards_ref = rewards
        self._terminals_ref = terminals
        self._action_mask_ref = action_mask

        self._obs = ExternalBuffer.from_buffer(observations, name="observations")
        self._rewards = ExternalBuffer.from_buffer(rewards, name="rewards")
        self._terminals = ExternalBuffer.from_buffer(terminals, name="terminals")
        self._action_mask = (
            ExternalBuffer.from_buffer(action_mask, name="action_mask") if action_mask is not None else None
        )
        if _dtype_name(self._rewards.dtype) != "FloatTensor":
            raise TypeError("rewards must be float32 because PufferLib reads the pointer as float32")
        if _dtype_name(self._terminals.dtype) != "FloatTensor":
            raise TypeError("terminals must be float32 because PufferLib reads the pointer as float32")

        if len(self._obs.shape) < 2:
            raise ValueError(f"observations must include batch and feature dimensions, got {self._obs.shape}")
        self.total_agents = int(self._obs.shape[0])
        if self._rewards.shape != (self.total_agents,):
            raise ValueError(f"rewards must have shape ({self.total_agents},), got {self._rewards.shape}")
        if self._terminals.shape != (self.total_agents,):
            raise ValueError(f"terminals must have shape ({self.total_agents},), got {self._terminals.shape}")
        if self._action_mask is not None and self._action_mask.shape[0] != self.total_agents:
            raise ValueError(
                f"action_mask first dimension must match total_agents ({self.total_agents}), "
                f"got {self._action_mask.shape}"
            )

        self.obs_size = int(prod(self._obs.shape[1:]))
        self.num_atns = int(num_atns)
        self.act_sizes = list(act_sizes) if act_sizes is not None else [1] * self.num_atns
        if len(self.act_sizes) != self.num_atns:
            raise ValueError(f"act_sizes length must match num_atns ({self.num_atns}), got {len(self.act_sizes)}")

        self.obs_dtype = _dtype_name(self._obs.dtype)
        self.obs_elem_size = 1 if self.obs_dtype == "ByteTensor" else 4
        self.action_mask_size = 0 if self._action_mask is None else int(prod(self._action_mask.shape[1:]))
        self.gpu = True

        self.gpu_obs_ptr = self._obs.ptr
        self.gpu_rewards_ptr = self._rewards.ptr
        self.gpu_terminals_ptr = self._terminals.ptr
        self.gpu_action_mask_ptr = 0 if self._action_mask is None else self._action_mask.ptr

        self.obs_ptr = self.gpu_obs_ptr
        self.rewards_ptr = self.gpu_rewards_ptr
        self.terminals_ptr = self.gpu_terminals_ptr

        self._step_callback = step_callback
        self._reset_callback = reset_callback
        self._log_callback = log_callback
        self._render_callback = render_callback
        self._close_callback = close_callback

    @classmethod
    def from_warp(
        cls,
        observations: Any,
        rewards: Any,
        terminals: Any,
        *,
        num_atns: int,
        act_sizes: list[int] | tuple[int, ...] | None = None,
        step_callback: Callable[[int], Any] | None = None,
        reset_callback: Callable[[], Any] | None = None,
        log_callback: Callable[[], dict[str, float] | None] | None = None,
        render_callback: Callable[[int], Any] | None = None,
        close_callback: Callable[[], Any] | None = None,
        action_mask: Any | None = None,
    ) -> "ExternalGPUVec":
        """Build a VecEnv wrapper from Warp arrays or Warp-like buffers."""

        return cls(
            observations=observations,
            rewards=rewards,
            terminals=terminals,
            num_atns=num_atns,
            act_sizes=act_sizes,
            step_callback=step_callback,
            reset_callback=reset_callback,
            log_callback=log_callback,
            render_callback=render_callback,
            close_callback=close_callback,
            action_mask=action_mask,
        )

    def reset(self) -> None:
        if self._reset_callback is not None:
            self._reset_callback()

    def gpu_step(self, actions_ptr: int) -> None:
        if self._step_callback is None:
            raise RuntimeError("ExternalGPUVec requires step_callback before gpu_step can be used")
        self._step_callback(int(actions_ptr))

    def log(self) -> dict[str, float]:
        if self._log_callback is None:
            return {}
        return dict(self._log_callback() or {})

    def render(self, env_id: int = 0) -> Any:
        if self._render_callback is not None:
            return self._render_callback(int(env_id))
        return None

    def close(self) -> None:
        if self._close_callback is not None:
            self._close_callback()

    def create_native_pufferl(self, args: dict[str, Any]) -> Any:
        """Create a compiled native ``PuffeRL`` trainer over these external buffers.

        The imported ``pufferlib._C`` module must be built for an Ocean env whose
        observation dtype/size and action heads match this external vector. The
        resulting trainer owns only its model, rollout buffers, and CUDA action
        buffer; observations, rewards, terminals, and action masks remain owned by
        the caller.
        """

        from pufferlib import _C

        return _C.create_external_pufferl(args, self)

    def native_rollouts(self, pufferl: Any) -> None:
        """Run one native rollout horizon and step the external vector in-place."""

        from pufferlib import _C

        _C.external_rollouts(pufferl, self.gpu_step)
