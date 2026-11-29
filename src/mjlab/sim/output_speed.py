"""Per-drive output speed cutoffs using the simulator's native force clamp."""

from contextlib import contextmanager

import mujoco
import numpy as np
import warp as wp

_MARKER = "mjlab_output_speed/"


def set_output_speed_limit(spec: mujoco.MjSpec, actuator: str, limit: float) -> None:
  """Bind a cutoff in rad/s to one force-limited hinge actuator."""
  if not np.isfinite(limit) or limit <= 0:
    raise ValueError("Output speed limit must be finite and positive")
  spec.add_numeric(name=f"{_MARKER}{actuator}", data=[limit])


def _drive_limits(model: mujoco.MjModel) -> list[tuple[int, int, float]]:
  drives = []
  for i in range(model.nnumeric):
    marker = model.numeric(i)
    if _MARKER not in marker.name:
      continue
    prefix, name = marker.name.split(_MARKER, 1)
    actuator = model.actuator(prefix + name).id
    joint = model.actuator_trnid[actuator, 0]
    gear = model.actuator_gear[actuator, 0]
    if (
      model.actuator_trntype[actuator] != mujoco.mjtTrn.mjTRN_JOINT
      or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE
      or not model.actuator_forcelimited[actuator]
      or gear == 0
      or marker.data.shape != (1,)
      or not np.isfinite(marker.data[0])
      or marker.data[0] <= 0
    ):
      raise ValueError(f"Invalid output speed cutoff on {prefix + name}")
    drives.append(
      (actuator, int(model.jnt_dofadr[joint]), float(np.copysign(marker.data[0], gear)))
    )
  return drives


@contextmanager
def native_output_speed(model: mujoco.MjModel, data: mujoco.MjData):
  """Apply the same cutoff during one native CPU MuJoCo dynamics call."""
  drives = _drive_limits(model)
  if not drives:
    yield
    return
  actuator, dof, signed_limit = map(np.asarray, zip(*drives, strict=True))
  velocity = data.qvel[dof.astype(int)] * np.sign(signed_limit)
  actuator = actuator.astype(int)
  original = model.actuator_forcerange[actuator]
  limited = original.copy()
  positive = velocity >= np.abs(signed_limit)
  negative = velocity <= -np.abs(signed_limit)
  limited[positive] = np.minimum(original[positive], 0.0)
  limited[negative] = np.maximum(original[negative], 0.0)
  model.actuator_forcerange[actuator] = limited
  try:
    yield
  finally:
    model.actuator_forcerange[actuator] = original


@wp.kernel
def _limit_drive(
  qvel: wp.array2d(dtype=float),  # type: ignore
  ranges: wp.array2d(dtype=wp.vec2),  # type: ignore
  drives: wp.array(dtype=wp.vec3i),  # type: ignore
  limits: wp.array(dtype=float),  # type: ignore
  original: wp.array2d(dtype=wp.vec2),  # type: ignore
):
  world, col = wp.tid()  # type: ignore
  drive = drives[col]
  actuator, dof, gear_sign = drive[0], drive[1], drive[2]
  speed = qvel[world, dof] * float(gear_sign)
  bounds = ranges[world, actuator]
  original[world, col] = bounds
  if speed >= limits[col]:
    bounds = wp.vec2(wp.min(bounds[0], 0.0), wp.min(bounds[1], 0.0))
  elif speed <= -limits[col]:
    bounds = wp.vec2(wp.max(bounds[0], 0.0), wp.max(bounds[1], 0.0))
  ranges[world, actuator] = bounds


@wp.kernel
def _restore_drive(
  ranges: wp.array2d(dtype=wp.vec2),  # type: ignore
  drives: wp.array(dtype=wp.vec3i),  # type: ignore
  original: wp.array2d(dtype=wp.vec2),  # type: ignore
):
  world, col = wp.tid()  # type: ignore
  ranges[world, drives[col][0]] = original[world, col]


class OutputSpeedCutoff:
  def __init__(self, drives, num_envs, device):
    self.dim = (num_envs, len(drives))
    self.drives = wp.array(
      [(act, dof, 1 if limit > 0 else -1) for act, dof, limit in drives],
      dtype=wp.vec3i,
      device=device,
    )
    self.limits = wp.array(
      [abs(limit) for _, _, limit in drives], dtype=float, device=device
    )
    self.original = wp.empty(
      self.dim,
      dtype=wp.vec2,  # pyright: ignore[reportArgumentType]
      device=device,
    )
    self.device = device

  @classmethod
  def from_model(cls, model, num_envs, device):
    drives = _drive_limits(model)
    return cls(drives, num_envs, device) if drives else None

  @contextmanager
  def apply(self, model, data):
    # Preserve live per-world DR and derating ranges across the dynamics call.
    ranges = model.actuator_forcerange
    wp.launch(
      _limit_drive,
      self.dim,
      [data.qvel, ranges, self.drives, self.limits, self.original],
      device=self.device,
    )
    try:
      yield
    finally:
      wp.launch(
        _restore_drive,
        self.dim,
        [ranges, self.drives, self.original],
        device=self.device,
      )
