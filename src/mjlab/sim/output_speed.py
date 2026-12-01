"""Per-drive output speed limits using the simulator's native force clamp.

Drive torque in the direction of motion is scaled linearly from full at the
knee speed to zero at the limit (no-load) speed. Braking torque is unchanged.
Without a knee the scale is a step at the limit.
"""

from contextlib import contextmanager

import mujoco
import numpy as np
import warp as wp

_MARKER = "mjlab_output_speed/"


def set_output_speed_limit(
  spec: mujoco.MjSpec, actuator: str, limit: float, knee: float | None = None
) -> None:
  """Bind a zero-drive speed in rad/s to one force-limited hinge actuator.

  ``knee`` is the highest speed with full drive torque; None means ``limit``.
  """
  if not np.isfinite(limit) or limit <= 0:
    raise ValueError("Output speed limit must be finite and positive")
  if knee is None:
    spec.add_numeric(name=f"{_MARKER}{actuator}", data=[limit])
    return
  if not np.isfinite(knee) or not 0 < knee <= limit:
    raise ValueError("Output speed knee must be positive and at most the limit")
  spec.add_numeric(name=f"{_MARKER}{actuator}", data=[limit, knee])


def _drive_limits(model: mujoco.MjModel) -> list[tuple[int, int, float]]:
  """Actuator, dof and gear-signed zero-drive speed of each limited drive."""
  return [drive[:3] for drive in _drive_curves(model)]


def _drive_curves(model: mujoco.MjModel) -> list[tuple[int, int, float, float]]:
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
      or marker.data.shape not in ((1,), (2,))
      or not np.isfinite(marker.data).all()
      or not 0 < marker.data[-1] <= marker.data[0]
    ):
      raise ValueError(f"Invalid output speed limit on {prefix + name}")
    drives.append(
      (
        actuator,
        int(model.jnt_dofadr[joint]),
        float(np.copysign(marker.data[0], gear)),
        float(marker.data[-1]),
      )
    )
  return drives


def _drive_scale(speed, limit, knee):
  """Fraction of drive torque available at a nonnegative speed."""
  span = limit - knee
  taper = np.clip((limit - speed) / np.where(span > 0, span, 1.0), 0.0, 1.0)
  return np.where(span > 0, taper, (speed < limit).astype(float))


@contextmanager
def native_output_speed(model: mujoco.MjModel, data: mujoco.MjData):
  """Apply the same drive limit during one native CPU MuJoCo dynamics call."""
  drives = _drive_curves(model)
  if not drives:
    yield
    return
  actuator, dof, signed_limit, knee = map(np.asarray, zip(*drives, strict=True))
  velocity = data.qvel[dof.astype(int)] * np.sign(signed_limit)
  actuator = actuator.astype(int)
  original = model.actuator_forcerange[actuator]
  limited = original.copy()
  scale = _drive_scale(np.abs(velocity), np.abs(signed_limit), knee)
  low, high = original[:, 0], original[:, 1]
  positive = (velocity > 0) & (scale < 1)
  negative = (velocity < 0) & (scale < 1)
  top = np.where(high > 0, high * scale, high)
  bottom = np.where(low < 0, low * scale, low)
  limited[positive, 1] = top[positive]
  limited[positive, 0] = np.minimum(low, top)[positive]
  limited[negative, 0] = bottom[negative]
  limited[negative, 1] = np.maximum(high, bottom)[negative]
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
  knees: wp.array(dtype=float),  # type: ignore
  original: wp.array2d(dtype=wp.vec2),  # type: ignore
):
  world, col = wp.tid()  # type: ignore
  drive = drives[col]
  actuator, dof, gear_sign = drive[0], drive[1], drive[2]
  speed = qvel[world, dof] * float(gear_sign)
  bounds = ranges[world, actuator]
  original[world, col] = bounds
  limit = limits[col]
  span = limit - knees[col]
  magnitude = wp.abs(speed)
  scale = 1.0
  if span > 0.0:
    scale = wp.clamp((limit - magnitude) / span, 0.0, 1.0)
  elif magnitude >= limit:
    scale = 0.0
  if scale < 1.0:
    low = bounds[0]
    high = bounds[1]
    if speed > 0.0:
      if high > 0.0:
        high = high * scale
      bounds = wp.vec2(wp.min(low, high), high)
    elif speed < 0.0:
      if low < 0.0:
        low = low * scale
      bounds = wp.vec2(low, wp.max(high, low))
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
      [(act, dof, 1 if limit > 0 else -1) for act, dof, limit, _ in drives],
      dtype=wp.vec3i,
      device=device,
    )
    self.limits = wp.array(
      [abs(limit) for _, _, limit, _ in drives], dtype=float, device=device
    )
    self.knees = wp.array(
      [knee for _, _, _, knee in drives], dtype=float, device=device
    )
    self.original = wp.empty(
      self.dim,
      dtype=wp.vec2,  # pyright: ignore[reportArgumentType]
      device=device,
    )
    self.device = device

  @classmethod
  def from_model(cls, model, num_envs, device):
    drives = _drive_curves(model)
    return cls(drives, num_envs, device) if drives else None

  @contextmanager
  def apply(self, model, data):
    # Preserve live per-world DR and derating ranges across the dynamics call.
    ranges = model.actuator_forcerange
    wp.launch(
      _limit_drive,
      self.dim,
      [data.qvel, ranges, self.drives, self.limits, self.knees, self.original],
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
