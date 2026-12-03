from __future__ import annotations

import gc
import warnings
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

import mujoco
import mujoco_warp as mjwarp
import torch
import warp as wp

from mjlab.entity.variants import VARIANT_DEPENDENT_FIELDS, build_variant_model
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.sim.output_speed import OutputSpeedCutoff
from mjlab.sim.randomization import expand_model_fields
from mjlab.sim.sim_data import TorchArray, WarpBridge
from mjlab.utils.nan_guard import NanGuard, NanGuardCfg

if TYPE_CHECKING:
  from mjlab.entity.variants import VariantMetadata
  from mjlab.sensor.sensor_context import SensorContext

# Type aliases for better IDE support while maintaining runtime compatibility
# At runtime, WarpBridge wraps the actual MJWarp objects.
if TYPE_CHECKING:
  ModelBridge = mjwarp.Model
  DataBridge = mjwarp.Data
else:
  ModelBridge = WarpBridge
  DataBridge = WarpBridge

# Minimum CUDA driver version supported for conditional CUDA graphs.
_GRAPH_CAPTURE_MIN_DRIVER = (12, 4)


@contextmanager
def _suspend_gc():
  """Temporarily disable the garbage collector.

  Prevents GC from finalizing stale Warp Graph objects during wp.ScopedCapture, which
  would record their destructor calls into the new graph and corrupt it on replay.
  """
  enabled = gc.isenabled()
  gc.disable()
  try:
    yield
  finally:
    if enabled:
      gc.enable()


_JACOBIAN_MAP = {
  "auto": mujoco.mjtJacobian.mjJAC_AUTO,
  "dense": mujoco.mjtJacobian.mjJAC_DENSE,
  "sparse": mujoco.mjtJacobian.mjJAC_SPARSE,
}
_CONE_MAP = {
  "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC,
  "pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL,
}
_INTEGRATOR_MAP = {
  "euler": mujoco.mjtIntegrator.mjINT_EULER,
  "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
}
_SOLVER_MAP = {
  "newton": mujoco.mjtSolver.mjSOL_NEWTON,
  "cg": mujoco.mjtSolver.mjSOL_CG,
  "pgs": mujoco.mjtSolver.mjSOL_PGS,
}
_BROADPHASE_MAP = {
  "nxn": mjwarp.BroadphaseType.NXN,
  "sap_tile": mjwarp.BroadphaseType.SAP_TILE,
  "sap_segmented": mjwarp.BroadphaseType.SAP_SEGMENTED,
}
_BROADPHASE_FILTER_MAP = {
  "plane": mjwarp.BroadphaseFilter.PLANE,
  "sphere": mjwarp.BroadphaseFilter.SPHERE,
  "aabb": mjwarp.BroadphaseFilter.AABB,
  "obb": mjwarp.BroadphaseFilter.OBB,
}

# Maps short flag names to MuJoCo enum values.
# Names match the XML <flag> attribute names (e.g. <flag contact="disable"/>).
_DISABLE_FLAG_MAP: dict[str, int] = {
  name.removeprefix("mjDSBL_").lower(): getattr(mujoco.mjtDisableBit, name).value
  for name in dir(mujoco.mjtDisableBit)
  if name.startswith("mjDSBL_")
}
_ENABLE_FLAG_MAP: dict[str, int] = {
  name.removeprefix("mjENBL_").lower(): getattr(mujoco.mjtEnableBit, name).value
  for name in dir(mujoco.mjtEnableBit)
  if name.startswith("mjENBL_")
}


@dataclass
class MujocoCfg:
  """Configuration for MuJoCo simulation parameters."""

  # Integrator settings.
  timestep: float = 0.002
  integrator: Literal["euler", "implicitfast"] = "implicitfast"

  # Friction settings.
  impratio: float = 1.0
  cone: Literal["pyramidal", "elliptic"] = "pyramidal"

  # Solver settings.
  jacobian: Literal["auto", "dense", "sparse"] = "auto"
  solver: Literal["newton", "cg", "pgs"] = "newton"
  iterations: int = 100
  tolerance: float = 1e-8
  ls_iterations: int = 50
  ls_tolerance: float = 0.01
  ccd_iterations: int = 50

  # Other.
  gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
  # Global MuJoCo option flags. Names match the XML <flag> attributes
  # (e.g. "contact", "gravity", "sensor"). See mjtDisableBit / mjtEnableBit.
  disableflags: tuple[str, ...] = ()
  """Disable flags to set (e.g. ``("contact",)`` to disable contacts)."""
  enableflags: tuple[str, ...] = ()
  """Enable flags to set (e.g. ``("energy",)`` to enable energy computation)."""

  def apply(self, model: mujoco.MjModel) -> None:
    """Apply configuration settings to a compiled MjModel."""
    model.opt.jacobian = _JACOBIAN_MAP[self.jacobian]
    model.opt.cone = _CONE_MAP[self.cone]
    model.opt.integrator = _INTEGRATOR_MAP[self.integrator]
    model.opt.solver = _SOLVER_MAP[self.solver]
    model.opt.timestep = self.timestep
    model.opt.impratio = self.impratio
    model.opt.gravity[:] = self.gravity
    model.opt.iterations = self.iterations
    model.opt.tolerance = self.tolerance
    model.opt.ls_iterations = self.ls_iterations
    model.opt.ls_tolerance = self.ls_tolerance
    model.opt.ccd_iterations = self.ccd_iterations
    for flag in self.disableflags:
      if flag not in _DISABLE_FLAG_MAP:
        raise ValueError(
          f"Unknown disable flag {flag!r}. Valid flags: {sorted(_DISABLE_FLAG_MAP)}"
        )
      model.opt.disableflags |= _DISABLE_FLAG_MAP[flag]
    for flag in self.enableflags:
      if flag not in _ENABLE_FLAG_MAP:
        raise ValueError(
          f"Unknown enable flag {flag!r}. Valid flags: {sorted(_ENABLE_FLAG_MAP)}"
        )
      model.opt.enableflags |= _ENABLE_FLAG_MAP[flag]


@dataclass(kw_only=True)
class SimulationCfg:
  nconmax: int | None = None
  """Number of contacts to allocate per world.

  Contacts exist in large heterogenous arrays: one world may have more than nconmax
  contacts. If None, a heuristic value is used."""
  njmax: int | None = None
  """Number of constraints to allocate per world.

  Constraint arrays are batched by world: no world may have more than njmax
  constraints. If None, a heuristic value is used."""
  contact_sensor_maxmatch: int = 64
  broadphase: Literal["nxn", "sap_tile", "sap_segmented"] | None = None
  """Broadphase collision algorithm. If None, use the MuJoCo Warp default."""
  broadphase_filter: tuple[Literal["plane", "sphere", "aabb", "obb"], ...] | None = None
  """Bounding-volume filters applied during broadphase collision checking.

  If None, use the MuJoCo Warp default."""
  ls_parallel: bool | None = None
  """Deprecated and ignored. Parallel linesearch was removed in MuJoCo Warp 3.10."""
  mujoco: MujocoCfg = field(default_factory=MujocoCfg)
  nan_guard: NanGuardCfg = field(default_factory=NanGuardCfg)
  per_world_fields: tuple[str, ...] = ()
  """Model fields expanded before the first graph capture."""

  @property
  def output_speed_cutoff(self) -> bool:
    """Enable the output speed drive limit at startup without changing the compiled model."""
    return getattr(self, "_output_speed_cutoff", True)

  @output_speed_cutoff.setter
  def output_speed_cutoff(self, enabled: bool) -> None:
    self._output_speed_cutoff = enabled

  @property
  def capture_reset_sense(self) -> bool:
    """Runtime-only capture hook; excluded from serialized training configs.

    Step/forward capture and the device/driver/mempool gate are unaffected.
    Leaving this unset preserves the normal full-graph path.
    """
    return getattr(self, "_capture_reset_sense", True)

  @capture_reset_sense.setter
  def capture_reset_sense(self, enabled: bool) -> None:
    self._capture_reset_sense = enabled

  def __post_init__(self) -> None:
    if self.ls_parallel is not None:
      warnings.warn(
        "SimulationCfg.ls_parallel is deprecated and ignored; parallel "
        "linesearch was removed in MuJoCo Warp 3.10.",
        DeprecationWarning,
        stacklevel=2,
      )

  def apply_wp_opt(self, wp_opt: mjwarp.Option) -> None:
    """Apply MuJoCo Warp-only settings to a warp Option (post ``put_model``)."""
    wp_opt.contact_sensor_maxmatch = self.contact_sensor_maxmatch
    if self.broadphase is not None:
      wp_opt.broadphase = _BROADPHASE_MAP[self.broadphase]
    if self.broadphase_filter is not None:
      wp_opt.broadphase_filter = mjwarp.BroadphaseFilter(0)
      for name in self.broadphase_filter:
        wp_opt.broadphase_filter |= _BROADPHASE_FILTER_MAP[name]


class Simulation:
  """GPU-accelerated MuJoCo simulation powered by MJWarp.

  CUDA Graph Capture
  ------------------
  On CUDA devices with memory pools enabled, the simulation captures CUDA graphs
  for ``step()``, ``forward()``, and ``reset()`` operations. Graph capture records
  a sequence of GPU kernels and their memory addresses, then replays the entire
  sequence with a single kernel launch, eliminating CPU overhead from repeated
  kernel dispatches.

  **Important:** A captured graph holds pointers to the GPU arrays that existed
  at capture time. If those arrays are later replaced (e.g., via
  ``expand_model_fields()``), the graph will still read from the old arrays,
  silently ignoring any new values. The ``expand_model_fields()`` method handles
  this automatically by calling ``create_graph()`` after replacing arrays.

  If you write code that replaces model or data arrays after simulation
  initialization, you **must** call ``create_graph()`` afterward to re-capture
  the graphs with the new memory addresses.
  """

  def __init__(
    self,
    num_envs: int,
    cfg: SimulationCfg,
    model: mujoco.MjModel | None = None,
    device: str = "cuda:0",
    *,
    spec: mujoco.MjSpec | None = None,
    variant_info: list[tuple[str, VariantMetadata]] | None = None,
  ):
    self.cfg = cfg
    self.device = device
    self.wp_device = wp.get_device(self.device)
    self.num_envs = num_envs
    self._default_model_fields: dict[str, torch.Tensor] = {}
    # Fields whose DR baseline is per-world (DR's `_select_default_values`
    # uses this to know whether to index `[env, ...]` vs `[...]`).
    # Variant-dependent fields go here; `geom_dataid` does not, because
    # DR does not randomize mesh selection.
    self._per_world_default_fields: set[str] = set()
    # Fields that have per-world warp arrays (viewer sync uses this to
    # know what to copy per env). Superset of `_per_world_default_fields`
    # plus `geom_dataid` for variant scenes.
    self._expanded_fields: set[str] = set()
    # Per-entity variant assignment, keyed by entity name (no trailing
    # slash). Empty for non-variant scenes.
    self._world_to_variant: dict[str, torch.Tensor] = {}

    if spec is not None and variant_info:
      self._init_with_variants(spec, variant_info)
    elif spec is not None:
      compiled = spec.compile()
      cfg.mujoco.apply(compiled)
      self._init_with_model(compiled)
    elif model is not None:
      cfg.mujoco.apply(model)
      self._init_with_model(model)
    else:
      raise ValueError("Either model or spec must be provided.")

  def _init_with_model(self, model: mujoco.MjModel) -> None:
    """Standard path: build warp model from compiled MjModel."""
    self._mj_model = model
    self._mj_data = mujoco.MjData(model)
    mujoco.mj_forward(self._mj_model, self._mj_data)

    with wp.ScopedDevice(self.wp_device):
      self._wp_model = mjwarp.put_model(self._mj_model)
      self.cfg.apply_wp_opt(self._wp_model.opt)
      self._finish_init()

  def _init_with_variants(
    self,
    spec: mujoco.MjSpec,
    variant_info: list[tuple[str, VariantMetadata]],
  ) -> None:
    """Per-world mesh path: build model with per-world geom_dataid.

    ``self._mj_model`` remains a single host-side template model. The actual
    simulation model may store variant-dependent fields as per-world arrays in
    ``self._wp_model`` / ``self.model``. CPU consumers that call MuJoCo APIs on
    ``self._mj_model`` must first sync the relevant per-world fields for the env
    they are rendering or inspecting.
    """
    with wp.ScopedDevice(self.wp_device):
      result = build_variant_model(
        spec,
        self.num_envs,
        variant_info,
        configure_model=self.cfg.mujoco.apply,
      )
      self._mj_model = result.mj_model
      self._mj_data = mujoco.MjData(self._mj_model)
      mujoco.mj_forward(self._mj_model, self._mj_data)

      self._wp_model = result.wp_model
      self.cfg.apply_wp_opt(self._wp_model.opt)

      # Snapshot variant-dependent fields as per-world defaults so
      # DR scale/add operations use each variant's base values.
      for field_name in VARIANT_DEPENDENT_FIELDS:
        arr = getattr(self._wp_model, field_name)
        self._default_model_fields[field_name] = torch.as_tensor(
          arr.numpy(), device=self.device
        ).clone()
      self._per_world_default_fields.update(VARIANT_DEPENDENT_FIELDS)

      self._finish_init()

    # Register variant-dependent fields as expanded so the native
    # viewer syncs them per-world.
    self._expanded_fields.update(VARIANT_DEPENDENT_FIELDS)
    self._expanded_fields.add("geom_dataid")
    self._expanded_fields.add("geom_matid")

    # Stash variant assignments as torch tensors keyed by bare entity name
    # (build_variant_model emits "<name>/" prefixes; strip the trailing slash for
    # the public API).
    for prefix, arr in result.world_to_variant.items():
      key = prefix.rstrip("/")
      self._world_to_variant[key] = torch.as_tensor(
        arr, dtype=torch.long, device=self.device
      )

  def _finish_init(self) -> None:
    """Common initialization after warp model is created."""
    self._wp_data = mjwarp.put_data(
      self._mj_model,
      self._mj_data,
      nworld=self.num_envs,
      nconmax=self.cfg.nconmax,
      njmax=self.cfg.njmax,
    )

    self._reset_mask_wp = wp.zeros(self.num_envs, dtype=bool)
    self._reset_mask = TorchArray(self._reset_mask_wp)

    fields = self.cfg.per_world_fields
    factory = getattr(self.cfg, "build_drive_limiter", None)
    self.drive_limiter = (
      None if factory is None else factory(self._mj_model, self.num_envs, self.wp_device)
    )
    self._output_speed = self.drive_limiter
    if self._output_speed is None:
      self._output_speed = OutputSpeedCutoff.from_model(
        self._mj_model, self.num_envs, self.wp_device
      )
    if self._output_speed is not None and "actuator_forcerange" not in fields:
      fields = (*fields, "actuator_forcerange")
    if self.drive_limiter is None and not self.cfg.output_speed_cutoff:
      self._output_speed = None
    if fields:
      invalid_fields = [name for name in fields if not hasattr(self._mj_model, name)]
      if invalid_fields:
        raise ValueError(f"Fields not found in model: {invalid_fields}")
      expand_model_fields(self._wp_model, self.num_envs, list(fields))
      self._expanded_fields.update(fields)

    self._model_bridge = WarpBridge(self._wp_model, nworld=self.num_envs)
    self._data_bridge = WarpBridge(self._wp_data)
    self._sensor_context: SensorContext | None = None

    self.use_cuda_graph = self._should_use_cuda_graph()
    self.create_graph()

    self.nan_guard = NanGuard(self.cfg.nan_guard, self.num_envs, self._mj_model)

  def create_graph(self) -> None:
    """Capture CUDA graphs for step, forward, and reset operations.

    This method must be called whenever GPU arrays in the model or data are
    replaced after initialization. The captured graphs hold pointers to the
    arrays that existed at capture time. If those arrays are replaced, the
    graphs will silently read from the old arrays, ignoring any new values.

    Called automatically by:
    - ``__init__()`` during simulation initialization
    - ``expand_model_fields()`` after replacing model arrays

    On CPU devices or when memory pools are disabled, this is a no-op.
    """
    self.step_graph = None
    self.forward_graph = None
    self.reset_graph = None
    self.sense_graph = None
    self._kinematics_graph: wp.Graph | None = None
    # Captured lazily: most runs use a single recompute level, if any.
    self._recompute_graphs: dict[RecomputeLevel, wp.Graph] = {}
    if self.use_cuda_graph:
      with _suspend_gc(), wp.ScopedDevice(self.wp_device):
        with wp.ScopedCapture() as capture:
          self._drive_dynamics(mjwarp.step)
        self.step_graph = capture.graph
        with wp.ScopedCapture() as capture:
          self._drive_dynamics(mjwarp.forward)
        self.forward_graph = capture.graph
        if self.cfg.capture_reset_sense:
          with wp.ScopedCapture() as capture:
            mjwarp.reset_data(self.wp_model, self.wp_data, reset=self._reset_mask_wp)
          self.reset_graph = capture.graph
        if self.cfg.capture_reset_sense and self._sensor_context is not None:
          with wp.ScopedCapture() as capture:
            self._sense_kernel()
          self.sense_graph = capture.graph

  # Properties.

  @property
  def mj_model(self) -> mujoco.MjModel:
    return self._mj_model

  @property
  def mj_data(self) -> mujoco.MjData:
    return self._mj_data

  @property
  def wp_model(self) -> mjwarp.Model:
    return self._wp_model

  @property
  def wp_data(self) -> mjwarp.Data:
    return self._wp_data

  @property
  def data(self) -> "DataBridge":
    return cast("DataBridge", self._data_bridge)

  @property
  def model(self) -> "ModelBridge":
    return cast("ModelBridge", self._model_bridge)

  @property
  def default_model_fields(self) -> dict[str, torch.Tensor]:
    """Default values for expanded model fields, used in domain randomization."""
    return self._default_model_fields

  @property
  def expanded_fields(self) -> set[str]:
    """Names of model fields that have been expanded for per-env DR."""
    return self._expanded_fields

  @property
  def per_world_default_fields(self) -> set[str]:
    """Fields with per-world defaults from mesh variant compilation."""
    return self._per_world_default_fields

  @property
  def world_to_variant(self) -> dict[str, torch.Tensor]:
    """Per-entity variant assignment for variant scenes.

    Maps entity name (without trailing slash) to a ``(num_envs,)`` tensor of
    variant indices. The index order matches the order of variants declared
    in the entity's :class:`VariantEntityCfg`. Empty for non-variant scenes.
    """
    return self._world_to_variant

  # Methods.

  def expand_model_fields(self, fields: tuple[str, ...]) -> None:
    """Expand model fields to support per-environment parameters."""
    fields = tuple(name for name in fields if name not in self._expanded_fields)
    if not fields:
      return

    invalid_fields = [f for f in fields if not hasattr(self._mj_model, f)]
    if invalid_fields:
      raise ValueError(f"Fields not found in model: {invalid_fields}")

    expand_model_fields(self._wp_model, self.num_envs, list(fields))
    self._expanded_fields.update(fields)
    self._model_bridge.clear_cache()

    if self._sensor_context is not None:
      self._sensor_context.recreate(self._mj_model, self._expanded_fields)

    # Field expansion allocates new arrays and replaces them via setattr. The
    # CUDA graph captured the old memory addresses, so we must recreate it.
    self.create_graph()

  def get_default_field(self, field: str) -> torch.Tensor:
    """Get the default value for a model field, caching for reuse.

    Returns the original values from the C MuJoCo model (mj_model), obtained
    from the final compiled scene spec before any randomization is applied.
    Not to be confused with the GPU Warp model (wp_model) which may have
    randomized values.
    """
    if field not in self._default_model_fields:
      if not hasattr(self._mj_model, field):
        raise ValueError(f"Field '{field}' not found in model")
      model_field = getattr(self.model, field)
      default_value = getattr(self._mj_model, field)
      self._default_model_fields[field] = torch.as_tensor(
        default_value, dtype=model_field.dtype, device=self.device
      ).clone()
    return self._default_model_fields[field]

  def recompute_constants(self, level: RecomputeLevel) -> None:
    """Recompute derived model constants after domain randomization.

    Args:
      level: Which constants to recompute. ``set_const`` is the most
        expensive (covers body_mass changes), ``set_const_0`` covers
        qpos0/body_inertia/dof_armature changes, and ``set_const_fixed``
        is the cheapest (covers body_gravcomp changes).
    """
    fn = getattr(mjwarp, level.name)
    with wp.ScopedDevice(self.wp_device):
      if not self.use_cuda_graph:
        fn(self._wp_model, self._wp_data)
        return
      # These routines launch hundreds of small kernels from Python (one solve
      # per DoF). With reset-mode randomization they run nearly every env step,
      # so replay them as a single CUDA graph like step/forward/reset.
      graph = self._recompute_graphs.get(level)
      if graph is None:
        with _suspend_gc(), wp.ScopedCapture() as capture:
          fn(self._wp_model, self._wp_data)
        graph = self._recompute_graphs[level] = cast(wp.Graph, capture.graph)
      wp.capture_launch(graph)

  def _drive_dynamics(self, dynamics) -> None:
    cutoff = self._output_speed
    scope = (
      nullcontext() if cutoff is None else cutoff.apply(self.wp_model, self.wp_data)
    )
    with scope:
      dynamics(self.wp_model, self.wp_data)
      if self.drive_limiter is not None and dynamics is mjwarp.step:
        self.drive_limiter.record_substep(self.wp_model, self.wp_data)

  def forward(self) -> None:
    with wp.ScopedDevice(self.wp_device):
      if self.use_cuda_graph and self.forward_graph is not None:
        wp.capture_launch(self.forward_graph)
      else:
        self._drive_dynamics(mjwarp.forward)

  def forward_kinematics(self) -> None:
    """Refresh poses and body velocities without collisions or dynamics.

    Runs only the kinematic stages of ``forward()``: body, site, and geom frames,
    centers of mass, and ``cvel``. Contacts, constraints, forces, accelerations,
    and ``sensordata`` keep their previous values. Use this only when a full
    ``forward()`` follows before anything reads those.
    """
    with wp.ScopedDevice(self.wp_device):
      if not self.use_cuda_graph:
        self._kinematics_kernel()
        return
      if self._kinematics_graph is None:
        with _suspend_gc(), wp.ScopedCapture() as capture:
          self._kinematics_kernel()
        self._kinematics_graph = capture.graph
      wp.capture_launch(cast(wp.Graph, self._kinematics_graph))

  def _kinematics_kernel(self) -> None:
    mjwarp.fwd_kinematics(self.wp_model, self.wp_data)
    mjwarp.com_vel(self.wp_model, self.wp_data)

  def step(self) -> None:
    with wp.ScopedDevice(self.wp_device):
      with self.nan_guard.watch(self.data):
        if self.use_cuda_graph and self.step_graph is not None:
          wp.capture_launch(self.step_graph)
        else:
          self._drive_dynamics(mjwarp.step)
      if self.drive_limiter is not None:
        self.drive_limiter.completed_substeps += 1

  def reset(self, env_ids: torch.Tensor | None = None) -> None:
    with wp.ScopedDevice(self.wp_device):
      if env_ids is None:
        self._reset_mask.fill_(True)
      else:
        self._reset_mask.fill_(False)
        self._reset_mask[env_ids] = True

      if self.use_cuda_graph and self.reset_graph is not None:
        wp.capture_launch(self.reset_graph)
      else:
        mjwarp.reset_data(self.wp_model, self.wp_data, reset=self._reset_mask_wp)

  def set_sensor_context(self, ctx: SensorContext) -> None:
    """Wire a SensorContext for camera/raycast sensing.

    Automatically re-captures CUDA graphs so the sense_graph includes
    the new sensor kernels.
    """
    self._sensor_context = ctx
    self.create_graph()

  def sense(self) -> None:
    """Execute the sense pipeline: prepare -> graph -> finalize.

    Runs BVH refit, camera rendering, and raycasting in a single
    CUDA graph launch. Should be called once per env step, right
    before observation computation.
    """
    if self._sensor_context is None:
      return

    ctx = self._sensor_context
    ctx.prepare()

    with wp.ScopedDevice(self.wp_device):
      if self.use_cuda_graph and self.sense_graph is not None:
        wp.capture_launch(self.sense_graph)
      else:
        self._sense_kernel()

    ctx.finalize()

  # Private methods.

  def _sense_kernel(self) -> None:
    """GPU kernel sequence for sensing (captured in sense_graph)."""
    assert self._sensor_context is not None
    ctx = self._sensor_context
    rc = ctx.render_context

    mjwarp.refit_bvh(self.wp_model, self.wp_data, rc)

    if ctx.has_cameras:
      mjwarp.render(self.wp_model, self.wp_data, rc)
      ctx.unpack_rgb()

    for sensor in ctx.raycast_sensors:
      sensor.raycast_kernel(rc=rc)

  def _should_use_cuda_graph(self) -> bool:
    """Determine if CUDA graphs can be used based on device and driver version."""
    if not self.wp_device.is_cuda:
      return False

    driver_ver = wp.get_cuda_driver_version()
    has_mempool = wp.is_mempool_enabled(self.wp_device)

    if driver_ver is None:
      print("[WARNING] CUDA Graphs disabled: driver version unavailable")
      return False

    if has_mempool and driver_ver >= _GRAPH_CAPTURE_MIN_DRIVER:
      return True

    reasons = []
    if not has_mempool:
      reasons.append("mempool disabled")
    if driver_ver < _GRAPH_CAPTURE_MIN_DRIVER:
      reasons.append(f"driver {driver_ver[0]}.{driver_ver[1]} < 12.4")
    print(f"[WARNING] CUDA Graphs disabled: {', '.join(reasons)}")
    return False
