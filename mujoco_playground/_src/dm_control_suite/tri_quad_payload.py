# Copyright 2025 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Three-quadrotor centralized payload transport environment."""

import math
from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx

from mujoco_playground._src import mjx_env
from mujoco_playground._src.dm_control_suite import common

_XML_PATH = (
    mjx_env.ROOT_PATH / "dm_control_suite" / "xmls" / "tri_quad_payload.xml"
)
_UAV_BODIES = ("uav_1", "uav_2", "uav_3")
_UAV_ROOT_JOINTS = ("uav_1_root", "uav_2_root", "uav_3_root")
_NUM_MOTORS_PER_UAV = 4
_ROTOR_SPIN_SIGNS = (1.0, -1.0, 1.0, -1.0)
_RESET_ROPE_LENGTH = 0.78
_RESET_ROPE_ANGLE_DEG = 30.0
_RESET_FORMATION_SCALE_MIN = 0.90
_RESET_FORMATION_SCALE_MAX = 1.12
_RESET_FORMATION_YAW_JITTER_DEG = 20.0


def default_config() -> config_dict.ConfigDict:
  return config_dict.create(
      ctrl_dt=0.02,
      sim_dt=0.004,
      episode_length=1000,
      action_repeat=1,
      obs_history=3,
      vision=False,
      impl="jax",
      nconmax=0,
      njmax=64,
      # Target reset ranges.
      target_min_x=-0.45,
      target_max_x=0.45,
      target_min_y=-0.45,
      target_max_y=0.45,
      target_min_z=0.95,
      target_max_z=1.45,
      # Reset randomization.
      payload_init_xy_range=0.10,
      payload_init_z_min=0.85,
      payload_init_z_max=1.15,
      payload_init_vel_std=0.05,
      uav_init_xy_jitter=0.12,
      uav_init_z_jitter=0.08,
      uav_init_roll_pitch_max=0.18,
      uav_init_lin_vel_std=0.10,
      uav_init_ang_vel_std=0.12,
      uav_init_rel_dist_max=0.89,
      # Rotor model and wrench-to-motor mixer.
      motor_arm_length=0.22,
      motor_thrust_coeff=1e-5,
      motor_torque_coeff=8e-7,
      motor_max_thrust=10.0,
      collective_thrust_min=0.0,
      collective_thrust_max=20.0,
      collective_thrust_action_delta=6.0,
      roll_pitch_torque_max=2.0,
      yaw_torque_max=0.8,
      yaw_cmd_max=0.75,
      commanded_attitude_limit_deg=30.0,
      attitude_kp_xy=2.8,
      attitude_kp_z=1.4,
      attitude_kd_xy=0.18,
      attitude_kd_z=0.10,
      # Progress shaping.
      pbrs_epsilon=0.05,
      w_p=3.0,
      w_v=0.5,
      # Success / failure.
      delta_p=0.18,
      delta_v=0.25,
      delta_omega=1.0,
      success_hold_time=0.5,
      refine_window_time=0.2,
      success_reward=50.0,
      failure_penalty=10.0,
      time_penalty=0.005,
      # Penalties.
      w_refine=1.5,
      w_progress_pos=2.0,
      progress_pos_clip=0.05,
      w_track_pos=0.05,
      w_track_vel=0.015,
      w_track_rope=0.01,
      track_pos_decay=2.0,
      track_vel_decay=4.0,
      track_rope_decay=2.5,
      track_secondary_pos_gate_decay=3.0,
      w_omega=0.005,
      w_att=0.03,
      w_maxf=0.001,
      w_f=0.0002,
      w_tau=0.002,
      w_delta_f=0.0005,
      w_delta_tau=0.005,
      refine_log_epsilon=0.01,
      # Termination thresholds.
      min_uav_z=0.10,
      min_payload_z=0.10,
      rope_angle_max_deg=50.0,
      uav_collision_distance=0.30,
      attitude_limit_deg=60.0,
      world_bound=5.0,
      state_abs_threshold=1e3,
  )


def _euler_to_quat(roll: jax.Array, pitch: jax.Array, yaw: jax.Array) -> jax.Array:
  cr = jp.cos(roll * 0.5)
  sr = jp.sin(roll * 0.5)
  cp = jp.cos(pitch * 0.5)
  sp = jp.sin(pitch * 0.5)
  cy = jp.cos(yaw * 0.5)
  sy = jp.sin(yaw * 0.5)
  return jp.array([
      cr * cp * cy + sr * sp * sy,
      sr * cp * cy - cr * sp * sy,
      cr * sp * cy + sr * cp * sy,
      cr * cp * sy - sr * sp * cy,
  ])


def _rotation_to_roll_pitch(rot: jax.Array) -> tuple[jax.Array, jax.Array]:
  roll = jp.arctan2(rot[..., 2, 1], rot[..., 2, 2])
  pitch = jp.arctan2(
      -rot[..., 2, 0],
      jp.sqrt(jp.square(rot[..., 2, 1]) + jp.square(rot[..., 2, 2])) + 1e-6,
  )
  return roll, pitch


def _safe_normalize(
    vec: jax.Array, fallback: jax.Array, eps: float = 1e-6
) -> tuple[jax.Array, jax.Array]:
  fallback = jp.asarray(fallback, dtype=vec.dtype)
  fallback = jp.broadcast_to(fallback, vec.shape)
  fallback_norm = jp.linalg.norm(fallback, axis=-1, keepdims=True)
  fallback = fallback / jp.maximum(fallback_norm, eps)

  vec_norm = jp.linalg.norm(vec, axis=-1, keepdims=True)
  normalized = vec / jp.maximum(vec_norm, eps)
  normalized = jp.where(vec_norm > eps, normalized, fallback)
  return normalized, vec_norm[..., 0]


def _vee_map(skew_mat: jax.Array) -> jax.Array:
  return jp.stack(
      [skew_mat[..., 2, 1], skew_mat[..., 0, 2], skew_mat[..., 1, 0]], axis=-1
  )


class Hover(mjx_env.MjxEnv):
  """Centralized tri-UAV payload task with mixer-based quadrotor actuation."""

  def __init__(
      self,
      config: config_dict.ConfigDict = default_config(),
      config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
  ):
    super().__init__(config, config_overrides)
    if self._config.vision:
      raise NotImplementedError(
          f"Vision not implemented for {self.__class__.__name__}."
      )

    self._xml_path = _XML_PATH.as_posix()
    self._model_assets = common.get_assets()
    self._mj_model = mujoco.MjModel.from_xml_string(
        _XML_PATH.read_text(), self._model_assets
    )
    self._mj_model.opt.timestep = self.sim_dt
    self._configure_rotor_model()
    self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
    self._post_init()

  def _configure_rotor_model(self) -> None:
    arm = float(self._config.motor_arm_length)
    yaw_moment_per_thrust = (
        float(self._config.motor_torque_coeff) / float(self._config.motor_thrust_coeff)
    )
    rotor_positions = (
        (arm, 0.0, 0.0),
        (0.0, arm, 0.0),
        (-arm, 0.0, 0.0),
        (0.0, -arm, 0.0),
    )

    for i in range(1, len(_UAV_BODIES) + 1):
      for j, (pos, spin_sign) in enumerate(
          zip(rotor_positions, _ROTOR_SPIN_SIGNS), start=1
      ):
        site_id = self._mj_model.site(f"uav_{i}_rotor_{j}").id
        actuator_id = self._mj_model.actuator(f"uav_{i}_motor_{j}").id
        self._mj_model.site_pos[site_id] = pos
        self._mj_model.actuator_ctrlrange[actuator_id, 0] = 0.0
        self._mj_model.actuator_ctrlrange[actuator_id, 1] = float(
            self._config.motor_max_thrust
        )
        self._mj_model.actuator_gear[actuator_id, :6] = [
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            spin_sign * yaw_moment_per_thrust,
        ]

  def _post_init(self) -> None:
    self._num_uavs = len(_UAV_BODIES)
    self._action_size = self._num_uavs * 4
    self._num_motors_per_uav = _NUM_MOTORS_PER_UAV
    self._obs_history = int(self._config.obs_history)
    if self._obs_history < 1:
      raise ValueError("obs_history must be at least 1.")
    if self._config.motor_thrust_coeff <= 0.0:
      raise ValueError("motor_thrust_coeff must be positive.")
    if self._config.motor_torque_coeff <= 0.0:
      raise ValueError("motor_torque_coeff must be positive.")
    if self._config.motor_max_thrust <= 0.0:
      raise ValueError("motor_max_thrust must be positive.")
    if self._config.collective_thrust_min < 0.0:
      raise ValueError("collective_thrust_min must be non-negative.")
    if self._config.collective_thrust_max <= self._config.collective_thrust_min:
      raise ValueError(
          "collective_thrust_max must be greater than collective_thrust_min."
      )
    if self._config.collective_thrust_action_delta <= 0.0:
      raise ValueError("collective_thrust_action_delta must be positive.")
    if self._config.yaw_cmd_max <= 0.0:
      raise ValueError("yaw_cmd_max must be positive.")
    if (
        self._config.commanded_attitude_limit_deg <= 0.0
        or self._config.commanded_attitude_limit_deg
        >= self._config.attitude_limit_deg
    ):
      raise ValueError(
          "commanded_attitude_limit_deg must be in (0, attitude_limit_deg)."
      )
    if (
        self._config.attitude_kp_xy <= 0.0
        or self._config.attitude_kp_z <= 0.0
        or self._config.attitude_kd_xy <= 0.0
        or self._config.attitude_kd_z <= 0.0
    ):
      raise ValueError("SE(3) attitude gains must be positive.")

    self._payload_body_id = self.mj_model.body("payload").id
    payload_joint_id = self.mj_model.joint("payload_root").id
    self._payload_qposadr = int(self.mj_model.jnt_qposadr[payload_joint_id])
    self._payload_qveladr = int(self.mj_model.jnt_dofadr[payload_joint_id])
    self._target_mocap_id = self.mj_model.body("target").mocapid[0]

    self._uav_body_ids = tuple(self.mj_model.body(name).id for name in _UAV_BODIES)
    self._uav_body_ids_arr = jp.array(self._uav_body_ids, dtype=jp.int32)
    self._gravity_mag = abs(float(self.mj_model.opt.gravity[2]))
    payload_mass = jp.array(
        self.mj_model.body_mass[self._payload_body_id], dtype=jp.float32
    )
    self._uav_masses = jp.array(
        [self.mj_model.body_mass[body_id] for body_id in self._uav_body_ids],
        dtype=jp.float32,
    )
    self._hover_force_nominal = self._gravity_mag * (
        self._uav_masses + payload_mass / self._num_uavs
    )
    self._uav_qposadr = tuple(
        int(self.mj_model.jnt_qposadr[self.mj_model.joint(name).id])
        for name in _UAV_ROOT_JOINTS
    )
    self._uav_qveladr = tuple(
        int(self.mj_model.jnt_dofadr[self.mj_model.joint(name).id])
        for name in _UAV_ROOT_JOINTS
    )
    self._uav_lin_vel_idx = jp.array(
        [[adr + 0, adr + 1, adr + 2] for adr in self._uav_qveladr],
        dtype=jp.int32,
    )
    self._uav_ang_vel_idx = jp.array(
        [[adr + 3, adr + 4, adr + 5] for adr in self._uav_qveladr],
        dtype=jp.int32,
    )

    motor_act_ids = []
    for i in range(1, self._num_uavs + 1):
      motor_act_ids.append([
          self.mj_model.actuator(f"uav_{i}_motor_{j}").id
          for j in range(1, self._num_motors_per_uav + 1)
      ])
    self._motor_actuator_ids = jp.array(motor_act_ids, dtype=jp.int32)
    self._motor_actuator_ids_flat = self._motor_actuator_ids.reshape((-1,))

    self._motor_thrust_min = jp.array(
        [
            [self.mj_model.actuator_ctrlrange[int(act_id), 0] for act_id in ids]
            for ids in motor_act_ids
        ],
        dtype=jp.float32,
    )
    self._motor_thrust_max = jp.array(
        [
            [self.mj_model.actuator_ctrlrange[int(act_id), 1] for act_id in ids]
            for ids in motor_act_ids
        ],
        dtype=jp.float32,
    )
    self._motor_thrust_scale = jp.maximum(
        jp.abs(self._motor_thrust_min), jp.abs(self._motor_thrust_max)
    )
    self._motor_omega_min = jp.sqrt(
        jp.maximum(self._motor_thrust_min, 0.0) / self._config.motor_thrust_coeff
    )
    self._motor_omega_max = jp.sqrt(
        jp.maximum(self._motor_thrust_max, 0.0) / self._config.motor_thrust_coeff
    )

    self._collective_thrust_ctrl_min = jp.full(
        (self._num_uavs,),
        self._config.collective_thrust_min,
        dtype=jp.float32,
    )
    self._collective_thrust_ctrl_max = jp.full(
        (self._num_uavs,),
        self._config.collective_thrust_max,
        dtype=jp.float32,
    )
    self._collective_thrust_ctrl_mid = 0.5 * (
        self._collective_thrust_ctrl_min + self._collective_thrust_ctrl_max
    )
    self._collective_thrust_ctrl_half_range = 0.5 * (
        self._collective_thrust_ctrl_max - self._collective_thrust_ctrl_min
    )
    self._collective_thrust_ctrl_scale = jp.maximum(
        jp.abs(self._collective_thrust_ctrl_min),
        jp.abs(self._collective_thrust_ctrl_max),
    )
    attitude_limit = self._config.attitude_limit_deg * jp.pi / 180.0
    commanded_attitude_limit = (
        self._config.commanded_attitude_limit_deg * jp.pi / 180.0
    )
    force_xy_limit = self._hover_force_nominal * jp.tan(commanded_attitude_limit)
    force_xy_limit = jp.minimum(
        force_xy_limit,
        self._config.collective_thrust_max * jp.sin(commanded_attitude_limit),
    )
    thrust_action_delta = jp.full(
        (self._num_uavs,),
        self._config.collective_thrust_action_delta,
        dtype=jp.float32,
    )
    force_z_mid = jp.clip(
        self._hover_force_nominal,
        self._config.collective_thrust_min,
        self._config.collective_thrust_max,
    )
    force_z_min = jp.clip(
        force_z_mid - thrust_action_delta,
        self._config.collective_thrust_min,
        self._config.collective_thrust_max,
    )
    force_z_max = jp.clip(
        force_z_mid + thrust_action_delta,
        self._config.collective_thrust_min,
        self._config.collective_thrust_max,
    )
    self._force_ctrl_min = jp.stack(
        [-force_xy_limit, -force_xy_limit, force_z_min], axis=1
    )
    self._force_ctrl_max = jp.stack(
        [force_xy_limit, force_xy_limit, force_z_max], axis=1
    )
    self._force_ctrl_mid = 0.5 * (self._force_ctrl_min + self._force_ctrl_max)
    self._force_ctrl_half_range = 0.5 * (
        self._force_ctrl_max - self._force_ctrl_min
    )
    self._force_ctrl_scale = jp.maximum(
        jp.abs(self._force_ctrl_min), jp.abs(self._force_ctrl_max)
    )

    self._yaw_ctrl_min = jp.full(
        (self._num_uavs,), -self._config.yaw_cmd_max, dtype=jp.float32
    )
    self._yaw_ctrl_max = jp.full(
        (self._num_uavs,), self._config.yaw_cmd_max, dtype=jp.float32
    )
    self._yaw_ctrl_mid = jp.zeros((self._num_uavs,), dtype=jp.float32)
    self._yaw_ctrl_half_range = jp.full(
        (self._num_uavs,), self._config.yaw_cmd_max, dtype=jp.float32
    )
    self._yaw_ctrl_scale = jp.maximum(
        jp.abs(self._yaw_ctrl_min), jp.abs(self._yaw_ctrl_max)
    )

    torque_limit = jp.array(
        [
            self._config.roll_pitch_torque_max,
            self._config.roll_pitch_torque_max,
            self._config.yaw_torque_max,
        ],
        dtype=jp.float32,
    )
    self._torque_ctrl_min = -jp.tile(torque_limit[None, :], (self._num_uavs, 1))
    self._torque_ctrl_max = jp.tile(torque_limit[None, :], (self._num_uavs, 1))
    self._torque_ctrl_mid = 0.5 * (self._torque_ctrl_min + self._torque_ctrl_max)
    self._torque_ctrl_half_range = 0.5 * (
        self._torque_ctrl_max - self._torque_ctrl_min
    )
    self._torque_ctrl_scale = jp.maximum(
        jp.abs(self._torque_ctrl_min), jp.abs(self._torque_ctrl_max)
    )

    self._motor_spin_signs = jp.array(_ROTOR_SPIN_SIGNS, dtype=jp.float32)
    self._yaw_moment_per_thrust = (
        self._config.motor_torque_coeff / self._config.motor_thrust_coeff
    )
    arm = jp.array(self._config.motor_arm_length, dtype=jp.float32)
    yaw_row = self._motor_spin_signs * self._yaw_moment_per_thrust
    self._allocation_matrix = jp.array(
        [
            [1.0, 1.0, 1.0, 1.0],
            [0.0, arm, 0.0, -arm],
            [-arm, 0.0, arm, 0.0],
            yaw_row,
        ],
        dtype=jp.float32,
    )
    self._allocation_inv = jp.linalg.inv(self._allocation_matrix)

    self._check_motor_actuator_gears(motor_act_ids)

    rope_angle = _RESET_ROPE_ANGLE_DEG * jp.pi / 180.0
    formation_radius = _RESET_ROPE_LENGTH * jp.sin(rope_angle)
    formation_height = _RESET_ROPE_LENGTH * jp.cos(rope_angle)
    self._formation_offsets = jp.array([
        [formation_radius, 0.0, formation_height],
        [-0.5 * formation_radius, 0.8660254 * formation_radius, formation_height],
        [-0.5 * formation_radius, -0.8660254 * formation_radius, formation_height],
    ])

    self._target_min = jp.array([
        self._config.target_min_x,
        self._config.target_min_y,
        self._config.target_min_z,
    ])
    self._target_max = jp.array([
        self._config.target_max_x,
        self._config.target_max_y,
        self._config.target_max_z,
    ])

    self._uav_pair_i = jp.array([0, 0, 1], dtype=jp.int32)
    self._uav_pair_j = jp.array([1, 2, 2], dtype=jp.int32)
    self._state_abs_threshold = float(self._config.state_abs_threshold)
    self._max_rope_angle = self._config.rope_angle_max_deg * jp.pi / 180.0
    self._attitude_limit = attitude_limit
    self._commanded_attitude_limit = commanded_attitude_limit
    self._attitude_soft_range = jp.maximum(
        self._attitude_limit - self._commanded_attitude_limit,
        5.0 * jp.pi / 180.0,
    )
    self._attitude_kp = jp.array(
        [
            self._config.attitude_kp_xy,
            self._config.attitude_kp_xy,
            self._config.attitude_kp_z,
        ],
        dtype=jp.float32,
    )
    self._attitude_kd = jp.array(
        [
            self._config.attitude_kd_xy,
            self._config.attitude_kd_xy,
            self._config.attitude_kd_z,
        ],
        dtype=jp.float32,
    )
    self._success_hold_steps = max(
        1, math.ceil(float(self._config.success_hold_time) / self.dt)
    )
    self._refine_window_steps = max(
        1, math.ceil(float(self._config.refine_window_time) / self.dt)
    )

  def _check_motor_actuator_gears(
      self, motor_act_ids: list[list[int]]
  ) -> None:
    expected_motor = jp.stack([
        jp.array([0.0, 0.0, 1.0, 0.0, 0.0, sign * self._yaw_moment_per_thrust])
        for sign in _ROTOR_SPIN_SIGNS
    ])

    motor_gears = jp.array([
        [self.mj_model.actuator_gear[int(act_id), :6] for act_id in ids]
        for ids in motor_act_ids
    ])

    motor_err = float(jp.max(jp.abs(motor_gears - expected_motor[None, :, :])))
    if motor_err > 1e-6:
      raise ValueError(
          "Unexpected rotor actuator gears. "
          f"motor_err={motor_err:.3e}"
      )

  def reset(self, rng: jax.Array) -> mjx_env.State:
    rng, rng_payload, rng_payload_vel, rng_target, rng_form_scale, rng_form_yaw = (
        jax.random.split(rng, 6)
    )

    qpos = jp.zeros(self.mjx_model.nq)
    qvel = jp.zeros(self.mjx_model.nv)

    payload_pos = jax.random.uniform(
        rng_payload,
        (3,),
        minval=jp.array([
            -self._config.payload_init_xy_range,
            -self._config.payload_init_xy_range,
            self._config.payload_init_z_min,
        ]),
        maxval=jp.array([
            self._config.payload_init_xy_range,
            self._config.payload_init_xy_range,
            self._config.payload_init_z_max,
        ]),
    )
    qpos = qpos.at[self._payload_qposadr : self._payload_qposadr + 3].set(payload_pos)
    qpos = qpos.at[self._payload_qposadr + 3 : self._payload_qposadr + 7].set(
        jp.array([1.0, 0.0, 0.0, 0.0])
    )
    qvel = qvel.at[self._payload_qveladr : self._payload_qveladr + 6].set(
        self._config.payload_init_vel_std * jax.random.normal(rng_payload_vel, (6,))
    )

    formation_scale = jax.random.uniform(
        rng_form_scale,
        (),
        minval=_RESET_FORMATION_SCALE_MIN,
        maxval=_RESET_FORMATION_SCALE_MAX,
    )
    yaw_jitter_max = _RESET_FORMATION_YAW_JITTER_DEG * jp.pi / 180.0
    formation_yaw = jax.random.uniform(
        rng_form_yaw, (), minval=-yaw_jitter_max, maxval=yaw_jitter_max
    )
    c_yaw = jp.cos(formation_yaw)
    s_yaw = jp.sin(formation_yaw)
    yaw_rot = jp.array([
        [c_yaw, -s_yaw, 0.0],
        [s_yaw, c_yaw, 0.0],
        [0.0, 0.0, 1.0],
    ])
    formation_offsets = (self._formation_offsets * formation_scale) @ yaw_rot.T

    for i in range(self._num_uavs):
      rng, rng_pos, rng_att, rng_yaw, rng_vel_lin, rng_vel_ang = jax.random.split(
          rng, 6
      )
      pos_jitter = jax.random.uniform(
          rng_pos,
          (3,),
          minval=jp.array([
              -self._config.uav_init_xy_jitter,
              -self._config.uav_init_xy_jitter,
              -self._config.uav_init_z_jitter,
          ]),
          maxval=jp.array([
              self._config.uav_init_xy_jitter,
              self._config.uav_init_xy_jitter,
              self._config.uav_init_z_jitter,
          ]),
      )
      rel_pos = formation_offsets[i] + pos_jitter
      rel_norm = jp.linalg.norm(rel_pos)
      rel_scale = jp.minimum(
          1.0, self._config.uav_init_rel_dist_max / (rel_norm + 1e-6)
      )
      uav_pos = payload_pos + rel_pos * rel_scale

      roll_pitch = jax.random.uniform(
          rng_att,
          (2,),
          minval=-self._config.uav_init_roll_pitch_max,
          maxval=self._config.uav_init_roll_pitch_max,
      )
      yaw = jax.random.uniform(rng_yaw, (), minval=-jp.pi, maxval=jp.pi)
      quat = _euler_to_quat(roll_pitch[0], roll_pitch[1], yaw)
      uav_vel = jp.concatenate([
          self._config.uav_init_lin_vel_std * jax.random.normal(rng_vel_lin, (3,)),
          self._config.uav_init_ang_vel_std * jax.random.normal(rng_vel_ang, (3,)),
      ])

      qpos_adr = self._uav_qposadr[i]
      qvel_adr = self._uav_qveladr[i]
      qpos = qpos.at[qpos_adr : qpos_adr + 3].set(uav_pos)
      qpos = qpos.at[qpos_adr + 3 : qpos_adr + 7].set(quat)
      qvel = qvel.at[qvel_adr : qvel_adr + 6].set(uav_vel)

    target_pos = jax.random.uniform(
        rng_target, (3,), minval=self._target_min, maxval=self._target_max
    )

    data = mjx_env.make_data(
        self.mj_model,
        qpos=qpos,
        qvel=qvel,
        impl=self.mjx_model.impl.value,
        nconmax=self._config.nconmax,
        njmax=self._config.njmax,
    )
    data = data.replace(
        mocap_pos=data.mocap_pos.at[self._target_mocap_id].set(target_pos)
    )
    data = mjx.forward(self.mjx_model, data)

    task = self._get_task_state(data)
    base_obs = self._get_base_obs(task)
    obs_hist = jp.tile(base_obs[None, :], (self._obs_history, 1))
    metrics = self._init_metrics(task)
    info = {
        "step_count": jp.zeros((), dtype=jp.int32),
        "obs_hist": obs_hist,
        "prev_pos_error": task["pos_error"],
        "prev_potential": task["potential"],
        "prev_collective_thrust_cmd": jp.zeros((self._num_uavs,)),
        "prev_torque_cmd": jp.zeros((self._num_uavs, 3)),
        "prev_motor_omega": jp.zeros((self._num_uavs, self._num_motors_per_uav)),
        "refine_steps_left": jp.zeros((), dtype=jp.int32),
        "success_hold_count": jp.zeros((), dtype=jp.int32),
    }

    reward_value, done = jp.zeros(2)
    obs = obs_hist.reshape((-1,))
    return mjx_env.State(data, obs, reward_value, done, metrics, info)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    time_penalty = jp.array(self._config.time_penalty, dtype=jp.float32)
    action = jp.clip(action, -1.0, 1.0).reshape((self._num_uavs, 4))
    ctrl_action, collective_thrust_cmd, torque_cmd, motor_omega, motor_thrust = (
        self._action_to_ctrl(action, state.data)
    )
    data = mjx_env.step(self.mjx_model, state.data, ctrl_action, self.n_substeps)

    task = self._get_task_state(data)
    reward_terms = self._get_reward_terms(
        task=task,
        collective_thrust_cmd=collective_thrust_cmd,
        torque_cmd=torque_cmd,
        motor_thrust=motor_thrust,
        info=state.info,
    )

    step_count = state.info["step_count"] + 1
    failure = self._get_failure_flags(data, task)
    stable = (
        (task["pos_error"] < self._config.delta_p)
        & (task["vel_error"] < self._config.delta_v)
        & (task["max_uav_omega"] < self._config.delta_omega)
        & (~failure["failure"])
    )
    success_hold_count = jp.where(
        stable,
        state.info["success_hold_count"] + 1,
        jp.zeros_like(state.info["success_hold_count"]),
    )
    refine_ready = stable & (success_hold_count >= self._success_hold_steps)
    refine_start = refine_ready & (state.info["refine_steps_left"] == 0)
    refine_continue = refine_ready & (state.info["refine_steps_left"] > 0)
    refine_active = refine_start | refine_continue
    refine_steps_left = jp.where(
        refine_start,
        jp.array(self._refine_window_steps, dtype=jp.int32),
        jp.where(
            refine_continue,
            jp.maximum(state.info["refine_steps_left"] - 1, 0),
            jp.zeros_like(state.info["refine_steps_left"]),
        ),
    )
    success = refine_continue & (state.info["refine_steps_left"] == 1)
    r_refine = jp.where(
        refine_active,
        self._config.w_refine
        * (
            jp.log(state.info["prev_pos_error"] + self._config.refine_log_epsilon)
            - jp.log(task["pos_error"] + self._config.refine_log_epsilon)
        ),
        0.0,
    )
    timeout = (step_count >= self._config.episode_length) & (~success) & (
        ~failure["failure"]
    )
    episode_terminal = success | failure["failure"] | timeout
    episode_time = step_count.astype(jp.float32) * self.dt

    success_reward = jp.where(success, self._config.success_reward, 0.0)
    failure_reward = jp.where(
        failure["failure"], -self._config.failure_penalty, 0.0
    )
    total_reward = (
        reward_terms["r_pbrs"]
        + reward_terms["r_progress_pos"]
        + reward_terms["r_track"]
        + r_refine
        + success_reward
        + failure_reward
        - time_penalty
        - reward_terms["r_omega"]
        - reward_terms["r_att"]
        - reward_terms["r_maxf"]
        - reward_terms["r_eng"]
        - reward_terms["r_delta_u"]
    )

    metrics = state.metrics
    metrics.update({
        "reward/pbrs": reward_terms["r_pbrs"],
        "reward/progress_pos": reward_terms["r_progress_pos"],
        "reward/track": reward_terms["r_track"],
        "reward/refine": r_refine,
        "reward/success": success_reward,
        "reward/failure": failure_reward,
        "reward/time": time_penalty,
        "reward/omega": reward_terms["r_omega"],
        "reward/attitude": reward_terms["r_att"],
        "reward/max_force": reward_terms["r_maxf"],
        "reward/energy": reward_terms["r_eng"],
        "reward/action_delta": reward_terms["r_delta_u"],
        "reward/total": total_reward,
        "task/pos_error": task["pos_error"],
        "task/vel_error": task["vel_error"],
        "task/max_uav_omega": task["max_uav_omega"],
        "task/max_motor_omega": jp.max(motor_omega),
        "task/max_rope_angle_deg": task["max_rope_angle"] * 180.0 / jp.pi,
        "task/min_uav_distance": task["min_uav_distance"],
        "error/terminal_pos_error": jp.where(
            episode_terminal, task["pos_error"], 0.0
        ),
        "error/success_arrival_time": jp.where(success, episode_time, 0.0),
        "error/success_arrival_steps": jp.where(
            success, step_count.astype(jp.float32), 0.0
        ),
        "error/success_terminal_pos_error": jp.where(
            success, task["pos_error"], 0.0
        ),
        "termination/success": success.astype(jp.float32),
        "termination/failure": failure["failure"].astype(jp.float32),
        "termination/timeout": timeout.astype(jp.float32),
        "phase/refine_active": refine_active.astype(jp.float32),
        "phase/refine_steps_left": refine_steps_left.astype(jp.float32),
        "done/success": success.astype(jp.float32),
        "done/failure": failure["failure"].astype(jp.float32),
        "done/timeout": timeout.astype(jp.float32),
        "done/failure_uav_collision": failure["uav_collision"].astype(jp.float32),
        "done/failure_uav_low": failure["uav_too_low"].astype(jp.float32),
        "done/failure_payload_low": failure["payload_too_low"].astype(jp.float32),
        "done/failure_rope_angle": failure["rope_angle_bad"].astype(jp.float32),
        "done/failure_attitude": failure["attitude_bad"].astype(jp.float32),
        "done/failure_oob": failure["out_of_bounds"].astype(jp.float32),
        "done/failure_numeric": failure["numeric"].astype(jp.float32),
    })

    info = state.info
    info["step_count"] = step_count
    base_obs = self._get_base_obs(task)
    obs_hist = jp.concatenate(
        [state.info["obs_hist"][1:], base_obs[None, :]], axis=0
    )
    info["obs_hist"] = obs_hist
    info["prev_pos_error"] = task["pos_error"]
    info["prev_potential"] = task["potential"]
    info["prev_collective_thrust_cmd"] = collective_thrust_cmd
    info["prev_torque_cmd"] = torque_cmd
    info["prev_motor_omega"] = motor_omega
    info["refine_steps_left"] = refine_steps_left
    info["success_hold_count"] = success_hold_count

    done = (success | failure["failure"] | timeout).astype(jp.float32)
    obs = obs_hist.reshape((-1,))
    return mjx_env.State(data, obs, total_reward, done, metrics, info)

  def _init_metrics(self, task: dict[str, jax.Array]) -> dict[str, jax.Array]:
    zero = jp.zeros(())
    return {
        "reward/pbrs": zero,
        "reward/progress_pos": zero,
        "reward/track": zero,
        "reward/refine": zero,
        "reward/success": zero,
        "reward/failure": zero,
        "reward/time": zero,
        "reward/omega": zero,
        "reward/attitude": zero,
        "reward/max_force": zero,
        "reward/energy": zero,
        "reward/action_delta": zero,
        "reward/total": zero,
        "task/pos_error": task["pos_error"],
        "task/vel_error": task["vel_error"],
        "task/max_uav_omega": task["max_uav_omega"],
        "task/max_motor_omega": zero,
        "task/max_rope_angle_deg": task["max_rope_angle"] * 180.0 / jp.pi,
        "task/min_uav_distance": task["min_uav_distance"],
        "error/terminal_pos_error": zero,
        "error/success_arrival_time": zero,
        "error/success_arrival_steps": zero,
        "error/success_terminal_pos_error": zero,
        "termination/success": zero,
        "termination/failure": zero,
        "termination/timeout": zero,
        "phase/refine_active": zero,
        "phase/refine_steps_left": zero,
        "done/success": zero,
        "done/failure": zero,
        "done/timeout": zero,
        "done/failure_uav_collision": zero,
        "done/failure_uav_low": zero,
        "done/failure_payload_low": zero,
        "done/failure_rope_angle": zero,
        "done/failure_attitude": zero,
        "done/failure_oob": zero,
        "done/failure_numeric": zero,
    }

  def _sanitize(self, value: jax.Array) -> jax.Array:
    value = jp.nan_to_num(
        value,
        nan=0.0,
        posinf=self._state_abs_threshold,
        neginf=-self._state_abs_threshold,
    )
    return jp.clip(value, -self._state_abs_threshold, self._state_abs_threshold)

  def _rho(self, x: jax.Array) -> jax.Array:
    eps = self._config.pbrs_epsilon
    return jp.sqrt(jp.square(x) + eps * eps) - eps

  def _get_task_state(self, data: mjx.Data) -> dict[str, jax.Array]:
    payload_pos = self._sanitize(data.xpos[self._payload_body_id])
    payload_vel = self._sanitize(
        data.qvel[self._payload_qveladr : self._payload_qveladr + 3]
    )
    target_pos = self._sanitize(data.mocap_pos[self._target_mocap_id])
    uav_pos = self._sanitize(data.xpos[self._uav_body_ids_arr])
    uav_vel = self._sanitize(data.qvel[self._uav_lin_vel_idx])
    uav_ang_vel = self._sanitize(data.qvel[self._uav_ang_vel_idx])
    uav_rot = self._sanitize(data.xmat[self._uav_body_ids_arr])
    uav_quat = self._sanitize(
        jp.stack([
            data.qpos[qpos_adr + 3 : qpos_adr + 7] for qpos_adr in self._uav_qposadr
        ])
    )

    roll, pitch = _rotation_to_roll_pitch(uav_rot)
    pos_error = jp.linalg.norm(payload_pos - target_pos)
    vel_error = jp.linalg.norm(payload_vel)
    uav_omega_norm = jp.linalg.norm(uav_ang_vel, axis=1)
    max_uav_omega = jp.max(uav_omega_norm)
    if self._num_uavs > 1:
      pairwise_dists = jp.linalg.norm(
          uav_pos[self._uav_pair_i] - uav_pos[self._uav_pair_j], axis=1
      )
      min_uav_distance = jp.min(pairwise_dists)
    else:
      min_uav_distance = jp.array(jp.inf, dtype=payload_pos.dtype)

    rope_vec = uav_pos - payload_pos[None, :]
    rope_len = jp.linalg.norm(rope_vec, axis=1)
    rope_dir = rope_vec / (rope_len[:, None] + 1e-6)
    rope_angles = jp.arccos(jp.clip(rope_dir[:, 2], -1.0, 1.0))
    max_rope_angle = jp.max(rope_angles)

    potential = -self._config.w_p * self._rho(pos_error) - self._config.w_v * self._rho(
        vel_error
    )

    return {
        "payload_pos": payload_pos,
        "payload_vel": payload_vel,
        "target_pos": target_pos,
        "uav_pos": uav_pos,
        "uav_vel": uav_vel,
        "uav_ang_vel": uav_ang_vel,
        "uav_quat": uav_quat,
        "roll": roll,
        "pitch": pitch,
        "pos_error": pos_error,
        "vel_error": vel_error,
        "uav_omega_norm": uav_omega_norm,
        "max_uav_omega": max_uav_omega,
        "min_uav_distance": min_uav_distance,
        "max_rope_angle": max_rope_angle,
        "potential": potential,
    }

  def _get_base_obs(self, task: dict[str, jax.Array]) -> jax.Array:
    return jp.concatenate([
        task["target_pos"] - task["payload_pos"],
        task["payload_vel"],
        (task["uav_pos"] - task["payload_pos"][None, :]).reshape((-1,)),
        task["uav_vel"].reshape((-1,)),
        task["uav_quat"].reshape((-1,)),
        task["uav_ang_vel"].reshape((-1,)),
    ])

  def _action_to_ctrl(
      self, action: jax.Array, data: mjx.Data
  ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    force_cmd = self._force_ctrl_mid + action[:, :3] * self._force_ctrl_half_range
    force_cmd = jp.clip(force_cmd, self._force_ctrl_min, self._force_ctrl_max)
    yaw_cmd = self._yaw_ctrl_mid + action[:, 3] * self._yaw_ctrl_half_range
    yaw_cmd = jp.clip(yaw_cmd, self._yaw_ctrl_min, self._yaw_ctrl_max)

    uav_rot = self._sanitize(data.xmat[self._uav_body_ids_arr])
    uav_ang_vel = self._sanitize(data.qvel[self._uav_ang_vel_idx])
    desired_rot = self._compute_desired_attitude(force_cmd, yaw_cmd)
    rot_err_mat = (
        jp.matmul(jp.swapaxes(desired_rot, -1, -2), uav_rot)
        - jp.matmul(jp.swapaxes(uav_rot, -1, -2), desired_rot)
    )
    rot_err = 0.5 * _vee_map(rot_err_mat)
    torque_cmd = -self._attitude_kp * rot_err - self._attitude_kd * uav_ang_vel
    torque_cmd = jp.clip(torque_cmd, self._torque_ctrl_min, self._torque_ctrl_max)
    collective_thrust_cmd = jp.linalg.norm(force_cmd, axis=1)
    collective_thrust_cmd = jp.clip(
        collective_thrust_cmd,
        self._collective_thrust_ctrl_min,
        self._collective_thrust_ctrl_max,
    )

    desired_wrench = jp.concatenate(
        [collective_thrust_cmd[:, None], torque_cmd], axis=1
    )
    motor_thrust = desired_wrench @ self._allocation_inv.T
    motor_thrust = jp.clip(
        motor_thrust, self._motor_thrust_min, self._motor_thrust_max
    )
    motor_omega = jp.sqrt(
        jp.maximum(motor_thrust, 0.0) / self._config.motor_thrust_coeff
    )
    motor_omega = jp.clip(motor_omega, self._motor_omega_min, self._motor_omega_max)
    motor_thrust = self._config.motor_thrust_coeff * jp.square(motor_omega)
    applied_wrench = motor_thrust @ self._allocation_matrix.T
    collective_thrust_cmd = applied_wrench[:, 0]
    torque_cmd = applied_wrench[:, 1:]

    ctrl_action = jp.zeros((self.mjx_model.nu,), dtype=jp.float32)
    ctrl_action = ctrl_action.at[self._motor_actuator_ids_flat].set(
        motor_thrust.reshape((-1,))
    )
    return ctrl_action, collective_thrust_cmd, torque_cmd, motor_omega, motor_thrust

  def _compute_desired_attitude(
      self, force_cmd: jax.Array, yaw_cmd: jax.Array
  ) -> jax.Array:
    b3_des, _ = _safe_normalize(
        force_cmd,
        jp.array([0.0, 0.0, 1.0], dtype=force_cmd.dtype),
    )
    yaw_heading = jp.stack(
        [jp.cos(yaw_cmd), jp.sin(yaw_cmd), jp.zeros_like(yaw_cmd)], axis=1
    )
    b2_des_raw = jp.cross(b3_des, yaw_heading)

    fallback_heading = jp.where(
        (jp.abs(b3_des[:, 0]) < 0.9)[:, None],
        jp.array([1.0, 0.0, 0.0], dtype=force_cmd.dtype),
        jp.array([0.0, 1.0, 0.0], dtype=force_cmd.dtype),
    )
    b2_des_fallback = jp.cross(b3_des, fallback_heading)
    b2_des_raw_norm = jp.linalg.norm(b2_des_raw, axis=1, keepdims=True)
    b2_des, _ = _safe_normalize(
        jp.where(b2_des_raw_norm > 1e-6, b2_des_raw, b2_des_fallback),
        jp.array([0.0, 1.0, 0.0], dtype=force_cmd.dtype),
    )
    b1_des, _ = _safe_normalize(
        jp.cross(b2_des, b3_des),
        jp.array([1.0, 0.0, 0.0], dtype=force_cmd.dtype),
    )
    return jp.stack([b1_des, b2_des, b3_des], axis=-1)

  def _get_reward_terms(
      self,
      task: dict[str, jax.Array],
      collective_thrust_cmd: jax.Array,
      torque_cmd: jax.Array,
      motor_thrust: jax.Array,
      info: dict[str, Any],
  ) -> dict[str, jax.Array]:
    thrust_util = jp.mean(
        jp.square(motor_thrust / (self._motor_thrust_scale + 1e-6)), axis=1
    )
    torque_util = jp.mean(
        jp.square(torque_cmd / (self._torque_ctrl_scale + 1e-6)), axis=1
    )
    has_prev_action = info["step_count"] > 0

    delta_collective_thrust = (
        collective_thrust_cmd - info["prev_collective_thrust_cmd"]
    )
    delta_torque = torque_cmd - info["prev_torque_cmd"]
    delta_collective_thrust_util = jp.square(
        delta_collective_thrust / (self._collective_thrust_ctrl_scale + 1e-6)
    )
    delta_torque_util = jp.mean(
        jp.square(delta_torque / (self._torque_ctrl_scale + 1e-6)), axis=1
    )
    omega_excess = jp.clip(task["uav_omega_norm"] - 0.5 * self._config.delta_omega, 0.0)
    omega_util = jp.square(omega_excess / (self._config.delta_omega + 1e-6))
    roll_excess = jp.clip(
        jp.abs(task["roll"]) - self._commanded_attitude_limit, 0.0
    )
    pitch_excess = jp.clip(
        jp.abs(task["pitch"]) - self._commanded_attitude_limit, 0.0
    )
    attitude_util = jp.square(roll_excess / (self._attitude_soft_range + 1e-6)) + jp.square(
        pitch_excess / (self._attitude_soft_range + 1e-6)
    )
    pos_gate = jp.exp(
        -self._config.track_secondary_pos_gate_decay * task["pos_error"]
    )
    pos_progress = jp.clip(
        info["prev_pos_error"] - task["pos_error"],
        -self._config.progress_pos_clip,
        self._config.progress_pos_clip,
    )
    r_track = (
        self._config.w_track_pos
        * jp.exp(-self._config.track_pos_decay * task["pos_error"])
        + pos_gate
        * (
            self._config.w_track_vel
            * jp.exp(-self._config.track_vel_decay * task["vel_error"])
            + self._config.w_track_rope
            * jp.exp(-self._config.track_rope_decay * task["max_rope_angle"])
        )
    )
    return {
        "r_pbrs": task["potential"] - info["prev_potential"],
        "r_progress_pos": self._config.w_progress_pos * pos_progress,
        "r_track": r_track,
        "r_omega": self._config.w_omega * jp.mean(omega_util),
        "r_att": self._config.w_att * jp.mean(attitude_util),
        "r_maxf": self._config.w_maxf * jp.max(thrust_util),
        "r_eng": self._config.w_f * jp.mean(thrust_util)
        + self._config.w_tau * jp.mean(torque_util),
        "r_delta_u": jp.where(
            has_prev_action,
            self._config.w_delta_f * jp.mean(delta_collective_thrust_util)
            + self._config.w_delta_tau * jp.mean(delta_torque_util),
            0.0,
        ),
    }

  def _get_failure_flags(
      self, data: mjx.Data, task: dict[str, jax.Array]
  ) -> dict[str, jax.Array]:
    if self._num_uavs > 1:
      pairwise_dists = jp.linalg.norm(
          task["uav_pos"][self._uav_pair_i] - task["uav_pos"][self._uav_pair_j],
          axis=1,
      )
      uav_collision = pairwise_dists.min() < self._config.uav_collision_distance
    else:
      uav_collision = jp.array(False)

    uav_too_low = jp.min(task["uav_pos"][:, 2]) < self._config.min_uav_z
    payload_too_low = task["payload_pos"][2] < self._config.min_payload_z
    rope_angle_bad = task["max_rope_angle"] > self._max_rope_angle
    attitude_bad = (
        (jp.abs(task["roll"]) > self._attitude_limit)
        | (jp.abs(task["pitch"]) > self._attitude_limit)
    ).any()
    out_of_bounds = (
        (jp.abs(task["payload_pos"]) > self._config.world_bound).any()
        | (jp.abs(task["uav_pos"]) > self._config.world_bound).any()
    )
    numeric = (
        (~jp.isfinite(data.qpos)).any()
        | (~jp.isfinite(data.qvel)).any()
        | (jp.abs(data.qpos) > self._config.state_abs_threshold).any()
        | (jp.abs(data.qvel) > self._config.state_abs_threshold).any()
    )
    failure = (
        uav_collision
        | uav_too_low
        | payload_too_low
        | rope_angle_bad
        | attitude_bad
        | out_of_bounds
        | numeric
    )
    return {
        "failure": failure,
        "uav_collision": uav_collision,
        "uav_too_low": uav_too_low,
        "payload_too_low": payload_too_low,
        "rope_angle_bad": rope_angle_bad,
        "attitude_bad": attitude_bad,
        "out_of_bounds": out_of_bounds,
        "numeric": numeric,
    }

  @property
  def xml_path(self) -> str:
    return self._xml_path

  @property
  def action_size(self) -> int:
    return self._action_size

  @property
  def mj_model(self) -> mujoco.MjModel:
    return self._mj_model

  @property
  def mjx_model(self) -> mjx.Model:
    return self._mjx_model
