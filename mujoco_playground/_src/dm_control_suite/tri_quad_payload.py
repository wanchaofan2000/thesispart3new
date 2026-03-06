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
      # PBRS reward.
      gamma_pbrs=0.99,
      pbrs_epsilon=0.05,
      w_p=3.0,
      w_v=0.5,
      # Success / failure.
      delta_p=0.12,
      delta_v=0.15,
      delta_omega=0.60,
      success_hold_time=1.0,
      refine_window_time=0.5,
      success_reward=10.0,
      failure_penalty=10.0,
      time_penalty=0.01,
      # Penalties.
      w_refine=1.0,
      w_omega=0.01,
      w_att=0.20,
      w_maxf=0.002,
      w_f=0.001,
      w_tau=0.01,
      w_delta_f=0.002,
      w_delta_tau=0.02,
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


class Hover(mjx_env.MjxEnv):
  """Centralized tri-UAV payload task with direct force and torque control."""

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
    self._mjx_model = mjx.put_model(self._mj_model, impl=self._config.impl)
    self._post_init()

  def _post_init(self) -> None:
    self._num_uavs = len(_UAV_BODIES)
    self._action_size = self._num_uavs * 6
    self._obs_history = int(self._config.obs_history)
    if self._obs_history < 1:
      raise ValueError("obs_history must be at least 1.")

    self._payload_body_id = self.mj_model.body("payload").id
    payload_joint_id = self.mj_model.joint("payload_root").id
    self._payload_qposadr = int(self.mj_model.jnt_qposadr[payload_joint_id])
    self._payload_qveladr = int(self.mj_model.jnt_dofadr[payload_joint_id])
    self._target_mocap_id = self.mj_model.body("target").mocapid[0]

    self._uav_body_ids = tuple(self.mj_model.body(name).id for name in _UAV_BODIES)
    self._uav_body_ids_arr = jp.array(self._uav_body_ids, dtype=jp.int32)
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

    force_act_ids = []
    torque_act_ids = []
    for i in range(1, self._num_uavs + 1):
      force_act_ids.append([
          self.mj_model.actuator(f"uav_{i}_fx").id,
          self.mj_model.actuator(f"uav_{i}_fy").id,
          self.mj_model.actuator(f"uav_{i}_fz").id,
      ])
      torque_act_ids.append([
          self.mj_model.actuator(f"uav_{i}_tx").id,
          self.mj_model.actuator(f"uav_{i}_ty").id,
          self.mj_model.actuator(f"uav_{i}_tz").id,
      ])
    self._force_actuator_ids = jp.array(force_act_ids, dtype=jp.int32)
    self._torque_actuator_ids = jp.array(torque_act_ids, dtype=jp.int32)
    self._force_actuator_ids_flat = self._force_actuator_ids.reshape((-1,))
    self._torque_actuator_ids_flat = self._torque_actuator_ids.reshape((-1,))

    self._force_ctrl_min = jp.array(
        [
            [self.mj_model.actuator_ctrlrange[int(act_id), 0] for act_id in ids]
            for ids in force_act_ids
        ],
        dtype=jp.float32,
    )
    self._force_ctrl_max = jp.array(
        [
            [self.mj_model.actuator_ctrlrange[int(act_id), 1] for act_id in ids]
            for ids in force_act_ids
        ],
        dtype=jp.float32,
    )
    self._torque_ctrl_min = jp.array(
        [
            [self.mj_model.actuator_ctrlrange[int(act_id), 0] for act_id in ids]
            for ids in torque_act_ids
        ],
        dtype=jp.float32,
    )
    self._torque_ctrl_max = jp.array(
        [
            [self.mj_model.actuator_ctrlrange[int(act_id), 1] for act_id in ids]
            for ids in torque_act_ids
        ],
        dtype=jp.float32,
    )
    self._force_ctrl_mid = 0.5 * (self._force_ctrl_min + self._force_ctrl_max)
    self._force_ctrl_half_range = 0.5 * (
        self._force_ctrl_max - self._force_ctrl_min
    )
    self._torque_ctrl_mid = 0.5 * (self._torque_ctrl_min + self._torque_ctrl_max)
    self._torque_ctrl_half_range = 0.5 * (
        self._torque_ctrl_max - self._torque_ctrl_min
    )
    self._force_ctrl_scale = jp.maximum(
        jp.abs(self._force_ctrl_min), jp.abs(self._force_ctrl_max)
    )
    self._torque_ctrl_scale = jp.maximum(
        jp.abs(self._torque_ctrl_min), jp.abs(self._torque_ctrl_max)
    )

    self._check_direct_actuator_gears(force_act_ids, torque_act_ids)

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
    self._attitude_limit = self._config.attitude_limit_deg * jp.pi / 180.0
    self._success_hold_steps = max(
        1, math.ceil(float(self._config.success_hold_time) / self.dt)
    )
    self._refine_window_steps = max(
        1, math.ceil(float(self._config.refine_window_time) / self.dt)
    )

  def _check_direct_actuator_gears(
      self,
      force_act_ids: list[list[int]],
      torque_act_ids: list[list[int]],
  ) -> None:
    expected_force = jp.array([
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
    ])
    expected_torque = jp.array([
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    ])

    force_gears = jp.array([
        [self.mj_model.actuator_gear[int(act_id), :6] for act_id in ids]
        for ids in force_act_ids
    ])
    torque_gears = jp.array([
        [self.mj_model.actuator_gear[int(act_id), :6] for act_id in ids]
        for ids in torque_act_ids
    ])

    force_err = float(jp.max(jp.abs(force_gears - expected_force[None, :, :])))
    torque_err = float(jp.max(jp.abs(torque_gears - expected_torque[None, :, :])))
    if force_err > 1e-6 or torque_err > 1e-6:
      raise ValueError(
          "Unexpected direct-control actuator gears. "
          f"force_err={force_err:.3e}, torque_err={torque_err:.3e}"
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
        "prev_force_cmd": jp.zeros((self._num_uavs, 3)),
        "prev_torque_cmd": jp.zeros((self._num_uavs, 3)),
        "refine_steps_left": jp.zeros((), dtype=jp.int32),
        "success_hold_count": jp.zeros((), dtype=jp.int32),
    }

    reward_value, done = jp.zeros(2)
    obs = obs_hist.reshape((-1,))
    return mjx_env.State(data, obs, reward_value, done, metrics, info)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    time_penalty = jp.array(self._config.time_penalty, dtype=jp.float32)
    action = jp.clip(action, -1.0, 1.0).reshape((self._num_uavs, 6))
    ctrl_action, force_cmd, torque_cmd = self._action_to_ctrl(action)
    data = mjx_env.step(self.mjx_model, state.data, ctrl_action, self.n_substeps)

    task = self._get_task_state(data)
    reward_terms = self._get_reward_terms(
        task=task,
        force_cmd=force_cmd,
        torque_cmd=torque_cmd,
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

    success_reward = jp.where(success, self._config.success_reward, 0.0)
    failure_reward = jp.where(
        failure["failure"], -self._config.failure_penalty, 0.0
    )
    total_reward = (
        reward_terms["r_pbrs"]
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
        "task/max_rope_angle_deg": task["max_rope_angle"] * 180.0 / jp.pi,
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
    info["prev_force_cmd"] = force_cmd
    info["prev_torque_cmd"] = torque_cmd
    info["refine_steps_left"] = refine_steps_left
    info["success_hold_count"] = success_hold_count

    done = (success | failure["failure"] | timeout).astype(jp.float32)
    obs = obs_hist.reshape((-1,))
    return mjx_env.State(data, obs, total_reward, done, metrics, info)

  def _init_metrics(self, task: dict[str, jax.Array]) -> dict[str, jax.Array]:
    zero = jp.zeros(())
    return {
        "reward/pbrs": zero,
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
        "task/max_rope_angle_deg": task["max_rope_angle"] * 180.0 / jp.pi,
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
      self, action: jax.Array
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    force_cmd = self._force_ctrl_mid + action[:, :3] * self._force_ctrl_half_range
    torque_cmd = self._torque_ctrl_mid + action[:, 3:] * self._torque_ctrl_half_range
    force_cmd = jp.clip(force_cmd, self._force_ctrl_min, self._force_ctrl_max)
    torque_cmd = jp.clip(torque_cmd, self._torque_ctrl_min, self._torque_ctrl_max)

    ctrl_action = jp.zeros((self.mjx_model.nu,), dtype=jp.float32)
    ctrl_action = ctrl_action.at[self._force_actuator_ids_flat].set(
        force_cmd.reshape((-1,))
    )
    ctrl_action = ctrl_action.at[self._torque_actuator_ids_flat].set(
        torque_cmd.reshape((-1,))
    )
    return ctrl_action, force_cmd, torque_cmd

  def _get_reward_terms(
      self,
      task: dict[str, jax.Array],
      force_cmd: jax.Array,
      torque_cmd: jax.Array,
      info: dict[str, Any],
  ) -> dict[str, jax.Array]:
    force_util = jp.mean(
        jp.square(force_cmd / (self._force_ctrl_scale + 1e-6)), axis=1
    )
    torque_util = jp.mean(
        jp.square(torque_cmd / (self._torque_ctrl_scale + 1e-6)), axis=1
    )
    has_prev_action = info["step_count"] > 0

    delta_force = force_cmd - info["prev_force_cmd"]
    delta_torque = torque_cmd - info["prev_torque_cmd"]
    delta_force_util = jp.mean(
        jp.square(delta_force / (self._force_ctrl_scale + 1e-6)), axis=1
    )
    delta_torque_util = jp.mean(
        jp.square(delta_torque / (self._torque_ctrl_scale + 1e-6)), axis=1
    )
    omega_util = jp.square(task["uav_omega_norm"] / (self._config.delta_omega + 1e-6))
    attitude_util = jp.square(task["roll"] / (self._attitude_limit + 1e-6)) + jp.square(
        task["pitch"] / (self._attitude_limit + 1e-6)
    )
    return {
        "r_pbrs": self._config.gamma_pbrs * task["potential"]
        - info["prev_potential"],
        "r_omega": self._config.w_omega * jp.mean(omega_util),
        "r_att": self._config.w_att * jp.mean(attitude_util),
        "r_maxf": self._config.w_maxf * jp.max(force_util),
        "r_eng": self._config.w_f * jp.mean(force_util)
        + self._config.w_tau * jp.mean(torque_util),
        "r_delta_u": jp.where(
            has_prev_action,
            self._config.w_delta_f * jp.mean(delta_force_util)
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
