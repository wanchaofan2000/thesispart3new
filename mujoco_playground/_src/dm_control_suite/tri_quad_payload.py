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
"""Three-quadrotor cooperative payload hover-tracking environment."""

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
_ROPE_NAMES = ("rope_1", "rope_2", "rope_3")


def default_config() -> config_dict.ConfigDict:
  return config_dict.create(
      ctrl_dt=0.02,
      sim_dt=0.004,
      # 20.0 s horizon.
      episode_length=1000,
      action_repeat=1,
      vision=False,
      impl="jax",
      nconmax=0,
      njmax=64,
      obs_history=3,
      # Direct action: [linear acceleration, body angular velocity].
      acc_cmd_limit=6.0,
      body_rate_cmd_limit=3.0,
      omega_track_gain=3.0,
      action_tanh_gain=1.25,
      action_smooth=0.20,
      acc_cmd_slew_limit=0.80,
      body_rate_cmd_slew_limit=0.60,
      # Nominal tripod geometry around payload.
      formation_rope_length=0.78,
      formation_rope_angle_deg=30.0,  # pi/6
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
      formation_scale_min=0.90,
      formation_scale_max=1.12,
      formation_yaw_jitter_deg=20.0,
      uav_init_rel_dist_max=0.89,
      # Reward.
      alpha_p=1.5,
      gamma_pbrs=0.99,
      w_p=3.0,
      v0=1.0,
      w_v=0.10,
      s0=0.02,
      w_s=0.06,
      w_u=0.02,
      w_du=0.005,
      d_gate=0.8,
      g_min=0.15,
      w_t=0.005,
      w_hover=0.20,
      d_hover=0.4,
      hover_form_ref=0.35,
      hover_vel_ref=1.20,
      hover_rate_ref=3.00,
      hover_tilt_ref=0.25,
      w_pos=0.10,
      pos_k=3.0,
      # Terminal stability shaping.
      terminal_stabilize_gate_dist=0.6,
      rope_angle_target_deg=30.0,  # pi/6
      rope_angle_tol_deg=8.0,
      w_rope_angle=0.01,
      rope_nominal_length=0.82,
      w_rope_stretch=0.005,
      uav_tilt_ref_deg=12.0,
      w_uav_tilt=0.008,
      uav_rate_ref=1.8,
      w_uav_rate=0.004,
      # Success / terminal reward.
      eps_p=0.12,
      eps_v=0.15,
      eps_s=0.015,
      success_hold_steps=25,
      success_reward=5.0,
      failure_reward=-5.0,
      failure_penalty_ramp_steps=200,
      failure_penalty_min_scale=0.20,
      timeout_penalty_per_sec=0.2,
      # Termination thresholds.
      min_uav_z=0.1,
      min_payload_z=0.1,
      rope_uav_cos_min=0.0,
      rope_payload_cos_min=0.0,
      rope_collision_threshold=0.10,
      uav_collision_threshold=0.4,
      world_bound=5.0,
      target_far_threshold=2.0,
      state_abs_threshold=1e3,
      rope_num_samples=6,
      rope_sample_alpha_min=0.20,
      rope_sample_alpha_max=0.85,
      fail_grace_steps=40,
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


class Hover(mjx_env.MjxEnv):
  """Centralized PPO task for tri-UAV payload hover and tracking."""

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

    self._uav_mass = jp.array(
        [self.mj_model.body_mass[body_id] for body_id in self._uav_body_ids],
        dtype=jp.float32,
    )
    self._uav_inertia = jp.array(
        [self.mj_model.body_inertia[body_id] for body_id in self._uav_body_ids],
        dtype=jp.float32,
    )

    self._rope_ids_arr = jp.array(
        [self.mj_model.tendon(name).id for name in _ROPE_NAMES], dtype=jp.int32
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
    self._force_ctrl_scale = jp.maximum(
        jp.abs(self._force_ctrl_min), jp.abs(self._force_ctrl_max)
    )
    self._torque_ctrl_scale = jp.maximum(
        jp.abs(self._torque_ctrl_min), jp.abs(self._torque_ctrl_max)
    )

    self._check_direct_actuator_gears(force_act_ids, torque_act_ids)

    self._uav_pair_i = jp.array([0, 0, 1], dtype=jp.int32)
    self._uav_pair_j = jp.array([1, 2, 2], dtype=jp.int32)

    rope_angle = self._config.formation_rope_angle_deg * jp.pi / 180.0
    formation_radius = self._config.formation_rope_length * jp.sin(rope_angle)
    formation_height = self._config.formation_rope_length * jp.cos(rope_angle)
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

    self._gravity = jp.array(self.mj_model.opt.gravity, dtype=jp.float32)
    self._world_up = jp.array([0.0, 0.0, 1.0], dtype=jp.float32)

    rope_num_samples = max(int(self._config.rope_num_samples), 2)
    rope_alpha_min = float(self._config.rope_sample_alpha_min)
    rope_alpha_max = float(self._config.rope_sample_alpha_max)
    if rope_alpha_min >= rope_alpha_max:
      raise ValueError(
          "rope_sample_alpha_min must be smaller than rope_sample_alpha_max."
      )
    self._rope_alphas = jp.linspace(rope_alpha_min, rope_alpha_max, rope_num_samples)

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
    payload_xy_range = self._config.payload_init_xy_range
    payload_z_min = self._config.payload_init_z_min
    payload_z_max = self._config.payload_init_z_max
    payload_vel_std = self._config.payload_init_vel_std
    uav_xy_jitter = self._config.uav_init_xy_jitter
    uav_z_jitter = self._config.uav_init_z_jitter
    uav_roll_pitch_max = self._config.uav_init_roll_pitch_max
    uav_lin_vel_std = self._config.uav_init_lin_vel_std
    uav_ang_vel_std = self._config.uav_init_ang_vel_std
    formation_scale = jax.random.uniform(
        rng_form_scale,
        (),
        minval=self._config.formation_scale_min,
        maxval=self._config.formation_scale_max,
    )
    yaw_jitter_max = self._config.formation_yaw_jitter_deg * jp.pi / 180.0
    formation_yaw = jax.random.uniform(
        rng_form_yaw, (), minval=-yaw_jitter_max, maxval=yaw_jitter_max
    )

    payload_pos = jax.random.uniform(
        rng_payload,
        (3,),
        minval=jp.array([-payload_xy_range, -payload_xy_range, payload_z_min]),
        maxval=jp.array([payload_xy_range, payload_xy_range, payload_z_max]),
    )
    qpos = qpos.at[self._payload_qposadr : self._payload_qposadr + 3].set(payload_pos)
    qpos = qpos.at[self._payload_qposadr + 3 : self._payload_qposadr + 7].set(
        jp.array([1.0, 0.0, 0.0, 0.0])
    )
    qvel = qvel.at[self._payload_qveladr : self._payload_qveladr + 6].set(
        payload_vel_std * jax.random.normal(rng_payload_vel, (6,))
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
          minval=jp.array([-uav_xy_jitter, -uav_xy_jitter, -uav_z_jitter]),
          maxval=jp.array([uav_xy_jitter, uav_xy_jitter, uav_z_jitter]),
      )
      rel_pos = formation_offsets[i] + pos_jitter
      rel_norm = jp.linalg.norm(rel_pos)
      rel_scale = jp.minimum(
          1.0, self._config.uav_init_rel_dist_max / (rel_norm + 1e-6)
      )
      rel_pos = rel_pos * rel_scale
      uav_pos = payload_pos + rel_pos
      roll_pitch = jax.random.uniform(
          rng_att, (2,), minval=-uav_roll_pitch_max, maxval=uav_roll_pitch_max
      )
      yaw = jax.random.uniform(rng_yaw, (), minval=-jp.pi, maxval=jp.pi)
      quat = _euler_to_quat(roll_pitch[0], roll_pitch[1], yaw)
      uav_vel = jp.concatenate([
          uav_lin_vel_std * jax.random.normal(rng_vel_lin, (3,)),
          uav_ang_vel_std * jax.random.normal(rng_vel_ang, (3,)),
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

    base_obs = self._get_base_obs(data)
    obs_hist = jp.tile(base_obs[None, :], (self._config.obs_history, 1))

    payload_pos = data.xpos[self._payload_body_id]
    uav_pos = data.xpos[self._uav_body_ids_arr]
    target_dist = jp.linalg.norm(data.mocap_pos[self._target_mocap_id] - payload_pos)
    rope_vec = uav_pos - payload_pos[None, :]
    rope_dir = rope_vec / (jp.linalg.norm(rope_vec, axis=1, keepdims=True) + 1e-6)

    metrics = {
        "reward/total": jp.zeros(()),
        "reward/prog": jp.zeros(()),
        "reward/stabilize": jp.zeros(()),
        "reward/terminal": jp.zeros(()),
        "task/target_dist": target_dist,
        "task/rope_angle_deg": jp.zeros(()),
        "task/uav_tilt_deg": jp.zeros(()),
        "ctrl/action_rms": jp.zeros(()),
        "done/success": jp.zeros(()),
        "done/timeout": jp.zeros(()),
        "done/failure": jp.zeros(()),
    }
    info = {
        "rng": rng,
        "step_count": jp.zeros((), dtype=jp.int32),
        "obs_hist": obs_hist,
        "prev_action": jp.zeros((self._num_uavs, 6)),
        "prev_acc_cmd": jp.zeros((self._num_uavs, 3)),
        "prev_body_rate_cmd": jp.zeros((self._num_uavs, 3)),
        "prev_dist": target_dist,
        "prev_rope_dir": rope_dir,
        "prev_u_tilde": jp.zeros((self._num_uavs, 6)),
        "success_hold_count": jp.zeros((), dtype=jp.int32),
    }

    reward_value, done = jp.zeros(2)
    obs = obs_hist.reshape((-1,))
    return mjx_env.State(data, obs, reward_value, done, metrics, info)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    action = action.reshape((self._num_uavs, 6))
    action_squashed = jp.tanh(self._config.action_tanh_gain * action)
    action_filtered = (
        (1.0 - self._config.action_smooth) * state.info["prev_action"]
        + self._config.action_smooth * action_squashed
    )
    acc_cmd_raw = action_filtered[:, :3] * self._config.acc_cmd_limit
    body_rate_cmd_raw = action_filtered[:, 3:] * self._config.body_rate_cmd_limit

    acc_cmd_delta = jp.clip(
        acc_cmd_raw - state.info["prev_acc_cmd"],
        -self._config.acc_cmd_slew_limit,
        self._config.acc_cmd_slew_limit,
    )
    body_rate_cmd_delta = jp.clip(
        body_rate_cmd_raw - state.info["prev_body_rate_cmd"],
        -self._config.body_rate_cmd_slew_limit,
        self._config.body_rate_cmd_slew_limit,
    )
    acc_cmd = state.info["prev_acc_cmd"] + acc_cmd_delta
    body_rate_cmd = state.info["prev_body_rate_cmd"] + body_rate_cmd_delta

    ctrl_action, force_cmd, torque_cmd = self._action_to_ctrl(
        state.data,
        acc_cmd,
        body_rate_cmd,
    )

    data = mjx_env.step(self.mjx_model, state.data, ctrl_action, self.n_substeps)

    step_count = state.info["step_count"] + 1
    base_obs = self._get_base_obs(data)
    payload_pos = data.xpos[self._payload_body_id]
    uav_pos = data.xpos[self._uav_body_ids_arr]
    after_grace = step_count > self._config.fail_grace_steps

    def _compute_collision_terms(_: None) -> tuple[jax.Array, jax.Array]:
      if self._num_uavs > 1:
        pairwise_dists = jp.linalg.norm(
            uav_pos[self._uav_pair_i] - uav_pos[self._uav_pair_j], axis=1
        )
        min_pair_dist = pairwise_dists.min()
      else:
        min_pair_dist = jp.array(10.0)
      rope_min_dist = self._rope_sample_min_dist(payload_pos, uav_pos)
      return min_pair_dist, rope_min_dist

    def _skip_collision_terms(_: None) -> tuple[jax.Array, jax.Array]:
      return jp.array(10.0), jp.array(10.0)

    min_pair_dist, rope_min_dist = jax.lax.cond(
        after_grace,
        _compute_collision_terms,
        _skip_collision_terms,
        operand=None,
    )
    fail = self._failure_flags(
        data,
        step_count,
        base_obs,
        min_pair_dist=min_pair_dist,
        rope_min_dist=rope_min_dist,
    )

    reward_terms = self._get_reward(
        data=data,
        force_cmd=force_cmd,
        torque_cmd=torque_cmd,
        info=state.info,
    )

    stable = (
        (reward_terms["dist"] < self._config.eps_p)
        & (reward_terms["v_xy"] < self._config.eps_v)
        & (reward_terms["swing_proxy"] < self._config.eps_s)
    )
    success_hold_count = jp.where(
        stable,
        state.info["success_hold_count"] + 1,
        jp.zeros_like(state.info["success_hold_count"]),
    )
    success = success_hold_count >= self._config.success_hold_steps
    success = success & (~fail["failure"]) & (~fail["timeout"])

    done_bool = success | fail["failure"] | fail["timeout"]
    done = done_bool.astype(jp.float32)

    failure_scale = jp.clip(
        step_count / (self._config.failure_penalty_ramp_steps + 1e-6),
        self._config.failure_penalty_min_scale,
        1.0,
    )
    timeout_penalty = -(
        self._config.timeout_penalty_per_sec * self.dt * self._config.episode_length
    )
    failure_terminal = self._config.failure_reward * failure_scale
    terminal_reward = jp.where(
        success,
        self._config.success_reward,
        jp.where(
            fail["failure"],
            failure_terminal,
            jp.where(fail["timeout"], timeout_penalty, 0.0),
        ),
    )
    reward_value = reward_terms["reward_dt"] + terminal_reward

    obs_hist = jp.concatenate([
        state.info["obs_hist"][1:],
        base_obs[None, :],
    ], axis=0)
    obs = obs_hist.reshape((-1,))

    metrics = state.metrics
    metrics["reward/prog"] = reward_terms["r_prog"]
    metrics["reward/stabilize"] = reward_terms["r_stabilize"]
    metrics["reward/terminal"] = terminal_reward
    metrics["reward/total"] = reward_value
    metrics["task/target_dist"] = reward_terms["dist"]
    metrics["task/rope_angle_deg"] = reward_terms["rope_angle"] * 180.0 / jp.pi
    metrics["task/uav_tilt_deg"] = reward_terms["uav_tilt"] * 180.0 / jp.pi
    metrics["ctrl/action_rms"] = jp.sqrt(jp.mean(jp.square(action_filtered)))

    metrics["done/success"] = success.astype(jp.float32)
    metrics["done/timeout"] = fail["timeout"].astype(jp.float32)
    metrics["done/failure"] = fail["failure"].astype(jp.float32)

    info = state.info
    info["step_count"] = step_count
    info["obs_hist"] = obs_hist
    info["prev_action"] = action_filtered
    info["prev_acc_cmd"] = acc_cmd
    info["prev_body_rate_cmd"] = body_rate_cmd
    info["prev_dist"] = reward_terms["dist"]
    info["prev_rope_dir"] = reward_terms["rope_dir"]
    info["prev_u_tilde"] = reward_terms["u_tilde"]
    info["success_hold_count"] = success_hold_count

    return mjx_env.State(data, obs, reward_value, done, metrics, info)

  def _get_base_obs(self, data: mjx.Data) -> jax.Array:
    payload_pos = data.xpos[self._payload_body_id]
    payload_vel = data.qvel[self._payload_qveladr : self._payload_qveladr + 3]
    target_rel = data.mocap_pos[self._target_mocap_id] - payload_pos

    uav_pos = data.xpos[self._uav_body_ids_arr]
    uav_vel = data.qvel[self._uav_lin_vel_idx]
    uav_ang_vel = data.qvel[self._uav_ang_vel_idx]
    uav_quat = jp.stack([
        data.qpos[qpos_adr + 3 : qpos_adr + 7] for qpos_adr in self._uav_qposadr
    ])

    return jp.concatenate([
        payload_pos,
        payload_vel,
        target_rel,
        uav_pos.reshape((-1,)),
        uav_vel.reshape((-1,)),
        uav_quat.reshape((-1,)),
        uav_ang_vel.reshape((-1,)),
    ])

  def _action_to_ctrl(
      self,
      data: mjx.Data,
      acc_cmd: jax.Array,
      body_rate_cmd: jax.Array,
  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    ang_vel = data.qvel[self._uav_ang_vel_idx]

    # Direct acceleration control in world frame.
    force_cmd = self._uav_mass[:, None] * (acc_cmd - self._gravity[None, :])
    # Direct angular-velocity control via first-order tracking torque.
    torque_cmd = (
        self._uav_inertia
        * self._config.omega_track_gain
        * (body_rate_cmd - ang_vel)
    )

    force_cmd = jp.clip(force_cmd, self._force_ctrl_min, self._force_ctrl_max)
    torque_cmd = jp.clip(torque_cmd, self._torque_ctrl_min, self._torque_ctrl_max)

    ctrl_action = jp.zeros((self.mjx_model.nu,))
    ctrl_action = ctrl_action.at[self._force_actuator_ids_flat].set(
        force_cmd.reshape((-1,))
    )
    ctrl_action = ctrl_action.at[self._torque_actuator_ids_flat].set(
        torque_cmd.reshape((-1,))
    )
    return ctrl_action, force_cmd, torque_cmd

  def _rope_sample_min_dist(
      self, payload_pos: jax.Array, uav_pos: jax.Array
  ) -> jax.Array:
    if self._num_uavs <= 1:
      return jp.array(10.0)

    rope_points = payload_pos[None, None, :] + self._rope_alphas[None, :, None] * (
        uav_pos[:, None, :] - payload_pos[None, None, :]
    )

    pair_i = rope_points[self._uav_pair_i]
    pair_j = rope_points[self._uav_pair_j]
    pair_dists = jp.linalg.norm(
        pair_i[:, :, None, :] - pair_j[:, None, :, :], axis=-1
    )
    return pair_dists.min()

  def _failure_flags(
      self,
      data: mjx.Data,
      step_count: jax.Array,
      base_obs: jax.Array,
      min_pair_dist: jax.Array,
      rope_min_dist: jax.Array,
  ) -> dict[str, jax.Array]:
    payload_pos = data.xpos[self._payload_body_id]
    target_pos = data.mocap_pos[self._target_mocap_id]
    uav_pos = data.xpos[self._uav_body_ids_arr]
    uav_body_z = data.xmat[self._uav_body_ids_arr, :, 2]

    timeout = step_count >= self._config.episode_length
    uav_too_low_raw = jp.min(uav_pos[:, 2]) < self._config.min_uav_z
    payload_too_low_raw = payload_pos[2] < self._config.min_payload_z

    rope_vec = uav_pos - payload_pos[None, :]
    rope_dir = rope_vec / (jp.linalg.norm(rope_vec, axis=1, keepdims=True) + 1e-6)

    rope_uav_cos = jp.sum(rope_dir * uav_body_z, axis=1)
    rope_uav_angle_bad_raw = (rope_uav_cos < self._config.rope_uav_cos_min).any()

    rope_payload_cos = jp.sum(rope_dir * self._world_up[None, :], axis=1)
    rope_payload_angle_bad_raw = (
        rope_payload_cos < self._config.rope_payload_cos_min
    ).any()

    rope_collision_raw = rope_min_dist < self._config.rope_collision_threshold

    uav_collision_raw = min_pair_dist < self._config.uav_collision_threshold

    out_of_bounds = (
        (jp.abs(payload_pos) > self._config.world_bound).any()
        | (jp.abs(uav_pos) > self._config.world_bound).any()
    )

    target_too_far_raw = (
        jp.linalg.norm(target_pos - payload_pos) > self._config.target_far_threshold
    )

    numeric_anomaly = (
        jp.isnan(data.qpos).any()
        | jp.isnan(data.qvel).any()
        | jp.isnan(base_obs).any()
        | (jp.abs(data.qpos) > self._config.state_abs_threshold).any()
        | (jp.abs(data.qvel) > self._config.state_abs_threshold).any()
        | (jp.abs(base_obs) > self._config.state_abs_threshold).any()
    )

    hard_failure = numeric_anomaly | out_of_bounds
    soft_failure_raw = (
        uav_too_low_raw
        | payload_too_low_raw
        | rope_uav_angle_bad_raw
        | rope_payload_angle_bad_raw
        | rope_collision_raw
        | uav_collision_raw
        | target_too_far_raw
    )
    after_grace = step_count > self._config.fail_grace_steps
    soft_failure = after_grace & soft_failure_raw
    failure = hard_failure | soft_failure

    return {
        "timeout": timeout,
        "failure": failure,
    }

  def _get_reward(
      self,
      data: mjx.Data,
      force_cmd: jax.Array,
      torque_cmd: jax.Array,
      info: dict[str, Any],
  ) -> dict[str, jax.Array]:
    payload_pos = data.xpos[self._payload_body_id]
    payload_vel = data.qvel[self._payload_qveladr : self._payload_qveladr + 3]
    target_pos = data.mocap_pos[self._target_mocap_id]
    uav_pos = data.xpos[self._uav_body_ids_arr]
    uav_vel = data.qvel[self._uav_lin_vel_idx]
    uav_ang_vel = data.qvel[self._uav_ang_vel_idx]
    uav_body_z = data.xmat[self._uav_body_ids_arr, :, 2]

    dist = jp.linalg.norm(target_pos - payload_pos)
    prev_dist = info["prev_dist"]
    r_prog = self._config.alpha_p * (prev_dist - self._config.gamma_pbrs * dist)

    hover_form_err = jp.mean(
        jp.linalg.norm(uav_pos - (payload_pos[None, :] + self._formation_offsets), axis=1)
    )
    hover_uav_speed = jp.mean(jp.linalg.norm(uav_vel, axis=1))
    hover_uav_rate = jp.mean(jp.linalg.norm(uav_ang_vel, axis=1))
    hover_tilt_err = jp.mean(1.0 - jp.clip(uav_body_z[:, 2], -1.0, 1.0))
    hover_score = jp.exp(
        -(
            jp.square(hover_form_err / (self._config.hover_form_ref + 1e-6))
            + jp.square(hover_uav_speed / (self._config.hover_vel_ref + 1e-6))
            + jp.square(hover_uav_rate / (self._config.hover_rate_ref + 1e-6))
            + jp.square(hover_tilt_err / (self._config.hover_tilt_ref + 1e-6))
        )
    )
    hover_gate = jp.clip(1.0 - dist / (self._config.d_hover + 1e-6), 0.0, 1.0)
    r_hover = hover_gate * self._config.w_hover * hover_score

    v_xy = jp.linalg.norm(payload_vel[:2])
    r_v = -self._config.w_v * jp.square(
        jp.clip(v_xy / (self._config.v0 + 1e-6), 0.0, 3.0)
    )

    rope_vec = uav_pos - payload_pos[None, :]
    rope_dir = rope_vec / (jp.linalg.norm(rope_vec, axis=1, keepdims=True) + 1e-6)
    swing_proxy = jp.mean(jp.linalg.norm(rope_dir - info["prev_rope_dir"], axis=1))
    r_swing = -self._config.w_s * jp.clip(
        swing_proxy / (self._config.s0 + 1e-6),
        0.0,
        3.0,
    )
    rope_cos_up = jp.clip(jp.sum(rope_dir * self._world_up[None, :], axis=1), -1.0, 1.0)
    rope_angles = jp.arccos(rope_cos_up)
    rope_angle = jp.mean(rope_angles)
    rope_angle_target = self._config.rope_angle_target_deg * jp.pi / 180.0
    rope_angle_tol = self._config.rope_angle_tol_deg * jp.pi / 180.0
    rope_angle_err = jp.abs(rope_angle - rope_angle_target)
    r_rope_angle = -self._config.w_rope_angle * jp.square(
        rope_angle_err / (rope_angle_tol + 1e-6)
    )
    rope_len = jp.linalg.norm(rope_vec, axis=1)
    rope_stretch = jp.mean(
        jp.clip(
            (rope_len - self._config.rope_nominal_length)
            / (self._config.rope_nominal_length + 1e-6),
            0.0,
            3.0,
        )
    )
    r_rope_stretch = -self._config.w_rope_stretch * jp.square(rope_stretch)
    uav_tilt = jp.mean(jp.arccos(jp.clip(uav_body_z[:, 2], -1.0, 1.0)))
    uav_tilt_ref = self._config.uav_tilt_ref_deg * jp.pi / 180.0
    r_uav_tilt = -self._config.w_uav_tilt * jp.square(
        uav_tilt / (uav_tilt_ref + 1e-6)
    )
    uav_rate = jp.mean(jp.linalg.norm(uav_ang_vel, axis=1))
    r_uav_rate = -self._config.w_uav_rate * jp.square(
        uav_rate / (self._config.uav_rate_ref + 1e-6)
    )

    force_tilde = force_cmd / (self._force_ctrl_scale + 1e-6)
    torque_tilde = torque_cmd / (self._torque_ctrl_scale + 1e-6)
    e_u = jp.mean(
        jp.sum(jp.square(force_tilde), axis=1)
        + 0.25 * jp.sum(jp.square(torque_tilde), axis=1)
    )
    u_tilde = jp.concatenate([force_tilde, torque_tilde], axis=1)
    e_du = jp.sum(jp.square(u_tilde - info["prev_u_tilde"]))

    near_gate = jp.clip(1.0 - dist / (self._config.d_gate + 1e-6), 0.0, 1.0)
    gate = self._config.g_min + (1.0 - self._config.g_min) * near_gate
    r_u = -(self._config.w_u * e_u + self._config.w_du * e_du)
    terminal_gate = jp.clip(
        1.0 - dist / (self._config.terminal_stabilize_gate_dist + 1e-6),
        0.0,
        1.0,
    )
    r_terminal_shape = terminal_gate * (
        r_rope_angle + r_rope_stretch + r_uav_tilt + r_uav_rate
    )

    r_pos = near_gate * self._config.w_pos * jp.exp(-self._config.pos_k * dist)
    r_stabilize = gate * (r_v + r_swing + r_u) + r_hover + r_pos + r_terminal_shape
    reward_raw = self._config.w_p * r_prog + r_stabilize - self._config.w_t
    reward_dt = reward_raw * self.dt

    return {
        "r_prog": r_prog,
        "r_stabilize": r_stabilize,
        "dist": dist,
        "v_xy": v_xy,
        "swing_proxy": swing_proxy,
        "rope_angle": rope_angle,
        "rope_angle_err": rope_angle_err,
        "uav_tilt": uav_tilt,
        "rope_dir": rope_dir,
        "u_tilde": u_tilde,
        "reward_dt": reward_dt,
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
