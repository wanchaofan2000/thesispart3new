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
"""Quadrotor hover-to-target environment."""

from typing import Any, Dict, Optional, Union

import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx

from mujoco_playground._src import mjx_env
from mujoco_playground._src import reward
from mujoco_playground._src.dm_control_suite import common

_XML_PATH = mjx_env.ROOT_PATH / "dm_control_suite" / "xmls" / "quadrotor.xml"


def default_config() -> config_dict.ConfigDict:
  return config_dict.create(
      ctrl_dt=0.02,
      sim_dt=0.005,
      episode_length=1000,
      action_repeat=1,
      vision=False,
      impl="jax",
      nconmax=0,
      njmax=20,
  )


def _wrap_to_pi(angle: jax.Array) -> jax.Array:
  return (angle + jp.pi) % (2 * jp.pi) - jp.pi


def _euler_to_quat(roll: jax.Array, pitch: jax.Array, yaw: jax.Array) -> jax.Array:
  """Converts XYZ Euler angles (rad) to a MuJoCo quaternion [w, x, y, z]."""
  cr = jp.cos(roll * 0.5)
  sr = jp.sin(roll * 0.5)
  cp = jp.cos(pitch * 0.5)
  sp = jp.sin(pitch * 0.5)
  cy = jp.cos(yaw * 0.5)
  sy = jp.sin(yaw * 0.5)

  qw = cr * cp * cy + sr * sp * sy
  qx = sr * cp * cy - cr * sp * sy
  qy = cr * sp * cy + sr * cp * sy
  qz = cr * cp * sy - sr * sp * cy
  return jp.array([qw, qx, qy, qz])


class Hover(mjx_env.MjxEnv):
  """Quadrotor hover and target-reaching task."""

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
    self._quad_body_id = self.mj_model.body("quadrotor").id
    self._target_mocap_id = self.mj_model.body("target").mocapid[0]
    self._target_geom_id = self.mj_model.geom("target").id
    root_jid = self.mj_model.joint("root").id
    self._root_qposadr = self.mj_model.jnt_qposadr[root_jid]
    self._root_qveladr = self.mj_model.jnt_dofadr[root_jid]

    self._target_pos_min = jp.array([-1.0, -1.0, 0.6])
    self._target_pos_max = jp.array([1.0, 1.0, 1.8])
    self._target_pos_margin = 1.5
    self._target_radius = self.mj_model.geom_size[self._target_geom_id, 0]
    self._max_xy = 4.0
    self._max_z = 3.0

  def reset(self, rng: jax.Array) -> mjx_env.State:
    rng, rng1, rng2, rng3, rng4, rng5, rng6 = jax.random.split(rng, 7)

    qpos = jp.zeros(self.mjx_model.nq)
    init_pos = jax.random.uniform(
        rng1,
        (3,),
        minval=jp.array([-0.2, -0.2, 0.9]),
        maxval=jp.array([0.2, 0.2, 1.3]),
    )
    roll_pitch = jax.random.uniform(rng2, (2,), minval=-0.12, maxval=0.12)
    yaw = jax.random.uniform(rng3, (), minval=-jp.pi, maxval=jp.pi)
    quat = _euler_to_quat(roll_pitch[0], roll_pitch[1], yaw)
    qpos = qpos.at[self._root_qposadr : self._root_qposadr + 3].set(init_pos)
    qpos = qpos.at[self._root_qposadr + 3 : self._root_qposadr + 7].set(quat)

    qvel = jp.zeros(self.mjx_model.nv)
    qvel = qvel.at[self._root_qveladr : self._root_qveladr + 6].set(
        0.05 * jax.random.normal(rng4, (6,))
    )

    target_pos = jax.random.uniform(
        rng5, (3,), minval=self._target_pos_min, maxval=self._target_pos_max
    )
    target_yaw = jax.random.uniform(rng6, (), minval=-jp.pi, maxval=jp.pi)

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

    metrics = {
        "reward/position": jp.zeros(()),
        "reward/yaw": jp.zeros(()),
        "reward/upright": jp.zeros(()),
        "reward/small_linear_velocity": jp.zeros(()),
        "reward/small_angular_velocity": jp.zeros(()),
        "reward/small_action": jp.zeros(()),
        "reward/goal_bonus": jp.zeros(()),
        "task/position_error": jp.zeros(()),
        "task/yaw_error": jp.zeros(()),
    }
    info = {
        "rng": rng,
        "target_yaw": target_yaw,
    }

    reward_value, done = jp.zeros(2)
    obs = self._get_obs(data, info)
    return mjx_env.State(data, obs, reward_value, done, metrics, info)

  def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
    action = jp.clip(action, -1.0, 1.0)
    data = mjx_env.step(self.mjx_model, state.data, action, self.n_substeps)
    reward_value = self._get_reward(data, action, state.info, state.metrics)
    obs = self._get_obs(data, state.info)

    position = data.xpos[self._quad_body_id]
    out_of_bounds = (
        (position[2] < 0.05)
        | (position[2] > self._max_z)
        | (jp.linalg.norm(position[:2]) > self._max_xy)
    )
    done = jp.isnan(data.qpos).any() | jp.isnan(data.qvel).any() | out_of_bounds
    done = done.astype(float)
    return mjx_env.State(data, obs, reward_value, done, state.metrics, state.info)

  def _get_obs(self, data: mjx.Data, info: dict[str, Any]) -> jax.Array:
    target_pos = data.mocap_pos[self._target_mocap_id]
    position = data.xpos[self._quad_body_id]
    quad_rot = data.xmat[self._quad_body_id]

    rel_pos_body = (target_pos - position) @ quad_rot
    lin_vel_world = data.qvel[self._root_qveladr : self._root_qveladr + 3]
    lin_vel_body = lin_vel_world @ quad_rot
    ang_vel_body = data.qvel[self._root_qveladr + 3 : self._root_qveladr + 6]
    body_z_axis = quad_rot[:, 2]

    yaw = jp.arctan2(quad_rot[1, 0], quad_rot[0, 0])
    yaw_error = _wrap_to_pi(info["target_yaw"] - yaw)

    return jp.concatenate([
        rel_pos_body,
        lin_vel_body,
        ang_vel_body,
        body_z_axis,
        jp.array([jp.sin(yaw_error), jp.cos(yaw_error)]),
    ])

  def _get_reward(
      self,
      data: mjx.Data,
      action: jax.Array,
      info: dict[str, Any],
      metrics: dict[str, Any],
  ) -> jax.Array:
    target_pos = data.mocap_pos[self._target_mocap_id]
    position = data.xpos[self._quad_body_id]
    quad_rot = data.xmat[self._quad_body_id]

    position_error = jp.linalg.norm(target_pos - position)
    position_reward = reward.tolerance(
        position_error,
        bounds=(0, self._target_radius),
        margin=self._target_pos_margin,
        sigmoid="long_tail",
    )
    metrics["reward/position"] = position_reward
    metrics["task/position_error"] = position_error

    yaw = jp.arctan2(quad_rot[1, 0], quad_rot[0, 0])
    yaw_error = jp.abs(_wrap_to_pi(info["target_yaw"] - yaw))
    yaw_reward = reward.tolerance(
        yaw_error,
        bounds=(0, 0.15),
        margin=jp.pi,
        sigmoid="long_tail",
    )
    metrics["reward/yaw"] = yaw_reward
    metrics["task/yaw_error"] = yaw_error

    upright_reward = reward.tolerance(
        quad_rot[2, 2],
        bounds=(0.8, float("inf")),
        margin=1.8,
        value_at_margin=0.0,
        sigmoid="linear",
    )
    metrics["reward/upright"] = upright_reward

    lin_vel = data.qvel[self._root_qveladr : self._root_qveladr + 3]
    small_linear_velocity = reward.tolerance(jp.linalg.norm(lin_vel), margin=2.0)
    metrics["reward/small_linear_velocity"] = small_linear_velocity

    ang_vel = data.qvel[self._root_qveladr + 3 : self._root_qveladr + 6]
    small_angular_velocity = reward.tolerance(jp.linalg.norm(ang_vel), margin=5.0)
    metrics["reward/small_angular_velocity"] = small_angular_velocity

    small_action = reward.tolerance(
        action, margin=1.0, value_at_margin=0.0, sigmoid="quadratic"
    ).mean()
    small_action = (4 + small_action) / 5
    metrics["reward/small_action"] = small_action

    goal_bonus = reward.tolerance(
        position_error, bounds=(0, 0.15), margin=0.3
    ) * reward.tolerance(yaw_error, bounds=(0, 0.2), margin=0.5)
    metrics["reward/goal_bonus"] = goal_bonus

    return (
        0.35 * position_reward
        + 0.15 * yaw_reward
        + 0.15 * upright_reward
        + 0.10 * small_linear_velocity
        + 0.10 * small_angular_velocity
        + 0.05 * small_action
        + 0.10 * goal_bonus
    )

  @property
  def xml_path(self) -> str:
    return self._xml_path

  @property
  def action_size(self) -> int:
    return self.mjx_model.nu

  @property
  def mj_model(self) -> mujoco.MjModel:
    return self._mj_model

  @property
  def mjx_model(self) -> mjx.Model:
    return self._mjx_model
