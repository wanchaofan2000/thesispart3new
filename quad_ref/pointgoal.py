from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

try:
    import mujoco.viewer as mj_viewer
except Exception:  # pragma: no cover
    mj_viewer = None


def _wrap_angle(angle: float) -> float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _euler_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def _quat_wxyz_to_rpy(quat_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_wxyz
    roll = np.arctan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    sinp = 2.0 * (w * y - z * x)
    pitch = np.sign(sinp) * (np.pi / 2.0) if np.abs(sinp) >= 1.0 else np.arcsin(sinp)
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.array([roll, pitch, yaw], dtype=np.float64)


class PointGoalEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        render_mode: str | None = None,
        frame_skip: int = 10,
        max_episode_steps: int = 800,
        goal_position_range: float = 1.2,
        success_radius: float = 0.12,
        success_yaw_tolerance: float = 0.20,
        hover_compensation: bool = True,
        max_force_xy: float = 6.0,
        max_force_z: float = 16.0,
        max_torque_xy: float = 1.2,
        max_torque_z: float = 0.6,
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render mode: {render_mode}")

        model_path = Path(__file__).resolve().parent / "assets" / "quadrotor_box.xml"
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.render_mode = render_mode
        self.frame_skip = frame_skip
        self.max_episode_steps = max_episode_steps
        self.goal_position_range = float(goal_position_range)
        self.success_radius = float(success_radius)
        self.success_yaw_tolerance = float(success_yaw_tolerance)
        self.hover_compensation = hover_compensation

        self.body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "quadrotor")
        self.goal_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal")
        self.mass = float(self.model.body_mass[self.body_id])
        self.hover_force = -self.mass * float(self.model.opt.gravity[2])
        self.max_force = np.array([max_force_xy, max_force_xy, max_force_z], dtype=np.float64)
        self.max_torque = np.array([max_torque_xy, max_torque_xy, max_torque_z], dtype=np.float64)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(21,), dtype=np.float32)

        self.goal_position = np.zeros(3, dtype=np.float64)
        self.goal_yaw = 0.0
        self._prev_distance = 0.0
        self._step_count = 0
        self._renderer: mujoco.Renderer | None = None
        self._viewer = None

    def _sample_goal(self) -> tuple[np.ndarray, float]:
        return (
            np.array(
                [
                    self.np_random.uniform(-self.goal_position_range, self.goal_position_range),
                    self.np_random.uniform(-self.goal_position_range, self.goal_position_range),
                    self.np_random.uniform(0.7, 1.5),
                ],
                dtype=np.float64,
            ),
            float(self.np_random.uniform(-np.pi, np.pi)),
        )

    def _sample_init(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rpy = np.array(
            [
                self.np_random.uniform(-0.15, 0.15),
                self.np_random.uniform(-0.15, 0.15),
                self.np_random.uniform(-np.pi, np.pi),
            ],
            dtype=np.float64,
        )
        return (
            np.array(
                [
                    self.np_random.uniform(-0.25, 0.25),
                    self.np_random.uniform(-0.25, 0.25),
                    self.np_random.uniform(0.9, 1.2),
                ],
                dtype=np.float64,
            ),
            _euler_to_quat_wxyz(*rpy),
            self.np_random.uniform(-0.1, 0.1, size=3).astype(np.float64),
            self.np_random.uniform(-0.15, 0.15, size=3).astype(np.float64),
        )

    def _state(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        qpos, qvel = self.data.qpos, self.data.qvel
        quat = qpos[3:7].copy()
        return qpos[:3].copy(), quat, qvel[:3].copy(), qvel[3:6].copy(), _quat_wxyz_to_rpy(quat)

    def _metrics(self) -> tuple[dict[str, float], np.ndarray]:
        pos, _, lin_vel, ang_vel, rpy = self._state()
        rel_pos = self.goal_position - pos
        info = {
            "distance": float(np.linalg.norm(rel_pos)),
            "yaw_error": float(np.abs(_wrap_angle(self.goal_yaw - rpy[2]))),
            "speed": float(np.linalg.norm(lin_vel)),
            "angular_speed": float(np.linalg.norm(ang_vel)),
            "roll": float(rpy[0]),
            "pitch": float(rpy[1]),
        }
        return info, rel_pos

    def _get_obs(self) -> np.ndarray:
        pos, quat, lin_vel, ang_vel, rpy = self._state()
        rel_pos = self.goal_position - pos
        yaw_err = _wrap_angle(self.goal_yaw - rpy[2])
        return np.concatenate(
            [pos, lin_vel, quat, ang_vel, rel_pos, [yaw_err], self.goal_position, [self.goal_yaw]]
        ).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.xfrc_applied[:, :] = 0.0

        pos, quat, lin_vel, ang_vel = self._sample_init()
        self.data.qpos[:3], self.data.qpos[3:7] = pos, quat
        self.data.qvel[:3], self.data.qvel[3:6] = lin_vel, ang_vel

        if options and "goal_position" in options:
            self.goal_position = np.asarray(options["goal_position"], dtype=np.float64).copy()
            if self.goal_position.shape != (3,):
                raise ValueError("options['goal_position'] must be shape (3,)")
            self.goal_yaw = float(options.get("goal_yaw", 0.0))
        else:
            self.goal_position, self.goal_yaw = self._sample_goal()

        self.model.site_pos[self.goal_site_id] = self.goal_position
        mujoco.mj_forward(self.model, self.data)
        self._step_count = 0
        self._prev_distance = float(np.linalg.norm(self.goal_position - self.data.qpos[:3]))

        obs = self._get_obs()
        info, _ = self._metrics()
        if self.render_mode == "human":
            self.render()
        return obs, info

    def _apply_action(self, action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        action = np.clip(action, -1.0, 1.0)
        force_body = action[:3] * self.max_force
        if self.hover_compensation:
            force_body[2] += self.hover_force
        force_body[2] = np.clip(force_body[2], 0.0, self.max_force[2])
        torque_body = action[3:] * self.max_torque

        rot = self.data.xmat[self.body_id].reshape(3, 3).copy()
        self.data.xfrc_applied[:, :] = 0.0
        self.data.xfrc_applied[self.body_id, :3] = rot @ force_body
        self.data.xfrc_applied[self.body_id, 3:] = rot @ torque_body
        return force_body, torque_body

    def step(self, action: np.ndarray):
        action = np.asarray(action, dtype=np.float64)
        force_body, torque_body = self._apply_action(action)
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.data.xfrc_applied[:, :] = 0.0
        self._step_count += 1

        info, _ = self._metrics()
        distance, yaw_error = info["distance"], info["yaw_error"]
        speed, angular_speed = info["speed"], info["angular_speed"]
        roll, pitch = info["roll"], info["pitch"]
        progress = self._prev_distance - distance
        self._prev_distance = distance

        reward = (
            4.0 * progress
            + 0.8 * np.exp(-1.4 * distance)
            + 0.3 * np.exp(-2.2 * yaw_error)
            - 0.05 * speed
            - 0.03 * angular_speed
            - 0.12 * (roll * roll + pitch * pitch)
            - 0.01 * float(np.dot(action, action))
            - 0.1
        )

        success = distance < self.success_radius and yaw_error < self.success_yaw_tolerance and speed < 0.5 and angular_speed < 1.5
        crash = self.data.qpos[2] < 0.12 or abs(roll) > 1.2 or abs(pitch) > 1.2 or distance > 3.0
        reward += 35.0 if success else 0.0
        reward -= 35.0 if crash else 0.0

        terminated = bool(success or crash)
        truncated = self._step_count >= self.max_episode_steps
        info.update(
            {
                "is_success": success,
                "is_crash": crash,
                "applied_force_body": force_body.astype(np.float32),
                "applied_torque_body": torque_body.astype(np.float32),
                "progress": float(progress),
            }
        )

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            if self._renderer is None:
                self._renderer = mujoco.Renderer(self.model, height=480, width=640)
            self._renderer.update_scene(self.data, camera="world")
            return self._renderer.render()
        if self.render_mode == "human":
            if mj_viewer is None:
                raise RuntimeError("mujoco.viewer is unavailable in this environment")
            if self._viewer is None:
                self._viewer = mj_viewer.launch_passive(self.model, self.data, show_left_ui=False, show_right_ui=False)
            self._viewer.sync()
        return None

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
