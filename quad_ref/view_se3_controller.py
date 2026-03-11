from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

import validate_se3_controller as se3val

try:
    import mujoco
    import mujoco.viewer as mj_viewer
except ImportError as exc:  # pragma: no cover
    raise RuntimeError(
        "mujoco and mujoco.viewer are required to run this script."
    ) from exc


_XML_PATH = Path(__file__).resolve().parent / "quadrotor_tri_payload_single.xml"


def _rotation_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        return np.array(
            [
                0.25 * s,
                (rot[2, 1] - rot[1, 2]) / s,
                (rot[0, 2] - rot[2, 0]) / s,
                (rot[1, 0] - rot[0, 1]) / s,
            ],
            dtype=np.float64,
        )

    diag = np.diag(rot)
    idx = int(np.argmax(diag))
    if idx == 0:
        s = 2.0 * np.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])
        quat = np.array(
            [
                (rot[2, 1] - rot[1, 2]) / s,
                0.25 * s,
                (rot[0, 1] + rot[1, 0]) / s,
                (rot[0, 2] + rot[2, 0]) / s,
            ],
            dtype=np.float64,
        )
    elif idx == 1:
        s = 2.0 * np.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])
        quat = np.array(
            [
                (rot[0, 2] - rot[2, 0]) / s,
                (rot[0, 1] + rot[1, 0]) / s,
                0.25 * s,
                (rot[1, 2] + rot[2, 1]) / s,
            ],
            dtype=np.float64,
        )
    else:
        s = 2.0 * np.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])
        quat = np.array(
            [
                (rot[1, 0] - rot[0, 1]) / s,
                (rot[0, 2] + rot[2, 0]) / s,
                (rot[1, 2] + rot[2, 1]) / s,
                0.25 * s,
            ],
            dtype=np.float64,
        )
    return quat / np.linalg.norm(quat)


def _add_arrow(
    scene,
    start: np.ndarray,
    end: np.ndarray,
    rgba: list[float],
    radius: float,
) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    scene.ngeom += 1
    geom = scene.geoms[scene.ngeom - 1]
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    mujoco.mjv_initGeom(
        geom=geom,
        type=mujoco.mjtGeom.mjGEOM_ARROW.value,
        size=np.zeros(3),
        pos=np.zeros(3),
        mat=np.zeros(9),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(
        geom=geom,
        type=mujoco.mjtGeom.mjGEOM_ARROW.value,
        width=radius,
        from_=start,
        to=end,
    )


class SingleQuadrotorSim:
    def __init__(self, cfg: se3val.ValidationConfig, ctrl_dt: float = 0.02):
        self.cfg = cfg
        self.model = mujoco.MjModel.from_xml_path(_XML_PATH.as_posix())
        self.model.opt.timestep = cfg.dt
        self.data = mujoco.MjData(self.model)

        self.body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "uav"
        )
        self.tracking_cam_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_CAMERA, "tracking"
        )
        self.ctrl_interval = max(1, int(round(ctrl_dt / cfg.dt)))
        self.force_draw_scale = 0.45 / cfg.collective_thrust_max
        self.yaw_draw_scale = 0.45

        self._substep_counter = 0
        self._last_control: se3val.ControllerOutput | None = None
        self._log: dict[str, list[np.ndarray | float]] = {}
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        init = se3val.initial_state()
        self.data.qpos[:3] = init.pos
        self.data.qpos[3:7] = _rotation_to_quat_wxyz(init.rot)
        self.data.qvel[:3] = init.vel
        self.data.qvel[3:6] = init.ang_vel
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self._substep_counter = 0
        self._last_control = None
        self._log = {
            "time": [],
            "force_cmd": [],
            "force_actual": [],
            "yaw_cmd": [],
            "yaw_actual": [],
            "yaw_error_deg": [],
            "thrust_dir_error_deg": [],
            "torque_cmd": [],
            "torque_actual": [],
            "motor_thrust": [],
            "motor_omega": [],
            "pos": [],
            "vel": [],
            "ang_vel": [],
        }

    def _state(self) -> se3val.QuadState:
        return se3val.QuadState(
            pos=self.data.qpos[:3].copy(),
            vel=self.data.qvel[:3].copy(),
            rot=self.data.xmat[self.body_id].reshape(3, 3).copy(),
            ang_vel=self.data.qvel[3:6].copy(),
        )

    def _update_control(self) -> None:
        state = self._state()
        force_cmd, yaw_cmd = se3val.periodic_reference(float(self.data.time), self.cfg)
        self._last_control = se3val.se3_controller(state, force_cmd, yaw_cmd, self.cfg)
        self.data.ctrl[:] = self._last_control.motor_thrust

    def _collect_sample(self) -> None:
        if self._last_control is None:
            return

        state = self._state()
        actual_collective_thrust = float(np.sum(self.data.ctrl))
        actual_force_world = state.rot @ np.array(
            [0.0, 0.0, actual_collective_thrust], dtype=np.float64
        )
        actual_torque = self.cfg.allocation_matrix @ self.data.ctrl
        yaw_actual = se3val._yaw_from_rotation(state.rot)
        yaw_error_deg = np.rad2deg(
            abs(se3val._wrap_to_pi(self._last_control.yaw_cmd - yaw_actual))
        )
        thrust_dir_error_deg = np.rad2deg(
            np.arccos(
                np.clip(
                    np.dot(state.rot[:, 2], self._last_control.desired_rot[:, 2]),
                    -1.0,
                    1.0,
                )
            )
        )

        self._log["time"].append(float(self.data.time))
        self._log["force_cmd"].append(self._last_control.force_cmd_world.copy())
        self._log["force_actual"].append(actual_force_world)
        self._log["yaw_cmd"].append(float(self._last_control.yaw_cmd))
        self._log["yaw_actual"].append(float(yaw_actual))
        self._log["yaw_error_deg"].append(float(yaw_error_deg))
        self._log["thrust_dir_error_deg"].append(float(thrust_dir_error_deg))
        self._log["torque_cmd"].append(self._last_control.torque_cmd.copy())
        self._log["torque_actual"].append(actual_torque[1:].copy())
        self._log["motor_thrust"].append(self.data.ctrl.copy())
        self._log["motor_omega"].append(
            np.sqrt(np.maximum(self.data.ctrl, 0.0) / self.cfg.motor_thrust_coeff)
        )
        self._log["pos"].append(state.pos.copy())
        self._log["vel"].append(state.vel.copy())
        self._log["ang_vel"].append(state.ang_vel.copy())

    def step(self) -> None:
        if self._substep_counter % self.ctrl_interval == 0:
            self._update_control()
        mujoco.mj_step(self.model, self.data)
        self._collect_sample()
        self._substep_counter += 1

    def draw_overlay(self, viewer) -> None:
        if self._last_control is None:
            return

        viewer.user_scn.ngeom = 0
        state = self._state()
        body_pos = state.pos
        actual_collective_thrust = float(np.sum(self.data.ctrl))
        actual_force_world = state.rot @ np.array(
            [0.0, 0.0, actual_collective_thrust], dtype=np.float64
        )

        ref_force_tip = body_pos + self.force_draw_scale * self._last_control.force_cmd_world
        actual_force_tip = body_pos + self.force_draw_scale * actual_force_world

        yaw_ref_origin = body_pos + np.array([0.0, 0.0, 0.16], dtype=np.float64)
        yaw_act_origin = body_pos + np.array([0.0, 0.0, 0.08], dtype=np.float64)
        yaw_ref_tip = yaw_ref_origin + self.yaw_draw_scale * np.array(
            [np.cos(self._last_control.yaw_cmd), np.sin(self._last_control.yaw_cmd), 0.0],
            dtype=np.float64,
        )
        yaw_actual = se3val._yaw_from_rotation(state.rot)
        yaw_act_tip = yaw_act_origin + self.yaw_draw_scale * np.array(
            [np.cos(yaw_actual), np.sin(yaw_actual), 0.0],
            dtype=np.float64,
        )

        _add_arrow(
            viewer.user_scn,
            body_pos,
            ref_force_tip,
            rgba=[0.20, 0.90, 0.30, 0.95],
            radius=0.012,
        )
        _add_arrow(
            viewer.user_scn,
            body_pos,
            actual_force_tip,
            rgba=[0.98, 0.50, 0.10, 0.95],
            radius=0.012,
        )
        _add_arrow(
            viewer.user_scn,
            yaw_ref_origin,
            yaw_ref_tip,
            rgba=[0.10, 0.85, 0.95, 0.95],
            radius=0.008,
        )
        _add_arrow(
            viewer.user_scn,
            yaw_act_origin,
            yaw_act_tip,
            rgba=[0.95, 0.20, 0.75, 0.95],
            radius=0.008,
        )

    def summary(self) -> dict[str, float]:
        log = {key: np.asarray(value) for key, value in self._log.items()}
        return se3val.summarize_results(log, self.cfg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Visualize the single-UAV periodic force+yaw tracking behavior of the "
            "tri_quad_payload SE(3) controller in MuJoCo viewer."
        )
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Simulation duration in seconds. Use 0 for no time limit.",
    )
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--save-npz",
        type=Path,
        default=Path("quad_ref/se3_controller_mujoco_viewer.npz"),
    )
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--no-sleep", action="store_true")
    parser.add_argument("--attitude-kp-xy", type=float, default=2.8)
    parser.add_argument("--attitude-kp-z", type=float, default=1.4)
    parser.add_argument("--attitude-kd-xy", type=float, default=0.18)
    parser.add_argument("--attitude-kd-z", type=float, default=0.10)
    return parser.parse_args()


def _print_summary(summary: dict[str, float], duration: float) -> None:
    print("MuJoCo viewer SE(3) validation summary")
    print(f"Simulated duration: {duration:.3f} s")
    print(
        "Force RMS error [N]: "
        f"{summary['force_rms_error_norm']:.3f}"
    )
    print(
        "Yaw RMS / max [deg]: "
        f"{summary['yaw_rms_error_deg']:.3f} / {summary['yaw_max_error_deg']:.3f}"
    )
    print(
        "Thrust-dir RMS / max [deg]: "
        f"{summary['thrust_dir_rms_error_deg']:.3f} / "
        f"{summary['thrust_dir_max_error_deg']:.3f}"
    )
    print(
        "Motor saturation fraction: "
        f"{100.0 * summary['motor_saturation_fraction']:.2f}%"
    )


def main() -> None:
    args = parse_args()
    cfg = se3val.ValidationConfig(
        attitude_kp_xy=args.attitude_kp_xy,
        attitude_kp_z=args.attitude_kp_z,
        attitude_kd_xy=args.attitude_kd_xy,
        attitude_kd_z=args.attitude_kd_z,
    )
    sim = SingleQuadrotorSim(cfg)

    duration_limit = float(args.duration)
    if args.headless:
        while duration_limit <= 0.0 or sim.data.time < duration_limit:
            sim.step()
        summary = sim.summary()
        _print_summary(summary, float(sim.data.time))
        if not args.no_save:
            se3val.save_npz(
                {key: np.asarray(value) for key, value in sim._log.items()},
                summary,
                cfg,
                args.save_npz,
            )
        return

    if mj_viewer is None:  # pragma: no cover
        raise RuntimeError("mujoco.viewer is unavailable in this environment")

    print("Viewer colors: green=force ref, orange=force actual, cyan=yaw ref, pink=yaw actual")
    with mj_viewer.launch_passive(
        sim.model,
        sim.data,
        show_left_ui=False,
        show_right_ui=False,
    ) as viewer:
        if sim.tracking_cam_id >= 0:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
            viewer.cam.fixedcamid = sim.tracking_cam_id

        last_wall_time = time.perf_counter()
        while viewer.is_running():
            if duration_limit > 0.0 and sim.data.time >= duration_limit:
                break

            sim.step()
            sim.draw_overlay(viewer)
            viewer.sync()

            if not args.no_sleep:
                now = time.perf_counter()
                elapsed = now - last_wall_time
                sleep_time = sim.model.opt.timestep - elapsed
                if sleep_time > 0.0:
                    time.sleep(sleep_time)
                    now = time.perf_counter()
                last_wall_time = now

    summary = sim.summary()
    _print_summary(summary, float(sim.data.time))
    if not args.no_save:
        se3val.save_npz(
            {key: np.asarray(value) for key, value in sim._log.items()},
            summary,
            cfg,
            args.save_npz,
        )


if __name__ == "__main__":
    main()
