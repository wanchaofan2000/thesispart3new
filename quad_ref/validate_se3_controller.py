from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


def _wrap_to_pi(angle: float) -> float:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _hat(vec: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [0.0, -vec[2], vec[1]],
            [vec[2], 0.0, -vec[0]],
            [-vec[1], vec[0], 0.0],
        ],
        dtype=np.float64,
    )


def _vee_map(skew_mat: np.ndarray) -> np.ndarray:
    return np.array(
        [skew_mat[2, 1], skew_mat[0, 2], skew_mat[1, 0]],
        dtype=np.float64,
    )


def _safe_normalize(vec: np.ndarray, fallback: np.ndarray) -> tuple[np.ndarray, float]:
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        return vec / norm, norm
    fallback_norm = float(np.linalg.norm(fallback))
    if fallback_norm <= 1e-6:
        raise ValueError("Fallback vector must be non-zero.")
    return fallback / fallback_norm, norm


def _project_to_so3(rot: np.ndarray) -> np.ndarray:
    u, _, vh = np.linalg.svd(rot)
    proj = u @ vh
    if np.linalg.det(proj) < 0.0:
        u[:, -1] *= -1.0
        proj = u @ vh
    return proj


def _exp_so3(omega_dt: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(omega_dt))
    if angle < 1e-8:
        return np.eye(3) + _hat(omega_dt)
    axis = omega_dt / angle
    axis_hat = _hat(axis)
    return (
        np.eye(3)
        + np.sin(angle) * axis_hat
        + (1.0 - np.cos(angle)) * (axis_hat @ axis_hat)
    )


def _rotation_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _yaw_from_rotation(rot: np.ndarray) -> float:
    return float(np.arctan2(rot[1, 0], rot[0, 0]))


@dataclass(frozen=True)
class ValidationConfig:
    # Keep these values aligned with tri_quad_payload.default_config().
    dt: float = 0.004
    duration: float = 20.0
    mass: float = 0.9
    gravity: float = 9.81
    inertia_xx: float = 0.02
    inertia_yy: float = 0.02
    inertia_zz: float = 0.04
    joint_damping: float = 0.15
    motor_arm_length: float = 0.22
    motor_thrust_coeff: float = 1e-5
    motor_torque_coeff: float = 8e-7
    motor_max_thrust: float = 10.0
    collective_thrust_min: float = 0.0
    collective_thrust_max: float = 20.0
    roll_pitch_torque_max: float = 2.0
    yaw_torque_max: float = 0.8
    yaw_cmd_max: float = math.pi
    attitude_limit_deg: float = 60.0
    attitude_kp_xy: float = 2.8
    attitude_kp_z: float = 1.4
    attitude_kd_xy: float = 0.18
    attitude_kd_z: float = 0.10

    @property
    def inertia(self) -> np.ndarray:
        return np.diag([self.inertia_xx, self.inertia_yy, self.inertia_zz]).astype(
            np.float64
        )

    @property
    def inertia_inv(self) -> np.ndarray:
        return np.diag(
            [1.0 / self.inertia_xx, 1.0 / self.inertia_yy, 1.0 / self.inertia_zz]
        ).astype(np.float64)

    @property
    def hover_thrust(self) -> float:
        return self.mass * self.gravity

    @property
    def attitude_limit_rad(self) -> float:
        return np.deg2rad(self.attitude_limit_deg)

    @property
    def force_xy_limit(self) -> float:
        return self.collective_thrust_max * np.sin(self.attitude_limit_rad)

    @property
    def torque_limit(self) -> np.ndarray:
        return np.array(
            [
                self.roll_pitch_torque_max,
                self.roll_pitch_torque_max,
                self.yaw_torque_max,
            ],
            dtype=np.float64,
        )

    @property
    def attitude_kp(self) -> np.ndarray:
        return np.array(
            [self.attitude_kp_xy, self.attitude_kp_xy, self.attitude_kp_z],
            dtype=np.float64,
        )

    @property
    def attitude_kd(self) -> np.ndarray:
        return np.array(
            [self.attitude_kd_xy, self.attitude_kd_xy, self.attitude_kd_z],
            dtype=np.float64,
        )

    @property
    def allocation_matrix(self) -> np.ndarray:
        yaw_row = np.array(
            [
                self.motor_torque_coeff / self.motor_thrust_coeff,
                -self.motor_torque_coeff / self.motor_thrust_coeff,
                self.motor_torque_coeff / self.motor_thrust_coeff,
                -self.motor_torque_coeff / self.motor_thrust_coeff,
            ],
            dtype=np.float64,
        )
        arm = self.motor_arm_length
        return np.array(
            [
                [1.0, 1.0, 1.0, 1.0],
                [0.0, arm, 0.0, -arm],
                [-arm, 0.0, arm, 0.0],
                yaw_row,
            ],
            dtype=np.float64,
        )


@dataclass
class QuadState:
    pos: np.ndarray
    vel: np.ndarray
    rot: np.ndarray
    ang_vel: np.ndarray


@dataclass
class ControllerOutput:
    force_cmd_world: np.ndarray
    yaw_cmd: float
    desired_rot: np.ndarray
    torque_cmd: np.ndarray
    motor_thrust: np.ndarray
    motor_omega: np.ndarray
    applied_wrench: np.ndarray


def periodic_reference(t: float, cfg: ValidationConfig) -> tuple[np.ndarray, float]:
    force_cmd = np.array(
        [
            0.26 * cfg.force_xy_limit * np.sin(0.70 * t)
            + 0.08 * cfg.force_xy_limit * np.sin(1.85 * t + 0.2),
            0.24 * cfg.force_xy_limit * np.sin(0.55 * t + 0.9),
            cfg.hover_thrust
            + 1.25 * np.sin(0.90 * t - 0.3)
            + 0.55 * np.sin(1.60 * t + 0.1),
        ],
        dtype=np.float64,
    )
    force_cmd[:2] = np.clip(force_cmd[:2], -cfg.force_xy_limit, cfg.force_xy_limit)
    force_cmd[2] = np.clip(
        force_cmd[2],
        cfg.collective_thrust_min,
        cfg.collective_thrust_max,
    )
    yaw_cmd = (
        0.65 * np.sin(0.35 * t) + 0.22 * np.sin(0.95 * t + 0.4)
    )
    yaw_cmd = float(np.clip(yaw_cmd, -cfg.yaw_cmd_max, cfg.yaw_cmd_max))
    return force_cmd, yaw_cmd


def compute_desired_attitude(force_cmd_world: np.ndarray, yaw_cmd: float) -> np.ndarray:
    b3_des, _ = _safe_normalize(force_cmd_world, np.array([0.0, 0.0, 1.0]))
    yaw_heading = np.array(
        [np.cos(yaw_cmd), np.sin(yaw_cmd), 0.0],
        dtype=np.float64,
    )
    b2_des_raw = np.cross(b3_des, yaw_heading)
    if np.linalg.norm(b2_des_raw) <= 1e-6:
        fallback_heading = (
            np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(b3_des[0]) < 0.9
            else np.array([0.0, 1.0, 0.0], dtype=np.float64)
        )
        b2_des_raw = np.cross(b3_des, fallback_heading)
    b2_des, _ = _safe_normalize(b2_des_raw, np.array([0.0, 1.0, 0.0]))
    b1_des, _ = _safe_normalize(np.cross(b2_des, b3_des), np.array([1.0, 0.0, 0.0]))
    return np.stack([b1_des, b2_des, b3_des], axis=-1)


def se3_controller(
    state: QuadState,
    force_cmd_world: np.ndarray,
    yaw_cmd: float,
    cfg: ValidationConfig,
) -> ControllerOutput:
    desired_rot = compute_desired_attitude(force_cmd_world, yaw_cmd)
    rot_err_mat = desired_rot.T @ state.rot - state.rot.T @ desired_rot
    rot_err = 0.5 * _vee_map(rot_err_mat)
    torque_cmd = -cfg.attitude_kp * rot_err - cfg.attitude_kd * state.ang_vel
    torque_cmd = np.clip(torque_cmd, -cfg.torque_limit, cfg.torque_limit)

    collective_thrust_cmd = float(np.linalg.norm(force_cmd_world))
    collective_thrust_cmd = float(
        np.clip(
            collective_thrust_cmd,
            cfg.collective_thrust_min,
            cfg.collective_thrust_max,
        )
    )

    desired_wrench = np.concatenate(
        [np.array([collective_thrust_cmd], dtype=np.float64), torque_cmd]
    )
    motor_thrust = np.linalg.solve(cfg.allocation_matrix, desired_wrench)
    motor_thrust = np.clip(motor_thrust, 0.0, cfg.motor_max_thrust)
    motor_omega = np.sqrt(np.maximum(motor_thrust, 0.0) / cfg.motor_thrust_coeff)
    applied_wrench = cfg.allocation_matrix @ motor_thrust
    return ControllerOutput(
        force_cmd_world=force_cmd_world,
        yaw_cmd=yaw_cmd,
        desired_rot=desired_rot,
        torque_cmd=torque_cmd,
        motor_thrust=motor_thrust,
        motor_omega=motor_omega,
        applied_wrench=applied_wrench,
    )


def step_dynamics(
    state: QuadState, applied_wrench: np.ndarray, cfg: ValidationConfig
) -> QuadState:
    thrust = float(applied_wrench[0])
    torque = applied_wrench[1:]
    thrust_world = state.rot @ np.array([0.0, 0.0, thrust], dtype=np.float64)
    gravity_force = np.array([0.0, 0.0, -cfg.mass * cfg.gravity], dtype=np.float64)
    damping_force = -cfg.joint_damping * state.vel
    lin_acc = (thrust_world + gravity_force + damping_force) / cfg.mass

    inertia_omega = cfg.inertia @ state.ang_vel
    damping_torque = -cfg.joint_damping * state.ang_vel
    ang_acc = cfg.inertia_inv @ (
        torque + damping_torque - np.cross(state.ang_vel, inertia_omega)
    )

    next_vel = state.vel + lin_acc * cfg.dt
    next_pos = state.pos + 0.5 * (state.vel + next_vel) * cfg.dt
    omega_mid = state.ang_vel + 0.5 * ang_acc * cfg.dt
    next_rot = _project_to_so3(state.rot @ _exp_so3(omega_mid * cfg.dt))
    next_ang_vel = state.ang_vel + ang_acc * cfg.dt
    return QuadState(next_pos, next_vel, next_rot, next_ang_vel)


def initial_state() -> QuadState:
    return QuadState(
        pos=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        vel=np.array([0.35, -0.18, 0.05], dtype=np.float64),
        rot=_rotation_from_rpy(
            np.deg2rad(12.0), np.deg2rad(-9.0), np.deg2rad(18.0)
        ),
        ang_vel=np.array([0.22, -0.16, 0.12], dtype=np.float64),
    )


def run_validation(cfg: ValidationConfig) -> dict[str, np.ndarray]:
    steps = int(round(cfg.duration / cfg.dt))
    time = np.arange(steps, dtype=np.float64) * cfg.dt
    state = initial_state()

    force_cmd = np.zeros((steps, 3), dtype=np.float64)
    force_actual = np.zeros((steps, 3), dtype=np.float64)
    yaw_cmd = np.zeros(steps, dtype=np.float64)
    yaw_actual = np.zeros(steps, dtype=np.float64)
    yaw_error_deg = np.zeros(steps, dtype=np.float64)
    thrust_dir_error_deg = np.zeros(steps, dtype=np.float64)
    torque_cmd = np.zeros((steps, 3), dtype=np.float64)
    torque_actual = np.zeros((steps, 3), dtype=np.float64)
    motor_thrust = np.zeros((steps, 4), dtype=np.float64)
    motor_omega = np.zeros((steps, 4), dtype=np.float64)
    pos = np.zeros((steps, 3), dtype=np.float64)
    vel = np.zeros((steps, 3), dtype=np.float64)
    ang_vel = np.zeros((steps, 3), dtype=np.float64)

    for idx, t in enumerate(time):
        ref_force_cmd, ref_yaw_cmd = periodic_reference(float(t), cfg)
        ctrl = se3_controller(state, ref_force_cmd, ref_yaw_cmd, cfg)

        current_body_z = state.rot[:, 2]
        desired_body_z = ctrl.desired_rot[:, 2]
        thrust_world = state.rot @ np.array(
            [0.0, 0.0, ctrl.applied_wrench[0]], dtype=np.float64
        )
        yaw_now = _yaw_from_rotation(state.rot)

        force_cmd[idx] = ref_force_cmd
        force_actual[idx] = thrust_world
        yaw_cmd[idx] = ref_yaw_cmd
        yaw_actual[idx] = yaw_now
        yaw_error_deg[idx] = np.rad2deg(abs(_wrap_to_pi(ref_yaw_cmd - yaw_now)))
        thrust_dir_error_deg[idx] = np.rad2deg(
            np.arccos(
                np.clip(np.dot(current_body_z, desired_body_z), -1.0, 1.0)
            )
        )
        torque_cmd[idx] = ctrl.torque_cmd
        torque_actual[idx] = ctrl.applied_wrench[1:]
        motor_thrust[idx] = ctrl.motor_thrust
        motor_omega[idx] = ctrl.motor_omega
        pos[idx] = state.pos
        vel[idx] = state.vel
        ang_vel[idx] = state.ang_vel

        state = step_dynamics(state, ctrl.applied_wrench, cfg)

    return {
        "time": time,
        "force_cmd": force_cmd,
        "force_actual": force_actual,
        "yaw_cmd": yaw_cmd,
        "yaw_actual": yaw_actual,
        "yaw_error_deg": yaw_error_deg,
        "thrust_dir_error_deg": thrust_dir_error_deg,
        "torque_cmd": torque_cmd,
        "torque_actual": torque_actual,
        "motor_thrust": motor_thrust,
        "motor_omega": motor_omega,
        "pos": pos,
        "vel": vel,
        "ang_vel": ang_vel,
    }


def summarize_results(log: dict[str, np.ndarray], cfg: ValidationConfig) -> dict[str, float]:
    force_error = log["force_actual"] - log["force_cmd"]
    torque_error = log["torque_actual"] - log["torque_cmd"]
    sat_mask = (log["motor_thrust"] <= 1e-6) | (
        log["motor_thrust"] >= cfg.motor_max_thrust - 1e-6
    )
    summary = {
        "force_rms_error_norm": float(
            np.sqrt(np.mean(np.sum(force_error * force_error, axis=1)))
        ),
        "force_rms_error_x": float(np.sqrt(np.mean(force_error[:, 0] ** 2))),
        "force_rms_error_y": float(np.sqrt(np.mean(force_error[:, 1] ** 2))),
        "force_rms_error_z": float(np.sqrt(np.mean(force_error[:, 2] ** 2))),
        "yaw_rms_error_deg": float(np.sqrt(np.mean(log["yaw_error_deg"] ** 2))),
        "yaw_max_error_deg": float(np.max(log["yaw_error_deg"])),
        "thrust_dir_rms_error_deg": float(
            np.sqrt(np.mean(log["thrust_dir_error_deg"] ** 2))
        ),
        "thrust_dir_max_error_deg": float(np.max(log["thrust_dir_error_deg"])),
        "torque_rms_error_norm": float(
            np.sqrt(np.mean(np.sum(torque_error * torque_error, axis=1)))
        ),
        "motor_saturation_fraction": float(np.mean(np.any(sat_mask, axis=1))),
        "max_motor_thrust": float(np.max(log["motor_thrust"])),
        "mean_speed": float(np.mean(np.linalg.norm(log["vel"], axis=1))),
    }
    return summary


def assess_summary(summary: dict[str, float]) -> str:
    if (
        summary["force_rms_error_norm"] < 1.8
        and summary["yaw_rms_error_deg"] < 12.0
        and summary["thrust_dir_rms_error_deg"] < 8.0
        and summary["motor_saturation_fraction"] < 0.10
    ):
        return (
            "Assessment: the current SE(3) controller gains are reasonable for "
            "this periodic force+yaw profile. Tracking stays tight without heavy "
            "mixer saturation."
        )
    return (
        "Assessment: the controller is stable on this profile, but the tracking "
        "or saturation margins suggest the gains/reference amplitude still need "
        "retuning."
    )


def maybe_plot(
    log: dict[str, np.ndarray],
    summary: dict[str, float],
    save_path: Path | None,
    show_plot: bool,
) -> None:
    if not save_path and not show_plot:
        return

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipped plotting.")
        return

    time = log["time"]
    fig, axes = plt.subplots(4, 1, figsize=(11, 12), sharex=True)

    force_labels = ("Fx", "Fy", "Fz")
    for axis, label in enumerate(force_labels):
        axes[0].plot(time, log["force_cmd"][:, axis], "--", linewidth=1.5, label=f"{label} cmd")
        axes[0].plot(time, log["force_actual"][:, axis], linewidth=1.2, label=f"{label} actual")
    axes[0].set_ylabel("World force [N]")
    axes[0].legend(ncol=3, fontsize=9)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(time, np.rad2deg(log["yaw_cmd"]), "--", label="yaw cmd")
    axes[1].plot(time, np.rad2deg(log["yaw_actual"]), label="yaw actual")
    axes[1].plot(time, log["yaw_error_deg"], label="|yaw error|")
    axes[1].set_ylabel("Yaw [deg]")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(time, log["thrust_dir_error_deg"], label="thrust-dir error")
    axes[2].plot(time, np.linalg.norm(log["torque_cmd"], axis=1), label="|tau cmd|")
    axes[2].plot(time, np.linalg.norm(log["torque_actual"], axis=1), label="|tau actual|")
    axes[2].set_ylabel("Error / torque")
    axes[2].legend(fontsize=9)
    axes[2].grid(True, alpha=0.3)

    for motor_idx in range(log["motor_thrust"].shape[1]):
        axes[3].plot(
            time,
            log["motor_thrust"][:, motor_idx],
            label=f"motor {motor_idx + 1}",
        )
    axes[3].set_ylabel("Motor thrust [N]")
    axes[3].set_xlabel("Time [s]")
    axes[3].legend(ncol=4, fontsize=9)
    axes[3].grid(True, alpha=0.3)

    fig.suptitle(
        (
            "Single-UAV SE(3) validation | "
            f"force RMS={summary['force_rms_error_norm']:.2f} N, "
            f"yaw RMS={summary['yaw_rms_error_deg']:.1f} deg, "
            f"dir RMS={summary['thrust_dir_rms_error_deg']:.1f} deg"
        ),
        fontsize=12,
    )
    fig.tight_layout()

    if save_path:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160, bbox_inches="tight")
        print(f"Saved plot to {save_path}")
    if show_plot:
        plt.show()
    plt.close(fig)


def save_npz(
    log: dict[str, np.ndarray],
    summary: dict[str, float],
    cfg: ValidationConfig,
    save_path: Path | None,
) -> None:
    if save_path is None:
        return
    save_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        key: value for key, value in log.items()
    }
    for key, value in summary.items():
        payload[f"summary/{key}"] = np.array(value, dtype=np.float64)
    payload["config/dt"] = np.array(cfg.dt, dtype=np.float64)
    payload["config/duration"] = np.array(cfg.duration, dtype=np.float64)
    np.savez_compressed(save_path, **payload)
    print(f"Saved data to {save_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the single-UAV SE(3) attitude controller used by "
            "tri_quad_payload against a periodic force+yaw reference."
        )
    )
    parser.add_argument("--duration", type=float, default=20.0)
    parser.add_argument("--dt", type=float, default=0.004)
    parser.add_argument(
        "--save-plot",
        type=Path,
        default=Path("quad_ref/se3_controller_validation.png"),
    )
    parser.add_argument(
        "--save-npz",
        type=Path,
        default=Path("quad_ref/se3_controller_validation.npz"),
    )
    parser.add_argument("--show-plot", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--attitude-kp-xy", type=float, default=2.8)
    parser.add_argument("--attitude-kp-z", type=float, default=1.4)
    parser.add_argument("--attitude-kd-xy", type=float, default=0.18)
    parser.add_argument("--attitude-kd-z", type=float, default=0.10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ValidationConfig(
        dt=args.dt,
        duration=args.duration,
        attitude_kp_xy=args.attitude_kp_xy,
        attitude_kp_z=args.attitude_kp_z,
        attitude_kd_xy=args.attitude_kd_xy,
        attitude_kd_z=args.attitude_kd_z,
    )

    log = run_validation(cfg)
    summary = summarize_results(log, cfg)

    print("Single-UAV SE(3) controller validation")
    print(f"Duration: {cfg.duration:.2f} s, dt: {cfg.dt:.4f} s")
    print(
        "Force RMS error [N]: "
        f"{summary['force_rms_error_norm']:.3f} "
        f"(x={summary['force_rms_error_x']:.3f}, "
        f"y={summary['force_rms_error_y']:.3f}, "
        f"z={summary['force_rms_error_z']:.3f})"
    )
    print(
        "Yaw error [deg]: "
        f"rms={summary['yaw_rms_error_deg']:.3f}, "
        f"max={summary['yaw_max_error_deg']:.3f}"
    )
    print(
        "Thrust-direction error [deg]: "
        f"rms={summary['thrust_dir_rms_error_deg']:.3f}, "
        f"max={summary['thrust_dir_max_error_deg']:.3f}"
    )
    print(
        "Torque RMS error [Nm]: "
        f"{summary['torque_rms_error_norm']:.3f}"
    )
    print(
        "Motor saturation fraction: "
        f"{100.0 * summary['motor_saturation_fraction']:.2f}%"
    )
    print(f"Max motor thrust: {summary['max_motor_thrust']:.3f} N")
    print(f"Mean translational speed: {summary['mean_speed']:.3f} m/s")
    print("Note: this check has no outer position loop, so translational drift is expected.")
    print(assess_summary(summary))

    save_npz(log, summary, cfg, save_path=args.save_npz)
    save_plot = None if args.no_plot else args.save_plot
    maybe_plot(log, summary, save_path=save_plot, show_plot=args.show_plot)


if __name__ == "__main__":
    main()
