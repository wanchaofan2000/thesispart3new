"""Run a trained tri-quad PPO policy on a circular payload reference."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Sequence

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from brax.training import networks as brax_networks
from brax.training.acme import running_statistics
from brax.training.agents.ppo import checkpoint as ppo_checkpoint
from brax.training.agents.ppo import networks as ppo_networks
import jax
import jax.numpy as jp
import mediapy as media
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgba
from ml_collections import config_dict
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import mujoco
import numpy as np

from mujoco_playground._src.dm_control_suite import tri_quad_payload

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_OUTPUT_DIRNAME = "circle_demo"
_THESIS_FIGURE_DPI = 300
_THESIS_ENGLISH_FONT_CANDIDATES = (
    "Times New Roman",
    "Nimbus Roman",
    "Nimbus Roman No9 L",
    "TeX Gyre Termes",
    "Liberation Serif",
    "DejaVu Serif",
)
_THESIS_CHINESE_FONT_CANDIDATES = (
    "SimSun",
    "NSimSun",
    "宋体",
    "Songti SC",
    "STSong",
    "Noto Serif CJK SC",
    "AR PL UMing CN",
)
_THESIS_TITLE_FONTSIZE = 28 * 2 / 3
_THESIS_LEGEND_FONTSIZE = 13.5
_THESIS_LATIN_DIGIT_RE = re.compile(r"[A-Za-z0-9]+")


def _format_mixed_font_text(text: str) -> str:
  if "$" in text:
    return text
  return _THESIS_LATIN_DIGIT_RE.sub(
      lambda match: rf"$\mathrm{{{match.group(0)}}}$", text
  )


def _configure_thesis_plot_style() -> None:
  from matplotlib import font_manager

  available_fonts = {font.name for font in font_manager.fontManager.ttflist}
  english_font = next(
      (
          font_name
          for font_name in _THESIS_ENGLISH_FONT_CANDIDATES
          if font_name in available_fonts
      ),
      "DejaVu Serif",
  )
  chinese_font = next(
      (
          font_name
          for font_name in _THESIS_CHINESE_FONT_CANDIDATES
          if font_name in available_fonts
      ),
      english_font,
  )

  plt.rcParams.update(
      {
          "figure.dpi": _THESIS_FIGURE_DPI,
          "savefig.dpi": _THESIS_FIGURE_DPI,
          "font.family": [english_font],
          "font.serif": [english_font, chinese_font, "DejaVu Serif"],
          "mathtext.fontset": "custom",
          "mathtext.rm": english_font,
          "mathtext.it": english_font,
          "mathtext.bf": english_font,
          "mathtext.bfit": english_font,
          "mathtext.cal": english_font,
          "mathtext.sf": english_font,
          "mathtext.tt": english_font,
          "mathtext.default": "rm",
          "axes.unicode_minus": False,
      }
  )
  return chinese_font, english_font


def _apply_axis_font(ax, chinese_font: str, english_font: str) -> None:
  from matplotlib.font_manager import FontProperties

  def _set_title_font(text) -> None:
    if text is None:
      return
    text.set_text(_format_mixed_font_text(text.get_text()))
    text.set_fontproperties(
        FontProperties(family=chinese_font, size=_THESIS_TITLE_FONTSIZE)
    )

  def _set_text_font(text, family: str, mixed_text: bool = False) -> None:
    if text is None:
      return
    if mixed_text:
      text.set_text(_format_mixed_font_text(text.get_text()))
    text.set_fontproperties(
        FontProperties(
            family=family,
            size=text.get_fontsize(),
            weight=text.get_fontweight(),
            style=text.get_fontstyle(),
        )
    )

  _set_title_font(ax.title)

  text_artists = [ax.xaxis.label, ax.yaxis.label]
  if hasattr(ax, "zaxis"):
    text_artists.append(ax.zaxis.label)
  for artist in text_artists:
    _set_text_font(artist, chinese_font, mixed_text=True)

  legend = ax.get_legend()
  if legend is not None:
    for text in legend.get_texts():
      _set_text_font(text, chinese_font, mixed_text=True)
    _set_text_font(legend.get_title(), chinese_font, mixed_text=True)

  tick_labels = list(ax.get_xticklabels()) + list(ax.get_yticklabels())
  if hasattr(ax, "get_zticklabels"):
    tick_labels += list(ax.get_zticklabels())
  for tick_label in tick_labels:
    _set_text_font(tick_label, english_font)

  offset_texts = [
      ax.xaxis.get_offset_text(),
      ax.yaxis.get_offset_text(),
  ]
  if hasattr(ax, "zaxis"):
    offset_texts.append(ax.zaxis.get_offset_text())
  for offset_text in offset_texts:
    _set_text_font(offset_text, english_font)


def _parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description=(
          "Load a trained TriQuadPayload PPO checkpoint, track a circular"
          " reference, and export video plus trajectory figures."
      )
  )
  parser.add_argument(
      "--checkpoint_path",
      type=Path,
      default=None,
      help=(
          "Checkpoint step directory, checkpoints root, or experiment logdir."
          " Defaults to the latest TriQuadPayload run in logs/."
      ),
  )
  parser.add_argument(
      "--output_dir",
      type=Path,
      default=None,
      help="Directory to write the demo artifacts into.",
  )
  parser.add_argument("--seed", type=int, default=1, help="Reset RNG seed.")
  parser.add_argument(
      "--duration",
      type=float,
      default=6.0,
      help="Total rollout time in seconds.",
  )
  parser.add_argument(
      "--hold_time",
      type=float,
      default=2.0,
      help="Blend time from the reset target to the circular reference.",
  )
  parser.add_argument(
      "--radius",
      type=float,
      default=0.80,
      help="Circle radius in meters.",
  )
  parser.add_argument(
      "--period",
      type=float,
      default=6.0,
      help="Circle period in seconds.",
  )
  parser.add_argument(
      "--phase_deg",
      type=float,
      default=0.0,
      help="Initial circle phase in degrees.",
  )
  parser.add_argument(
      "--center_x", type=float, default=0.0, help="Circle center x in meters."
  )
  parser.add_argument(
      "--center_y", type=float, default=0.0, help="Circle center y in meters."
  )
  parser.add_argument(
      "--center_z", type=float, default=1.15, help="Circle center z in meters."
  )
  parser.add_argument(
      "--render_every",
      type=int,
      default=2,
      help="Subsample factor for rendered frames.",
  )
  parser.add_argument(
      "--skip_video",
      action="store_true",
      help="Only export figures and raw stats.",
  )
  parser.add_argument(
      "--stop_on_done",
      action="store_true",
      help="Stop rollout on the first terminal flag instead of running full duration.",
  )
  parser.add_argument(
      "--disable_jit",
      action="store_true",
      help="Skip jitting policy and env.step. Useful for quick debugging.",
  )
  return parser.parse_args()


def _latest_checkpoint_dir(base: Path) -> Path:
  step_dirs = sorted(p for p in base.iterdir() if p.is_dir() and p.name.isdigit())
  if not step_dirs:
    raise FileNotFoundError(f"No numeric checkpoint directories found under {base}")
  return step_dirs[-1]


def _resolve_checkpoint_dir(path: Path | None) -> Path:
  if path is None:
    logdirs = sorted(_REPO_ROOT.glob("logs/TriQuadPayload-*"))
    if not logdirs:
      raise FileNotFoundError("No TriQuadPayload logs found under logs/.")
    return _latest_checkpoint_dir(logdirs[-1] / "checkpoints")

  path = path.expanduser().resolve()
  if path.is_dir() and (path / "ppo_network_config.json").exists():
    return path
  if path.is_dir() and (path / "checkpoints").exists():
    return _latest_checkpoint_dir(path / "checkpoints")
  if path.is_dir() and (path / "config.json").exists():
    return _latest_checkpoint_dir(path)
  if path.is_dir():
    return _latest_checkpoint_dir(path)
  raise FileNotFoundError(f"Checkpoint path does not exist or is not a directory: {path}")


def _load_env_config(checkpoint_dir: Path, duration: float) -> config_dict.ConfigDict:
  config_path = checkpoint_dir.parent / "config.json"
  config = tri_quad_payload.default_config()
  if config_path.exists():
    with config_path.open("r", encoding="utf-8") as fp:
      config.update_from_flattened_dict(json.load(fp))
  config.impl = "jax"
  config.vision = False
  required_episode_length = int(math.ceil(duration / float(config.ctrl_dt))) + 2
  if required_episode_length > int(config.episode_length):
    config.episode_length = required_episode_length
  return config


def _load_policy_from_checkpoint(checkpoint_dir: Path, env: tri_quad_payload.Hover):
  config_path = checkpoint_dir / "ppo_network_config.json"
  if not config_path.exists():
    raise FileNotFoundError(f"PPO checkpoint config not found: {config_path}")

  with config_path.open("r", encoding="utf-8") as fp:
    checkpoint_cfg = json.load(fp)

  network_kwargs = dict(checkpoint_cfg["network_factory_kwargs"])
  activation_name = network_kwargs.get("activation")
  if activation_name is not None:
    network_kwargs["activation"] = brax_networks.ACTIVATION[activation_name]

  for key in (
      "policy_network_kernel_init_fn",
      "value_network_kernel_init_fn",
      "mean_kernel_init_fn",
  ):
    init_name = network_kwargs.get(key)
    if init_name is not None:
      network_kwargs[key] = brax_networks.KERNEL_INITIALIZER[init_name]

  preprocess_fn = (
      running_statistics.normalize
      if checkpoint_cfg.get("normalize_observations", False)
      else (lambda obs, params: obs)
  )
  ppo_network = ppo_networks.make_ppo_networks(
      env.observation_size,
      env.action_size,
      preprocess_observations_fn=preprocess_fn,
      **network_kwargs,
  )
  params = ppo_checkpoint.load(checkpoint_dir)
  make_policy = ppo_networks.make_inference_fn(ppo_network)
  return make_policy(params, deterministic=True)


def _smoothstep(x: float) -> float:
  x = float(np.clip(x, 0.0, 1.0))
  return x * x * (3.0 - 2.0 * x)


def _circle_target(
    t: float,
    initial_target: np.ndarray,
    *,
    center: np.ndarray,
    radius: float,
    period: float,
    hold_time: float,
    phase: float,
) -> np.ndarray:
  circle_angle = phase
  if t > hold_time:
    circle_angle += 2.0 * math.pi * (t - hold_time) / period
  circle_target = center + radius * np.array(
      [math.cos(circle_angle), math.sin(circle_angle), 0.0], dtype=np.float64
  )
  if hold_time <= 0.0:
    return circle_target
  blend = _smoothstep(t / hold_time)
  return (1.0 - blend) * initial_target + blend * circle_target


def _apply_target(
    env: tri_quad_payload.Hover,
    state,
    target_pos: np.ndarray,
):
  target = jp.asarray(target_pos, dtype=jp.float32)
  mocap_pos = state.data.mocap_pos.at[env._target_mocap_id].set(target)  # pylint: disable=protected-access
  data = state.data.replace(mocap_pos=mocap_pos)
  task = env._get_task_state(data)  # pylint: disable=protected-access
  base_obs = env._get_base_obs(task)  # pylint: disable=protected-access
  obs_hist = state.info["obs_hist"].at[-1].set(base_obs)

  info = dict(state.info)
  info["obs_hist"] = obs_hist
  info["prev_pos_error"] = task["pos_error"]
  info["prev_potential"] = task["potential"]

  metrics = dict(state.metrics)
  metrics["task/pos_error"] = task["pos_error"]
  metrics["task/vel_error"] = task["vel_error"]
  metrics["task/max_uav_omega"] = task["max_uav_omega"]
  metrics["task/max_rope_angle_deg"] = task["max_rope_angle"] * 180.0 / jp.pi
  metrics["task/min_uav_distance"] = task["min_uav_distance"]

  return state.replace(
      data=data,
      obs=obs_hist.reshape((-1,)),
      metrics=metrics,
      info=info,
  )


def _done_reason(metrics: dict[str, jp.ndarray]) -> str | None:
  for key, reason in (
      ("done/success", "success"),
      ("done/failure_uav_collision", "uav_collision"),
      ("done/failure_uav_low", "uav_too_low"),
      ("done/failure_payload_low", "payload_too_low"),
      ("done/failure_rope_angle", "rope_angle"),
      ("done/failure_attitude", "attitude"),
      ("done/failure_oob", "out_of_bounds"),
      ("done/failure_numeric", "numeric"),
      ("done/failure", "failure"),
      ("done/timeout", "timeout"),
  ):
    value = metrics.get(key)
    if value is not None and float(value) > 0.5:
      return reason
  return None


def _extract_rollout_stats(
    env: tri_quad_payload.Hover,
    trajectory: Sequence,
) -> dict[str, np.ndarray]:
  qpos = np.stack([np.asarray(state.data.qpos) for state in trajectory], axis=0)
  qvel = np.stack([np.asarray(state.data.qvel) for state in trajectory], axis=0)
  time_axis = np.stack([np.asarray(state.data.time) for state in trajectory], axis=0)
  mocap_pos = np.stack([np.asarray(state.data.mocap_pos) for state in trajectory], axis=0)

  payload_pos = qpos[
      :, env._payload_qposadr : env._payload_qposadr + 3  # pylint: disable=protected-access
  ]
  payload_vel = qvel[
      :, env._payload_qveladr : env._payload_qveladr + 3  # pylint: disable=protected-access
  ]
  target_pos = mocap_pos[
      :, env._target_mocap_id, :  # pylint: disable=protected-access
  ]
  uav_pos = np.stack(
      [
          qpos[:, adr : adr + 3]
          for adr in env._uav_qposadr  # pylint: disable=protected-access
      ],
      axis=1,
  )
  rewards = np.asarray([float(state.reward) for state in trajectory], dtype=np.float64)

  relative_position_error = np.linalg.norm(target_pos - payload_pos, axis=1)
  payload_speed = np.linalg.norm(payload_vel, axis=1)
  pairwise_dists = np.stack(
      [
          np.linalg.norm(uav_pos[:, i] - uav_pos[:, j], axis=1)
          for i, j in zip(
              np.asarray(env._uav_pair_i),  # pylint: disable=protected-access
              np.asarray(env._uav_pair_j),  # pylint: disable=protected-access
          )
      ],
      axis=1,
  )
  min_uav_distance = pairwise_dists.min(axis=1)
  rope_vec = uav_pos - payload_pos[:, None, :]
  rope_len = np.linalg.norm(rope_vec, axis=2, keepdims=True)
  rope_dir = rope_vec / np.maximum(rope_len, 1e-6)
  rope_angles_deg = np.degrees(np.arccos(np.clip(rope_dir[:, :, 2], -1.0, 1.0)))
  max_rope_angle_deg = rope_angles_deg.max(axis=1)

  return {
      "time": time_axis,
      "payload_pos": payload_pos,
      "payload_vel": payload_vel,
      "target_pos": target_pos,
      "uav_pos": uav_pos,
      "reward": rewards,
      "relative_position_error": relative_position_error,
      "payload_speed": payload_speed,
      "min_uav_distance": min_uav_distance,
      "max_rope_angle_deg": max_rope_angle_deg,
  }


def _set_axes_equal(ax, points: np.ndarray) -> None:
  mins = points.min(axis=0)
  maxs = points.max(axis=0)
  centers = 0.5 * (mins + maxs)
  radius = 0.5 * np.max(maxs - mins)
  radius = max(radius, 0.1)
  ax.set_xlim(centers[0] - radius, centers[0] + radius)
  ax.set_ylim(centers[1] - radius, centers[1] + radius)
  ax.set_zlim(centers[2] - radius, centers[2] + radius)
  ax.set_box_aspect((1.0, 1.0, 0.8))


def _add_gradient_traj(
    ax,
    points: np.ndarray,
    color: str,
    label: str,
    linewidth: float = 2.4,
) -> None:
  if len(points) < 2:
    return
  segments = np.stack([points[:-1], points[1:]], axis=1)
  rgba = np.tile(np.asarray(to_rgba(color)), (len(segments), 1))
  rgba[:, 3] = np.linspace(0.08, 0.95, len(segments))
  widths = np.linspace(0.8 * linewidth, linewidth, len(segments))
  collection = Line3DCollection(segments, colors=rgba, linewidths=widths)
  ax.add_collection3d(collection)
  ax.scatter(*points[0], color=color, s=26, alpha=0.35, marker="o")
  ax.scatter(*points[-1], color=color, s=64, alpha=1.0, marker="o", label=label)


def _plot_time_response(stats: dict[str, np.ndarray], output_path: Path) -> None:
  chinese_font, english_font = _configure_thesis_plot_style()
  time_axis = stats["time"]
  metric_specs = (
      ("relative_position_error", "位置误差（米）", "#F57C00"),
      ("payload_speed", "载荷速度（米/秒）", "#1E88E5"),
      ("min_uav_distance", "最小无人机间距（米）", "#43A047"),
      ("max_rope_angle_deg", "最大绳索夹角（度）", "#E53935"),
  )

  fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8), sharex=True)
  axes = axes.ravel()
  for idx, (ax, (key, ylabel, color)) in enumerate(zip(axes, metric_specs)):
    ax.plot(time_axis, stats[key], linewidth=1.9, color=color)
    ax.set_ylabel(ylabel, fontsize=13)
    if idx >= 2:
      ax.set_xlabel("时间（秒）", fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="both", labelsize=11)
    _apply_axis_font(ax, chinese_font, english_font)

  suptitle = fig.suptitle("三机协同吊载圆轨迹跟踪响应", fontsize=_THESIS_TITLE_FONTSIZE)
  from matplotlib.font_manager import FontProperties
  suptitle.set_text(_format_mixed_font_text(suptitle.get_text()))
  suptitle.set_fontproperties(
      FontProperties(family=chinese_font, size=_THESIS_TITLE_FONTSIZE)
  )
  fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
  fig.savefig(output_path.as_posix(), dpi=_THESIS_FIGURE_DPI, bbox_inches="tight")
  plt.close(fig)


def _plot_gradient_trajectory(
    stats: dict[str, np.ndarray],
    output_path: Path,
) -> None:
  chinese_font, english_font = _configure_thesis_plot_style()
  payload_pos = stats["payload_pos"]
  target_pos = stats["target_pos"]
  uav_pos = stats["uav_pos"]

  fig = plt.figure(figsize=(10.5, 8.2))
  ax = fig.add_subplot(111, projection="3d")

  ax.plot(
      target_pos[:, 0],
      target_pos[:, 1],
      target_pos[:, 2],
      color="#222222",
      linestyle="--",
      linewidth=1.4,
      alpha=0.75,
      label="目标轨迹",
  )
  ax.scatter(
      target_pos[0, 0],
      target_pos[0, 1],
      target_pos[0, 2],
      color="#555555",
      s=42,
      marker="^",
      alpha=0.9,
      label="目标起点",
  )

  _add_gradient_traj(ax, payload_pos, "#FB8C00", "载荷", linewidth=3.0)
  _add_gradient_traj(ax, uav_pos[:, 0, :], "#1565C0", "无人机1")
  _add_gradient_traj(ax, uav_pos[:, 1, :], "#2E7D32", "无人机2")
  _add_gradient_traj(ax, uav_pos[:, 2, :], "#C62828", "无人机3")

  payload_end = payload_pos[-1]
  rope_colors = ("#1565C0", "#2E7D32", "#C62828")
  for idx, rope_color in enumerate(rope_colors):
    uav_end = uav_pos[-1, idx]
    ax.plot(
        [payload_end[0], uav_end[0]],
        [payload_end[1], uav_end[1]],
        [payload_end[2], uav_end[2]],
        linestyle="--",
        linewidth=1.4,
        color=rope_color,
        alpha=0.8,
    )

  all_points = np.concatenate(
      [payload_pos, target_pos, uav_pos.reshape((-1, 3))], axis=0
  )
  _set_axes_equal(ax, all_points)
  ax.set_xlabel("x轴（米）")
  ax.set_ylabel("y轴（米）")
  ax.set_zlabel("z轴（米）")
  ax.set_title("三机协同吊载圆轨迹跟踪", fontsize=_THESIS_TITLE_FONTSIZE, pad=16.0)
  ax.view_init(elev=24.0, azim=-54.0)
  ax.legend(loc="upper left", fontsize=_THESIS_LEGEND_FONTSIZE)
  _apply_axis_font(ax, chinese_font, english_font)
  fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.92)
  fig.savefig(output_path.as_posix(), dpi=_THESIS_FIGURE_DPI, bbox_inches="tight")
  plt.close(fig)


def _save_summary(
    output_dir: Path,
    checkpoint_dir: Path,
    stats: dict[str, np.ndarray],
    first_done_reason: str | None,
    first_done_time: float | None,
    first_done_step: int | None,
    args: argparse.Namespace,
) -> None:
  summary = {
      "checkpoint_dir": checkpoint_dir.as_posix(),
      "first_done_reason": first_done_reason,
      "first_done_time": first_done_time,
      "first_done_step": first_done_step,
      "stop_on_done": bool(args.stop_on_done),
      "num_steps": int(stats["time"].shape[0]),
      "duration": float(stats["time"][-1]) if len(stats["time"]) else 0.0,
      "final_position_error": float(stats["relative_position_error"][-1]),
      "mean_position_error": float(np.mean(stats["relative_position_error"])),
      "max_position_error": float(np.max(stats["relative_position_error"])),
      "mean_payload_speed": float(np.mean(stats["payload_speed"])),
      "min_uav_distance": float(np.min(stats["min_uav_distance"])),
      "max_rope_angle_deg": float(np.max(stats["max_rope_angle_deg"])),
      "circle_reference": {
          "center_x": float(args.center_x),
          "center_y": float(args.center_y),
          "center_z": float(args.center_z),
          "radius": float(args.radius),
          "period": float(args.period),
          "phase_deg": float(args.phase_deg),
          "hold_time": float(args.hold_time),
      },
  }
  with (output_dir / "circle_demo_summary.json").open("w", encoding="utf-8") as fp:
    json.dump(summary, fp, ensure_ascii=False, indent=2)


def main() -> None:
  args = _parse_args()
  checkpoint_dir = _resolve_checkpoint_dir(args.checkpoint_path)
  output_dir = (
      args.output_dir.expanduser().resolve()
      if args.output_dir is not None
      else checkpoint_dir.parent.parent / _DEFAULT_OUTPUT_DIRNAME
  )
  output_dir.mkdir(parents=True, exist_ok=True)

  config = _load_env_config(checkpoint_dir, args.duration)
  env = tri_quad_payload.Hover(config=config)
  policy = _load_policy_from_checkpoint(checkpoint_dir, env)
  if not args.disable_jit:
    policy = jax.jit(policy)
    step_fn = jax.jit(env.step)
  else:
    step_fn = env.step

  rng = jax.random.PRNGKey(args.seed)
  reset_key, rng = jax.random.split(rng)
  state = env.reset(reset_key)

  center = np.array([args.center_x, args.center_y, args.center_z], dtype=np.float64)
  phase = math.radians(args.phase_deg)
  initial_target = np.asarray(state.data.mocap_pos[env._target_mocap_id], dtype=np.float64)  # pylint: disable=protected-access

  trajectory = []
  n_steps = int(math.ceil(args.duration / env.dt))
  first_done_reason = None
  first_done_time = None
  first_done_step = None

  initial_command = _circle_target(
      0.0,
      initial_target,
      center=center,
      radius=args.radius,
      period=args.period,
      hold_time=args.hold_time,
      phase=phase,
  )
  state = _apply_target(env, state, initial_command)
  trajectory.append(state)

  for step_idx in range(n_steps):
    t = step_idx * env.dt
    target_pos = _circle_target(
        t,
        initial_target,
        center=center,
        radius=args.radius,
        period=args.period,
        hold_time=args.hold_time,
        phase=phase,
    )
    state = _apply_target(env, state, target_pos)
    rng, act_key = jax.random.split(rng)
    action, _ = policy(state.obs, act_key)
    state = step_fn(state, action)
    trajectory.append(state)

    if float(state.done) > 0.5:
      if first_done_reason is None:
        first_done_reason = _done_reason(state.metrics)
        first_done_time = float(state.data.time)
        first_done_step = step_idx + 1
      if args.stop_on_done:
        break

  stats = _extract_rollout_stats(env, trajectory)
  np.savez_compressed((output_dir / "circle_demo_rollout_stats.npz").as_posix(), **stats)
  _plot_time_response(stats, output_dir / "circle_time_response.png")
  _plot_gradient_trajectory(stats, output_dir / "circle_trajectory_gradient.png")
  _save_summary(
      output_dir,
      checkpoint_dir,
      stats,
      first_done_reason,
      first_done_time,
      first_done_step,
      args,
  )

  if not args.skip_video:
    render_every = max(1, args.render_every)
    fps = 1.0 / env.dt / render_every
    scene_option = mujoco.MjvOption()
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = False
    scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False
    frames = env.render(
        trajectory[::render_every],
        height=480,
        width=640,
        scene_option=scene_option,
    )
    media.write_video((output_dir / "circle_demo.mp4").as_posix(), frames, fps=fps)

  print(f"Checkpoint: {checkpoint_dir}")
  print(f"Artifacts written to: {output_dir}")
  print(
      "Final position error:"
      f" {float(stats['relative_position_error'][-1]):.3f} m |"
      f" max rope angle: {float(np.max(stats['max_rope_angle_deg'])):.2f} deg |"
      f" min UAV distance: {float(np.min(stats['min_uav_distance'])):.3f} m"
  )
  if first_done_reason is not None:
    print(
        "First terminal event observed:"
        f" {first_done_reason} at t={first_done_time:.2f}s"
        f" (step {first_done_step})"
    )


if __name__ == "__main__":
  main()
