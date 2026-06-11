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
"""Train a PPO agent using JAX on the specified environment."""

import csv
import datetime
import functools
import json
import os
import re
import time
import warnings

xla_flags = os.environ.get("XLA_FLAGS", "")
if "--xla_gpu_triton_gemm_any=True" not in xla_flags:
  xla_flags = f"{xla_flags} --xla_gpu_triton_gemm_any=True".strip()
os.environ["XLA_FLAGS"] = xla_flags
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MUJOCO_GL", "egl")

from absl import app
from absl import flags
from absl import logging
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import networks_vision as ppo_networks_vision
from brax.training.agents.ppo import train as ppo
from etils import epath
import jax
import jax.numpy as jp
import mediapy as media
from ml_collections import config_dict
import mujoco
import mujoco_playground
from mujoco_playground import registry
from mujoco_playground import wrapper
from mujoco_playground.config import dm_control_suite_params
from mujoco_playground.config import locomotion_params
from mujoco_playground.config import manipulation_params
import numpy as np
import tensorboardX

try:
  import wandb
except ImportError:
  wandb = None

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


def _configure_triquad_plot_style() -> None:
  import matplotlib as mpl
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

  mpl.rcParams.update(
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


def _apply_triquad_axis_font(ax, chinese_font: str, english_font: str) -> None:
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


# Ignore the info logs from brax
logging.set_verbosity(logging.WARNING)

# Suppress warnings

# Suppress RuntimeWarnings from JAX
warnings.filterwarnings("ignore", category=RuntimeWarning, module="jax")
# Suppress DeprecationWarnings from JAX
warnings.filterwarnings("ignore", category=DeprecationWarning, module="jax")
# Suppress UserWarnings from absl (used by JAX and TensorFlow)
warnings.filterwarnings("ignore", category=UserWarning, module="absl")


_ENV_NAME = flags.DEFINE_string(
    "env_name",
    "LeapCubeReorient",
    f"Name of the environment. One of {', '.join(registry.ALL_ENVS)}",
)
_IMPL = flags.DEFINE_enum("impl", "jax", ["jax", "warp"], "MJX implementation")
_PLAYGROUND_CONFIG_OVERRIDES = flags.DEFINE_string(
    "playground_config_overrides",
    None,
    "Overrides for the playground env config.",
)
_VISION = flags.DEFINE_boolean("vision", False, "Use vision input")
_LOAD_CHECKPOINT_PATH = flags.DEFINE_string(
    "load_checkpoint_path", None, "Path to load checkpoint from"
)
_SUFFIX = flags.DEFINE_string("suffix", None, "Suffix for the experiment name")
_PLAY_ONLY = flags.DEFINE_boolean(
    "play_only", False, "If true, only play with the model and do not train"
)
_USE_WANDB = flags.DEFINE_boolean(
    "use_wandb",
    False,
    "Use Weights & Biases for logging (ignored in play-only mode)",
)
_USE_TB = flags.DEFINE_boolean(
    "use_tb", False, "Use TensorBoard for logging (ignored in play-only mode)"
)
_DOMAIN_RANDOMIZATION = flags.DEFINE_boolean(
    "domain_randomization", False, "Use domain randomization"
)
_SEED = flags.DEFINE_integer("seed", 1, "Random seed")
_NUM_TIMESTEPS = flags.DEFINE_integer(
    "num_timesteps", 1_000_000, "Number of timesteps"
)
_NUM_VIDEOS = flags.DEFINE_integer(
    "num_videos", 1, "Number of videos to record after training."
)
_NUM_EVALS = flags.DEFINE_integer("num_evals", 5, "Number of evaluations")
_NUM_RESETS_PER_EVAL = flags.DEFINE_integer(
    "num_resets_per_eval", 10, "Number of environment resets between evaluations"
)
_REWARD_SCALING = flags.DEFINE_float("reward_scaling", 0.1, "Reward scaling")
_EPISODE_LENGTH = flags.DEFINE_integer("episode_length", 1000, "Episode length")
_NORMALIZE_OBSERVATIONS = flags.DEFINE_boolean(
    "normalize_observations", True, "Normalize observations"
)
_ACTION_REPEAT = flags.DEFINE_integer("action_repeat", 1, "Action repeat")
_UNROLL_LENGTH = flags.DEFINE_integer("unroll_length", 10, "Unroll length")
_NUM_MINIBATCHES = flags.DEFINE_integer(
    "num_minibatches", 8, "Number of minibatches"
)
_NUM_UPDATES_PER_BATCH = flags.DEFINE_integer(
    "num_updates_per_batch", 8, "Number of updates per batch"
)
_DISCOUNTING = flags.DEFINE_float("discounting", 0.97, "Discounting")
_LEARNING_RATE = flags.DEFINE_float("learning_rate", 5e-4, "Learning rate")
_ENTROPY_COST = flags.DEFINE_float("entropy_cost", 5e-3, "Entropy cost")
_NUM_ENVS = flags.DEFINE_integer("num_envs", 1024, "Number of environments")
_NUM_EVAL_ENVS = flags.DEFINE_integer(
    "num_eval_envs", 128, "Number of evaluation environments"
)
_BATCH_SIZE = flags.DEFINE_integer("batch_size", 256, "Batch size")
_MAX_GRAD_NORM = flags.DEFINE_float("max_grad_norm", 1.0, "Max grad norm")
_CLIPPING_EPSILON = flags.DEFINE_float(
    "clipping_epsilon", 0.2, "Clipping epsilon for PPO"
)
_POLICY_HIDDEN_LAYER_SIZES = flags.DEFINE_list(
    "policy_hidden_layer_sizes",
    [64, 64, 64],
    "Policy hidden layer sizes",
)
_VALUE_HIDDEN_LAYER_SIZES = flags.DEFINE_list(
    "value_hidden_layer_sizes",
    [64, 64, 64],
    "Value hidden layer sizes",
)
_POLICY_OBS_KEY = flags.DEFINE_string(
    "policy_obs_key", "state", "Policy obs key"
)
_VALUE_OBS_KEY = flags.DEFINE_string("value_obs_key", "state", "Value obs key")
_RSCOPE_ENVS = flags.DEFINE_integer(
    "rscope_envs",
    None,
    "Number of parallel environment rollouts to save for the rscope viewer",
)
_DETERMINISTIC_RSCOPE = flags.DEFINE_boolean(
    "deterministic_rscope",
    True,
    "Run deterministic rollouts for the rscope viewer",
)
_RUN_EVALS = flags.DEFINE_boolean(
    "run_evals",
    True,
    "Run evaluation rollouts between policy updates.",
)
_LOG_TRAINING_METRICS = flags.DEFINE_boolean(
    "log_training_metrics",
    False,
    "Whether to log training metrics and callback to progress_fn. Significantly"
    " slows down training if too frequent.",
)
_TRAINING_METRICS_STEPS = flags.DEFINE_integer(
    "training_metrics_steps",
    1_000_000,
    "Number of steps between logging training metrics. Increase if training"
    " experiences slowdown.",
)


def get_rl_config(env_name: str) -> config_dict.ConfigDict:
  if env_name in mujoco_playground.manipulation._envs:
    if _VISION.value:
      return manipulation_params.brax_vision_ppo_config(env_name, _IMPL.value)
    return manipulation_params.brax_ppo_config(env_name, _IMPL.value)
  elif env_name in mujoco_playground.locomotion._envs:
    return locomotion_params.brax_ppo_config(env_name, _IMPL.value)
  elif env_name in mujoco_playground.dm_control_suite._envs:
    if _VISION.value:
      return dm_control_suite_params.brax_vision_ppo_config(
          env_name, _IMPL.value
      )
    return dm_control_suite_params.brax_ppo_config(env_name, _IMPL.value)

  raise ValueError(f"Env {env_name} not found in {registry.ALL_ENVS}.")


def rscope_fn(full_states, obs, rew, done):
  """
  All arrays are of shape (unroll_length, rscope_envs, ...)
  full_states: dict with keys 'qpos', 'qvel', 'time', 'metrics'
  obs: nd.array or dict obs based on env configuration
  rew: nd.array rewards
  done: nd.array done flags
  """
  # Calculate cumulative rewards per episode, stopping at first done flag
  done_mask = jp.cumsum(done, axis=0)
  valid_rewards = rew * (done_mask == 0)
  episode_rewards = jp.sum(valid_rewards, axis=0)
  print(
      "Collected rscope rollouts with reward"
      f" {episode_rewards.mean():.3f} +- {episode_rewards.std():.3f}"
  )


_TRIQUAD_PROGRESS_FIELDS = (
    "num_steps",
    "eval/episode_reward",
    "eval/success_rate",
    "eval/failure_rate",
    "eval/timeout_rate",
    "eval/avg_arrival_time",
    "eval/terminal_pos_error",
    "episode/sum_reward",
    "episode/success_rate",
    "episode/failure_rate",
    "episode/timeout_rate",
    "episode/avg_arrival_time",
    "episode/terminal_pos_error",
)


def _metric_or_none(metrics, *keys):
  for key in keys:
    if key in metrics:
      return float(metrics[key])
  return None


def _augment_triquad_metrics(metrics):
  """Adds paper-oriented derived metrics for the tri-quad payload task."""
  augmented = dict(metrics)

  def derive(
      name: str,
      success_keys: tuple[str, ...],
      failure_keys: tuple[str, ...],
      timeout_keys: tuple[str, ...],
      terminal_error_keys: tuple[str, ...],
      weighted_arrival_time_keys: tuple[str, ...],
  ) -> None:
    success = _metric_or_none(augmented, *success_keys)
    failure = _metric_or_none(augmented, *failure_keys)
    timeout = _metric_or_none(augmented, *timeout_keys)
    terminal_error = _metric_or_none(augmented, *terminal_error_keys)
    weighted_arrival_time = _metric_or_none(
        augmented, *weighted_arrival_time_keys
    )

    if success is not None:
      augmented[f"{name}/success_rate"] = success
    if failure is not None:
      augmented[f"{name}/failure_rate"] = failure
    if timeout is not None:
      augmented[f"{name}/timeout_rate"] = timeout
    if terminal_error is not None:
      augmented[f"{name}/terminal_pos_error"] = terminal_error
    if success is not None and weighted_arrival_time is not None:
      augmented[f"{name}/avg_arrival_time"] = (
          weighted_arrival_time / max(success, 1e-6) if success > 1e-6 else 0.0
      )

  derive(
      "eval",
      ("eval/episode_termination/success",),
      ("eval/episode_termination/failure",),
      ("eval/episode_termination/timeout",),
      ("eval/episode_error/terminal_pos_error",),
      ("eval/episode_error/success_arrival_time",),
  )
  derive(
      "episode",
      ("episode/termination/success", "episode_termination/success"),
      ("episode/termination/failure", "episode_termination/failure"),
      ("episode/termination/timeout", "episode_termination/timeout"),
      ("episode/error/terminal_pos_error", "episode_error/terminal_pos_error"),
      (
          "episode/error/success_arrival_time",
          "episode_error/success_arrival_time",
      ),
  )
  return augmented


def _append_triquad_progress_csv(path, num_steps: int, metrics) -> None:
  row = {"num_steps": int(num_steps)}
  for key in _TRIQUAD_PROGRESS_FIELDS[1:]:
    value = metrics.get(key)
    row[key] = "" if value is None else float(value)

  exists = path.exists()
  with open(path.as_posix(), "a", encoding="utf-8", newline="") as fp:
    writer = csv.DictWriter(fp, fieldnames=_TRIQUAD_PROGRESS_FIELDS)
    if not exists:
      writer.writeheader()
    writer.writerow(row)


def _save_triquad_progress_plot(
    csv_path: epath.Path,
    output_path: epath.Path | None = None,
) -> None:
  if not csv_path.exists():
    return

  try:
    import matplotlib.pyplot as plt
  except ImportError:
    print("matplotlib is not installed; skipped tri-quad progress plotting.")
    return

  if output_path is None:
    output_path = csv_path.parent / "tri_quad_payload_training_curves.png"

  chinese_font, english_font = _configure_triquad_plot_style()

  steps = []
  columns = {field: [] for field in _TRIQUAD_PROGRESS_FIELDS[1:]}
  with open(csv_path.as_posix(), "r", encoding="utf-8", newline="") as fp:
    reader = csv.DictReader(fp)
    for row in reader:
      steps.append(float(row["num_steps"]))
      for field in _TRIQUAD_PROGRESS_FIELDS[1:]:
        value = row.get(field, "")
        columns[field].append(np.nan if value in ("", None) else float(value))

  if not steps:
    return

  steps = np.asarray(steps, dtype=np.float64)
  columns = {
      field: np.asarray(values, dtype=np.float64)
      for field, values in columns.items()
  }

  metric_specs = (
      ("episode/success_rate", "eval/success_rate", "成功率", "#1565C0"),
      ("episode/sum_reward", "eval/episode_reward", "平均回报", "#FB8C00"),
      (
          "episode/avg_arrival_time",
          "eval/avg_arrival_time",
          "到达时间（秒）",
          "#2E7D32",
      ),
      (
          "episode/terminal_pos_error",
          "eval/terminal_pos_error",
          "终端位置误差（米）",
          "#C62828",
      ),
  )

  fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), sharex=True)
  axes = axes.ravel()

  for ax, (episode_key, eval_key, ylabel, color) in zip(axes, metric_specs):
    episode_values = columns[episode_key]
    eval_values = columns[eval_key]
    if np.isfinite(episode_values).any():
      ax.plot(
          steps,
          episode_values,
          color=color,
          linewidth=1.6,
          alpha=0.88,
          label="训练",
      )
    if np.isfinite(eval_values).any():
      ax.plot(
          steps,
          eval_values,
          color=color,
          linewidth=2.0,
          marker="o",
          markersize=4.5,
          markerfacecolor="white",
          markeredgewidth=1.2,
          label="评估",
      )
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.28)
    ax.ticklabel_format(style="sci", axis="x", scilimits=(0, 0))
    if np.isfinite(eval_values).any() and np.isfinite(episode_values).any():
      ax.legend(loc="best", fontsize=_THESIS_LEGEND_FONTSIZE)
    _apply_triquad_axis_font(ax, chinese_font, english_font)

  axes[2].set_xlabel("环境步数")
  axes[3].set_xlabel("环境步数")
  _apply_triquad_axis_font(axes[2], chinese_font, english_font)
  _apply_triquad_axis_font(axes[3], chinese_font, english_font)
  suptitle = fig.suptitle("三机协同吊载MAPPO训练曲线", fontsize=_THESIS_TITLE_FONTSIZE)
  from matplotlib.font_manager import FontProperties
  suptitle.set_text(_format_mixed_font_text(suptitle.get_text()))
  suptitle.set_fontproperties(
      FontProperties(family=chinese_font, size=_THESIS_TITLE_FONTSIZE)
  )
  fig.tight_layout()
  fig.savefig(
      output_path.as_posix(),
      dpi=_THESIS_FIGURE_DPI,
      bbox_inches="tight",
  )
  plt.close(fig)


def _save_triquad_summary(
    logdir: epath.Path,
    env_cfg,
    env_cfg_overrides,
    ppo_params,
    latest_metrics,
) -> None:
  summary = {
      "env_config": env_cfg.to_dict() if hasattr(env_cfg, "to_dict") else dict(env_cfg),
      "env_config_overrides": env_cfg_overrides,
      "ppo_config": ppo_params.to_dict() if hasattr(ppo_params, "to_dict") else dict(ppo_params),
      "final_metrics": {
          key: float(value)
          for key, value in latest_metrics.items()
          if key in _TRIQUAD_PROGRESS_FIELDS[1:]
      },
  }
  with (logdir / "tri_quad_payload_summary.json").open(
      "w", encoding="utf-8"
  ) as fp:
    json.dump(summary, fp, ensure_ascii=False, indent=2)


def _extract_triquad_rollout_stats(rollout, env) -> dict[str, np.ndarray]:
  qpos = np.stack([np.asarray(state.data.qpos) for state in rollout], axis=0)
  qvel = np.stack([np.asarray(state.data.qvel) for state in rollout], axis=0)
  time_axis = np.stack([np.asarray(state.data.time) for state in rollout], axis=0)
  mocap_pos = np.stack(
      [np.asarray(state.data.mocap_pos) for state in rollout], axis=0
  )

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
      "target_pos": target_pos,
      "uav_pos": uav_pos,
      "relative_position_error": relative_position_error,
      "payload_speed": payload_speed,
      "min_uav_distance": min_uav_distance,
      "max_rope_angle_deg": max_rope_angle_deg,
  }


def _set_triquad_axes_equal(ax, points: np.ndarray) -> None:
  mins = points.min(axis=0)
  maxs = points.max(axis=0)
  centers = 0.5 * (mins + maxs)
  radius = 0.5 * np.max(maxs - mins)
  radius = max(float(radius), 0.1)
  ax.set_xlim(centers[0] - radius, centers[0] + radius)
  ax.set_ylim(centers[1] - radius, centers[1] + radius)
  ax.set_zlim(centers[2] - radius, centers[2] + radius)
  ax.set_box_aspect((1.0, 1.0, 0.8))


def _clip_triquad_stats_window(
    rollout_stats: dict[str, np.ndarray], horizon_s: float = 4.0
) -> dict[str, np.ndarray]:
  time_axis = np.asarray(rollout_stats["time"])
  mask = time_axis <= float(horizon_s) + 1e-9
  if not np.any(mask):
    return rollout_stats
  return {
      key: np.asarray(value)[mask] if np.asarray(value).shape[:1] == time_axis.shape else value
      for key, value in rollout_stats.items()
  }


def _add_triquad_gradient_traj(
    ax,
    points: np.ndarray,
    color: str,
    label: str,
    linewidth: float = 2.4,
) -> None:
  from matplotlib.colors import to_rgba
  from mpl_toolkits.mplot3d.art3d import Line3DCollection

  if len(points) < 2:
    return
  segments = np.stack([points[:-1], points[1:]], axis=1)
  rgba = np.tile(np.asarray(to_rgba(color)), (len(segments), 1))
  rgba[:, 3] = np.linspace(0.08, 0.95, len(segments))
  widths = np.linspace(0.8 * linewidth, linewidth, len(segments))
  collection = Line3DCollection(segments, colors=rgba, linewidths=widths)
  ax.add_collection3d(collection)
  ax.scatter(*points[0], color=color, s=22, alpha=0.32, marker="o")
  ax.scatter(*points[-1], color=color, s=60, alpha=1.0, marker="o", label=label)


def _save_triquad_rollout_artifacts(
    logdir: epath.Path, rollout_stats: dict[str, np.ndarray]
) -> None:
  np.savez_compressed(
      (logdir / "tri_quad_payload_rollout_stats.npz").as_posix(),
      **rollout_stats,
  )

  try:
    import matplotlib.pyplot as plt
  except ImportError:
    print("matplotlib is not installed; skipped tri-quad plotting.")
    return

  chinese_font, english_font = _configure_triquad_plot_style()

  plot_stats = _clip_triquad_stats_window(rollout_stats, horizon_s=4.0)
  time_axis = plot_stats["time"]
  metric_specs = (
      ("relative_position_error", "位置误差（米）", "#F57C00"),
      ("payload_speed", "载荷速度（米/秒）", "#1E88E5"),
      ("min_uav_distance", "最小无人机间距（米）", "#43A047"),
      ("max_rope_angle_deg", "最大绳索夹角（度）", "#E53935"),
  )
  fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.8), sharex=True)
  axes = axes.ravel()
  for idx, (ax, (key, ylabel, color)) in enumerate(zip(axes, metric_specs)):
    ax.plot(
        time_axis,
        plot_stats[key],
        linewidth=1.9,
        color=color,
    )
    ax.set_ylabel(ylabel, fontsize=13)
    if idx >= 2:
      ax.set_xlabel("时间（秒）", fontsize=13)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="both", labelsize=11)
    _apply_triquad_axis_font(ax, chinese_font, english_font)

  suptitle = fig.suptitle("三机协同吊载时域响应", fontsize=_THESIS_TITLE_FONTSIZE)
  from matplotlib.font_manager import FontProperties
  suptitle.set_text(_format_mixed_font_text(suptitle.get_text()))
  suptitle.set_fontproperties(
      FontProperties(family=chinese_font, size=_THESIS_TITLE_FONTSIZE)
  )
  fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
  fig.savefig(
      (logdir / "tri_quad_payload_time_response.png").as_posix(),
      dpi=_THESIS_FIGURE_DPI,
      bbox_inches="tight",
  )
  plt.close(fig)

  fig = plt.figure(figsize=(9, 7))
  ax = fig.add_subplot(111, projection="3d")
  payload_pos = plot_stats["payload_pos"]
  target_pos = plot_stats["target_pos"]
  uav_pos = plot_stats["uav_pos"]

  target_span = np.max(np.linalg.norm(target_pos - target_pos[0], axis=1))
  if target_span > 1e-6:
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
  else:
    ax.scatter(
        target_pos[0, 0],
        target_pos[0, 1],
        target_pos[0, 2],
        color="#555555",
        s=80,
        marker="*",
        alpha=0.95,
        label="目标点",
    )

  _add_triquad_gradient_traj(ax, payload_pos, "#FB8C00", "载荷", linewidth=3.0)
  _add_triquad_gradient_traj(ax, uav_pos[:, 0, :], "#1565C0", "无人机1")
  _add_triquad_gradient_traj(ax, uav_pos[:, 1, :], "#2E7D32", "无人机2")
  _add_triquad_gradient_traj(ax, uav_pos[:, 2, :], "#C62828", "无人机3")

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
  _set_triquad_axes_equal(ax, all_points)
  ax.set_xlabel("x轴（米）")
  ax.set_ylabel("y轴（米）")
  ax.set_zlabel("z轴（米）")
  ax.set_title("三机协同吊载三维轨迹", fontsize=_THESIS_TITLE_FONTSIZE)
  ax.view_init(elev=24.0, azim=-54.0)
  ax.legend(loc="best", fontsize=_THESIS_LEGEND_FONTSIZE)
  _apply_triquad_axis_font(ax, chinese_font, english_font)
  fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.92)
  fig.savefig(
      (logdir / "tri_quad_payload_trajectory_3d.png").as_posix(),
      dpi=_THESIS_FIGURE_DPI,
      bbox_inches="tight",
  )
  plt.close(fig)


def main(argv):
  """Run training and evaluation for the specified environment."""

  del argv

  # Load environment configuration
  env_cfg = registry.get_default_config(_ENV_NAME.value)
  env_cfg["impl"] = _IMPL.value

  ppo_params = get_rl_config(_ENV_NAME.value)

  if _NUM_TIMESTEPS.present:
    ppo_params.num_timesteps = _NUM_TIMESTEPS.value
  if _PLAY_ONLY.present:
    ppo_params.num_timesteps = 0
  if _NUM_EVALS.present:
    ppo_params.num_evals = _NUM_EVALS.value
  if _NUM_RESETS_PER_EVAL.present:
    ppo_params.num_resets_per_eval = _NUM_RESETS_PER_EVAL.value
  if _REWARD_SCALING.present:
    ppo_params.reward_scaling = _REWARD_SCALING.value
  if _EPISODE_LENGTH.present:
    ppo_params.episode_length = _EPISODE_LENGTH.value
  if _NORMALIZE_OBSERVATIONS.present:
    ppo_params.normalize_observations = _NORMALIZE_OBSERVATIONS.value
  if _ACTION_REPEAT.present:
    ppo_params.action_repeat = _ACTION_REPEAT.value
  if _UNROLL_LENGTH.present:
    ppo_params.unroll_length = _UNROLL_LENGTH.value
  if _NUM_MINIBATCHES.present:
    ppo_params.num_minibatches = _NUM_MINIBATCHES.value
  if _NUM_UPDATES_PER_BATCH.present:
    ppo_params.num_updates_per_batch = _NUM_UPDATES_PER_BATCH.value
  if _DISCOUNTING.present:
    ppo_params.discounting = _DISCOUNTING.value
  if _LEARNING_RATE.present:
    ppo_params.learning_rate = _LEARNING_RATE.value
  if _ENTROPY_COST.present:
    ppo_params.entropy_cost = _ENTROPY_COST.value
  if _NUM_ENVS.present:
    ppo_params.num_envs = _NUM_ENVS.value
  if _NUM_EVAL_ENVS.present:
    ppo_params.num_eval_envs = _NUM_EVAL_ENVS.value
  if _BATCH_SIZE.present:
    ppo_params.batch_size = _BATCH_SIZE.value
  if _MAX_GRAD_NORM.present:
    ppo_params.max_grad_norm = _MAX_GRAD_NORM.value
  if _CLIPPING_EPSILON.present:
    ppo_params.clipping_epsilon = _CLIPPING_EPSILON.value
  if _POLICY_HIDDEN_LAYER_SIZES.present:
    ppo_params.network_factory.policy_hidden_layer_sizes = list(
        map(int, _POLICY_HIDDEN_LAYER_SIZES.value)
    )
  if _VALUE_HIDDEN_LAYER_SIZES.present:
    ppo_params.network_factory.value_hidden_layer_sizes = list(
        map(int, _VALUE_HIDDEN_LAYER_SIZES.value)
    )
  if _POLICY_OBS_KEY.present:
    ppo_params.network_factory.policy_obs_key = _POLICY_OBS_KEY.value
  if _VALUE_OBS_KEY.present:
    ppo_params.network_factory.value_obs_key = _VALUE_OBS_KEY.value
  if _VISION.value:
    env_cfg.vision = True
    env_cfg.vision_config.render_batch_size = ppo_params.num_envs
  env_cfg_overrides = {}
  if _PLAYGROUND_CONFIG_OVERRIDES.value is not None:
    env_cfg_overrides = json.loads(_PLAYGROUND_CONFIG_OVERRIDES.value)
  env = registry.load(
      _ENV_NAME.value, config=env_cfg, config_overrides=env_cfg_overrides
  )
  if _RUN_EVALS.present:
    ppo_params.run_evals = _RUN_EVALS.value
  if _LOG_TRAINING_METRICS.present:
    ppo_params.log_training_metrics = _LOG_TRAINING_METRICS.value
  if _TRAINING_METRICS_STEPS.present:
    ppo_params.training_metrics_steps = _TRAINING_METRICS_STEPS.value

  print(f"Environment Config:\n{env_cfg}")
  if env_cfg_overrides:
    print(f"Environment Config Overrides:\n{env_cfg_overrides}\n")
  print(f"PPO Training Parameters:\n{ppo_params}")

  # Generate unique experiment name
  now = datetime.datetime.now()
  timestamp = now.strftime("%Y%m%d-%H%M%S")
  exp_name = f"{_ENV_NAME.value}-{timestamp}"
  if _SUFFIX.value is not None:
    exp_name += f"-{_SUFFIX.value}"
  print(f"Experiment name: {exp_name}")

  # Set up logging directory
  logdir = epath.Path("logs").resolve() / exp_name
  logdir.mkdir(parents=True, exist_ok=True)
  print(f"Logs are being stored in: {logdir}")
  is_triquad_payload = _ENV_NAME.value.startswith("TriQuadPayload")
  triquad_progress_csv = logdir / "tri_quad_payload_progress.csv"

  # Initialize Weights & Biases if required
  if _USE_WANDB.value and not _PLAY_ONLY.value:
    if wandb is None:
      raise ImportError(
          "wandb is required for --use_wandb. "
          "Install via: pip install wandb"
      )
    wandb.init(project="mjxrl", name=exp_name)
    wandb.config.update(env_cfg.to_dict())
    wandb.config.update({"env_name": _ENV_NAME.value})

  # Initialize TensorBoard if required
  if _USE_TB.value and not _PLAY_ONLY.value:
    writer = tensorboardX.SummaryWriter(logdir)

  # Handle checkpoint loading
  if _LOAD_CHECKPOINT_PATH.value is not None:
    # Convert to absolute path
    ckpt_path = epath.Path(_LOAD_CHECKPOINT_PATH.value).resolve()
    if ckpt_path.is_dir():
      latest_ckpts = list(ckpt_path.glob("*"))
      latest_ckpts = [ckpt for ckpt in latest_ckpts if ckpt.is_dir()]
      latest_ckpts.sort(key=lambda x: int(x.name))
      latest_ckpt = latest_ckpts[-1]
      restore_checkpoint_path = latest_ckpt
      print(f"Restoring from: {restore_checkpoint_path}")
    else:
      restore_checkpoint_path = ckpt_path
      print(f"Restoring from checkpoint: {restore_checkpoint_path}")
  else:
    print("No checkpoint path provided, not restoring from checkpoint")
    restore_checkpoint_path = None

  # Set up checkpoint directory
  ckpt_path = logdir / "checkpoints"
  ckpt_path.mkdir(parents=True, exist_ok=True)
  print(f"Checkpoint path: {ckpt_path}")

  # Save environment configuration
  with open(ckpt_path / "config.json", "w", encoding="utf-8") as fp:
    json.dump(env_cfg.to_dict(), fp, indent=4)

  training_params = dict(ppo_params)
  if "network_factory" in training_params:
    del training_params["network_factory"]

  network_fn = (
      ppo_networks_vision.make_ppo_networks_vision
      if _VISION.value
      else ppo_networks.make_ppo_networks
  )
  if hasattr(ppo_params, "network_factory"):
    network_factory = functools.partial(
        network_fn, **ppo_params.network_factory
    )
  else:
    network_factory = network_fn

  if _DOMAIN_RANDOMIZATION.value:
    training_params["randomization_fn"] = registry.get_domain_randomizer(
        _ENV_NAME.value
    )

  if _VISION.value:
    env = wrapper.wrap_for_brax_training(
        env,
        vision=True,
        num_vision_envs=env_cfg.vision_config.render_batch_size,
        episode_length=ppo_params.episode_length,
        action_repeat=ppo_params.action_repeat,
        randomization_fn=training_params.get("randomization_fn"),
    )

  num_eval_envs = (
      ppo_params.num_envs
      if _VISION.value
      else ppo_params.get("num_eval_envs", 128)
  )

  if "num_eval_envs" in training_params:
    del training_params["num_eval_envs"]

  train_fn = functools.partial(
      ppo.train,
      **training_params,
      network_factory=network_factory,
      seed=_SEED.value,
      restore_checkpoint_path=restore_checkpoint_path,
      save_checkpoint_path=ckpt_path,
      wrap_env_fn=None if _VISION.value else wrapper.wrap_for_brax_training,
      num_eval_envs=num_eval_envs,
  )

  times = [time.monotonic()]
  latest_progress_metrics = {}

  # Progress function for logging
  def progress(num_steps, metrics):
    nonlocal latest_progress_metrics
    if is_triquad_payload:
      metrics = _augment_triquad_metrics(metrics)
    times.append(time.monotonic())
    latest_progress_metrics = metrics

    # Log to Weights & Biases
    if _USE_WANDB.value and not _PLAY_ONLY.value:
      wandb.log(metrics, step=num_steps)

    # Log to TensorBoard
    if _USE_TB.value and not _PLAY_ONLY.value:
      for key, value in metrics.items():
        writer.add_scalar(key, value, num_steps)
      writer.flush()
    if is_triquad_payload:
      _append_triquad_progress_csv(triquad_progress_csv, num_steps, metrics)
    has_eval_metrics = "eval/episode_reward" in metrics
    if _RUN_EVALS.value and has_eval_metrics:
      if is_triquad_payload:
        print(
            f"{num_steps}: reward={metrics['eval/episode_reward']:.3f},"
            f" success={metrics.get('eval/success_rate', 0.0):.3f},"
            f" arrival={metrics.get('eval/avg_arrival_time', 0.0):.3f}s,"
            f" terminal_err={metrics.get('eval/terminal_pos_error', 0.0):.3f}"
        )
      else:
        print(f"{num_steps}: reward={metrics['eval/episode_reward']:.3f}")
    if _LOG_TRAINING_METRICS.value:
      if "episode/sum_reward" in metrics:
        if is_triquad_payload:
          print(
              f"{num_steps}: mean episode"
              f" reward={metrics['episode/sum_reward']:.3f},"
              f" success={metrics.get('episode/success_rate', 0.0):.3f},"
              f" arrival={metrics.get('episode/avg_arrival_time', 0.0):.3f}s,"
              f" terminal_err={metrics.get('episode/terminal_pos_error', 0.0):.3f}"
          )
        else:
          print(
              f"{num_steps}: mean episode"
              f" reward={metrics['episode/sum_reward']:.3f}"
          )

  # Load evaluation environment.
  eval_env = None
  if not _VISION.value:
    eval_env = registry.load(
        _ENV_NAME.value, config=env_cfg, config_overrides=env_cfg_overrides
    )
  num_envs = 1
  if _VISION.value:
    num_envs = env_cfg.vision_config.render_batch_size

  policy_params_fn = lambda *args: None
  if _RSCOPE_ENVS.value:
    # Interactive visualisation of policy checkpoints
    from rscope import brax as rscope_utils

    if not _VISION.value:
      rscope_env = registry.load(
          _ENV_NAME.value, config=env_cfg, config_overrides=env_cfg_overrides
      )
      rscope_env = wrapper.wrap_for_brax_training(
          rscope_env,
          episode_length=ppo_params.episode_length,
          action_repeat=ppo_params.action_repeat,
          randomization_fn=training_params.get("randomization_fn"),
      )
    else:
      rscope_env = env

    rscope_handle = rscope_utils.BraxRolloutSaver(
        rscope_env,
        ppo_params,
        _VISION.value,
        _RSCOPE_ENVS.value,
        _DETERMINISTIC_RSCOPE.value,
        jax.random.PRNGKey(_SEED.value),
        rscope_fn,
    )

    def policy_params_fn(current_step, make_policy, params):  # pylint: disable=unused-argument
      rscope_handle.set_make_policy(make_policy)
      rscope_handle.dump_rollout(params)

  # Train or load the model
  make_inference_fn, params, _ = train_fn(  # pylint: disable=no-value-for-parameter
      environment=env,
      progress_fn=progress,
      policy_params_fn=policy_params_fn,
      eval_env=eval_env,
  )

  print("Done training.")
  if len(times) > 1:
    print(f"Time to JIT compile: {times[1] - times[0]}")
    if "training/walltime" in latest_progress_metrics:
      print(
          "Time to train:"
          f" {float(latest_progress_metrics['training/walltime'])}"
      )
    else:
      print(f"Time to train: {times[-1] - times[1]}")

  print("Starting inference...")

  # Create inference function.
  inference_fn = make_inference_fn(params, deterministic=True)
  jit_inference_fn = jax.jit(inference_fn)

  # Run evaluation rollouts.
  rollout_length = (
      _EPISODE_LENGTH.value
      if _EPISODE_LENGTH.present
      else ppo_params.episode_length
  )

  def do_rollout(rng, state):
    empty_data = state.data.__class__(
        **{k: None for k in state.data.__annotations__}
    )  # pytype: disable=attribute-error
    empty_traj = state.__class__(**{k: None for k in state.__annotations__})  # pytype: disable=attribute-error
    empty_traj = empty_traj.replace(data=empty_data)

    def step(carry, _):
      state, rng = carry
      rng, act_key = jax.random.split(rng)
      act = jit_inference_fn(state.obs, act_key)[0]
      state = eval_env.step(state, act)
      traj_data = empty_traj.tree_replace({
          "data.qpos": state.data.qpos,
          "data.qvel": state.data.qvel,
          "data.time": state.data.time,
          "data.ctrl": state.data.ctrl,
          "data.mocap_pos": state.data.mocap_pos,
          "data.mocap_quat": state.data.mocap_quat,
          "data.xfrc_applied": state.data.xfrc_applied,
      })
      if _VISION.value:
        traj_data = jax.tree_util.tree_map(lambda x: x[0], traj_data)
      return (state, rng), traj_data

    _, traj = jax.lax.scan(
        step, (state, rng), None, length=rollout_length
    )
    return traj

  rng = jax.random.split(jax.random.PRNGKey(_SEED.value), _NUM_VIDEOS.value)
  reset_states = jax.jit(jax.vmap(eval_env.reset))(rng)
  if _VISION.value:
    reset_states = jax.tree_util.tree_map(lambda x: x[0], reset_states)
  traj_stacked = jax.jit(jax.vmap(do_rollout))(rng, reset_states)
  trajectories = [None] * _NUM_VIDEOS.value
  for i in range(_NUM_VIDEOS.value):
    t = jax.tree.map(lambda x, i=i: x[i], traj_stacked)
    trajectories[i] = [
        jax.tree.map(lambda x, j=j: x[j], t)
        for j in range(rollout_length)
    ]

  # Render and save the rollout.
  render_every = 2
  fps = 1.0 / eval_env.dt / render_every
  print(f"FPS for rendering: {fps}")
  scene_option = mujoco.MjvOption()
  scene_option.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = False
  scene_option.flags[mujoco.mjtVisFlag.mjVIS_PERTFORCE] = False
  scene_option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTFORCE] = False
  for i, rollout in enumerate(trajectories):
    traj = rollout[::render_every]
    frames = eval_env.render(
        traj, height=480, width=640, scene_option=scene_option
    )
    rollout_path = logdir / f"rollout{i}.mp4"
    media.write_video(rollout_path.as_posix(), frames, fps=fps)
    print(f"Rollout video saved as '{rollout_path}'.")

  if is_triquad_payload:
    _save_triquad_summary(
        logdir,
        env_cfg,
        env_cfg_overrides,
        ppo_params,
        _augment_triquad_metrics(latest_progress_metrics),
    )
    _save_triquad_progress_plot(triquad_progress_csv)
    if trajectories:
      rollout_stats = _extract_triquad_rollout_stats(trajectories[0], eval_env)
      _save_triquad_rollout_artifacts(logdir, rollout_stats)
      print(
          "Saved tri-quad rollout artifacts:"
          " tri_quad_payload_training_curves.png,"
          " tri_quad_payload_rollout_stats.npz,"
          " tri_quad_payload_time_response.png,"
          " tri_quad_payload_trajectory_3d.png,"
          " tri_quad_payload_summary.json"
      )


def run():
  """Entry point for uv/pip script."""
  app.run(main)


if __name__ == "__main__":
  run()
