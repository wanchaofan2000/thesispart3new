#!/usr/bin/env python3
"""Post-process tri-quad PPO logs into paper-ready plots."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np


_PROGRESS_FIELDS = (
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


def _find_latest_logdir(root: Path) -> Path:
  candidates = sorted(
      [p for p in root.glob("TriQuadPayload-*") if p.is_dir()],
      key=lambda p: p.stat().st_mtime,
  )
  if not candidates:
    raise FileNotFoundError(f"No TriQuadPayload log directories found in {root}")
  return candidates[-1]


def _set_axes_equal(ax, points: np.ndarray) -> None:
  mins = points.min(axis=0)
  maxs = points.max(axis=0)
  centers = 0.5 * (mins + maxs)
  radius = 0.5 * np.max(maxs - mins)
  radius = max(float(radius), 0.1)
  ax.set_xlim(centers[0] - radius, centers[0] + radius)
  ax.set_ylim(centers[1] - radius, centers[1] + radius)
  ax.set_zlim(centers[2] - radius, centers[2] + radius)
  ax.set_box_aspect((1.0, 1.0, 0.8))


def _clip_stats_window(stats: dict[str, np.ndarray], horizon_s: float = 4.0) -> dict[str, np.ndarray]:
  time_axis = np.asarray(stats["time"])
  mask = time_axis <= float(horizon_s) + 1e-9
  if not np.any(mask):
    return stats
  return {
      key: np.asarray(value)[mask] if np.asarray(value).shape[:1] == time_axis.shape else value
      for key, value in stats.items()
  }


def _add_gradient_traj(ax, points: np.ndarray, color: str, label: str, linewidth: float = 2.4) -> None:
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


def _configure_thesis_plot_style() -> None:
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


def plot_progress(csv_path: Path, output_path: Path) -> None:
  import matplotlib.pyplot as plt
  chinese_font, english_font = _configure_thesis_plot_style()

  steps = []
  columns = {field: [] for field in _PROGRESS_FIELDS[1:]}
  with csv_path.open("r", encoding="utf-8", newline="") as fp:
    reader = csv.DictReader(fp)
    for row in reader:
      steps.append(float(row["num_steps"]))
      for field in _PROGRESS_FIELDS[1:]:
        value = row.get(field, "")
        columns[field].append(np.nan if value in ("", None) else float(value))

  if not steps:
    raise ValueError(f"No rows found in {csv_path}")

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
    _apply_axis_font(ax, chinese_font, english_font)

  axes[2].set_xlabel("环境步数")
  axes[3].set_xlabel("环境步数")
  _apply_axis_font(axes[2], chinese_font, english_font)
  _apply_axis_font(axes[3], chinese_font, english_font)
  suptitle = fig.suptitle("三机协同吊载MAPPO训练曲线", fontsize=_THESIS_TITLE_FONTSIZE)
  from matplotlib.font_manager import FontProperties
  suptitle.set_text(_format_mixed_font_text(suptitle.get_text()))
  suptitle.set_fontproperties(
      FontProperties(family=chinese_font, size=_THESIS_TITLE_FONTSIZE)
  )
  fig.tight_layout()
  fig.savefig(output_path.as_posix(), dpi=_THESIS_FIGURE_DPI, bbox_inches="tight")
  plt.close(fig)


def plot_time_response(stats_path: Path, output_path: Path) -> None:
  import matplotlib.pyplot as plt
  chinese_font, english_font = _configure_thesis_plot_style()

  stats = dict(np.load(stats_path))
  stats = _clip_stats_window(stats, horizon_s=4.0)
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

  suptitle = fig.suptitle("三机协同吊载时域响应", fontsize=_THESIS_TITLE_FONTSIZE)
  from matplotlib.font_manager import FontProperties
  suptitle.set_text(_format_mixed_font_text(suptitle.get_text()))
  suptitle.set_fontproperties(
      FontProperties(family=chinese_font, size=_THESIS_TITLE_FONTSIZE)
  )
  fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
  fig.savefig(output_path.as_posix(), dpi=_THESIS_FIGURE_DPI, bbox_inches="tight")
  plt.close(fig)


def plot_gradient_trajectory(stats_path: Path, output_path: Path) -> None:
  import matplotlib.pyplot as plt
  chinese_font, english_font = _configure_thesis_plot_style()

  stats = dict(np.load(stats_path))
  stats = _clip_stats_window(stats, horizon_s=4.0)
  payload_pos = stats["payload_pos"]
  target_pos = stats["target_pos"]
  uav_pos = stats["uav_pos"]

  fig = plt.figure(figsize=(10.5, 8.2))
  ax = fig.add_subplot(111, projection="3d")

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
  ax.set_title("三机协同吊载三维轨迹", fontsize=_THESIS_TITLE_FONTSIZE, pad=16.0)
  ax.view_init(elev=24.0, azim=-54.0)
  ax.legend(loc="best", fontsize=_THESIS_LEGEND_FONTSIZE)
  _apply_axis_font(ax, chinese_font, english_font)
  fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.92)
  fig.savefig(output_path.as_posix(), dpi=_THESIS_FIGURE_DPI, bbox_inches="tight")
  plt.close(fig)


def main() -> None:
  parser = argparse.ArgumentParser()
  parser.add_argument(
      "--logdir",
      type=Path,
      default=None,
      help="TriQuadPayload log directory. Defaults to the latest one under ./logs.",
  )
  parser.add_argument(
      "--logs_root",
      type=Path,
      default=Path("logs"),
      help="Root directory that stores TriQuadPayload-* runs.",
  )
  args = parser.parse_args()

  logdir = args.logdir or _find_latest_logdir(args.logs_root)
  csv_path = logdir / "tri_quad_payload_progress.csv"
  stats_path = logdir / "tri_quad_payload_rollout_stats.npz"

  if not csv_path.exists():
    raise FileNotFoundError(f"Missing progress CSV: {csv_path}")

  plot_progress(csv_path, logdir / "tri_quad_payload_training_curves.png")
  print(f"Wrote {logdir / 'tri_quad_payload_training_curves.png'}")

  if stats_path.exists():
    plot_time_response(stats_path, logdir / "tri_quad_payload_time_response.png")
    plot_gradient_trajectory(stats_path, logdir / "tri_quad_payload_trajectory_3d.png")
    print(f"Wrote {logdir / 'tri_quad_payload_time_response.png'}")
    print(f"Wrote {logdir / 'tri_quad_payload_trajectory_3d.png'}")


if __name__ == "__main__":
  main()
