from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import polars as pl


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "visualizations" / "rlni"
LINE_COLORS = ("#3b9eff", "#ff851f")
LINE_STYLES = ("-", "--", ":")


def _players(replay):
    # Roster slots can change, but RLNI columns follow the player id.
    players = {}
    for column in replay.columns:
        if not column.startswith("player_") or not column.endswith("_team_id"):
            continue

        prefix = column.removesuffix("_team_id")
        rows = replay.select(f"{prefix}_id", f"{prefix}_name", column).unique(maintain_order=True)
        for player_id, name, team in rows.iter_rows():
            if player_id in (None, "") or team not in (0, 1):
                continue
            if player_id not in players or name:
                players[player_id] = (name or str(player_id), int(team))

    return players


def _clock_labels(replay, ticks):
    if "game_seconds_remaining" in replay.columns:
        remaining = replay["game_seconds_remaining"].to_numpy()
    else:
        remaining = 300.0 - replay["frame_seconds_elapsed"].to_numpy()

    # Regulation can continue at 0:00 until the ball touches the ground.
    overtime = remaining < 0
    if "is_overtime" in replay.columns:
        overtime = replay["is_overtime"].fill_null(False).to_numpy().astype(bool)
    elif "kickoff_in_progress" in replay.columns:
        kickoff = replay["kickoff_in_progress"].fill_null(False).to_numpy()
        overtime = np.maximum.accumulate((remaining <= 0) & kickoff)

    labels = []
    for index in ticks:
        seconds = max(remaining[index], 0)
        if overtime[index]:
            seconds = (replay["frame_seconds_elapsed"][int(index)] - 300.0
                       if "frame_seconds_elapsed" in replay.columns else remaining[index])
        minutes, seconds = divmod(round(abs(seconds)), 60)
        labels.append(f"{'+' if overtime[index] else ''}{minutes}:{seconds:02d}")

    return labels


def visualize_rlni(frames: pl.DataFrame, *, viz_mode: str = "standard",
                   output_dir: str | Path = OUTPUT_DIR, show: bool = True):
    import matplotlib.pyplot as plt

    if viz_mode not in ("standard", "cumulative"):
        raise ValueError("viz_mode must be 'standard' or 'cumulative'")
    if frames.is_empty() or ("replay_id" in frames.columns and frames["replay_id"].n_unique() != 1):
        raise ValueError("Expected scored frames from one replay")

    replay = frames.sort(pl.col("frame_number").cast(pl.Int64))
    replay_name = replay["replay_name"][0] if "replay_name" in replay.columns else None
    replay_id = replay["replay_id"][0] if "replay_id" in replay.columns else replay_name
    title = f"RLNI Timeline - {replay_name or replay_id}"
    if viz_mode == "cumulative":
        title += " - Cumulative"

    numbers = replay["frame_number"].cast(pl.Int64).to_numpy()
    ticks = np.unique(np.linspace(0, replay.height - 1, 11).round().astype(int))
    labels = _clock_labels(replay, ticks)
    figure, axis = plt.subplots(figsize=(17.92, 7.35), dpi=100)
    figure.patch.set_facecolor("#111827")
    axis.set_facecolor("#182235")

    counts = [0, 0]
    for player_id, (name, team) in _players(replay).items():
        column = f"player_{player_id}_rlni"
        if column not in replay.columns:
            continue

        # Only sampled frames have scores. Keep their original frame numbers.
        values = replay[column].cast(pl.Float64).to_numpy()
        valid = np.isfinite(values)
        if not valid.any():
            continue

        scores = values[valid]
        if viz_mode == "cumulative":
            scores = scores.cumsum()

        style = LINE_STYLES[counts[team] % len(LINE_STYLES)]
        axis.plot(numbers[valid], scores, color=LINE_COLORS[team], linestyle=style,
                  linewidth=1.35, label=name)
        counts[team] += 1

    if not axis.lines:
        plt.close(figure)
        raise ValueError("Replay has no finite RLNI scores to plot")

    axis.set_xticks(numbers[ticks], labels)
    if replay.height > 1:
        axis.set_xlim(numbers[0], numbers[-1])
    axis.set_xlabel("Game Clock", color="#d1d5db", fontsize=13)
    axis.set_ylabel("RLNI", color="#d1d5db", fontsize=13)
    axis.set_title(title, color="#d1d5db", fontsize=17, pad=10)
    axis.tick_params(colors="#cbd5e1", labelsize=11)
    axis.grid(True, color="#334155", linewidth=0.65, alpha=0.8)

    for spine in axis.spines.values():
        spine.set_color("#64748b")

    legend = axis.legend(loc="lower left", frameon=True, fontsize=11,
                         facecolor="#111827", edgecolor="#cbd5e1", framealpha=0.75)
    for label in legend.get_texts():
        label.set_color("#e5e7eb")

    figure.tight_layout(pad=1.0)
    safe_replay_id = re.sub(r"[^\w.-]+", "_", str(replay_id)).strip("._") or "replay"
    suffix = "_cumulative" if viz_mode == "cumulative" else ""
    output_path = Path(output_dir) / f"rlni_timeline_{safe_replay_id}{suffix}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, facecolor=figure.get_facecolor())

    if show:
        plt.show()

    return figure
