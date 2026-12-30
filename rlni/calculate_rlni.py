from __future__ import annotations

import json
import math
import os
import subprocess
import torch
import numpy as np
import polars as pl
from pathlib import Path
from shared import PLAYER_FEATURES, SOURCE_HZ, valid_sample_steps
from lgps.dataset import prepared_sample_rate
from lgps.targets import open_horizon
from lgps.inference import (
    MODEL_PATH, PROBABILITY_COLUMNS, _model_inputs, _native_lgps_inputs, _native_lgps_logits,
    _player_slots, _prepare_if_needed, _probabilities, _read_frame, load_native_lgps_model,
)


ROOT = Path(__file__).resolve().parent.parent
BINARY = ROOT / 'rlni/target/release' / ('rlni.exe' if os.name == 'nt' else 'rlni')
RLNI_SUFFIX = '_rocket_league_neural_index'
CHANNELS = tuple(name.removeprefix('latent_') for name in PROBABILITY_COLUMNS)
CHECKPOINT = ROOT / 'results/lgps/lgps_transformer.pt'
SEGMENT_DTYPE = np.cumsum(np.ones(1, dtype=bool)).dtype


def _column_optionals(frame, name):
    if name not in frame.columns:
        return None
    values = []
    for value in frame[name].to_list():
        if value is None:
            values.append(None)
        else:
            number = float(value)
            values.append(number if math.isfinite(number) else None)
    return values


def _wire_floats(values):
    return np.array([np.nan if value is None else value for value in values], dtype=np.float64)


def _read_source(source):
    if isinstance(source, pl.DataFrame):
        return source

    path = Path(source)
    if path.suffix.lower() == '.replay':
        from analyzerl_boxcars import parse_replay

        frame = parse_replay(path, event_tagging=True)
        if frame is None:
            raise ValueError(f'No replay frames found in {path}')

        return frame

    return _read_frame(path)


def _rosters(frame):
    columns = [name for name in frame.columns if name.startswith('player_')
               and name.split('_')[1].isdigit() and name.split('_', 2)[-1] in ('id', 'team_id')]
    if not columns:
        raise ValueError('Expected player ids and teams in replay frames')

    changes = pl.any_horizontal([pl.col(name).ne_missing(pl.col(name).shift()) for name in columns])
    boundaries = np.flatnonzero(frame.select(changes).to_series().to_numpy()[1:]) + 1
    start = 0
    for end in [*boundaries.tolist(), frame.height]:
        yield frame.slice(start, end - start)
        start = end


class RocketLeagueNeuralIndex:
    mask_context = False

    def __init__(self, lgps_model_path=None, *, lgps_model=None, device='auto', sample_rate=None,
                 shapley_mode='exact', seed=0, lgps_batch_size=256,
                 frame_batch_size=64, precision='fp32', threads=None, mask_context=False):
        if shapley_mode not in ('exact', 'approximate'):
            raise ValueError(f'Unknown shapley_mode: {shapley_mode}')
        self.mask_context = bool(mask_context)
        if min(lgps_batch_size, frame_batch_size) < 1:
            raise ValueError('Expected positive batch sizes')

        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        if precision not in ('fp32', 'fp16') or (precision == 'fp16' and torch.device(device).type != 'cuda'):
            raise ValueError('Expected fp32 or CUDA fp16')

        path = lgps_model_path or (CHECKPOINT if CHECKPOINT.is_file() else MODEL_PATH)
        self.model = (load_native_lgps_model(path, device) if lgps_model is None
                      else lgps_model.to(device).eval())
        config = self.model.config
        if 'players' not in self.model.model_entities:
            raise ValueError('RLNI requires an LGPS model with player entities')

        self.horizon = None if open_horizon(config.horizon_seconds) else float(config.horizon_seconds)
        if self.horizon is not None and (not math.isfinite(self.horizon) or self.horizon <= 0):
            raise ValueError('Expected a positive finite horizon, zero, or None')

        self.device = device
        self._explicit_rate = sample_rate is not None
        self.sample_rate = config.sample_rate if sample_rate is None else sample_rate
        if not 0 < self.sample_rate <= SOURCE_HZ:
            raise ValueError(f'sample_rate must lie in (0, {SOURCE_HZ:g}]')
        self.shapley_mode = shapley_mode
        self.seed = seed
        self.lgps_batch_size = lgps_batch_size
        self.frame_batch_size = frame_batch_size
        self.precision = precision
        self.threads = threads

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.model = None

    def _read_replay(self, frame):
        prepared = _prepare_if_needed(frame, self.sample_rate)
        rate = prepared_sample_rate(prepared, self.sample_rate if self._explicit_rate else None)
        if rate is None:
            rate = self.sample_rate
        if '_sample_rate' not in prepared and prepared.height > 1:
            steps = np.diff(prepared['frame_number'].to_numpy().astype(np.int64))
            if not valid_sample_steps(steps, rate).any():
                raise ValueError(f'No prepared frame intervals match {rate:g} Hz. Check sample_rate.')
        return prepared, rate

    def _predict(self, values, rows, positions, masks):
        config = self.model.config
        result = np.empty((len(rows), 3))

        for start in range(0, len(rows), self.lgps_batch_size):
            batch = slice(start, start + self.lgps_batch_size)
            indices = rows[batch]
            feed = {name: torch.as_tensor(value if name == 'entity_types' else value[indices],
                                          device=self.device) for name, value in values.items()}

            hidden = np.zeros((len(indices), 44), dtype=bool)
            hidden[:, 43] = self.mask_context
            on_field = PLAYER_FEATURES.index('on_field')
            for bit, position in enumerate(positions):
                reference = (masks[batch] & (1 << bit)) == 0
                hidden[:, 1 + position] = reference
                if 'players' in feed and reference.any():
                    selected = torch.as_tensor(reference, device=self.device)
                    feed['players'][selected, position, on_field] = 1.0

            feed['entity_mask'] = torch.as_tensor(hidden, device=self.device)
            logits = _native_lgps_logits(self.model, feed, 0, len(indices), self.precision)
            result[batch] = _probabilities(logits, config.targets_per_team, self.horizon,
                                           config.two_way_prediction)

        if not np.isfinite(result).all():
            raise ValueError('Nonfinite LGPS probabilities')

        return result

    def _prepare_roster(self, players, teams, ticks, frame, sample_rate, segment):
        return {
            'players': players,
            'shapley_mode': self.shapley_mode,
            'teams': teams,
            'sample_rate': float(sample_rate),
            'source_hz': float(SOURCE_HZ),
            'frame_batch_size': int(self.frame_batch_size),
            'ticks': ticks.tolist(),
            'sample_ticks': _column_optionals(frame, '_sample_tick'),
            'stint_ids': _column_optionals(frame, 'stint_id'),
            'blue_scores': _column_optionals(frame, 'blue_score'),
            'orange_scores': _column_optionals(frame, 'orange_score'),
            'source_times': _column_optionals(frame, '_source_time'),
            'segment': int(segment),
        }

    def _score_roster(self, frame, segment, sample_rate):
        positions, ids, teams = [], [], []
        for position, slot in enumerate(_player_slots(frame)):
            if slot is None:
                continue
            team = frame[f'player_{slot}_team_id'][0]
            if team in (0, 1):
                positions.append(position)
                player = frame[f'player_{slot}_id'][0]
                if player is None or player == '':
                    raise ValueError(f'Missing player id for slot {slot}')
                ids.append(str(player))
                teams.append(int(team))

        players = len(ids)
        if not players or len(set(ids)) != players:
            raise ValueError('Expected unique player ids for the roster')

        count = frame.height
        ticks = frame['frame_number'].to_numpy().astype(np.int64)
        values = _model_inputs(frame, _native_lgps_inputs(self.model), self.model.model_entities)
        roster = self._prepare_roster(players, teams, ticks, frame, sample_rate, segment)
        plan = json.loads(subprocess.run(
            [BINARY], input=json.dumps({'op': 'prepare', 'request': roster}, allow_nan=False),
            stdout=subprocess.PIPE, text=True, check=True,
        ).stdout)
        seconds = np.asarray(plan['seconds'], dtype=np.float64)
        segments = np.asarray(plan['segments'], dtype=np.int64).astype(SEGMENT_DTYPE, copy=False)
        next_segment = int(plan['next_segment'])
        boundary = np.asarray(plan['boundary_frames'], dtype=np.int64)
        full_mask = int(plan['full_mask'])
        coalition_masks = np.asarray(plan['coalition_masks'], dtype=np.int64)
        batches = [np.asarray(batch, dtype=np.int64) for batch in plan['batches']]

        if len(boundary):
            boundary_predictions = self._predict(
                values, boundary, positions, np.full(len(boundary), full_mask, dtype=np.int64),
            )
        else:
            boundary_predictions = np.empty((0, 3), dtype=np.float64)

        batch_predictions = []
        for frames in batches:
            current = np.repeat(frames, len(coalition_masks))
            masks = np.tile(coalition_masks, len(frames))
            predictions = self._predict(values, current, positions, masks)
            batch_predictions.extend(predictions.ravel().tolist())

        payload = {
            'op': 'compute',
            'request': roster,
            'boundary_predictions': boundary_predictions.ravel().tolist(),
            'batch_predictions': batch_predictions,
        }
        result = json.loads(subprocess.run(
            [BINARY], input=json.dumps(payload, allow_nan=False, separators=(',', ':')),
            stdout=subprocess.PIPE, text=True, check=True,
        ).stdout)
        observed = _wire_floats(result['observed']).reshape(count, len(PROBABILITY_COLUMNS))
        delta = _wire_floats(result['delta']).reshape(count, len(PROBABILITY_COLUMNS))
        if len(result['players']) != players:
            raise RuntimeError('RLNI Rust binary returned an unexpected player count')

        columns = {
            'frame_number': ticks, 'rlni_segment': segments,
            'rlni_seconds_since_last': seconds,
        }
        for index, name in enumerate(PROBABILITY_COLUMNS):
            columns[name] = observed[:, index]
            columns[f'rlni_change_{name}'] = delta[:, index]

        for bit, player in enumerate(ids):
            player_result = result['players'][bit]
            added = _wire_floats(player_result['added'])
            lost = _wire_floats(player_result['lost'])
            # Rust applies the value function to the signed, time-weighted
            # channels: offensive_rlni - defensive_rlni.
            net = _wire_floats(player_result['net'])
            channel_values = _wire_floats(player_result['channels']).reshape(count, len(CHANNELS))
            for index, side in enumerate(('blue', 'orange', 'neither')):
                columns[f'player_{player}_{side}_rlni'] = channel_values[:, index] * seconds
            columns[f'player_{player}_offensive_rlni'] = added
            columns[f'player_{player}_defensive_rlni'] = lost
            scores = {
                'goal_probability_added': added, 'goal_probability_lost': lost,
                **{name: channel_values[:, index] for index, name in enumerate(CHANNELS)},
            }
            prefix = f'player_{player}{RLNI_SUFFIX}'
            columns[f'player_{player}_rlni'] = net
            columns[prefix] = net
            columns.update({f'{prefix}_{name}': value for name, value in scores.items()})

        return pl.DataFrame(columns, nan_to_null=True), next_segment

    def _score_replay(self, frame):
        if frame.is_empty():
            return frame
        numbers = frame['frame_number'].cast(pl.Int64)
        if numbers.null_count() or numbers.n_unique() != frame.height:
            raise ValueError('Expected unique, non-null frame numbers within each replay')
        frame = frame.sort(pl.col('frame_number').cast(pl.Int64))
        prepared, rate = self._read_replay(frame)
        if prepared.is_empty():
            return frame

        segment = 0
        tables = []
        for roster in _rosters(prepared):
            table, segment = self._score_roster(roster, segment, rate)
            tables.append(table)

        scores = pl.concat(tables, how='diagonal_relaxed')
        # Align only within this replay. Keep original frame numbers and dtypes.
        aligned = frame.select(pl.col('frame_number').cast(pl.Int64)).join(
            scores, on='frame_number', how='left', maintain_order='left', validate='1:1',
        )
        return frame.with_columns(aligned.drop('frame_number').get_columns())

    def score(self, sources):
        # Return each replay in frame order with LGPS and RLNI on evaluated rows.
        if self.model is None:
            raise RuntimeError('RLNI scorer is closed')
        if isinstance(sources, (str, Path, pl.DataFrame)):
            sources = [sources]

        frames = []
        previous = torch.get_num_threads()
        if self.threads is not None:
            torch.set_num_threads(self.threads)
        try:
            for source in sources:
                raw = _read_source(source)
                groups = (raw.partition_by('replay_id', maintain_order=True)
                          if raw.height and 'replay_id' in raw else [raw])
                frames.extend(self._score_replay(group) for group in groups)
        finally:
            if self.threads is not None:
                torch.set_num_threads(previous)

        return pl.concat(frames, how='diagonal_relaxed') if frames else pl.DataFrame()

    calculate = score
