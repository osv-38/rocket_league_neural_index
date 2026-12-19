from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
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
PACKAGE_DIR = Path(__file__).resolve().parent
CRATE_MANIFEST = PACKAGE_DIR / 'Cargo.toml'

if __package__ in (None, ''):
    for directory in (PACKAGE_DIR, ROOT):
        directory_text = str(directory)
        if directory_text not in sys.path:
            sys.path.insert(0, directory_text)



RLNI_SUFFIX = '_rocket_league_neural_index'
CHANNELS = tuple(name.removeprefix('latent_') for name in PROBABILITY_COLUMNS)
CHECKPOINT = ROOT / 'results/lgps/lgps_transformer.pt'
SEGMENT_DTYPE = np.cumsum(np.ones(1, dtype=bool)).dtype

def _binary_name():
    return 'rlni.exe' if os.name == 'nt' else 'rlni'


def _crate_target_dir():
    configured = os.environ.get('RLNI_RUST_TARGET_DIR') or os.environ.get('CARGO_TARGET_DIR')
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_absolute() else PACKAGE_DIR / path
    default = PACKAGE_DIR / 'target'
    if (default.exists() and os.access(default, os.W_OK)) or (
            not default.exists() and os.access(PACKAGE_DIR, os.W_OK)):
        return default
    digest = hashlib.sha256(str(PACKAGE_DIR).encode('utf-8')).hexdigest()[:12]
    return Path(tempfile.gettempdir()) / f'rlni-rust-{digest}'


def _crate_source_mtime():
    paths = [PACKAGE_DIR / 'Cargo.toml', PACKAGE_DIR / 'Cargo.lock']
    source_dir = PACKAGE_DIR / 'src'
    if source_dir.is_dir():
        paths.extend(source_dir.rglob('*.rs'))
    newest = 0.0
    for path in paths:
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:
            continue
    return newest


def build_rust_binary():
    """Build the RLNI Rust binary with Cargo and return its path."""
    target_dir = _crate_target_dir()
    binary = target_dir / 'release' / _binary_name()
    if not CRATE_MANIFEST.is_file():
        raise RuntimeError(f'Missing RLNI Rust manifest: {CRATE_MANIFEST}')
    cargo = shutil.which('cargo')
    if cargo is None:
        raise RuntimeError(
            'cargo is required to build the RLNI Rust binary. '
            'Install a Rust toolchain or set RLNI_RUST_BINARY to a prebuilt binary.'
        )
    command = [cargo, 'build', '--release', '--manifest-path', str(CRATE_MANIFEST)]
    if (PACKAGE_DIR / 'Cargo.lock').is_file():
        command.insert(3, '--locked')
    environment = os.environ.copy()
    environment['CARGO_TARGET_DIR'] = str(target_dir)
    completed = subprocess.run(
        command, cwd=str(PACKAGE_DIR), env=environment, capture_output=True, text=True, check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f'Failed to build RLNI Rust binary: {detail}')
    if not binary.is_file():
        raise RuntimeError(f'Cargo build did not produce {binary}')
    return binary


def rust_binary():
    """Return the RLNI Rust binary path, building it when stale or missing."""
    override = os.environ.get('RLNI_RUST_BINARY')
    if override:
        path = Path(override).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    target_dir = _crate_target_dir()
    binary = target_dir / 'release' / _binary_name()
    try:
        fresh = binary.is_file() and binary.stat().st_mtime >= _crate_source_mtime()
    except OSError:
        fresh = False
    return binary if fresh else build_rust_binary()


def _run_binary(binary, request):
    try:
        message = json.dumps(request, separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise RuntimeError(f'Failed to encode RLNI Rust request: {error}') from error
    try:
        completed = subprocess.run(
            [str(binary)], input=message, capture_output=True, text=True,
            encoding='utf-8', check=False,
        )
    except OSError as error:
        raise RuntimeError(f'Failed to run RLNI Rust binary {binary}: {error}') from error
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(f'RLNI Rust binary failed{": " + detail if detail else ""}')
    line = completed.stdout.strip()
    if not line:
        detail = completed.stderr.strip()
        raise RuntimeError(f'RLNI Rust binary returned no output{": " + detail if detail else ""}')
    try:
        response = json.loads(line)
    except json.JSONDecodeError as error:
        raise RuntimeError(f'RLNI Rust binary returned invalid JSON: {line[:200]!r}') from error
    if not isinstance(response, dict):
        raise RuntimeError('RLNI Rust binary returned a non-object JSON response')
    return response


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
    mask_context = True

    def __init__(self, lgps_model_path=None, *, lgps_model=None, device='auto', sample_rate=None,
                 shapley_mode='exact', seed=0, lgps_batch_size=256,
                 frame_batch_size=64, precision='fp32', threads=None, mask_context=True):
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
        if self.horizon is not None:
            if config.two_way_prediction or not math.isfinite(self.horizon) or self.horizon <= 0:
                raise ValueError('Finite-horizon RLNI requires three-way LGPS probabilities and a positive horizon')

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

            # The ball is token zero. Unincluded players remain present with LGPS's
            # learned mask embedding as the fixed reference player state, while all
            # physical non-player entities stay observed. Game context is masked by
            # default, including on boundary frames and the fully observed coalition;
            # mask_context=False keeps it observed on every prediction.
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
            'horizon': self.horizon,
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
        binary = rust_binary()
        request_payload = self._prepare_roster(players, teams, ticks, frame, sample_rate, segment)
        plan = _run_binary(binary, {'op': 'prepare', 'request': request_payload})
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

        result = _run_binary(binary, {
            'op': 'compute',
            'request': request_payload,
            'boundary_predictions': boundary_predictions.ravel().tolist(),
            'batch_predictions': batch_predictions,
        })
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
            net = _wire_floats(player_result['net'])
            channel_values = _wire_floats(player_result['channels']).reshape(count, len(CHANNELS))
            scores = {
                'goal_probability_added': added, 'goal_probability_lost': lost,
                **{name: channel_values[:, index] for index, name in enumerate(CHANNELS)},
            }
            prefix = f'player_{player}{RLNI_SUFFIX}'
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
        """Return each replay in frame order with LGPS and RLNI on evaluated rows."""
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
