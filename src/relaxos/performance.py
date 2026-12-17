"""Measured MLIP performance surfaces and optional full-relaxation history."""

from __future__ import annotations

import csv
import json
import math
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Estimate:
    """Whole-GPU atom steps per second and peak GiB for one (workers, atoms) pair."""

    rate: float
    memory: float

    def __post_init__(self):
        if not all(type(x) in (int, float) and x > 0 and math.isfinite(x)
                   for x in (self.rate, self.memory)):
            raise ValueError('Rate and peak GiB must be positive and finite')


def _read_history(path, model):
    history = {}
    failures = set()
    with Path(path).open(encoding='utf-8-sig', newline='') as stream:
        rows = csv.DictReader(stream)
        required = {'model', 'p', 'b', 'status', 'atom_steps_s', 'peak_net'}
        missing = required.difference(rows.fieldnames or ())
        if missing:
            raise ValueError(f'Missing relaxation history columns: {sorted(missing)}')
        for row in rows:
            if row['model'] != model:
                continue
            try:
                p, b = int(row['p']), int(row['b'])
                if p < 1 or b < 1:
                    continue
                if row['status'] in ('allocator_cap', 'oom'):
                    failures.add((p, b))
                    continue
                if row['status'] != 'ok':
                    continue
                estimate = Estimate(float(row['atom_steps_s']), float(row['peak_net']))
            except (ValueError, TypeError):
                continue
            if (p, b) in history:
                raise ValueError(f'Duplicate relaxation history for {model} {(p, b)}')
            history[p, b] = estimate
    return history, failures


def _bounds(axis, value):
    """Return equal bounds for an exact hit, or None outside the measured axis."""
    i = bisect_left(axis, value)
    if i == len(axis):
        return None
    if axis[i] == value:
        return value, value
    if i == 0:
        return None
    return axis[i-1], axis[i]


class PerformanceModel:
    """A model-specific static grid and separate measurements of full relaxation.

    Static memory is sampled board peak. History uses peak net of external tasks.
    Both are planning estimates. Live memory limits must still gate dispatch.
    """

    def __init__(self, gpu, model, grid, history, failures=()):
        self.gpu = gpu
        self.model = model
        self.history = history
        self.failures = frozenset(failures)
        self._grid = grid
        self.points = tuple(sorted((p, b) for p, b, d in grid if d == 'mix'))
        if not self.points:
            raise ValueError(f'No mixed-density measurements for model {model!r}')
        self._sizes = {}
        for p, b in self.points:
            self._sizes.setdefault(p, []).append(b)
        self._workers = sorted(self._sizes)

    @classmethod
    def from_files(cls, profile, model='mace', history=None):
        """Read profile.json and optionally a single combined.csv from the same model."""
        data = json.loads(Path(profile).read_text(encoding='utf-8-sig'))
        return cls.from_data(data, model, history)

    @classmethod
    def from_data(cls, data, model='mace', history=None):
        """Validate the same schema for file-based and automatically collected points."""
        if not isinstance(data, dict) or not isinstance(data.get('entries'), list):
            raise ValueError('Expected a profile object with an entries array')
        gpu = data.get('gpu')
        if not isinstance(gpu, str) or not gpu.strip():
            raise ValueError('Expected a GPU identifier')
        if not isinstance(model, str) or not model.strip():
            raise ValueError('Expected a model name')
        grid = {}
        for i, row in enumerate(data['entries']):
            if not isinstance(row, dict) or not isinstance(row.get('model'), str):
                raise ValueError(f'Invalid profile entry {i}')
            if row['model'] != model or row.get('status', 'ok') != 'ok':
                continue
            p, b, density = row.get('p'), row.get('b'), row.get('density')
            if (type(p) is not int or type(b) is not int or min(p, b) < 1
                    or density not in ('mix', 'low', 'high')):
                raise ValueError(f'Invalid profile coordinates at entry {i}')
            if (p, b, density) in grid:
                raise ValueError(f'Duplicate profile point {(p, b, density)}')
            grid[p, b, density] = Estimate(row.get('atoms_s'), row.get('board_peak'))
        measured, failures = ({}, ()) if history is None else _read_history(history, model)
        return cls(gpu, model, grid, measured, failures)

    def allowed(self, workers, atoms):
        """Avoid known failed shapes and larger configurations on both axes."""
        if (workers, atoms) in self.history and (workers, atoms) not in self.failures:
            return True
        return not any(workers >= p and atoms >= b for p, b in self.failures)

    def _row(self, p, b):
        pair = _bounds(self._sizes[p], b)
        if pair is None:
            return None
        low, high = pair
        left = self._grid[p, low, 'mix']
        if low == high:
            return left
        right = self._grid[p, high, 'mix']
        w = math.log(b/low) / math.log(high/low)
        rate = math.exp((1-w)*math.log(left.rate) + w*math.log(right.rate))
        memory = left.memory + (right.memory-left.memory)*(b-low)/(high-low)
        return Estimate(rate, memory)

    def predict(self, p: int, b: float, density: str = 'mix') -> Estimate | None:
        """Use log-log batch throughput, linear batch memory and linear worker interpolation.

        Both adjacent worker rows must cover the requested size. Low and high
        density measurements are returned only at their exact sampled points.
        """
        if (type(p) is not int or p < 1 or type(b) not in (int, float)
                or b <= 0 or not math.isfinite(b)):
            return None
        if density != 'mix':
            return self._grid.get((p, b, density))
        pair = _bounds(self._workers, p)
        if pair is None:
            return None
        low, high = pair
        left = self._row(low, b)
        if low == high or left is None:
            return left
        right = self._row(high, b)
        if right is None:
            return None
        w = (p-low)/(high-low)
        return Estimate((1-w)*left.rate + w*right.rate, (1-w)*left.memory + w*right.memory)
