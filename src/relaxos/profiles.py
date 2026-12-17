"""Versioned, device-specific performance measurements. No CIFs or unit results."""
import hashlib
import json
import math
import os
import re
import tempfile
from contextlib import contextmanager
from importlib import metadata, util
from pathlib import Path

from .performance import Estimate, PerformanceModel


def default_directory():
    project = Path(__file__).resolve().parents[2]
    if not (project/'pyproject.toml').is_file() or not (project/'src/relaxos').is_dir():
        project = Path.cwd()
    return project/'profiles'


def _source_hash(module):
    """Fingerprint unpacked backends without importing their GPU code or saving paths."""
    spec = util.find_spec(module)
    if not spec or not spec.origin:
        return 'unversioned'
    entry = Path(spec.origin)
    folder = entry.parent
    paths = sorted(folder.rglob('*')) if spec.submodule_search_locations else [entry]
    h = hashlib.sha256()
    for f in paths:
        if f.suffix in {'.py', '.cpp', '.cu', '.h', '.hip', '.cuh', '.hpp'} and f.is_file():
            h.update(f.relative_to(folder).as_posix().encode())
            h.update(hashlib.sha256(f.read_bytes()).digest())
    return 'sha256:'+h.hexdigest()


def identity(device, model, checkpoint):
    """Share between identical cards, independent of index, node or input paths."""
    key = {k: device[k] for k in ('backend','device','arch','total_bytes','torch',
                                  'runtime','driver','dtk')}
    if model == 'matris':
        from .adapters.matris_runner import matris_options
        key['matris_options'] = matris_options()
    engine = {'mace': 'fasteq' if device['backend']=='hip' else 'cueq',
              'matris': 'matris', 'chgnet': 'chgnet'}[model]
    versions = {}
    modules = {'nvalchemi-toolkit':'nvalchemi', 'nvalchemi-toolkit-ops':'nvalchemiops',
               'mace-torch':'mace', 'cuequivariance-torch':'cuequivariance_torch'}
    packages = ['torch', 'nvalchemi-toolkit', 'nvalchemi-toolkit-ops',
                'mace-torch' if model=='mace' else model]
    if engine in ('cueq','fasteq'):
        packages += ['cuequivariance','cuequivariance-torch']
    if engine=='fasteq':
        packages += ['fasteq','mace_native_neighbors','mace_catl_model',
                     'mace_batched_adapter','mace_batched_geometry']
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = _source_hash(modules.get(package, package))
    digest = 'package-default'
    if checkpoint is not None:
        h = hashlib.sha256()
        with Path(checkpoint).open('rb') as f:
            for block in iter(lambda: f.read(2**20), b''):
                h.update(block)
        digest = h.hexdigest()
    return dict(key, model=model, compute=engine, precision='fp32', checkpoint=digest,
                packages=versions, protocol='fire-frechet-v1')


@contextmanager
def _writer(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'.lock').open('a+b') as stream:
        if os.name=='posix':
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX)
        else:
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        yield


class ProfileStore:
    def __init__(self, root, key):
        self.key = key
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]
        name = re.sub('[^a-zA-Z0-9_-]+', '-', key['device']).strip('-')[:48]
        self.path = Path(root)/f"{key['backend']}-{name}-{key['model']}-{digest}"/'profile.json'

    def _parse(self, data):
        if (not isinstance(data, dict) or data.get('schema')!=1
                or data.get('identity')!=self.key or data['gpu']!=self.key['device']
                or type(data['capacity']) is not int or data['capacity']<1
                or not math.isfinite(data['factor']) or data['factor']<1):
            raise ValueError('Incompatible calibration')
        model = PerformanceModel.from_data(data, self.key['model'])
        for row in data['observations']:
            p, b, n = row['p'], row['b'], row['count']
            if any(type(i) is not int or i<1 for i in (p,b,n)) or (p,b) in model.history:
                raise ValueError('Invalid measured configuration')
            model.history[p,b] = Estimate(row['rate'], row['peak'])
        return model, data['factor']

    def _read(self):
        try:
            data = json.loads(self.path.read_text(encoding='utf8'))
            return data, self._parse(data)
        except (FileNotFoundError, TypeError, KeyError, ValueError, OverflowError):
            return None, None

    def load(self, capacity):
        data, result = self._read()
        return result if data and data['capacity']>=capacity else None

    def _write(self, data):
        self._parse(data)
        raw = json.dumps(data, indent=2, allow_nan=False, sort_keys=True)
        with tempfile.NamedTemporaryFile(dir=self.path.parent, delete=False, suffix='.tmp') as f:
            temp = Path(f.name)
            try:
                f.write((raw+'\n').encode())
                f.flush()
                os.fsync(f.fileno())
            except BaseException:
                f.close()
                temp.unlink(missing_ok=True)
                raise
        try:
            os.replace(temp, self.path)
        finally:
            temp.unlink(missing_ok=True)

    def save(self, grid, capacity, factor, *, refresh=False):
        data = dict(schema=1, gpu=self.key['device'], identity=self.key,
                    capacity=capacity, factor=factor, observations=[], entries=[
            dict(model=self.key['model'], p=p, b=b, density='mix',
                 atoms_s=point.rate, board_peak=point.memory)
            for (p,b), point in sorted(grid.items())])
        with _writer(self.path.parent):
            previous, _ = self._read()
            if previous and not refresh:
                if previous['capacity']>=capacity:
                    return
                data['observations'] = previous['observations']
                data['factor'] = max(factor, previous['factor'])
            self._write(data)

    def update(self, observations, factor):
        """Merge only finished production waves. Keep peak high water marks."""
        with _writer(self.path.parent):
            data, _ = self._read()
            if not data:
                return
            rows = {(r['p'],r['b']):r for r in data['observations']}
            for obs in observations:
                p, b = obs['p'], obs['b']
                row = rows.setdefault((p,b), dict(p=p, b=b, count=0, rate=0., peak=0.))
                row['count'] += 1
                row['rate'] += (obs['rate']-row['rate'])/min(8, row['count'])
                row['peak'] = max(row['peak'], obs['peak'])
            data['observations'] = list(rows.values())
            data['factor'] = max(factor, data['factor'])
            self._write(data)
