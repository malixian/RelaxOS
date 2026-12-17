"""Build and verify native HIP neighbors once before launching MACE workers.

Use the DTK and alchemi_hygon environment in a dedicated working directory.
Run python -m relaxos.prepare_hip then source hip_cache/env.sh.
"""
import argparse
import importlib
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile


def configure(cache, components, arch):
    """Set up isolated directories for this Python, Torch and DTK installation."""
    cache = cache.resolve()
    cache.mkdir(parents=True, mode=0o700, exist_ok=True)
    if os.name == 'posix' and (cache.stat().st_uid != os.geteuid() or cache.stat().st_mode & 0o022):
        raise PermissionError('Use a private HIP cache owned by the current user')
    env = dict(PYTORCH_ROCM_ARCH=arch, MAX_JOBS=os.environ.get('MAX_JOBS', '2'),
               FASTEQ_CODEGEN_BACKEND='native', FASTEQ_INFERENCE='1',
               FASTEQ_UNIFORM1D_PARALLEL_COMPILE='0')
    dirs = {'XDG_CACHE_HOME': 'xdg', 'TORCH_EXTENSIONS_DIR': 'torch_extensions',
            'FASTEQ_JIT_CACHE_DIR': 'fasteq', 'TRITON_CACHE_DIR': 'triton', 'TMPDIR': 'tmp'}
    for component, _, _ in components:
        if not component.isidentifier():
            raise ValueError(f'Invalid HIP component {component}')
        dirs[f'NVALCHEMI_HIP_{component}_BUILD_DIR'] = 'neighbor_build/' + component
    for key, relative in dirs.items():
        folder = (cache / relative).resolve()
        if cache not in folder.parents:
            raise ValueError(f'{key} resolves outside HIP cache')
        folder.mkdir(parents=True, exist_ok=True)
        env[key] = str(folder)
    return env


def publish(cache, env):
    """Atomically publish shell exports after an independent process loads all operators."""
    with tempfile.NamedTemporaryFile(dir=cache, mode='w', encoding='utf-8', delete=False) as f:
        for key, value in env.items():
            f.write(f'export {key}={shlex.quote(value)}\n')
    os.replace(f.name, cache / 'env.sh')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=Path('hip_cache'))
    parser.add_argument('--verify-only', action='store_true', help='Skip building new libraries')
    args = parser.parse_args(argv)
    import fcntl
    import torch
    from mace_native_neighbors import NEIGHBOR_MODULES

    if not getattr(torch.version, 'hip', None):
        parser.error('A HIP-enabled PyTorch build is required')
    arch = os.environ.get('PYTORCH_ROCM_ARCH') or (
        torch.cuda.get_device_properties(0).gcnArchName.split(':')[0])
    cache = args.cache_dir.expanduser().resolve()
    env = configure(cache, NEIGHBOR_MODULES, arch)
    os.environ.update(env)
    with (cache / '.prepare.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not args.verify_only:
            for component, module, name in NEIGHBOR_MODULES:
                print(f'Building {component} for {arch}', flush=True)
                directory = Path(env[f'NVALCHEMI_HIP_{component}_BUILD_DIR'])
                lib = importlib.import_module('nvalchemiops.' + module)._load_jit_extension()
                if Path(lib.__file__).resolve() != directory / (name + '.so'):
                    raise RuntimeError(f'Unexpected library for {component}: {lib.__file__}')
        subprocess.run([sys.executable, '-B', '-c',
                        'import torch; from mace_native_neighbors import preload_native_neighbors; '
                        'print("Loaded HIP neighbors:", len(preload_native_neighbors()))'],
                       check=True)
        publish(cache, env)
    print(f'Run: source {shlex.quote(str(cache / "env.sh"))}')


if __name__ == '__main__':
    main()
