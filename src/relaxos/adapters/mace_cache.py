"""Per-run cache of the converted MACE-MP FP32 module.

Rank zero builds on CUDA before the pool starts its other workers. Only that
rank publishes. Readers get a private model and allocator, not shared CUDA
storage. The directory must be new, private and owned by the controller.
"""

import hashlib
import inspect
import io
import os
from pathlib import Path
import tempfile
import time


def _artifact(directory, checkpoint):
    # torch.load(weights_only=False) accepts executable Python objects. Never
    # consume user-selected persistent artifacts or a shared writable directory.
    root = Path(directory)
    info = root.lstat()
    if not root.is_dir() or root.is_symlink() or (
        os.name == 'posix' and (info.st_uid != os.geteuid() or info.st_mode & 0o077)
    ):
        raise PermissionError('Model cache requires a private directory')
    digest = hashlib.sha256()
    with open(checkpoint, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return root / f'cueq-fp32-{digest.hexdigest()}.bin'


def _publish(path, model, torch):
    # Serialize the inner module only. The wrapper's derived lookup table and
    # configuration are reconstructed on each device, as in from_checkpoint.
    data = io.BytesIO()
    torch.save(model, data)
    payload = data.getbuffer()
    output = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(output.name)
    try:
        with output as f:
            f.write(hashlib.sha256(payload).digest())
            f.write(payload)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _restore(path, torch, uses_cueq):
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError('No converted model in this run')
    with path.open('rb') as f:
        expected = f.read(32)
        payload = f.read()
    if hashlib.sha256(payload).digest() != expected:
        raise ValueError('Corrupt converted model')

    import cuequivariance_ops_torch  # noqa: F401  register CUDA operators
    from mace.modules.wrapper_ops import with_cueq_conv_fusion

    # Match the default set by mace.cli.convert_e3nn_cueq.run. Reconstruct
    # segmented polynomials on the CPU before moving the full module to CUDA.
    torch.set_default_dtype(torch.float32)
    model = torch.load(io.BytesIO(payload), map_location='cpu', weights_only=False)
    if (not uses_cueq(model) or next(model.parameters()).dtype != torch.float32
            or not len(model.interactions)):
        raise ValueError('Unexpected converted MACE architecture or dtype')
    rebound = 0
    for layer in model.interactions:
        # SegmentedPolynomial.__reduce__ discards the instance-bound method.
        tp = layer.conv_tp
        if 'edge_index' not in inspect.signature(tp.forward).parameters:
            with_cueq_conv_fusion(tp)
            rebound += 1
        if 'edge_index' not in inspect.signature(tp.forward).parameters:
            raise ValueError('Missing fused MACE convolution')
    return model, rebound


def load_mace(checkpoint, *, directory=None, rank=0, stats=None):
    """Construct the wrapper, falling back to normal conversion on cache errors."""
    import torch
    from nvalchemi.models.mace import MACEWrapper, _mace_uses_cueq

    device = torch.device('cuda:0')
    if stats is None:
        stats = {}
    stats.update(model_cache='disabled', model_cache_seconds=0., model_cache_rebound=0)
    if directory and rank != 0:
        start = time.perf_counter()
        try:
            model, rebound = _restore(_artifact(directory, checkpoint), torch, _mace_uses_cueq)
        except (MemoryError, torch.cuda.OutOfMemoryError):
            raise
        except Exception as exc:
            stats.update(model_cache='fallback', model_cache_error=type(exc).__name__)
        else:
            # GPU placement is deliberately outside the fallback handler.
            # Never retry failed GPU work by allocating a second model.
            wrapper = MACEWrapper(model.to(device), train=False).eval()
            stats.update(model_cache='hit', model_cache_rebound=rebound)
            return wrapper
        finally:
            stats['model_cache_seconds'] = time.perf_counter() - start

    wrapper = MACEWrapper.from_checkpoint(
        checkpoint, device=device, dtype=torch.float32, enable_cueq=True,
        compile_model=False).eval()
    if not _mace_uses_cueq(wrapper.model):
        raise RuntimeError('cuEquivariance conversion was not activated')
    if directory and rank == 0:
        start = time.perf_counter()
        try:
            _publish(_artifact(directory, checkpoint), wrapper.model, torch)
            stats['model_cache'] = 'published'
        except (MemoryError, torch.cuda.OutOfMemoryError):
            raise
        except Exception as exc:
            stats.update(model_cache='fallback', model_cache_error=type(exc).__name__)
        finally:
            stats['model_cache_seconds'] = time.perf_counter() - start
    return wrapper
