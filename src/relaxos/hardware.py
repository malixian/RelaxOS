"""Accelerator discovery. Importing this module does not initialize PyTorch."""

import os
from pathlib import Path


def _first_line(*paths):
    for path in paths:
        try:
            value = Path(path).read_text().strip()
        except (OSError, UnicodeError):
            continue
        if value:
            return value.splitlines()[0]
    return ''


def _hip_versions():
    root = next((os.environ[key] for key in
                 ('DTK_HOME', 'DTK_ROOT', 'ROCM_HOME', 'ROCM_PATH', 'HIP_PATH')
                 if os.environ.get(key)), '/opt/dtk')
    info = Path(root)/'.info'
    dtk = _first_line(info/'rocm_version', info/'version-dev', info/'version')
    driver = _first_line('/sys/module/hycu/version', '/sys/module/hyhal/version',
                         '/sys/module/hydcu/version',
                         '/sys/module/amdgpu/version')
    return driver or 'unknown', dtk


def _identity(props, backend):
    uuid = str(getattr(props, 'uuid', '') or '').strip()
    # Some HIP drivers use all-zero UUIDs when no serial number is available.
    if uuid.removeprefix('GPU-').removeprefix('MIG-').replace('-', '').strip('0'):
        if backend == 'cuda' and not uuid.startswith(('GPU-', 'MIG-')):
            return 'GPU-' + uuid
        return uuid
    if backend == 'hip' and hasattr(props, 'pci_bus_id'):
        domain = getattr(props, 'pci_domain_id', 0)
        device = getattr(props, 'pci_device_id', 0)
        return f'pci:{domain:04x}:{props.pci_bus_id:02x}:{device:02x}.0'
    raise RuntimeError('Cannot safely identify the selected GPU from PyTorch device properties')


def _hip_visibility(index):
    # ROCR filters devices *before* HIP applies its ordinal list. Preserve the
    # ROCR mask and select a token only from the HIP (or CUDA alias) list.
    mask = os.environ.get('HIP_VISIBLE_DEVICES', os.environ.get('CUDA_VISIBLE_DEVICES'))
    token = str(index)
    if mask is not None:
        tokens = mask.split(',')
        if index >= len(tokens) or not tokens[index].strip():
            raise ValueError('The inherited HIP device mask is inconsistent with PyTorch')
        token = tokens[index].strip()
    visibility = {'HIP_VISIBLE_DEVICES': token}
    if 'ROCR_VISIBLE_DEVICES' in os.environ:
        visibility['ROCR_VISIBLE_DEVICES'] = os.environ['ROCR_VISIBLE_DEVICES']
    if 'CUDA_VISIBLE_DEVICES' in os.environ:
        visibility['CUDA_VISIBLE_DEVICES'] = token
    return visibility


def detect_device(gpu=0, backend='auto'):
    """Return JSON-ready metadata for a PyTorch logical device, honoring visibility masks."""
    if backend not in ('auto', 'cuda', 'hip') or type(gpu) is not int or gpu < 0:
        raise ValueError('Expected backend auto/cuda/hip and a nonnegative GPU index')
    import torch

    if getattr(torch.version, 'hip', None):
        actual, runtime = 'hip', torch.version.hip
    elif getattr(torch.version, 'cuda', None):
        actual, runtime = 'cuda', torch.version.cuda
    else:
        raise RuntimeError('Install a CUDA or HIP build of PyTorch to run GPU workers')
    if backend not in ('auto', actual):
        raise ValueError(f'Requested {backend}, but PyTorch was built for {actual}')
    count = torch.cuda.device_count()
    if gpu >= count:
        raise ValueError(f'GPU index {gpu} is outside the {count} visible devices')
    props = torch.cuda.get_device_properties(gpu)
    uuid = _identity(props, actual)
    if actual == 'hip':
        arch = props.gcnArchName
        driver, dtk = _hip_versions()
        visibility = _hip_visibility(gpu)
    else:
        import pynvml

        arch, dtk = f'sm_{props.major}{props.minor}', ''
        pynvml.nvmlInit()
        try:
            driver = pynvml.nvmlSystemGetDriverVersion()
            if isinstance(driver, bytes):
                driver = driver.decode()
        finally:
            pynvml.nvmlShutdown()
        visibility = {'CUDA_VISIBLE_DEVICES': uuid}
    return dict(backend=actual, device=props.name, arch=arch, total_bytes=int(props.total_memory),
                torch=str(torch.__version__), runtime=str(runtime), driver=driver, dtk=dtk,
                uuid=uuid, index=gpu, visibility=visibility)


def verify_worker_device():
    """Fail before model allocation if a child was bound to another accelerator."""
    expected = os.environ.get('RELAXOS_EXPECTED_DEVICE_UUID')
    if not expected:
        return
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError('Expected exactly one visible accelerator in this worker')
    backend = 'hip' if getattr(torch.version, 'hip', None) else 'cuda'
    actual = _identity(torch.cuda.get_device_properties(0), backend)
    if actual != expected:
        raise RuntimeError(f'Worker GPU {actual} does not match manager GPU {expected}')
