"""Exercise real device selection, identity checks and lease budgets on a CPU host."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from relaxos import gpu


GiB = 2**30


def torch_build(hip, ids):
    version = SimpleNamespace(hip='7.2' if hip else None, cuda=None if hip else '12.9')
    devices = [SimpleNamespace(uuid=uuid, name='BW1000' if hip else 'H100',
                               total_memory=(64 if hip else 80)*GiB, gcnArchName='gfx936',
                               major=9, minor=0) for uuid in ids]
    cuda = SimpleNamespace(device_count=lambda: len(devices),
                           get_device_properties=devices.__getitem__,
                           mem_get_info=lambda i: ((60-i)*GiB, 64*GiB))
    return SimpleNamespace(version=version, __version__='2.10.0', cuda=cuda)


class NVML:
    def __init__(self):
        self.sessions = 0

    def nvmlInit(self):
        self.sessions += 1

    def nvmlShutdown(self):
        self.sessions -= 1

    def nvmlSystemGetDriverVersion(self):
        return b'591.11'

    def nvmlDeviceGetHandleByUUID(self, uuid):
        if isinstance(uuid, bytes):
            uuid = uuid.decode()
        return {'GPU-alpha': 4, 'GPU-beta': 3}[uuid]

    def nvmlDeviceGetUUID(self, device):
        return {4: b'GPU-alpha', 3: b'GPU-beta'}[device]

    def nvmlDeviceGetMemoryInfo(self, device):
        return SimpleNamespace(free=(80-device)*GiB, used=device*GiB, total=80*GiB)


class HardwareTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        env = patch.dict(os.environ, clear=True)
        env.start()
        self.addCleanup(env.stop)
        if sys.platform == 'win32':
            # AF_UNIX is unavailable to multiprocessing on this host. Run the
            # real manager and accounting with only the socket listener absent.
            listener = patch('relaxos.server.Listener')
            listener.start().return_value.accept.side_effect = OSError()
            self.addCleanup(listener.stop)

    def start(self, device):
        resource = gpu.create_resource(self.root, device=device, model=None, ceiling=2)
        self.addCleanup(resource.close)
        return resource

    def test_hycu_module_version_is_part_of_device_identity(self):
        def kernel_version(path):
            if str(path).replace(chr(92),'/')=='/sys/module/hycu/version':
                return '6.4.2-V2.1.0'
            raise FileNotFoundError(path)
        with patch.object(Path, 'read_text', kernel_version), patch.dict(
                sys.modules, torch=torch_build(True, ['h7'])):
            self.assertEqual(gpu.detect_device()['driver'], '6.4.2-V2.1.0')

    def test_hip_without_nvml_uses_the_logical_device_for_worker_and_memory(self):
        info = self.root/'.info'
        info.mkdir()
        (info/'rocm_version').write_text('26.10\n')
        os.environ.update(ROCM_HOME=str(self.root), HIP_VISIBLE_DEVICES='5,3',
                          ROCR_VISIBLE_DEVICES='0,1,2,3,4,5')
        with patch.dict(sys.modules, torch=torch_build(True, ['h5', 'h3']), pynvml=None):
            device = gpu.detect_device(1)
            keys = ('backend', 'device', 'arch', 'torch', 'runtime',
                    'dtk', 'total_bytes', 'uuid', 'index')
            self.assertEqual([device[k] for k in keys],
                             ['hip', 'BW1000', 'gfx936', '2.10.0', '7.2', '26.10', 64*GiB, 'h3', 1])
            json.dumps(device)
            resource = self.start(device)
            self.assertEqual(resource.snapshot()['used_gib'], 5)
            self.assertEqual(resource.snapshot()['total_gib'], 64)
            env = resource.environment(1)
            self.assertEqual(env['HIP_VISIBLE_DEVICES'], '3')
            self.assertEqual(env['RELAXOS_EXPECTED_DEVICE_UUID'], 'h3')
            self.assertEqual(os.environ['HIP_VISIBLE_DEVICES'], '5,3')
            resource.close()

    def test_hip_honors_inherited_cuda_mask_and_rejects_wrong_worker(self):
        os.environ['CUDA_VISIBLE_DEVICES'] = '7,2'
        with patch.dict(sys.modules, torch=torch_build(True, ['h7', 'h2']), pynvml=None):
            device = gpu.detect_device(0, 'hip')
            resource = self.start(device)
            env = resource.environment(0)
            self.assertEqual(env['HIP_VISIBLE_DEVICES'], '7')
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '7')
            with patch.dict(os.environ, env):
                with self.assertRaises(RuntimeError):
                    gpu.verify_worker_device()  # More than one visible device.
                with patch.dict(sys.modules, torch=torch_build(True, ['h2'])):
                    with self.assertRaises(RuntimeError):
                        gpu.verify_worker_device()
                with patch.dict(sys.modules, torch=torch_build(True, ['h7'])):
                    gpu.verify_worker_device()

    def test_hip_with_rocr_only_keeps_its_ordinal_space_and_supports_pci_identity(self):
        os.environ['ROCR_VISIBLE_DEVICES'] = '6,4'
        torch = torch_build(True, ['h6', None])
        props = torch.cuda.get_device_properties(1)
        props.pci_bus_id, props.pci_device_id, props.pci_domain_id = 207, 0, 0
        with patch.dict(sys.modules, torch=torch, pynvml=None):
            device = gpu.detect_device(1)
            self.assertIn('cf:00.0', device['uuid'])
            resource = self.start(device)
            env = dict(os.environ, **resource.environment(0))
            self.assertEqual((env['ROCR_VISIBLE_DEVICES'], env['HIP_VISIBLE_DEVICES']), ('6,4', '1'))

    def test_cuda_uses_identity_instead_of_unmasked_nvml_ordinal(self):
        os.environ['CUDA_VISIBLE_DEVICES'] = '4,3'
        nvml = NVML()
        with patch.dict(sys.modules, torch=torch_build(False, ['alpha', 'beta']), pynvml=nvml):
            device = gpu.detect_device(1, 'cuda')
            self.assertEqual(device['driver'], '591.11')
            self.assertEqual(device['arch'], 'sm_90')
            self.assertEqual(device['runtime'], '12.9')
            self.assertEqual(device['uuid'], 'GPU-beta')
            self.assertEqual(nvml.sessions, 0)
            resource = self.start(device)
            self.assertEqual(resource.snapshot()['used_gib'], 3)
            env = resource.environment(0)
            self.assertEqual(env['CUDA_VISIBLE_DEVICES'], 'GPU-beta')
            self.assertEqual(env['RELAXOS_EXPECTED_DEVICE_UUID'], 'GPU-beta')
            with patch.dict(os.environ, env), patch.dict(sys.modules, torch=torch_build(False, ['beta'])):
                gpu.verify_worker_device()
            resource.close()
            self.assertEqual(nvml.sessions, 0)

    def test_invalid_request_cannot_silently_fall_back_to_device_zero(self):
        torch = torch_build(True, ['h7'])
        with patch.dict(sys.modules, torch=torch, pynvml=None):
            for index, backend in [(-1, 'auto'), (1, 'auto'), (0, 'cuda'), (0, 'bogus')]:
                with self.subTest(index=index, backend=backend), self.assertRaises(ValueError):
                    gpu.detect_device(index, backend)
            torch.version.hip = None
            with self.assertRaises(RuntimeError):
                gpu.detect_device()

    def test_blank_uuid_must_never_identify_a_worker(self):
        torch = torch_build(True, ['GPU-00000000-0000-0000-0000-000000000000'])
        with patch.dict(sys.modules, torch=torch, pynvml=None):
            with self.assertRaises(RuntimeError):
                gpu.detect_device()

    def test_reordered_hip_device_is_rejected_before_starting_server(self):
        torch = torch_build(True, ['card1'])
        with patch.dict(sys.modules, torch=torch, pynvml=None):
            device = gpu.detect_device()
            torch.cuda.get_device_properties(0).uuid = 'card2'
            with self.assertRaises(RuntimeError):
                self.start(device)
            self.assertFalse((self.root/'control.bin').exists())

    def test_legacy_worker_does_not_import_torch(self):
        with patch.dict(sys.modules, torch=None, pynvml=None):
            gpu.verify_worker_device()
