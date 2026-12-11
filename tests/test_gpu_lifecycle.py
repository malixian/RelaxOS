import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from relaxos.gpu import GPUResource


class NVML:
    def __init__(self):
        self.sessions=0

    def nvmlInit(self):
        self.sessions+=1

    def nvmlShutdown(self):
        self.sessions-=1

    def nvmlDeviceGetHandleByIndex(self, index):
        if index < 0:
            raise ValueError('invalid GPU')
        return index

    def nvmlDeviceGetMemoryInfo(self, device):
        return SimpleNamespace(total=80*2**30)


class LifecycleTests(unittest.TestCase):
    def test_invalid_gpu_does_not_leave_nvml_session_open(self):
        nvml=NVML()
        with tempfile.TemporaryDirectory() as folder, patch.dict('sys.modules',pynvml=nvml):
            with self.assertRaises(ValueError):GPUResource(folder,gpu=-1)
        self.assertEqual(nvml.sessions,0)

    def test_existing_run_rejection_does_not_leave_nvml_session_open(self):
        nvml=NVML()
        with tempfile.TemporaryDirectory() as folder, patch.dict('sys.modules',pynvml=nvml):
            (Path(folder)/'control.bin').touch()
            with self.assertRaises(FileExistsError):GPUResource(folder)
        self.assertEqual(nvml.sessions,0)
