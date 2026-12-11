import subprocess
import sys
import unittest


class PackageTests(unittest.TestCase):
    def test_public_accounting_api(self):
        import relaxos

        self.assertEqual(relaxos.__version__, "0.1.0")
        budget = relaxos.LeaseBudget(limit=10, guard=1, external=2)
        budget.report(1, reserved=1, allocated=0.1)
        self.assertTrue(budget.try_lease(1, 3, 1, 0.1))

    def test_import_does_not_require_gpu_dependencies(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; sys.modules['torch']=None; sys.modules['pynvml']=None; "
                "import relaxos; print(relaxos.__version__)",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "0.1.0")


if __name__ == "__main__":
    unittest.main()
