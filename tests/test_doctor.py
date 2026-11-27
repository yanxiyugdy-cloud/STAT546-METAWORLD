import unittest
from unittest.mock import patch

from stat546_rl.doctor import memory_bytes


class DoctorPlatformTests(unittest.TestCase):
    def test_windows_without_sysconf_does_not_block_gpu_preflight(self):
        with patch("stat546_rl.doctor.os.sysconf", create=True, side_effect=AttributeError), \
             patch("stat546_rl.doctor.platform.system", return_value="Windows"):
            self.assertIsNone(memory_bytes())


if __name__ == "__main__":
    unittest.main()
