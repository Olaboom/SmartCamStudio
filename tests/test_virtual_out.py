"""Virtual camera registration and lifecycle regressions without modifying Windows registry."""
from __future__ import annotations

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.camera import virtual_out


class RegistryKey:
    def __init__(self, registry, location):
        self.registry = registry
        self.location = location

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class MemoryRegistry:
    HKEY_CLASSES_ROOT = "HKCR"
    HKEY_CURRENT_USER = "HKCU"
    KEY_READ = 1
    KEY_WRITE = 2
    KEY_WOW64_64KEY = 256
    KEY_WOW64_32KEY = 512
    REG_SZ = 1
    REG_BINARY = 3

    def __init__(self):
        self.keys = {}
        self.writes = []

    def _location(self, path, access):
        view = access & (self.KEY_WOW64_64KEY | self.KEY_WOW64_32KEY)
        return view, path.removeprefix("Software\\Classes\\")

    def OpenKey(self, root, path, reserved, access):
        location = self._location(path, access)
        if location not in self.keys:
            raise FileNotFoundError(path)
        return RegistryKey(self, location)

    def CreateKeyEx(self, root, path, reserved, access):
        location = self._location(path, access)
        self.keys.setdefault(location, {})
        self.writes.append(location)
        return RegistryKey(self, location)

    def QueryValueEx(self, key, name):
        try:
            return key.registry.keys[key.location][name]
        except KeyError:
            raise FileNotFoundError(name) from None

    def SetValueEx(self, key, name, reserved, value_type, value):
        key.registry.keys[key.location][name] = (value, value_type)


class DriverRegistrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.drivers = Path(self.temp.name)
        for bits in (32, 64):
            (self.drivers / f"obs-virtualcam-module{bits}.dll").touch()
        self.registry = MemoryRegistry()
        self.registry_patch = patch.dict(sys.modules, winreg=self.registry)
        self.registry_patch.start()
        self.addCleanup(self.registry_patch.stop)
        self.drivers_patch = patch.object(virtual_out, "DRIVERS_DIR", self.drivers)
        self.drivers_patch.start()
        self.addCleanup(self.drivers_patch.stop)
        self.platform_patch = patch.object(virtual_out.sys, "platform", "win32")
        self.platform_patch.start()
        self.addCleanup(self.platform_patch.stop)

    def test_registers_both_views_and_healthy_registration_is_unchanged(self):
        self.assertTrue(virtual_out.ensure_virtualcam_driver_registered())
        views = {view for view, _ in self.registry.writes}
        self.assertEqual(views, {256, 512})
        self.registry.writes.clear()
        self.assertTrue(virtual_out.ensure_virtualcam_driver_registered())
        self.assertEqual(self.registry.writes, [])

    def test_existing_dll_with_missing_camera_enumeration_is_repaired(self):
        self.assertTrue(virtual_out.ensure_virtualcam_driver_registered())
        instance = f"CLSID\\{virtual_out.DSHOW_VIDCAP_CAT}\\Instance\\{virtual_out.OBS_VCAM_CLSID}"
        del self.registry.keys[(256, instance)]
        self.registry.writes.clear()
        self.assertTrue(virtual_out.ensure_virtualcam_driver_registered())
        self.assertIn((256, instance), self.registry.keys)
        self.assertTrue(self.registry.writes)

    def test_broken_32bit_driver_is_repaired(self):
        self.assertTrue(virtual_out.ensure_virtualcam_driver_registered())
        key = f"CLSID\\{virtual_out.OBS_VCAM_CLSID}\\InprocServer32"
        self.registry.keys[(512, key)][""] = ("Z:\\removed\\obs.dll", self.registry.REG_SZ)
        self.assertTrue(virtual_out.ensure_virtualcam_driver_registered())
        self.assertEqual(self.registry.keys[(512, key)][""][0], str(self.drivers / "obs-virtualcam-module32.dll"))

    def test_permission_error_is_reported_as_failure(self):
        with patch.object(self.registry, "CreateKeyEx", side_effect=PermissionError("denied")):
            self.assertFalse(virtual_out.ensure_virtualcam_driver_registered())

    def test_missing_32bit_driver_is_not_reported_as_fully_registered(self):
        (self.drivers / "obs-virtualcam-module32.dll").unlink()
        self.assertFalse(virtual_out.ensure_virtualcam_driver_registered())

    def test_frozen_app_retries_missing_32bit_registration_on_next_start(self):
        (self.drivers / "obs-virtualcam-module32.dll").unlink()
        with patch.object(virtual_out.sys, "frozen", True, create=True):
            self.assertFalse(virtual_out.ensure_virtualcam_driver_registered())
            self.assertFalse(virtual_out.ensure_virtualcam_driver_registered())


class VirtualOutputTests(unittest.TestCase):
    def setUp(self):
        self.backend = SimpleNamespace(Camera=Mock(), PixelFormat=SimpleNamespace(BGR="BGR"))
        self.backend.Camera.return_value.device = "OBS Virtual Camera"
        self.backend_patch = patch.object(virtual_out, "pyvirtualcam", self.backend)
        self.backend_patch.start()
        self.addCleanup(self.backend_patch.stop)
        self.registration_patch = patch.object(virtual_out, "ensure_virtualcam_driver_registered", return_value=True)
        self.registration = self.registration_patch.start()
        self.addCleanup(self.registration_patch.stop)
        self.output = virtual_out.VirtualCamOutput()
        self.addCleanup(self.output.close)

    def test_registration_failure_does_not_report_streaming(self):
        self.registration.return_value = False
        self.assertFalse(self.output.ensure_open(1280, 720))
        self.assertFalse(self.output.active)
        self.backend.Camera.assert_not_called()
        self.assertIn("驱动注册失败", self.output.status_text)

    def test_fps_change_reopens_camera(self):
        self.assertTrue(self.output.ensure_open(1280, 720, 30))
        self.assertTrue(self.output.ensure_open(1280, 720, 30))
        self.assertEqual(self.backend.Camera.call_count, 1)
        self.assertTrue(self.output.ensure_open(1280, 720, 60))
        self.assertEqual(self.backend.Camera.call_count, 2)
        self.assertEqual(self.backend.Camera.call_args.kwargs["fps"], 60)

    def test_send_failure_preserves_error_and_can_recover(self):
        camera = self.backend.Camera.return_value
        camera.send.side_effect = RuntimeError("lost output")
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        self.output.send(frame)
        self.assertFalse(self.output.active)
        self.assertIsNone(self.output._cam)
        self.assertIn("lost output", self.output.status_text)
        camera.close.assert_called_once()
        camera.send.side_effect = None
        self.output.send(frame)
        self.assertTrue(self.output.active)

    def test_noncontiguous_frame_is_copied_before_sending(self):
        frame = np.zeros((8, 16, 3), dtype=np.uint8)[:, ::2]
        self.output.send(frame)
        sent = self.backend.Camera.return_value.send.call_args.args[0]
        self.assertTrue(sent.flags["C_CONTIGUOUS"])
        np.testing.assert_array_equal(sent, frame)


if __name__ == "__main__":
    unittest.main()
