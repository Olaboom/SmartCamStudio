"""Windows installer layout and interaction checks using real Tk widgets."""
from __future__ import annotations

from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import Mock, patch

if sys.platform == "win32":
    import tkinter as tk

    ROOT = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "packaging"))

    from installer_ui import SetupWizardApp


@unittest.skipUnless(sys.platform == "win32", "Windows installer UI")
class InstallerUITests(unittest.TestCase):
    destination = str(Path.home() / "SmartCam Setup Test")

    def make_wizard(self, scale=100, area=(0, 0, 1024, 550), install=None):
        original_tk = tk.Tk

        def scaled_root():
            root = original_tk()
            root.tk.call("tk", "scaling", scale / 75)
            return root

        with patch("installer_ui.tk.Tk", side_effect=scaled_root), patch("installer_ui._work_area", return_value=area):
            wizard = SetupWizardApp(self.destination, install)
        self.addCleanup(wizard.root.destroy)
        wizard.root.update()
        return wizard

    def assert_button_visible(self, wizard):
        button = wizard.btn_install
        root = wizard.root
        self.assertTrue(button.winfo_ismapped())
        self.assertGreaterEqual(button.winfo_height(), button.winfo_reqheight())
        self.assertGreaterEqual(button.winfo_width(), button.winfo_reqwidth())
        self.assertGreaterEqual(button.winfo_rootx(), root.winfo_rootx())
        self.assertGreaterEqual(button.winfo_rooty(), root.winfo_rooty())
        self.assertLessEqual(button.winfo_rootx() + button.winfo_width(), root.winfo_rootx() + root.winfo_width())
        self.assertLessEqual(button.winfo_rooty() + button.winfo_height(), root.winfo_rooty() + root.winfo_height())

    def wait_for(self, wizard, predicate):
        deadline = time.monotonic() + 3
        while not predicate() and time.monotonic() < deadline:
            wizard.root.update()
            time.sleep(0.01)
        self.assertTrue(predicate(), "Installer did not reach expected state")

    def test_action_stays_visible_on_compact_high_dpi_displays(self):
        for scale in (100, 125, 150, 175, 200, 250):
            with self.subTest(scale=scale):
                wizard = self.make_wizard(scale)
                self.assert_button_visible(wizard)
                self.assertLessEqual(wizard.root.winfo_height(), 550)
                wizard.root.geometry("420x300")
                wizard.root.update()
                self.assert_button_visible(wizard)
                self.assertTrue(wizard.scrollbar.winfo_ismapped())
                wizard.root.withdraw()

    def test_keyboard_focus_scrolls_to_last_option(self):
        wizard = self.make_wizard(200)
        wizard.root.focus_force()
        wizard.canvas.yview_moveto(0)
        option = wizard.form_controls[-1]
        option.focus_set()
        wizard.root.update()
        top = option.winfo_rooty() - wizard.canvas.winfo_rooty()
        self.assertGreaterEqual(top, 0)
        self.assertLessEqual(top + option.winfo_height(), wizard.canvas.winfo_height())
        self.assert_button_visible(wizard)

    def test_invalid_directory_never_starts_installation(self):
        install = Mock()
        wizard = self.make_wizard(200, install=install)
        for bad in ("", "relative/path", Path.home().anchor, str(Path.home().anchor) + "folder\\.."):
            with self.subTest(path=bad):
                wizard.var_dir.set(bad)
                wizard.btn_install.invoke()
                wizard.root.update()
                self.assertEqual(wizard.state, "ready")
                self.assertTrue(wizard.path_error.cget("text"))
                self.assert_button_visible(wizard)
        install.assert_not_called()

    def test_failure_restores_controls_and_retry_finishes(self):
        unblock = threading.Event()
        self.addCleanup(unblock.set)
        calls = []

        def install(**options):
            calls.append(options)
            options["progress_cb"](1, 2, "sample")
            if len(calls) == 1:
                unblock.wait(3)
                raise PermissionError("test directory is not writable")
            return options["install_dir"] / "SmartCamStudio.exe"

        wizard = self.make_wizard(200, install=install)
        wizard.var_desktop.set(False)
        wizard.var_startmenu.set(False)
        wizard.var_launch.set(False)
        with patch("installer_ui.messagebox.showerror") as error, patch("installer_ui.subprocess.Popen") as launch:
            wizard.btn_install.invoke()
            self.wait_for(wizard, lambda: wizard.progress["value"] == 50)
            self.assertEqual(wizard.state, "installing")
            self.assertEqual(wizard.btn_cancel.cget("state"), "disabled")
            self.assertTrue(all(widget.cget("state") == "disabled" for widget in wizard.form_controls))
            wizard._close()
            self.assertTrue(wizard.root.winfo_exists())
            self.assert_button_visible(wizard)
            unblock.set()
            self.wait_for(wizard, lambda: wizard.state == "ready")
            self.assertTrue(all(widget.cget("state") == "normal" for widget in wizard.form_controls))
            error.assert_called_once()
            wizard.btn_install.invoke()
            self.wait_for(wizard, lambda: wizard.state == "done")
            self.assertEqual(wizard.progress["value"], 100)
            self.assert_button_visible(wizard)
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[-1]["install_dir"], Path(self.destination).resolve())
            self.assertFalse(calls[-1]["make_desktop"])
            self.assertFalse(calls[-1]["make_startmenu"])
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
