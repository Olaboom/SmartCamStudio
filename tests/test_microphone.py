from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from src.audio import bridge as audio
from src.audio.denoise import FRAME_SIZE, SAMPLE_RATE, NoiseSuppressor
from src.audio.effects import OVERDRIVE_PEAK, MicOverdrive
from src.config import AppConfig
from src import startup
from src.ui.main_window import MainWindow
from src.ui.microphone import MicrophoneBar


class FakeStream:
    def __init__(self, **kwargs):
        self.settings = kwargs
        self.active = False
        self.closed = False

    def start(self):
        self.active = True

    def abort(self):
        self.active = False

    def close(self):
        self.closed = True

    def feed(self, samples, *, priming=False):
        size = len(samples)
        output = np.full((size, self.settings["channels"][1]), np.nan, dtype=np.float32)
        self.settings["callback"](samples, output, size, None, SimpleNamespace(priming_output=priming))
        return output


class FakeAudio:
    def __init__(self, cable=True, default=0):
        self.streams = []
        self.cable = cable
        self.default = default

    def query_hostapis(self):
        return [{"name": "Windows WASAPI", "default_input_device": self.default,
                 "devices": range(len(self.query_devices()))}]

    def query_devices(self):
        values = [("Headset", 1, 0), ("Built-in mic", 2, 0), ("Speakers", 0, 2)]
        if self.cable:
            values += [("CABLE Input (VB-Audio Virtual Cable)", 0, 2),
                       ("CABLE Output (VB-Audio Virtual Cable)", 2, 0)]
        return [
            {"name": name, "max_input_channels": inp, "max_output_channels": out}
            for name, inp, out in values
        ]

    def WasapiSettings(self, **kwargs):
        return kwargs

    def Stream(self, **kwargs):
        stream = FakeStream(**kwargs)
        self.streams.append(stream)
        return stream


@pytest.fixture(scope="module")
def qt_app():
    return QApplication.instance() or QApplication([])


def test_safe_route_selection(monkeypatch):
    no_cable = FakeAudio(cable=False)
    monkeypatch.setattr(audio, "_audio_backend", lambda: no_cable)
    mic = audio.MicrophoneBridge()
    with pytest.raises(audio.AudioSetupError, match="VB-CABLE"):
        mic.start()
    assert not mic.active and not no_cable.streams

    virtual_default = FakeAudio(default=4)
    monkeypatch.setattr(audio, "_audio_backend", lambda: virtual_default)
    with pytest.raises(audio.AudioSetupError, match="找不到"):
        mic.start()
    assert not virtual_default.streams


def test_real_denoiser_attenuates_synthetic_fan():
    t = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / SAMPLE_RATE
    fan = 0.025 * np.sin(2 * np.pi * 151 * t) + 0.01 * np.sin(2 * np.pi * 302 * t)
    fan += 0.006 * np.random.default_rng(25).normal(size=t.size)
    denoiser = NoiseSuppressor()
    try:
        out = np.concatenate([denoiser.process(x).copy() for x in fan.reshape(-1, FRAME_SIZE)])
    finally:
        denoiser.close()
    assert np.isfinite(out).all()
    assert np.std(out[-SAMPLE_RATE:]) < 0.32 * np.std(fan[-SAMPLE_RATE:])


def test_overdrive_changes_timbre_and_limits_peak():
    effect = MicOverdrive()
    t = np.arange(FRAME_SIZE, dtype=np.float32) / SAMPLE_RATE
    samples = 0.4 * np.sin(2 * np.pi * 1000 * t)
    original = samples.copy()
    effect.process(samples, True)
    processed = effect.process(samples, True).copy()
    assert np.isfinite(processed).all()
    assert np.max(np.abs(processed)) <= OVERDRIVE_PEAK + 1e-6
    assert np.sqrt(np.mean(processed ** 2)) <= np.sqrt(np.mean(samples ** 2))
    spectrum = np.abs(np.fft.rfft(processed))
    assert spectrum[30] > 0.08 * spectrum[10]
    np.testing.assert_array_equal(samples, original)
    assert not effect.process(np.zeros(FRAME_SIZE, np.float32), True).any()


def test_overdrive_switches_gradually_and_resets():
    effect = MicOverdrive()
    samples = np.full(FRAME_SIZE, 0.25, np.float32)
    np.testing.assert_array_equal(effect.process(samples, False), samples)
    fade_in = effect.process(samples, True).copy()
    wet = effect.process(samples, True).copy()
    assert fade_in[0] == samples[0] and fade_in[-1] == wet[-1]
    fade_out = effect.process(samples, False).copy()
    assert np.isclose(fade_out[0], wet[0]) and fade_out[-1] == samples[-1]
    np.testing.assert_array_equal(effect.process(samples, False), samples)
    effect.process(samples, True)
    effect.reset()
    np.testing.assert_array_equal(effect.process(samples, False), samples)


def test_bridge_process_mute_and_release(monkeypatch):
    backend = FakeAudio()
    monkeypatch.setattr(audio, "_audio_backend", lambda: backend)
    mic = audio.MicrophoneBridge()
    assert not backend.streams
    mic.start("Built-in mic")
    stream = backend.streams[0]
    assert mic.active and stream.settings["device"] == (1, 3)
    assert stream.settings["samplerate"] == SAMPLE_RATE
    assert stream.settings["extra_settings"][0]["auto_convert"]
    block = np.tile(np.array([0.2, 0.0], np.float32), (FRAME_SIZE, 1))
    assert np.isfinite(stream.feed(block)).all()
    mic.denoise_enabled = False
    assert np.allclose(stream.feed(block), 0.1)
    assert mic.level >= 0.1
    mic.muted = True
    assert not stream.feed(block).any() and mic.level == 0.0
    mic.muted = False
    assert not stream.feed(block, priming=True).any()
    assert not stream.feed(block[:100]).any()
    mic.stop()
    assert not mic.active and stream.closed and mic.muted is False


def test_overdrive_uses_denoised_audio_and_mute_has_priority(monkeypatch):
    backend = FakeAudio()
    monkeypatch.setattr(audio, "_audio_backend", lambda: backend)
    mic = audio.MicrophoneBridge()
    mic.start()

    class FixedDenoiser:
        def process(self, samples):
            return np.full_like(samples, 0.15)

        def close(self):
            pass

    mic._denoiser.close()
    mic._denoiser = FixedDenoiser()
    stream = backend.streams[0]
    silence = np.zeros((FRAME_SIZE, 1), np.float32)
    try:
        mic.overdrive_enabled = True
        stream.feed(silence)
        assert np.allclose(stream.feed(silence), 0.11)
        mic.muted = True
        assert not stream.feed(silence).any() and mic.level == 0.0
        mic.muted = False
        assert np.allclose(stream.feed(silence), 0.11)
    finally:
        mic.stop()
    assert not mic.overdrive_enabled
    mic.start()
    try:
        assert not mic.overdrive_enabled
        mic.denoise_enabled = False
        assert np.allclose(backend.streams[-1].feed(np.full_like(silence, 0.2)), 0.2)
    finally:
        mic.stop()


def test_overdrive_controls_reset_after_stop(qt_app, monkeypatch):
    backend = FakeAudio()
    monkeypatch.setattr(audio, "_audio_backend", lambda: backend)
    bar = MicrophoneBar(AppConfig())
    assert not bar.overdrive.isEnabled() and not bar.overdrive.isChecked()
    try:
        bar.toggle.click()
        assert bar.overdrive.isEnabled() and not bar.overdrive.isChecked()
        bar.overdrive.click()
        assert bar.bridge.overdrive_enabled and "炸麦" in bar.status.text()
        bar.mute.click()
        assert bar.status.text() == "已静音"
        bar.mute.click()
        assert "炸麦" in bar.status.text()
        bar.toggle.click()
        assert not bar.overdrive.isEnabled() and not bar.overdrive.isChecked()
        assert not bar.bridge.overdrive_enabled
        bar.toggle.click()
        assert not bar.overdrive.isChecked() and not bar.bridge.overdrive_enabled
    finally:
        bar.stop()
        bar.deleteLater()


def test_failed_stream_start_releases_resources(monkeypatch):
    backend = FakeAudio()

    def fail(_self):
        raise RuntimeError("busy")

    monkeypatch.setattr(FakeStream, "start", fail)
    monkeypatch.setattr(audio, "_audio_backend", lambda: backend)
    mic = audio.MicrophoneBridge()
    with pytest.raises(RuntimeError, match="busy"):
        mic.start()
    assert backend.streams[0].closed
    assert not mic.active and mic._denoiser is None


def test_stream_close_error_still_releases_denoiser(monkeypatch):
    backend = FakeAudio()
    monkeypatch.setattr(audio, "_audio_backend", lambda: backend)
    mic = audio.MicrophoneBridge()
    mic.start()
    denoiser = mic._denoiser

    def fail_close():
        raise RuntimeError("device disconnected")

    monkeypatch.setattr(backend.streams[0], "close", fail_close)
    mic.muted = True
    mic.level = 0.5
    mic.stop()
    assert not mic.active and mic._denoiser is None
    assert denoiser._state is None
    assert not mic.muted and mic.level == 0.0 and mic.last_frame == 0.0
    assert mic.receiver == ""
    mic.stop()


def test_disconnected_stream_resets_microphone_controls(qt_app, monkeypatch):
    class DisconnectedStream:
        closed = False

        @property
        def active(self):
            raise RuntimeError("invalid device")

        def close(self):
            self.closed = True

    backend = FakeAudio()
    monkeypatch.setattr(audio, "_audio_backend", lambda: backend)
    bar = MicrophoneBar(AppConfig())
    bar.toggle.click()
    original = bar.bridge._stream
    disconnected = DisconnectedStream()
    bar.bridge._stream = disconnected
    original.close()
    bar._update_meter()
    assert disconnected.closed and not bar.bridge.active
    assert not bar._timer.isActive() and not bar.mute.isEnabled()
    assert bar.toggle.text() == "开启麦克风"
    assert "断开" in bar.status.text()
    assert bar.bridge._denoiser is None


def test_microphone_bar_shows_missing_cable_without_capture(qt_app, monkeypatch):
    backend = FakeAudio(cable=False)
    monkeypatch.setattr(audio, "_audio_backend", lambda: backend)
    bar = MicrophoneBar(AppConfig())
    bar.toggle.click()
    assert "VB-CABLE" in bar.status.text()
    assert not backend.streams and not bar.mute.isEnabled()


def test_startup_command_does_not_include_capture_arguments(monkeypatch):
    import winreg

    values = {}

    def query(_key, name):
        if name not in values:
            raise FileNotFoundError(name)
        return values[name], winreg.REG_SZ

    monkeypatch.setattr(winreg, "OpenKey", lambda *args: nullcontext())
    monkeypatch.setattr(winreg, "CreateKey", lambda *args: nullcontext())
    monkeypatch.setattr(winreg, "QueryValueEx", query)
    monkeypatch.setattr(winreg, "SetValueEx", lambda _key, name, _zero, _ty, val: values.update({name: val}))
    monkeypatch.setattr(winreg, "DeleteValue", lambda _key, name: values.pop(name))
    assert not startup.startup_enabled()
    startup.set_startup_enabled(True)
    assert startup.startup_enabled()
    assert values[startup.RUN_NAME].endswith(" main.py --startup") or values[startup.RUN_NAME].endswith(
        r"\main.py --startup"
    )
    startup.set_startup_enabled(False)
    assert not startup.startup_enabled()


def test_microphone_works_with_camera_off_and_close_releases_both(qt_app, monkeypatch, tmp_path):
    import src.config
    from src.camera.capture import QtCameraCapture

    backend = FakeAudio()
    camera_starts = []
    monkeypatch.setattr(src.config, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(audio, "_audio_backend", lambda: backend)
    monkeypatch.setattr(QtCameraCapture, "start_device", lambda *args: camera_starts.append(args))
    win = MainWindow(AppConfig(virtual_cam_enabled=True))
    try:
        assert not backend.streams and not camera_starts
        assert not win.btn_vcam.isEnabled()
        assert win.minimumSizeHint().width() <= 1200
        win.combo_res.setCurrentIndex(1)
        win.toggle_vcam_external()
        assert not camera_starts and not win.processor.isRunning()
        win.microphone.toggle.click()
        assert win.microphone.bridge.active and not camera_starts
        win.microphone.mute.click()
        assert win.microphone.status.text() == "已静音"
        win.btn_camera.click()
        assert len(camera_starts) == 1
        assert win.microphone.bridge.active
        win.btn_camera.click()
        assert not win.processor.isRunning() and win.microphone.bridge.active
        win.close()
        assert not win.microphone.bridge.active and backend.streams[0].closed
        assert win.preview._image is None
    finally:
        win.request_quit()
