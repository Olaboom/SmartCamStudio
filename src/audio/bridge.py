"""Route one user-selected microphone through RNNoise to VB-CABLE on Windows."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from src.audio.denoise import FRAME_SIZE, SAMPLE_RATE, NoiseSuppressor
from src.audio.effects import MicOverdrive

CABLE_URL = "https://vb-audio.com/Cable/"
MISSING_CABLE = "未检测到 VB-CABLE"
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AudioDevice:
    index: int
    name: str
    channels: int


@dataclass(frozen=True)
class AudioDevices:
    inputs: tuple[AudioDevice, ...]
    default_input: int
    sink: AudioDevice | None
    receiver: str = ""

    def select_input(self, name: str) -> AudioDevice | None:
        if name:
            return next((d for d in self.inputs if d.name == name), None)
        return next((d for d in self.inputs if d.index == self.default_input), None)


class AudioSetupError(RuntimeError):
    pass


def _audio_backend():
    import sounddevice

    return sounddevice


def _is_cable(name: str, prefix: str) -> bool:
    name = name.casefold()
    return name.startswith(prefix) and "vb-audio" in name


def list_audio_devices(backend=None) -> AudioDevices:
    sd = backend if backend is not None else _audio_backend()
    wasapi = next((api for api in sd.query_hostapis() if api["name"] == "Windows WASAPI"), None)
    if wasapi is None:
        raise AudioSetupError("Windows 音频服务不可用")
    all_devices = sd.query_devices()
    inputs = []
    sink = None
    receiver = ""
    for i in wasapi["devices"]:
        dev = all_devices[i]
        name = dev["name"]
        if _is_cable(name, "cable output"):
            if dev["max_input_channels"] and not receiver:
                receiver = name
        elif dev["max_input_channels"]:
            inputs.append(AudioDevice(i, name, dev["max_input_channels"]))
        if dev["max_output_channels"] and _is_cable(name, "cable input (") and sink is None:
            sink = AudioDevice(i, name, dev["max_output_channels"])
    # Both visible endpoints are needed for the call. Never route to speakers.
    return AudioDevices(tuple(inputs), wasapi["default_input_device"], sink if receiver else None, receiver)


class MicrophoneBridge:
    def __init__(self) -> None:
        self._stream = None
        self._denoiser = None
        self._overdrive = MicOverdrive()
        self.muted = False
        self.denoise_enabled = True
        self.overdrive_enabled = False
        self.level = 0.0
        self.last_frame = 0.0
        self.error = ""
        self.receiver = ""

    @property
    def active(self) -> bool:
        if self._stream is None:
            return False
        try:
            return self._stream.active
        except Exception:
            self.error = "麦克风已断开，请检查设备后重新开启"
            return False

    def start(self, input_name: str = "") -> None:
        self.stop()
        self.error = ""
        try:
            sd = _audio_backend()
            devices = list_audio_devices(sd)
            if devices.sink is None:
                raise AudioSetupError(MISSING_CABLE)
            source = devices.select_input(input_name)
            if source is None:
                raise AudioSetupError("找不到所选麦克风，请在设置里重新选择")
            try:
                self._denoiser = NoiseSuppressor()
            except Exception as exc:
                raise AudioSetupError("降噪组件无法加载，请修复安装") from exc
            settings = sd.WasapiSettings(auto_convert=True)
            self._stream = sd.Stream(
                device=(source.index, devices.sink.index),
                samplerate=SAMPLE_RATE,
                blocksize=FRAME_SIZE,
                channels=(min(source.channels, 2), min(devices.sink.channels, 2)),
                dtype="float32",
                latency="low",
                extra_settings=(settings, settings),
                callback=self._callback,
            )
            self.receiver = devices.receiver
            self.last_frame = time.monotonic()
            self._stream.start()
        except Exception:
            self.stop()
            raise

    def _callback(self, indata, outdata, frames, _timing, status) -> None:
        outdata.fill(0)
        if frames != FRAME_SIZE or status.priming_output:
            return
        try:
            self.last_frame = time.monotonic()
            if indata.shape[1] == 1:
                samples = indata[:, 0]
            else:
                # Some USB mono microphones expose a stereo endpoint with one silent channel.
                samples = np.mean(indata, axis=1, dtype=np.float32)
            if self.denoise_enabled:
                samples = self._denoiser.process(samples)
            if not self.muted:
                samples = self._overdrive.process(samples, self.overdrive_enabled)
                outdata[:] = samples[:, None]
                self.level = max(float(np.max(np.abs(samples))), self.level * 0.95)
            else:
                self.level = 0.0
        except Exception:
            outdata.fill(0)
            self.level = 0.0
            self.error = "音频处理已中断"

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                # PortAudio close discards pending buffers and stops callbacks.
                stream.close()
            except Exception:
                logger.warning("Audio stream could not close cleanly", exc_info=True)
        denoiser, self._denoiser = self._denoiser, None
        try:
            if denoiser is not None:
                denoiser.close()
        finally:
            self.muted = False
            self.overdrive_enabled = False
            self._overdrive.reset()
            self.level = 0.0
            self.last_frame = 0.0
            self.receiver = ""
