"""Camera-side emergency-beacon authentication.

ATLAS treats a real emergency beacon as a red/blue light that alternates
several times per second. Brake lamps, traffic signals, and white headlights
do not match that pattern, so the detector requires all of the following
inside a short sliding window:

- both a saturated red flash and a saturated blue flash
- the two colors out of phase (one rises while the other falls)
- a flash rate inside the beacon band (default 1.5–8 Hz)

A temporal peak (zero-crossing rate, confirmed with an FFT when there are
enough samples) is the authentication signal. Detection latches only after
the pattern holds, and it drops only after the pattern has been gone for a
short grace period, so a single bad frame does not flap the signal.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class EmergencyReport:
    detected: bool
    confidence: float
    frequency_hz: float
    alternating: bool
    red_level: float
    blue_level: float
    reason: str


def beacon_energies(frame: np.ndarray) -> tuple[float, float]:
    """Return the fraction of pixels that look like a saturated red or blue lamp."""
    if frame is None or frame.size == 0 or frame.ndim != 3:
        return 0.0, 0.0
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]
    red = ((hue <= 12) | (hue >= 168)) & (sat >= 90) & (val >= 140)
    blue = (hue >= 95) & (hue <= 135) & (sat >= 90) & (val >= 120)
    area = float(red.size)
    return float(red.sum()) / area, float(blue.sum()) / area


class EmergencyBeaconDetector:
    def __init__(
        self,
        window_seconds: float = 2.5,
        min_span_seconds: float = 2.0,
        min_hz: float = 1.5,
        max_hz: float = 8.0,
        confirm_seconds: float = 0.5,
        clear_seconds: float = 0.8,
        min_energy: float = 0.0004,
    ) -> None:
        if window_seconds < min_span_seconds:
            raise ValueError("window_seconds must be >= min_span_seconds")
        if min_hz <= 0 or max_hz <= min_hz:
            raise ValueError("beacon band must satisfy 0 < min_hz < max_hz")
        self.window_seconds = float(window_seconds)
        self.min_span_seconds = float(min_span_seconds)
        self.min_hz = float(min_hz)
        self.max_hz = float(max_hz)
        self.confirm_seconds = float(confirm_seconds)
        self.clear_seconds = float(clear_seconds)
        self.min_energy = float(min_energy)
        self._samples: list[tuple[float, float, float]] = []
        self._latched = False
        self._hit_since: float | None = None
        self._miss_since: float | None = None
        self._frequency_hz = 0.0
        self._alternating = False
        self._confidence = 0.0

    def reset(self) -> None:
        self._samples.clear()
        self._latched = False
        self._hit_since = None
        self._miss_since = None
        self._frequency_hz = 0.0
        self._alternating = False
        self._confidence = 0.0

    def update(self, frame: np.ndarray, timestamp: float) -> EmergencyReport:
        red, blue = beacon_energies(frame)
        self._samples.append((float(timestamp), red, blue))
        cutoff = float(timestamp) - self.window_seconds
        if self._samples and self._samples[0][0] < cutoff:
            self._samples = [sample for sample in self._samples if sample[0] >= cutoff]

        raw, reason = self._evaluate(float(timestamp))
        detected, reason = self._apply_hysteresis(raw, reason, float(timestamp))
        level_red = self._samples[-1][1]
        level_blue = self._samples[-1][2]
        return EmergencyReport(
            detected=detected,
            confidence=self._confidence if detected or raw else 0.0,
            frequency_hz=self._frequency_hz if detected or raw else 0.0,
            alternating=self._alternating if detected or raw else False,
            red_level=level_red,
            blue_level=level_blue,
            reason=reason,
        )

    def _apply_hysteresis(self, raw: bool, reason: str, timestamp: float) -> tuple[bool, str]:
        if raw:
            self._miss_since = None
            if self._hit_since is None:
                self._hit_since = timestamp
            held = timestamp - self._hit_since
            if self._latched or held >= self.confirm_seconds:
                self._latched = True
                return True, "confirmed"
            return False, "confirming"
        self._hit_since = None
        if not self._latched:
            return False, reason
        if self._miss_since is None:
            self._miss_since = timestamp
        if timestamp - self._miss_since >= self.clear_seconds:
            self._latched = False
            self._miss_since = None
            self._confidence = 0.0
            self._frequency_hz = 0.0
            self._alternating = False
            return False, "cleared"
        return True, "holding"

    def _evaluate(self, timestamp: float) -> tuple[bool, str]:
        if len(self._samples) < 8:
            return False, "warming_up"
        times = np.asarray([sample[0] for sample in self._samples], dtype=np.float64)
        red = np.asarray([sample[1] for sample in self._samples], dtype=np.float64)
        blue = np.asarray([sample[2] for sample in self._samples], dtype=np.float64)
        span = float(times[-1] - times[0])
        if span < self.min_span_seconds:
            return False, "warming_up"

        fps = (len(times) - 1) / span
        nyquist = 0.5 * fps
        band_max = min(self.max_hz, nyquist * 0.85)
        if band_max <= self.min_hz:
            return False, "fps_too_low"

        red_ptp = float(np.ptp(red))
        blue_ptp = float(np.ptp(blue))
        if red_ptp < self.min_energy or blue_ptp < self.min_energy:
            return False, "color_missing"

        red_on = float(np.mean(red > self.min_energy * 0.5))
        blue_on = float(np.mean(blue > self.min_energy * 0.5))
        if red_on < 0.12 or blue_on < 0.12:
            return False, "color_missing"

        rate = _crossing_hz(red, blue, times)
        fft_hz, fft_ratio = _dominant_hz(red - blue, span / (len(times) - 1))
        in_band = self.min_hz <= rate <= band_max
        corr = _correlation(red, blue)
        alternating = bool(np.isfinite(corr) and corr <= -0.25)

        fft_in_band = self.min_hz <= fft_hz <= band_max
        fft_agrees = fft_in_band and abs(fft_hz - rate) <= 1.5
        contradicts = (not fft_in_band) and fft_ratio >= 0.45 and abs(fft_hz - rate) > 1.5

        confidence = 0.0
        if in_band:
            confidence += 0.45
        if alternating:
            confidence += 0.35
        if fft_agrees:
            confidence += 0.20
        if contradicts:
            confidence -= 0.35
        confidence = float(np.clip(confidence, 0.0, 1.0))

        self._frequency_hz = float(rate)
        self._alternating = alternating
        self._confidence = confidence

        # Anti-phase red/blue inside the beacon band is the authentication test.
        # The FFT term supports that rate; a strong out-of-band FFT rejects it.
        if in_band and alternating and confidence >= 0.8 and not contradicts:
            return True, "pattern"
        return False, "no_beacon"


def _correlation(red: np.ndarray, blue: np.ndarray) -> float:
    if float(np.std(red)) < 1e-8 or float(np.std(blue)) < 1e-8:
        return 0.0
    return float(np.corrcoef(red, blue)[0, 1])


def _crossing_hz(red: np.ndarray, blue: np.ndarray, times: np.ndarray) -> float:
    """Flash rate over the active part of the window, so a quiet lead-in does not dilute it."""
    diff = red - blue
    amplitude = float(np.percentile(np.abs(diff), 90))
    if amplitude <= 0:
        return 0.0
    level = diff / amplitude
    active = np.abs(level) >= 0.4
    if int(active.sum()) < 4:
        return 0.0
    indexes = np.flatnonzero(active)
    duration = float(times[indexes[-1]] - times[indexes[0]])
    if duration <= 0:
        return 0.0
    signs = np.sign(level)
    signs[~active] = 0
    nonzero = signs[signs != 0]
    crossings = int(np.count_nonzero(nonzero[1:] * nonzero[:-1] < 0))
    return float(crossings / duration / 2.0)


def _dominant_hz(series: np.ndarray, dt: float) -> tuple[float, float]:
    if series.size < 12 or dt <= 0:
        return 0.0, 0.0
    centered = series - float(np.mean(series))
    if float(np.max(np.abs(centered))) <= 0:
        return 0.0, 0.0
    window = np.hanning(centered.size)
    spectrum = np.abs(np.fft.rfft(centered * window)) ** 2
    freqs = np.fft.rfftfreq(centered.size, d=dt)
    spectrum[0] = 0.0
    total = float(spectrum.sum()) + 1e-12
    index = int(np.argmax(spectrum))
    return float(freqs[index]), float(spectrum[index] / total)
