"""
Tutorial Horror SSVEP Attention Level
-------------------------------------
A small Pygame level that can use the NeuroPawn Knight EEG headset as the
game mechanic:

- Flickering broken objects are the SSVEP visual stimuli.
- The player enters a focus area and stares at the flickering object.
- A stable SSVEP lock fills the progress bar.
- Progress does not decay in SSVEP mode.
- Failure to solve the focused object within 20 seconds triggers a jumpscare.

Run with a headset:
    python tutorial_attention_level.py --eeg --port /dev/cu.usbserial-A5069RR4

Run without a headset for testing:
    python tutorial_attention_level.py --mock-eeg

Run automated trials:
    python tutorial_attention_level.py --demo success
    python tutorial_attention_level.py --demo failure

Controls:
    Mouse = focus reticle
    SPACE = simulated SSVEP lock in mock mode only
    F = toggle fullscreen
    R = reset after a jumpscare or restart the level
    ESC = quit
"""

import argparse
import math
import random
import sys
import time
from dataclasses import dataclass

import numpy as np
import pygame


WIDTH, HEIGHT = 1100, 700
FPS = 60

REPAIR_SECONDS = 5.0
CHALLENGE_SECONDS = 20.0
FOCUS_DISTANCE = 95

SSVEP_WINDOW_SECONDS = 3.0
SSVEP_UPDATE_SECONDS = 0.20
SSVEP_LOCK_THRESHOLD = 2.25
SSVEP_LOCK_STABLE_SECONDS = 0.40
SSVEP_BANDWIDTH_HZ = 0.35
SSVEP_NOISE_BAND_HZ = 2.0

SOUND_SAMPLE_RATE = 44100


@dataclass
class RepairObject:
    name: str
    x: int
    y: int
    radius: int
    freq_hz: float
    base_color: tuple
    fixed_color: tuple
    progress: float = 0.0
    fixed: bool = False
    phase: float = 0.0

    def update(self, dt: float, focused: bool, attention_quality: float) -> bool:
        self.phase += dt
        if self.fixed:
            self.progress = 1.0
            return False

        was_fixed = False
        if focused and attention_quality > 0:
            self.progress += (dt / REPAIR_SECONDS) * attention_quality
            if self.progress >= 1.0:
                self.progress = 1.0
                self.fixed = True
                was_fixed = True

        return was_fixed

    def flicker_intensity(self) -> float:
        if self.fixed:
            return 1.0

        # Keep the actual stimulus deterministic. Random brightness noise looks
        # spooky, but it smears the SSVEP frequency the headset is trying to see.
        return 1.0 if math.sin(2 * math.pi * self.freq_hz * self.phase) >= 0 else 0.08

    def current_color(self) -> tuple:
        if self.fixed:
            return self.fixed_color

        intensity = self.flicker_intensity()
        return tuple(max(0, min(255, int(c * intensity))) for c in self.base_color)

    def contains(self, pos) -> bool:
        x, y = pos
        return math.hypot(x - self.x, y - self.y) <= self.radius + FOCUS_DISTANCE


class SoundManager:
    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.ambient = None
        self.focus = None
        self.fix = None
        self.jumpscare = None
        self.focus_channel = None

    def load(self) -> None:
        if not self.enabled:
            return

        try:
            pygame.mixer.init(frequency=SOUND_SAMPLE_RATE, size=-16, channels=1, buffer=512)
            self.ambient = self._make_ambient_loop()
            self.focus = self._make_focus_loop()
            self.fix = self._make_fix_sound()
            self.jumpscare = self._make_jumpscare_sound()
            self.ambient.set_volume(0.22)
            self.focus.set_volume(0.18)
            self.fix.set_volume(0.45)
            self.jumpscare.set_volume(0.95)
        except pygame.error as exc:
            self.enabled = False
            print(f"Sound disabled: {exc}")

    def start_ambient(self) -> None:
        if self.enabled and self.ambient:
            self.ambient.play(loops=-1, fade_ms=900)

    def set_focus_active(self, active: bool) -> None:
        if not self.enabled or not self.focus:
            return

        if active:
            if self.focus_channel is None or not self.focus_channel.get_busy():
                self.focus_channel = self.focus.play(loops=-1, fade_ms=160)
        elif self.focus_channel is not None:
            self.focus_channel.fadeout(250)
            self.focus_channel = None

    def play_fix(self) -> None:
        if self.enabled and self.fix:
            self.fix.play()

    def play_jumpscare(self) -> None:
        if self.enabled and self.jumpscare:
            self.jumpscare.play()

    def stop(self) -> None:
        if self.enabled:
            pygame.mixer.fadeout(300)

    def _sound_from_float(self, samples: np.ndarray) -> pygame.mixer.Sound:
        samples = np.clip(samples, -1.0, 1.0)
        samples_i16 = (samples * 32767).astype(np.int16)
        return pygame.sndarray.make_sound(samples_i16)

    def _fade(self, samples: np.ndarray, fade_seconds: float = 0.03) -> np.ndarray:
        fade_samples = max(1, int(SOUND_SAMPLE_RATE * fade_seconds))
        fade_samples = min(fade_samples, len(samples) // 2)
        ramp = np.linspace(0.0, 1.0, fade_samples)
        samples[:fade_samples] *= ramp
        samples[-fade_samples:] *= ramp[::-1]
        return samples

    def _make_ambient_loop(self) -> pygame.mixer.Sound:
        duration = 3.0
        t = np.linspace(0, duration, int(SOUND_SAMPLE_RATE * duration), endpoint=False)
        drone = (
            0.35 * np.sin(2 * np.pi * 43 * t)
            + 0.20 * np.sin(2 * np.pi * 61.5 * t)
            + 0.12 * np.sin(2 * np.pi * 87 * t)
        )
        wobble = 0.55 + 0.45 * np.sin(2 * np.pi * 0.33 * t)
        noise = 0.03 * np.random.default_rng(7).standard_normal(len(t))
        return self._sound_from_float(self._fade((drone * wobble + noise) * 0.45, 0.08))

    def _make_focus_loop(self) -> pygame.mixer.Sound:
        duration = 0.8
        t = np.linspace(0, duration, int(SOUND_SAMPLE_RATE * duration), endpoint=False)
        pulse = np.sin(2 * np.pi * 11 * t) > 0
        buzz = np.sin(2 * np.pi * 95 * t) * pulse.astype(float)
        buzz += 0.15 * np.sin(2 * np.pi * 190 * t)
        return self._sound_from_float(self._fade(buzz * 0.35, 0.02))

    def _make_fix_sound(self) -> pygame.mixer.Sound:
        duration = 0.55
        t = np.linspace(0, duration, int(SOUND_SAMPLE_RATE * duration), endpoint=False)
        envelope = np.exp(-5.0 * t)
        tone = np.sin(2 * np.pi * 330 * t) + 0.45 * np.sin(2 * np.pi * 660 * t)
        return self._sound_from_float(self._fade(tone * envelope * 0.45, 0.01))

    def _make_jumpscare_sound(self) -> pygame.mixer.Sound:
        duration = 1.2
        t = np.linspace(0, duration, int(SOUND_SAMPLE_RATE * duration), endpoint=False)
        rng = np.random.default_rng(13)
        sweep = np.sin(2 * np.pi * (920 - 620 * t) * t)
        bass = np.sin(2 * np.pi * 41 * t)
        noise = rng.standard_normal(len(t))
        envelope = np.exp(-2.2 * t)
        burst = (0.65 * noise + 0.35 * sweep + 0.45 * bass) * envelope
        burst[: int(0.08 * SOUND_SAMPLE_RATE)] *= 2.1
        return self._sound_from_float(self._fade(burst * 0.85, 0.005))


class MockSSVEPDetector:
    def __init__(self):
        self.status = "Manual signal: hold SPACE while focused"
        self.scores = {}
        self.locked_frequency = None

    def start(self, _target_freqs) -> None:
        pass

    def update(self, _target_freqs, space_pressed: bool = False) -> None:
        self.locked_frequency = None
        self.scores = {}
        if space_pressed:
            self.status = "Manual signal lock"
        else:
            self.status = "Manual signal: hold SPACE while focused"

    def attention_for(self, obj: RepairObject, focused: bool, space_pressed: bool = False):
        locked = focused and space_pressed
        score = 3.0 if locked else 0.0
        self.scores[obj.freq_hz] = score
        if locked:
            self.locked_frequency = obj.freq_hz
        return (1.0 if locked else 0.0), locked, score

    def stop(self) -> None:
        pass


class AutomatedTrialController:
    def __init__(self, outcome: str):
        self.outcome = outcome

    def input_state(self, objects, game_over: bool):
        if game_over:
            return (WIDTH // 2, HEIGHT // 2), False

        target = next((obj for obj in objects if not obj.fixed), None)
        if target is None:
            return (WIDTH // 2, HEIGHT // 2), False

        # Center the reticle on the current unresolved stimulus. The detector
        # controls whether that focus turns into enough usable signal.
        return (target.x, target.y), self.outcome == "success"


class AutomatedSSVEPDetector:
    def __init__(self, outcome: str):
        self.outcome = outcome
        self.status = "Signal ready"
        self.scores = {}
        self.locked_frequency = None
        self.started_at = None

    def start(self, _target_freqs) -> None:
        self.started_at = time.monotonic()

    def update(self, _target_freqs, space_pressed: bool = False) -> None:
        del space_pressed
        self.locked_frequency = None

    def attention_for(self, obj: RepairObject, focused: bool, space_pressed: bool = False):
        del space_pressed
        if self.outcome == "success" and focused:
            score = 3.4
            self.scores[obj.freq_hz] = score
            self.locked_frequency = obj.freq_hz
            self.status = f"Signal lock {obj.freq_hz:.2f} Hz | SNR {score:.2f}x"
            return 1.15, True, score

        if self.outcome == "failure" and focused:
            elapsed = 0.0 if self.started_at is None else time.monotonic() - self.started_at
            weak_lock_windows = (
                (2.0, 6.5),
                (9.5, 12.5),
                (15.0, 17.0),
            )
            has_partial_lock = any(start <= elapsed <= end for start, end in weak_lock_windows)
            if has_partial_lock:
                score = 2.65
                self.scores[obj.freq_hz] = score
                self.locked_frequency = obj.freq_hz
                self.status = f"Signal lock {obj.freq_hz:.2f} Hz | SNR {score:.2f}x"
                return 0.28, True, score

        score = 0.8 if focused else 0.0
        self.scores[obj.freq_hz] = score
        self.locked_frequency = None
        if focused:
            self.status = f"Signal searching | best {obj.freq_hz:.2f} Hz SNR {score:.2f}x"
        else:
            self.status = "Signal ready"
        return 0.0, False, score

    def stop(self) -> None:
        pass


class NeuroPawnSSVEPDetector:
    def __init__(self, port: str, gain: int, threshold: float):
        self.port = port
        self.gain = gain
        self.threshold = threshold
        self.board = None
        self.exg_channels = []
        self.sampling_rate = None
        self.window_samples = None
        self.last_update = 0.0
        self.scores = {}
        self.locked_frequency = None
        self.candidate_frequency = None
        self.candidate_since = None
        self.status = "EEG not started"

    def start(self, target_freqs) -> None:
        from brainflow.board_shim import BoardShim, BrainFlowInputParams
        from neuropawn import (
            BOARD_ID,
            activate_board_channels,
            get_exg_channels,
        )

        params = BrainFlowInputParams()
        params.serial_port = self.port
        params.other_info = f'{{"gain": {self.gain}}}'

        self.board = BoardShim(BOARD_ID, params)
        self.board.prepare_session()
        self.exg_channels = get_exg_channels()
        self.sampling_rate = BoardShim.get_sampling_rate(BOARD_ID)
        self.window_samples = int(self.sampling_rate * SSVEP_WINDOW_SECONDS)

        self.board.start_stream()
        activate_board_channels(self.board, len(self.exg_channels), self.gain)
        self.status = (
            f"EEG ready: {len(self.exg_channels)} channels, "
            f"{self.sampling_rate} Hz, targets {', '.join(f'{f:.2f}' for f in target_freqs)} Hz"
        )

    def update(self, target_freqs, space_pressed: bool = False) -> None:
        del space_pressed
        if self.board is None:
            return

        now = time.monotonic()
        if now - self.last_update < SSVEP_UPDATE_SECONDS:
            return
        self.last_update = now

        current_data = self.board.get_current_board_data(self.window_samples)
        if current_data.shape[1] < int(self.sampling_rate * 1.5):
            self.status = "EEG warming up: collecting SSVEP window"
            self.locked_frequency = None
            return

        exg_data = current_data[self.exg_channels, :]
        self.scores = compute_ssvep_scores(exg_data, self.sampling_rate, target_freqs)
        if not self.scores:
            self.status = "EEG waiting for usable data"
            self.locked_frequency = None
            return

        sorted_scores = sorted(self.scores.items(), key=lambda item: item[1], reverse=True)
        best_freq, best_score = sorted_scores[0]
        second_score = sorted_scores[1][1] if len(sorted_scores) > 1 else 0.0

        candidate = None
        if best_score >= self.threshold and best_score >= second_score * 1.12:
            candidate = best_freq

        if candidate != self.candidate_frequency:
            self.candidate_frequency = candidate
            self.candidate_since = now if candidate is not None else None

        if candidate is not None and self.candidate_since is not None:
            stable_seconds = now - self.candidate_since
            if stable_seconds >= SSVEP_LOCK_STABLE_SECONDS:
                self.locked_frequency = candidate
                self.status = f"EEG lock {candidate:.2f} Hz | SNR {best_score:.2f}x"
            else:
                self.locked_frequency = None
                self.status = f"EEG stabilizing {candidate:.2f} Hz | SNR {best_score:.2f}x"
        else:
            self.locked_frequency = None
            self.status = f"EEG searching | best {best_freq:.2f} Hz SNR {best_score:.2f}x"

    def attention_for(self, obj: RepairObject, focused: bool, space_pressed: bool = False):
        del space_pressed
        score = self.scores.get(obj.freq_hz, 0.0)
        locked = focused and self.locked_frequency == obj.freq_hz
        if not locked:
            return 0.0, False, score

        quality = min(1.35, max(0.75, score / self.threshold))
        return quality, True, score

    def stop(self) -> None:
        if self.board is None:
            return
        try:
            self.board.stop_stream()
        except Exception:
            pass
        try:
            self.board.release_session()
        except Exception:
            pass
        self.board = None


def compute_ssvep_scores(exg_data: np.ndarray, sampling_rate: int, target_freqs) -> dict:
    from neuropawn import apply_exg_filter

    if exg_data.shape[1] < int(sampling_rate * 1.5):
        return {}

    filtered = np.vstack([
        apply_exg_filter(channel_data, sampling_rate)
        for channel_data in exg_data
    ])
    filtered -= np.mean(filtered, axis=1, keepdims=True)

    fft_window = np.hanning(filtered.shape[1])
    fft_values = np.fft.rfft(filtered * fft_window, axis=1)
    fft_freqs = np.fft.rfftfreq(filtered.shape[1], d=1.0 / sampling_rate)
    power = np.mean(np.abs(fft_values) ** 2, axis=0)

    scores = {}
    for target_freq in target_freqs:
        signal_mask = np.abs(fft_freqs - target_freq) <= SSVEP_BANDWIDTH_HZ
        noise_mask = (
            (np.abs(fft_freqs - target_freq) <= SSVEP_NOISE_BAND_HZ)
            & (np.abs(fft_freqs - target_freq) >= SSVEP_BANDWIDTH_HZ * 1.8)
        )

        if not np.any(signal_mask) or not np.any(noise_mask):
            scores[target_freq] = 0.0
            continue

        signal_power = float(np.max(power[signal_mask]))
        noise_power = float(np.median(power[noise_mask])) + 1e-12
        scores[target_freq] = signal_power / noise_power

    return scores


def parse_args():
    parser = argparse.ArgumentParser(description="NeuroPawn SSVEP horror tutorial level.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--eeg", action="store_true", help="Use live NeuroPawn Knight EEG SSVEP input.")
    mode.add_argument("--mock-eeg", action="store_true", help="Use SPACE as a manual SSVEP lock for testing.")
    mode.add_argument(
        "--demo",
        choices=["success", "failure"],
        help="Run an automated success or failure trial using generated inputs.",
    )
    parser.add_argument("--port", help="NeuroPawn Knight serial port, for example /dev/cu.usbserial-A5069RR4.")
    parser.add_argument("--gain", type=int, default=12, choices=[1, 2, 3, 4, 6, 8, 12])
    parser.add_argument("--threshold", type=float, default=SSVEP_LOCK_THRESHOLD, help="SNR threshold for SSVEP lock.")
    parser.add_argument("--challenge-seconds", type=float, default=CHALLENGE_SECONDS)
    parser.add_argument("--fullscreen", action="store_true", help="Start fullscreen.")
    parser.add_argument("--no-sound", action="store_true", help="Disable generated horror sound effects.")
    parser.add_argument("--list-ports", action="store_true", help="List serial ports and exit.")
    return parser.parse_args()


def reset_objects():
    return [
        RepairObject(
            name="lamp",
            x=300,
            y=330,
            radius=85,
            freq_hz=8.57,
            base_color=(255, 220, 145),
            fixed_color=(255, 235, 175),
        ),
        RepairObject(
            name="TV",
            x=790,
            y=355,
            radius=100,
            freq_hz=10.0,
            base_color=(120, 180, 210),
            fixed_color=(120, 230, 210),
        ),
    ]


def create_display(fullscreen: bool):
    flags = pygame.FULLSCREEN if fullscreen else pygame.RESIZABLE
    size = (0, 0) if fullscreen else (WIDTH, HEIGHT)
    return pygame.display.set_mode(size, flags)


def get_viewport(window_size):
    window_w, window_h = window_size
    scale = min(window_w / WIDTH, window_h / HEIGHT)
    scaled_w = int(WIDTH * scale)
    scaled_h = int(HEIGHT * scale)
    offset_x = (window_w - scaled_w) // 2
    offset_y = (window_h - scaled_h) // 2
    return offset_x, offset_y, scaled_w, scaled_h, scale


def window_to_logical(pos, window_size):
    offset_x, offset_y, _scaled_w, _scaled_h, scale = get_viewport(window_size)
    x = (pos[0] - offset_x) / scale
    y = (pos[1] - offset_y) / scale
    return (
        int(max(0, min(WIDTH - 1, x))),
        int(max(0, min(HEIGHT - 1, y))),
    )


def present(logical_surface, screen):
    window_size = screen.get_size()
    offset_x, offset_y, scaled_w, scaled_h, _scale = get_viewport(window_size)
    screen.fill((0, 0, 0))
    scaled = pygame.transform.smoothscale(logical_surface, (scaled_w, scaled_h))
    screen.blit(scaled, (offset_x, offset_y))
    pygame.display.flip()


def draw_room(surface):
    surface.fill((10, 10, 14))
    pygame.draw.rect(surface, (22, 21, 25), (0, 0, WIDTH, int(HEIGHT * 0.63)))
    pygame.draw.rect(surface, (15, 13, 12), (0, int(HEIGHT * 0.63), WIDTH, int(HEIGHT * 0.37)))

    vanishing = (WIDTH // 2, int(HEIGHT * 0.52))
    for x in range(-200, WIDTH + 300, 120):
        pygame.draw.line(surface, (30, 27, 26), vanishing, (x, HEIGHT), 1)

    for y in range(int(HEIGHT * 0.66), HEIGHT, 45):
        pygame.draw.line(surface, (28, 25, 24), (0, y), (WIDTH, y), 1)

    pygame.draw.rect(surface, (32, 30, 34), (440, 180, 220, 250), 2)
    pygame.draw.rect(surface, (18, 17, 20), (470, 210, 160, 220))
    pygame.draw.circle(surface, (80, 70, 50), (610, 320), 5)

    for _ in range(45):
        x = random.randint(0, WIDTH - 1)
        y = random.randint(0, HEIGHT - 1)
        alpha = random.randint(8, 22)
        surface.set_at((x, y), (alpha, alpha, alpha))

    vignette = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    for i in range(90):
        alpha = int(i * 1.5)
        pygame.draw.rect(vignette, (0, 0, 0, alpha), (i, i, WIDTH - 2 * i, HEIGHT - 2 * i), 1)
    surface.blit(vignette, (0, 0))


def draw_lamp(surface, obj: RepairObject):
    color = obj.current_color()

    pygame.draw.line(surface, (65, 58, 45), (obj.x, obj.y + 70), (obj.x, obj.y + 180), 6)
    pygame.draw.rect(surface, (55, 45, 35), (obj.x - 45, obj.y + 180, 90, 15))

    glow_radius = 115 if obj.fixed else int(50 + 75 * obj.flicker_intensity())
    glow = pygame.Surface((glow_radius * 2, glow_radius * 2), pygame.SRCALPHA)
    pygame.draw.circle(glow, (*color, 50 if obj.fixed else 34), (glow_radius, glow_radius), glow_radius)
    surface.blit(glow, (obj.x - glow_radius, obj.y - glow_radius + 25))

    pygame.draw.polygon(
        surface,
        color,
        [
            (obj.x - 70, obj.y + 35),
            (obj.x + 70, obj.y + 35),
            (obj.x + 45, obj.y - 45),
            (obj.x - 45, obj.y - 45),
        ],
    )
    pygame.draw.polygon(
        surface,
        (35, 30, 22),
        [
            (obj.x - 70, obj.y + 35),
            (obj.x + 70, obj.y + 35),
            (obj.x + 45, obj.y - 45),
            (obj.x - 45, obj.y - 45),
        ],
        3,
    )


def draw_tv(surface, obj: RepairObject):
    color = obj.current_color()

    pygame.draw.rect(surface, (18, 18, 20), (obj.x - 140, obj.y - 80, 280, 165), border_radius=12)
    pygame.draw.rect(surface, (4, 4, 5), (obj.x - 120, obj.y - 60, 240, 120), border_radius=4)

    screen_surf = pygame.Surface((232, 112), pygame.SRCALPHA)
    if obj.fixed:
        screen_surf.fill((*obj.fixed_color, 145))
        for i in range(7):
            pygame.draw.line(screen_surf, (170, 210, 205, 50), (0, i * 18), (232, i * 18), 1)
    else:
        screen_surf.fill((*color, 90))
        for _ in range(85):
            x = random.randint(0, 231)
            y = random.randint(0, 111)
            v = random.randint(40, 180)
            pygame.draw.rect(screen_surf, (v, v, v, random.randint(30, 110)), (x, y, random.randint(1, 4), 1))

    surface.blit(screen_surf, (obj.x - 116, obj.y - 56))
    pygame.draw.line(surface, (70, 70, 75), (obj.x - 45, obj.y - 82), (obj.x - 95, obj.y - 140), 2)
    pygame.draw.line(surface, (70, 70, 75), (obj.x + 45, obj.y - 82), (obj.x + 95, obj.y - 140), 2)


def draw_progress(surface, obj: RepairObject, font, signal_score: float, locked: bool):
    if obj.fixed:
        label = font.render(f"{obj.name} stabilized", True, (160, 230, 180))
    elif locked:
        label = font.render(
            f"{obj.name} SSVEP lock {obj.freq_hz:.2f} Hz | SNR {signal_score:.2f}x",
            True,
            (190, 245, 205),
        )
    else:
        label = font.render(
            f"Stare at {obj.name} | target {obj.freq_hz:.2f} Hz | SNR {signal_score:.2f}x",
            True,
            (230, 220, 190),
        )

    bar_w, bar_h = 320, 20
    x, y = WIDTH // 2 - bar_w // 2, HEIGHT - 102

    pygame.draw.rect(surface, (25, 25, 28), (x, y, bar_w, bar_h), border_radius=8)
    pygame.draw.rect(surface, (150, 210, 165), (x, y, int(bar_w * obj.progress), bar_h), border_radius=8)
    pygame.draw.rect(surface, (100, 100, 100), (x, y, bar_w, bar_h), 2, border_radius=8)
    surface.blit(label, (WIDTH // 2 - label.get_width() // 2, y - 31))


def draw_focus_reticle(surface, mouse_pos, focused_obj, locked: bool):
    x, y = mouse_pos
    color = (120, 250, 160) if locked else (180, 230, 190) if focused_obj else (210, 210, 210)
    pygame.draw.circle(surface, color, (x, y), 10, 1)
    pygame.draw.line(surface, color, (x - 16, y), (x - 6, y), 1)
    pygame.draw.line(surface, color, (x + 6, y), (x + 16, y), 1)
    pygame.draw.line(surface, color, (x, y - 16), (x, y - 6), 1)
    pygame.draw.line(surface, color, (x, y + 6), (x, y + 16), 1)


def draw_text(surface, font, small_font, objects, detector, eeg_mode: bool, automated_mode: bool, challenge_obj, time_left):
    fixed_count = sum(o.fixed for o in objects)
    title = font.render("Tutorial: stabilize the haunted signals", True, (235, 230, 210))
    surface.blit(title, (30, 25))

    if eeg_mode or automated_mode:
        instructions = [
            "Enter a focus area and stare still at the flickering object",
            "Stable NeuroPawn SSVEP lock fills the bar; progress does not decay",
            "F = fullscreen    R = reset    ESC = quit",
        ]
    else:
        instructions = [
            "Manual test: mouse = focus, hold SPACE = signal lock",
            "Progress does not decay; solve within 20 seconds once a focus starts",
            "F = fullscreen    R = reset    ESC = quit",
        ]

    for i, line in enumerate(instructions):
        txt = small_font.render(line, True, (180, 178, 165))
        surface.blit(txt, (32, 65 + i * 24))

    objective = small_font.render(f"Objects stabilized: {fixed_count}/2", True, (190, 220, 190))
    surface.blit(objective, (WIDTH - objective.get_width() - 30, 28))

    status = small_font.render(detector.status, True, (160, 200, 210))
    surface.blit(status, (32, HEIGHT - 42))

    if challenge_obj and not challenge_obj.fixed:
        timer_color = (240, 95, 85) if time_left < 6 else (235, 220, 175)
        timer = font.render(f"{challenge_obj.name.upper()} WINDOW: {max(0.0, time_left):04.1f}s", True, timer_color)
        surface.blit(timer, (WIDTH // 2 - timer.get_width() // 2, 24))

    if fixed_count == len(objects):
        msg = font.render("Both signals stabilized. The room feels safer... for now.", True, (180, 240, 190))
        surface.blit(msg, (WIDTH // 2 - msg.get_width() // 2, 610))


def draw_jumpscare(surface, font, small_font, elapsed: float):
    surface.fill((4, 0, 0))
    shake_x = random.randint(-10, 10)
    shake_y = random.randint(-8, 8)
    pulse = 0.5 + 0.5 * math.sin(elapsed * 35)
    red = int(150 + 105 * pulse)

    center = (WIDTH // 2 + shake_x, HEIGHT // 2 + shake_y)
    pygame.draw.circle(surface, (red, 10, 10), center, 190)
    pygame.draw.circle(surface, (15, 0, 0), (center[0] - 70, center[1] - 35), 30)
    pygame.draw.circle(surface, (15, 0, 0), (center[0] + 70, center[1] - 35), 30)
    pygame.draw.circle(surface, (255, 255, 235), (center[0] - 70, center[1] - 35), 8)
    pygame.draw.circle(surface, (255, 255, 235), (center[0] + 70, center[1] - 35), 8)
    pygame.draw.rect(surface, (12, 0, 0), (center[0] - 70, center[1] + 65, 140, 55), border_radius=10)
    for i in range(7):
        pygame.draw.polygon(
            surface,
            (240, 235, 210),
            [
                (center[0] - 60 + i * 20, center[1] + 65),
                (center[0] - 50 + i * 20, center[1] + 102),
                (center[0] - 40 + i * 20, center[1] + 65),
            ],
        )

    msg = font.render("SIGNAL LOST", True, (255, 240, 230))
    hint = small_font.render("Press R to try again, or ESC to quit", True, (245, 220, 210))
    surface.blit(msg, (WIDTH // 2 - msg.get_width() // 2 + shake_x, 94 + shake_y))
    surface.blit(hint, (WIDTH // 2 - hint.get_width() // 2, HEIGHT - 92))


def get_focused_object(objects, mouse_pos):
    for obj in objects:
        if not obj.fixed and obj.contains(mouse_pos):
            return obj
    return None


def maybe_resolve_port(args):
    if args.list_ports:
        from neuropawn import get_serial_ports, print_serial_ports

        ports = get_serial_ports()
        if ports:
            print_serial_ports(ports)
        else:
            print("No serial ports found.")
        sys.exit(0)

    if not args.eeg:
        return None

    if args.port:
        return args.port

    from neuropawn import resolve_serial_port

    return resolve_serial_port(None)


def main():
    args = parse_args()
    port = maybe_resolve_port(args)
    eeg_mode = args.eeg
    automated_mode = args.demo is not None

    if not eeg_mode and not args.mock_eeg and not automated_mode:
        print("No input mode selected; using --mock-eeg. Add --eeg --port <serial> for NeuroPawn.")

    objects = reset_objects()
    target_freqs = [obj.freq_hz for obj in objects]

    if automated_mode:
        detector = AutomatedSSVEPDetector(args.demo)
        trial_controller = AutomatedTrialController(args.demo)
    elif eeg_mode:
        detector = NeuroPawnSSVEPDetector(port=port, gain=args.gain, threshold=args.threshold)
        trial_controller = None
    else:
        detector = MockSSVEPDetector()
        trial_controller = None

    print("Starting input detector...")
    detector.start(target_freqs)

    pygame.mixer.pre_init(frequency=SOUND_SAMPLE_RATE, size=-16, channels=1, buffer=512)
    pygame.init()
    pygame.display.set_caption("NeuroPawn SSVEP Horror Tutorial")
    screen = create_display(args.fullscreen)
    logical_surface = pygame.Surface((WIDTH, HEIGHT))
    clock = pygame.time.Clock()

    font = pygame.font.SysFont("arial", 26)
    small_font = pygame.font.SysFont("arial", 18)
    pygame.mouse.set_visible(False)

    sounds = SoundManager(enabled=not args.no_sound)
    sounds.load()
    sounds.start_ambient()

    fullscreen = args.fullscreen
    challenge_obj = None
    challenge_start = None
    game_over = False
    jumpscare_start = None

    try:
        while True:
            dt = clock.tick(FPS) / 1000.0
            now = time.monotonic()
            mouse_pos = window_to_logical(pygame.mouse.get_pos(), screen.get_size())
            keys = pygame.key.get_pressed()
            space_pressed = keys[pygame.K_SPACE]

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        return
                    if event.key == pygame.K_f:
                        fullscreen = not fullscreen
                        screen = create_display(fullscreen)
                    if event.key == pygame.K_r:
                        objects = reset_objects()
                        target_freqs = [obj.freq_hz for obj in objects]
                        challenge_obj = None
                        challenge_start = None
                        game_over = False
                        jumpscare_start = None
                        sounds.set_focus_active(False)

            if trial_controller is not None:
                mouse_pos, space_pressed = trial_controller.input_state(objects, game_over)

            detector.update(target_freqs, space_pressed=space_pressed)

            focused_obj = None if game_over else get_focused_object(objects, mouse_pos)
            if focused_obj and challenge_obj is None:
                challenge_obj = focused_obj
                challenge_start = now

            if challenge_obj and challenge_obj.fixed:
                challenge_obj = None
                challenge_start = None

            active_obj = challenge_obj if challenge_obj and not challenge_obj.fixed else focused_obj
            attention_quality = 0.0
            locked = False
            signal_score = 0.0

            if active_obj and not game_over:
                focused_on_active = focused_obj is active_obj
                attention_quality, locked, signal_score = detector.attention_for(
                    active_obj,
                    focused=focused_on_active,
                    space_pressed=space_pressed,
                )
                fixed_now = active_obj.update(dt, focused_on_active, attention_quality)
                if fixed_now:
                    sounds.play_fix()

            for obj in objects:
                if obj is not active_obj:
                    obj.update(dt, focused=False, attention_quality=0.0)

            time_left = args.challenge_seconds
            if challenge_obj and challenge_start is not None and not challenge_obj.fixed:
                time_left = args.challenge_seconds - (now - challenge_start)
                if time_left <= 0 and not game_over:
                    game_over = True
                    jumpscare_start = now
                    sounds.set_focus_active(False)
                    sounds.play_jumpscare()

            sounds.set_focus_active(bool(active_obj and not game_over and not active_obj.fixed))

            if game_over:
                elapsed = now - jumpscare_start if jumpscare_start is not None else 0.0
                draw_jumpscare(logical_surface, font, small_font, elapsed)
                present(logical_surface, screen)
                continue

            draw_room(logical_surface)
            draw_lamp(logical_surface, objects[0])
            draw_tv(logical_surface, objects[1])

            if focused_obj:
                ring_color = (120, 250, 160) if locked and focused_obj is active_obj else (180, 230, 190)
                pygame.draw.circle(logical_surface, ring_color, (focused_obj.x, focused_obj.y), focused_obj.radius + 20, 2)

            if active_obj and not active_obj.fixed:
                draw_progress(logical_surface, active_obj, small_font, signal_score, locked)

            draw_text(
                logical_surface,
                font,
                small_font,
                objects,
                detector,
                eeg_mode=eeg_mode,
                automated_mode=automated_mode,
                challenge_obj=challenge_obj,
                time_left=time_left,
            )
            draw_focus_reticle(logical_surface, mouse_pos, focused_obj, locked and focused_obj is active_obj)
            present(logical_surface, screen)

    finally:
        sounds.stop()
        detector.stop()
        pygame.quit()


if __name__ == "__main__":
    main()
