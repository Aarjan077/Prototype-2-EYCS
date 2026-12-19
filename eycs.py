# EYCS Prototype 2: Raspberry Pi camera, five GPIO buttons and guitar playback.
from __future__ import annotations  # Keep type annotations compatible with Python 3.11.
from collections import deque  # Keep short histories of gestures and movement.
from pathlib import Path  # Find sound files relative to the program folder.
import math  # Calculate angles and movement values.
import os  # Use Raspberry Pi environment settings and camera data.
import re  # Recognise chord and rhythm names in filenames.
import shutil  # Find camera and audio conversion programs.
import subprocess  # Start the camera utility and audio converter.
import threading  # Keep sound and hand recognition running in the background.
import time  # Measure movement speed and playback timing.
import wave  # Read the recorded WAV audio correctly.
os.environ.setdefault('GPIOZERO_PIN_FACTORY', 'lgpio')  # Use the lgpio driver to read the Raspberry Pi GPIO pins.
import cv2  # Use OpenCV for the camera and application window.
import mediapipe as mp  # Use MediaPipe to locate hand and finger joints.
import numpy as np  # Use NumPy for movement calculations and audio data.
import pygame  # Use Pygame to play the recorded guitar sounds.
from gpiozero import Button  # Read the Raspberry Pi buttons using internal pull-ups.
CAMERA_WIDTH = 960  # Capture a clear camera image at this width.
CAMERA_HEIGHT = 720  # Set the height of the camera image.
CAMERA_FPS = 20  # Limit camera capture to keep the Pi responsive.
TRACKING_WIDTH = 320  # Use a smaller image for faster hand tracking.
PREVIEW_WIDTH = 640  # Set the width of the live camera preview.
PREVIEW_HEIGHT = 480  # Set the height of the live camera preview.
SIDEBAR_WIDTH = 430  # Leave room for the chord controls and status.
CAMERA_INDEX = 0  # Use the first Raspberry Pi camera.
SHOW_LANDMARKS = True  # Draw the recognised hand joints on the camera image.
SOUNDS_DIR = Path(__file__).resolve().parent / 'sounds'  # Look for guitar recordings beside this program.
SAMPLE_RATE = 44100  # Match the sample rate of the guitar recordings.
AUDIO_VOLUME = 0.65  # Keep speaker playback below clipping level.
CROSSFADE_MS = 90  # Blend between chords instead of cutting the sound.
AUDIO_BUFFER = 1024  # Give the speaker enough samples to play smoothly.
MOTION_START_THRESHOLD = 0.48  # Start a phrase when hand motion exceeds this value.
MOTION_STOP_THRESHOLD = 0.26  # Stop requesting new phrases below this speed.
STOP_CONFIRM_SECONDS = 0.14  # Wait briefly before confirming the hand is still.
HAND_LOST_SECONDS = 0.25  # Reset movement after the camera loses the hand.
STATE_STALE_SECONDS = 0.55  # Ignore tracking results that are too old.
COMBO_WINDOW_SECONDS = 0.18  # Allow 180 ms for a two-button chord selection.
BUTTON_BOUNCE_SECONDS = 0.025  # Ignore tiny electrical flickers from button presses.
WINDOW_NAME = 'EYCS - LIVE CAMERA + REAL GUITAR | RASPBERRY PI'  # Name the Raspberry Pi application window.
# List every chord the player can select.
CHORD_NAMES = ('C', 'G', 'D', 'Am', 'Em', 'E', 'A', 'Bm', 'Dm', 'F')
# Match one to four fingers with guitar rhythms.
STRUM_PATTERNS = {1: 'DDUUDD', 2: 'DDUDU', 3: 'DUUDUUDDU', 4: 'DDDD'}
# Identify the rhythm stored in each sound filename.
FILENAME_PATTERNS = {'dduudd': 1, 'ddudu': 2, 'duuduuddu': 3, 'duuduudu': 3, 'dddd': 4}
GPIO_BY_BUTTON = {1: 17, 2: 27, 3: 22, 4: 23, 5: 24}  # Choose the Raspberry Pi GPIO pin for each button.
# Give each physical button its own chord.
SINGLE_CHORDS = {frozenset({1}): 'C', frozenset({2}): 'G', frozenset({3}): 'D', frozenset({4}): 'Am', frozenset({5}): 'Em'}
# Use two-button combinations for the other five chords.
COMBO_CHORDS = {frozenset({1, 2}): 'E', frozenset({2, 3}): 'A', frozenset({3, 4}): 'Bm', frozenset({4, 5}): 'Dm', frozenset({1, 3}): 'F'}
ALL_CHORD_INPUTS = {**SINGLE_CHORDS, **COMBO_CHORDS}  # Combine single-button and two-button chord choices.

class PiCameraStream:  # Read frames from the Raspberry Pi camera without building up a delay.

    def __init__(self):  # Set up PiCameraStream before it starts working.
        executable = shutil.which('rpicam-vid') or shutil.which('libcamera-vid')
        if not executable:  # Explain which camera utility the Pi needs.
            raise RuntimeError('Missing rpicam-vid. Install rpicam-apps, then test rpicam-hello.')
        if CAMERA_WIDTH % 32 or CAMERA_HEIGHT % 16:  # Use frame dimensions supported by YUV420 camera output.
            raise ValueError('CAMERA_WIDTH must be /32, CAMERA_HEIGHT must be /16')
        self.command = [executable, '--camera', str(CAMERA_INDEX), '--timeout', '0', '--nopreview', '--codec', 'yuv420', '--width', str(CAMERA_WIDTH), '--height', str(CAMERA_HEIGHT), '--framerate', str(CAMERA_FPS), '-o', '-']
        self.frame_size = CAMERA_WIDTH * CAMERA_HEIGHT * 3 // 2
        self.process = None
        self.thread = None
        self.stop_event = threading.Event()
        self.lock = threading.Lock()  # Protect values shared between background threads.
        self.frame = None  # Keep the latest image from the camera.
        self.frame_id = 0  # Keep track of the newest captured image.
        self.frame_time = 0.0

    def start(self):  # Start this background process.
        print('Starting camera:', ' '.join(self.command), flush=True)
        self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self.thread = threading.Thread(target=self._read_loop, daemon=True)
        self.thread.start()  # Start working in the background.
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            with self.lock:  # Safely read or change values shared between threads.
                if self.frame_id:  # The camera is ready once the first frame arrives.
                    print('Camera stream ready.', flush=True)
                    return  # Finish this step and go back to the caller.
            if self.process.poll() is not None:
                break
            time.sleep(0.05)
        self.close()
        raise RuntimeError("No camera frames received. Run 'rpicam-hello -t 5000' and check the camera ribbon cable.")

    def _read_loop(self):  # Read new frames and discard old ones to avoid preview lag.
        pending = bytearray()
        try:
            while not self.stop_event.is_set():  # Keep the background work going while EYCS is open.
                chunk = os.read(self.process.stdout.fileno(), 131072)
                if not chunk:
                    break
                pending.extend(chunk)
                available = len(pending) // self.frame_size
                if not available:
                    continue
                if available > 1:  # Skip old frames so the camera preview stays current.
                    del pending[:(available - 1) * self.frame_size]
                raw = bytes(pending[:self.frame_size])
                del pending[:self.frame_size]
                yuv = np.frombuffer(raw, np.uint8).reshape(CAMERA_HEIGHT * 3 // 2, CAMERA_WIDTH)
                bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
                with self.lock:  # Safely read or change values shared between threads.
                    self.frame = bgr  # Keep the latest image from the camera.
                    self.frame_id += 1
                    self.frame_time = time.monotonic()
        except (OSError, ValueError, cv2.error) as error:
            if not self.stop_event.is_set():
                print('Camera stream error:', error, flush=True)

    def latest(self):  # Return the newest available camera frame.
        with self.lock:  # Safely read or change values shared between threads.
            return (self.frame_id, self.frame, self.frame_time)  # Give back the newest camera frame.

    def close(self):  # Close this resource cleanly when EYCS exits.
        self.stop_event.set()  # Tell the background worker to stop.
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()  # Ask the camera utility to stop.
                try:
                    self.process.wait(timeout=2)  # Allow the camera process to exit cleanly.
                except subprocess.TimeoutExpired:
                    self.process.kill()  # Force the camera utility to stop if it is stuck.
                    self.process.wait(timeout=2)  # Allow the camera process to exit cleanly.
        if self.thread is not None:
            self.thread.join(timeout=1)  # Wait briefly for the camera worker to stop.
        if self.process and self.process.stdout:
            self.process.stdout.close()  # Close the camera data stream.

# Convert an MP3 recording into the WAV format used for playback.
def convert_mp3_to_wav(mp3_path: Path) -> Path:
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:  # Explain how to install the MP3 converter if it is missing.
        raise RuntimeError(f'Found {mp3_path.name}, but ffmpeg is missing. Install it with: sudo apt install -y ffmpeg')
    cache = SOUNDS_DIR / '.eycs_wav_cache'
    cache.mkdir(exist_ok=True)
    wav_path = cache / (mp3_path.stem + '.wav')
    # Reuse a WAV that was already converted from this MP3.
    if wav_path.exists() and wav_path.stat().st_mtime >= mp3_path.stat().st_mtime:  # Reuse the converted sound if it is still current.
        return wav_path
    cmd = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y', '-i', str(mp3_path), '-ar', str(SAMPLE_RATE), '-ac', '2', '-c:a', 'pcm_s16le', str(wav_path)]
    # Convert the sound file using ffmpeg.
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f'Audio conversion failed for {mp3_path.name}: {result.stderr.strip()}')
    print('Converted:', mp3_path.name, '->', wav_path.name)
    return wav_path

def load_guitar_samples():  # Find the recordings and check that they can be played.
    if not SOUNDS_DIR.is_dir():  # Check that the sounds folder exists beside eycs.py.
        raise FileNotFoundError(f"Sounds folder not found: {SOUNDS_DIR}\nCreate a 'sounds' folder next to eycs.py and put your recordings there.")
    candidates = {}
    for path in sorted(SOUNDS_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in ('.wav', '.mp3'):  # Only check WAV and MP3 sound files.
            if path.stem not in candidates or path.suffix.lower() == '.wav':
                candidates[path.stem] = path
    recordings = {}
    for path in candidates.values():
        # Read the chord and rhythm from the sound filename.
        found = re.fullmatch('([a-gA-G]m?)\\(([^()]*)\\)', path.stem)
        if found is None:  # Ignore sound files that do not match the naming scheme.
            print('Ignoring unrecognised audio name:', path.name)
            continue
        chord_raw, pattern_raw = found.groups()
        chord = chord_raw[0].upper() + chord_raw[1:].lower()
        pattern_id = FILENAME_PATTERNS.get(pattern_raw.lower())
        if chord not in CHORD_NAMES or pattern_id is None:
            print('Ignoring unmapped sample:', path.name)
            continue
        if path.suffix.lower() == '.mp3':  # Convert MP3 samples before handing them to Pygame.
            path = convert_mp3_to_wav(path)
        with wave.open(str(path), 'rb') as wav_file:  # Read the guitar file and check its audio format.
            # Reject recordings with the wrong WAV settings.
            if wav_file.getframerate() != SAMPLE_RATE or wav_file.getsampwidth() != 2 or wav_file.getnchannels() not in (1, 2) or (wav_file.getcomptype() != 'NONE'):
                raise ValueError(f'{path.name}: audio must be 44100 Hz, 16-bit PCM, mono/stereo WAV.')
            channels = wav_file.getnchannels()
            raw = wav_file.readframes(wav_file.getnframes())
        # Store the raw samples used to make the guitar sound.
        pcm = np.frombuffer(raw, dtype='<i2').reshape(-1, channels)
        if channels == 1:  # Turn mono audio into stereo for the speaker.
            pcm = np.repeat(pcm, 2, axis=1)  # Store the raw samples used to make the guitar sound.
        recordings[chord, pattern_id] = np.ascontiguousarray(pcm)
    if not recordings:  # Explain the recording filename or format problem clearly.
        raise RuntimeError('No valid guitar samples loaded. Expected names like C(dduudd).wav or Am(ddudu).mp3 in the sounds folder.')
    missing = [f'{chord}({sequence})' for chord in CHORD_NAMES for pattern, sequence in STRUM_PATTERNS.items() if (chord, pattern) not in recordings]
    print(f'Loaded {len(recordings)}/40 real guitar recordings.')
    if missing:
        print('WARNING: Missing samples:', ', '.join(missing), flush=True)
    return recordings  # Give the loaded recordings back to the player.

class GuitarAudio:  # Play complete guitar recordings independently of the camera.

    def __init__(self, recordings):  # Set up GuitarAudio before it starts working.
        pygame.mixer.pre_init(SAMPLE_RATE, -16, 2, AUDIO_BUFFER)  # Set the sample rate, stereo output and playback buffer.
        pygame.mixer.init()  # Open the audio device for the guitar recordings.
        pygame.mixer.set_num_channels(6)  # Allow overlapping recordings during chord changes.
        self.audio = {}
        for key, pcm in recordings.items():  # Prepare each recording for the right chord and rhythm.
            sound = pygame.sndarray.make_sound(pcm)  # Create the sound that will play through the speaker.
            sound.set_volume(AUDIO_VOLUME)  # Use the chosen speaker volume for this recording.
            self.audio[key] = (pcm, sound)
        self.channels = [pygame.mixer.Channel(i) for i in range(6)]
        self.sound_references = [None] * len(self.channels)  # Keep sounds in memory while they are playing.
        self.channel_cursor = 0
        self.active_channel = None
        self.active_key = None  # Remember the selected chord, rhythm and playback state.
        self.started = 0.0
        self.start_fraction = 0.0
        self.lock = threading.Lock()  # Protect values shared between background threads.
        self.request = ('C', 0, False, False)  # Remember the selected chord, rhythm and playback state.
        self.playing = False
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()  # Start working in the background.

    def update(self, chord, pattern, moving, muted):  # Store the newest input and update the current state.
        with self.lock:  # Safely read or change values shared between threads.
            # Remember the selected chord, rhythm and playback state.
            self.request = (chord, pattern, moving, muted)

    def is_playing(self):  # Report whether a guitar recording is still playing.
        with self.lock:  # Safely read or change values shared between threads.
            return self.playing

    def current_fraction(self):  # Work out the position reached in the current recording.
        if self.active_key is None:
            return 0.0
        duration = len(self.audio[self.active_key][0]) / SAMPLE_RATE
        return min(1.0, self.start_fraction + (time.monotonic() - self.started) / max(duration, 0.001))

    def play_clip(self, key, fraction=0.0):  # Play the selected chord and rhythm through the speaker.
        pcm, complete_sound = self.audio[key]
        if fraction > 0.88:  # Restart near the end of the phrase instead of playing a tiny leftover section.
            fraction = 0.0
        if fraction > 0:  # Continue from the same point when changing a chord mid-phrase.
            start = min(int(len(pcm) * fraction), len(pcm) - 1)
            # Create the sound that will play through the speaker.
            sound = pygame.sndarray.make_sound(np.ascontiguousarray(pcm[start:]))
            sound.set_volume(AUDIO_VOLUME)  # Use the chosen speaker volume for this recording.
        else:
            sound = complete_sound  # Create the sound that will play through the speaker.
        previous = self.active_channel  # Remember the sound that may need fading out.
        index = self.channel_cursor
        self.channel_cursor = (index + 1) % len(self.channels)
        channel = self.channels[index]  # Use one available audio channel for this recording.
        channel.stop()
        self.sound_references[index] = sound
        channel.play(sound, loops=0, fade_ms=25)  # Play one full recording without looping it internally.
        if previous is not None and previous != channel and previous.get_busy():
            previous.fadeout(CROSSFADE_MS)  # Fade out the previous chord for a smoother change.
        self.active_channel = channel
        self.active_key = key  # Remember the selected chord, rhythm and playback state.
        self.started = time.monotonic()
        self.start_fraction = fraction
        print('Playing:', key[0], STRUM_PATTERNS[key[1]], flush=True)

    def _loop(self):  # Keep playback independent of the camera, including full phrase endings.
        while not self.stop_event.is_set():  # Keep the background work going while EYCS is open.
            with self.lock:  # Safely read or change values shared between threads.
                chord, pattern, moving, muted = self.request
            # Remember the selected chord, rhythm and playback state.
            key = (chord, pattern) if pattern in STRUM_PATTERNS else None
            active = bool(self.active_channel and self.active_channel.get_busy())
            if muted:  # Stop playback while mute is enabled.
                if self.active_channel:
                    self.active_channel.fadeout(70)  # Fade out sound when mute is switched on.
                self.active_channel = None
                self.active_key = None  # Remember the selected chord, rhythm and playback state.
            elif active:  # Keep playing the current recording to the end, even if the hand stops.
                if moving and key in self.audio and (key != self.active_key):
                    same_rhythm = self.active_key is not None and key[1] == self.active_key[1]
                    self.play_clip(key, self.current_fraction() if same_rhythm else 0.0)
            else:
                self.active_channel = None
                self.active_key = None  # Remember the selected chord, rhythm and playback state.
                if moving and key in self.audio:  # Start the next complete phrase only while the hand is moving.
                    self.play_clip(key)
            with self.lock:  # Safely read or change values shared between threads.
                self.playing = bool(self.active_channel and self.active_channel.get_busy())
            self.stop_event.wait(0.008)

    def close(self):  # Close this resource cleanly when EYCS exits.
        self.stop_event.set()  # Tell the background worker to stop.
        self.thread.join(timeout=2)  # Give the audio thread time to finish.
        for channel in self.channels:  # Release all audio channels when the program closes.
            channel.stop()
        pygame.mixer.quit()  # Close the speaker output on exit.

def joint_angle(a, b, c):  # Measure how straight one finger joint is.
    ab = np.array([a.x - b.x, a.y - b.y, a.z - b.z])
    cb = np.array([c.x - b.x, c.y - b.y, c.z - b.z])
    divisor = np.linalg.norm(ab) * np.linalg.norm(cb)
    if divisor <= 1e-09:  # Avoid division by zero when landmarks overlap.
        return 0.0
    # Return the angle of this finger joint.
    return math.degrees(math.acos(np.clip(np.dot(ab, cb) / divisor, -1, 1)))  # Return the angle of this finger joint.

def recognise_fingers(landmarks):  # Use the four fingers (not the thumb) to choose a strumming pattern.
    # Use hand landmark positions to read the gesture.
    joints = ((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
    # Check which of the four fingers are straight.
    raised = tuple((joint_angle(landmarks[a], landmarks[b], landmarks[c]) > 152 and joint_angle(landmarks[b], landmarks[c], landmarks[d]) > 142 for a, b, c, d in joints))
    return {(True, False, False, False): 1, (True, True, False, False): 2, (True, True, True, False): 3, (True, True, True, True): 4}.get(raised, 0)

class GestureStabiliser:  # Wait for a consistent gesture before changing rhythms.

    def __init__(self):  # Set up GestureStabiliser before it starts working.
        self.history = deque(maxlen=4)
        self.selected = 0
        self.last_valid = 0.0

    def update(self, observation, visible, now):  # Store the newest input and update the current state.
        if visible:  # Use the detected hand to read fingers and movement.
            self.history.append(observation)
            if observation in STRUM_PATTERNS:
                self.last_valid = now
                if self.history.count(observation) >= 2:  # Wait for a stable gesture before selecting the rhythm.
                    self.selected = observation
            elif now - self.last_valid > 0.28:
                self.selected = 0
                self.history.clear()  # Clear old readings before the next attempt.
        elif now - self.last_valid > 0.28:
            self.selected = 0
            self.history.clear()  # Clear old readings before the next attempt.
        return self.selected  # Give back the recognised finger pattern.

class MotionTracker:  # Measure hand movement without reacting to finger twitches.

    def __init__(self):  # Set up MotionTracker before it starts working.
        self.start_threshold = MOTION_START_THRESHOLD
        self.reset()

    def reset(self):  # Clear old tracking data before measuring movement again.
        self.position = None
        self.history = deque(maxlen=6)
        self.speed_score = 0.0
        self.moving = False  # Track whether the hand is currently moving.
        self.last_seen = 0.0
        self.still_since = None

    def update(self, landmarks, now, frame_shape):  # Store the newest input and update the current state.
        height, width = frame_shape[:2]
        aspect = width / height  # Adjust the hand measurements for the camera image size.
        # Use hand landmark positions to read the gesture.
        xy = np.array([[p.x * aspect, p.y] for p in landmarks])
        # Follow the palm so finger movements do not trigger sound.
        palm = 0.55 * xy[0] + 0.45 * xy[[5, 9, 13, 17]].mean(axis=0)
        # Adjust the hand measurements for the camera image size.
        scale = max(0.055, float(np.linalg.norm(xy[5] - xy[17])))
        if self.last_seen and now - self.last_seen > 0.4:  # Restart motion measurements after a long tracking gap.
            threshold = self.start_threshold
            self.reset()
            self.start_threshold = threshold
        self.last_seen = now
        self.position = palm if self.position is None else 0.65 * palm + 0.35 * self.position
        self.history.append((now, self.position.copy()))
        while len(self.history) > 2 and now - self.history[0][0] > 0.12:
            self.history.popleft()
        t0, p0 = self.history[0]
        elapsed = now - t0  # Calculate the time between hand positions.
        # Calculate how quickly the hand moved.
        instant = float(np.linalg.norm(self.position - p0) / scale / elapsed) if elapsed >= 0.045 else 0.0
        self.speed_score = 0.66 * instant + 0.34 * self.speed_score
        if not self.moving:
            if self.speed_score >= self.start_threshold:  # Start playing when the hand moves fast enough.
                self.moving = True  # Track whether the hand is currently moving.
                self.still_since = None
        elif self.speed_score <= MOTION_STOP_THRESHOLD:  # Check whether the hand has become still.
            if self.still_since is None:  # Start measuring how long the hand stays still.
                self.still_since = now
            elif now - self.still_since >= STOP_CONFIRM_SECONDS:
                self.moving = False  # Track whether the hand is currently moving.
        else:
            self.still_since = None
        return (self.moving, self.speed_score)  # Report whether the hand is moving and how fast.

    def missing(self, now):  # Handle a hand that briefly disappears from the camera.
        if now - self.last_seen > HAND_LOST_SECONDS:  # Clear stale motion readings when the hand disappears.
            threshold = self.start_threshold
            self.reset()
            self.start_threshold = threshold
        return (self.moving, self.speed_score)  # Report whether the hand is moving and how fast.

class HandWorker:  # Track the hand in a separate thread so the preview stays responsive.

    def __init__(self, camera):  # Set up HandWorker before it starts working.
        self.camera = camera
        self.lock = threading.Lock()  # Protect values shared between background threads.
        self.stop_event = threading.Event()
        self.thread = None
        self.error = None  # Keep any tracking problem available for troubleshooting.
        self.threshold = MOTION_START_THRESHOLD
        self.state = {'visible': False, 'observed': 0, 'selected': 0, 'moving': False, 'speed': 0.0, 'fps': 0.0, 'landmarks': None, 'updated': 0.0}

    def start(self):  # Start this background process.
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()  # Start working in the background.

    def snapshot(self):  # Give the main window the latest tracking result.
        with self.lock:  # Safely read or change values shared between threads.
            return (self.state.copy(), self.error)

    def adjust(self, amount):  # Change how much motion is needed to trigger playback.
        with self.lock:  # Safely read or change values shared between threads.
            self.threshold = min(1.3, max(0.2, self.threshold + amount))
            print('Movement threshold:', round(self.threshold, 2), flush=True)

    def _run(self):  # Read and process new hand-tracking frames.
        try:
            if not hasattr(mp, 'solutions'):
                raise RuntimeError('MediaPipe legacy Hands API not found. Install mediapipe==0.10.18 in your Python 3.11 environment.')
            detector = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1, model_complexity=0, min_detection_confidence=0.55, min_tracking_confidence=0.5)
            stabiliser = GestureStabiliser()
            motion = MotionTracker()
            last_frame_id = -1  # Avoid processing the same camera frame twice.
            last_update = time.monotonic()
            tracking_fps = 0.0  # Measure how quickly the hand tracking is running.
            try:
                while not self.stop_event.is_set():  # Keep the background work going while EYCS is open.
                    frame_id, frame, _ = self.camera.latest()
                    # Wait for a fresh camera frame before tracking the hand.
                    if frame is None or frame_id == last_frame_id:
                        self.stop_event.wait(0.004)
                        continue
                    last_frame_id = frame_id  # Avoid processing the same camera frame twice.
                    # Adjust the hand measurements for the camera image size.
                    height = round(TRACKING_WIDTH * frame.shape[0] / frame.shape[1])
                    # Reduce the frame size to make hand tracking faster.
                    small = cv2.resize(frame, (TRACKING_WIDTH, height), interpolation=cv2.INTER_AREA)
                    small = cv2.flip(small, 1)  # Reduce the frame size to make hand tracking faster.
                    # Convert the camera image into the colours MediaPipe expects.
                    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
                    result = detector.process(rgb)  # Save the result returned by the hand detector.
                    now = time.monotonic()  # Use a precise clock to measure response times.
                    visible = bool(result.multi_hand_landmarks)  # Check whether the camera can see a hand.
                    observation = 0
                    landmarks = None
                    if visible:  # Use the detected hand to read fingers and movement.
                        landmarks = result.multi_hand_landmarks[0]
                        observation = recognise_fingers(landmarks.landmark)
                        moving, speed = motion.update(landmarks.landmark, now, frame.shape)
                    else:
                        moving, speed = motion.missing(now)
                    selected = stabiliser.update(observation, visible, now)
                    dt = now - last_update  # Measure the time since the previous tracking update.
                    if 0 < dt < 2:
                        new_fps = 1.0 / dt  # Measure how quickly the hand tracking is running.
                        # Measure how quickly the hand tracking is running.
                        tracking_fps = new_fps if tracking_fps == 0 else 0.85 * tracking_fps + 0.15 * new_fps
                    last_update = now
                    with self.lock:  # Safely read or change values shared between threads.
                        motion.start_threshold = self.threshold
                        self.state = {'visible': visible, 'observed': observation, 'selected': selected, 'moving': moving, 'speed': speed, 'fps': tracking_fps, 'landmarks': landmarks, 'updated': now}
            finally:
                detector.close()
        except Exception as error:
            with self.lock:
                self.error = str(error)
            print('Hand tracking stopped:', error, flush=True)

    def close(self):  # Close this resource cleanly when EYCS exits.
        self.stop_event.set()  # Tell the background worker to stop.
        if self.thread:
            self.thread.join(timeout=2)  # Give the audio thread time to finish.

class ChordButtonReader:  # Read five buttons and recognise single and paired presses.

    def __init__(self):  # Set up ChordButtonReader before it starts working.
        self.buttons = {}  # Keep the available chord controls ready to use.
        try:
            for number, bcm in GPIO_BY_BUTTON.items():
                self.buttons[number] = Button(bcm, pull_up=True, bounce_time=BUTTON_BOUNCE_SECONDS)
        except Exception:
            self.close()
            raise
        self.previous = frozenset()  # Remember the sound that may need fading out.
        self.held_during_session = set()
        self.session_started = 0.0
        self.committed = False

    def poll(self, now):  # Read each GPIO button and recognise the intended chord.
        # Collect which buttons are held down right now.
        pressed = frozenset((number for number, button in self.buttons.items() if button.is_pressed))
        chosen = None  # Start with no new chord selected.
        if pressed and (not self.previous):  # Check whether the pressed buttons make a valid chord.
            self.session_started = now
            self.held_during_session.clear()  # Clear old readings before the next attempt.
            self.committed = False
        if pressed:  # Check whether the pressed buttons make a valid chord.
            self.held_during_session.update(pressed)  # Remember all buttons pressed during this chord choice.
            combination = frozenset(self.held_during_session)
            if not self.committed:  # Avoid selecting the same chord twice from one press.
                # Check whether two buttons together select another chord.
                if len(combination) == 2 and combination in COMBO_CHORDS:  # Two buttons together select an extra chord.
                    # Recognise two buttons only within the combination window.
                    if now - self.session_started <= COMBO_WINDOW_SECONDS:
                        chosen = COMBO_CHORDS[combination]  # Start with no new chord selected.
                        self.committed = True
                # Check whether the pressed buttons make a valid chord.
                elif len(combination) == 1 and now - self.session_started >= COMBO_WINDOW_SECONDS:  # Select a single chord after waiting for a possible pair.
                    chosen = SINGLE_CHORDS.get(combination)  # Start with no new chord selected.
                    self.committed = bool(chosen)
        elif self.previous:
            combination = frozenset(self.held_during_session)
            # Select a short single-button press when it is released.
            if not self.committed and len(combination) == 1:
                chosen = SINGLE_CHORDS.get(combination)  # Start with no new chord selected.
            self.held_during_session.clear()  # Clear old readings before the next attempt.
            self.committed = False
        self.previous = pressed  # Remember the sound that may need fading out.
        return chosen

    def close(self):  # Close this resource cleanly when EYCS exits.
        for button in self.buttons.values():  # Check each of the available chord buttons.
            button.close()
        self.buttons.clear()  # Clear old readings before the next attempt.

# Draw the live camera and show the five-button chord combinations.
def draw_window(frame, chord, state, playing, muted):
    # Make a screen for the camera and controls.
    screen = np.full((PREVIEW_HEIGHT, PREVIEW_WIDTH + SIDEBAR_WIDTH, 3), (35, 27, 22), dtype=np.uint8)
    # Size the camera image to fit the preview.
    preview = cv2.resize(frame, (PREVIEW_WIDTH, PREVIEW_HEIGHT), interpolation=cv2.INTER_AREA)
    preview = cv2.flip(preview, 1)  # Size the camera image to fit the preview.
    if SHOW_LANDMARKS and state['landmarks'] is not None:
        # Draw the detected finger joints on the camera image.
        mp.solutions.drawing_utils.draw_landmarks(preview, state['landmarks'], mp.solutions.hands.HAND_CONNECTIONS)
    screen[:, :PREVIEW_WIDTH] = preview
    sx = PREVIEW_WIDTH + 16

    # Write a short piece of text on the application window.
    def label(message, x, y, scale=0.52, color=(235, 235, 235), thickness=1):
        cv2.putText(screen, str(message), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)
    cv2.rectangle(screen, (10, 10), (240, 50), (17, 45, 27), -1)
    cv2.circle(screen, (29, 30), 8, (65, 230, 65), -1)
    label('LIVE CAMERA', 48, 38, 0.73, thickness=2)
    cv2.rectangle(screen, (10, PREVIEW_HEIGHT - 72), (450, PREVIEW_HEIGHT - 40), (24, 28, 33), -1)
    label('HAND MOVING' if state['moving'] else 'HAND STILL - NO NEW TRIGGER', 20, PREVIEW_HEIGHT - 49, 0.51, (100, 240, 120) if state['moving'] else (90, 185, 255), 2)
    cv2.rectangle(screen, (10, PREVIEW_HEIGHT - 35), (450, PREVIEW_HEIGHT - 4), (24, 28, 33), -1)
    label(f"Detected: {state['observed']} fingers" if state['visible'] else 'Show your hand to camera', 20, PREVIEW_HEIGHT - 13, 0.52)
    label('EYCS | REAL GUITAR', sx, 28, 0.66, (130, 235, 255), 2)
    label(f'Chord: {chord}', sx, 65, 0.95, (70, 230, 255), 2)
    label(f"Finger gesture: {(state['observed'] if state['visible'] else '-')}", sx, 94)
    status = 'MUTED' if muted else 'PLAYING - HAND MOVING' if playing and state['moving'] else 'FINISHING RECORDING' if playing else 'READY - MOVE YOUR HAND' if state['selected'] else 'NO VALID FINGER GESTURE'
    label(status, sx, 121, 0.49, (85, 240, 125) if playing else (120, 195, 255), 2)
    label('FINGERS  ->  RECORDED PATTERN', sx, 150, 0.51, (185, 205, 220))
    for fingers, sequence in STRUM_PATTERNS.items():  # Show or check each available strumming pattern.
        label(f"{fingers} finger{('s' if fingers != 1 else ' ')}    {sequence}", sx + 4, 174 + (fingers - 1) * 24, 0.51, (100, 245, 120) if state['selected'] == fingers else (230, 230, 230), 2 if state['selected'] == fingers else 1)
    label('SELECT A CHORD - FIVE BUTTONS', sx, 281, 0.55, (145, 230, 255), 2)
    left_rows = [('B1', 'C'), ('B2', 'G'), ('B3', 'D'), ('B4', 'Am'), ('B5', 'Em')]
    right_rows = [('B1+B2', 'E'), ('B2+B3', 'A'), ('B3+B4', 'Bm'), ('B4+B5', 'Dm'), ('B1+B3', 'F')]
    hit_boxes = []  # Keep the available chord controls ready to use.
    for col, rows in enumerate((left_rows, right_rows)):
        for row, (button_label, name) in enumerate(rows):
            x1 = sx + col * 202
            y1 = 295 + row * 31
            x2 = x1 + 185
            y2 = y1 + 27
            cv2.rectangle(screen, (x1, y1), (x2, y2), (60, 135, 77) if name == chord else (69, 67, 65), -1)
            cv2.rectangle(screen, (x1, y1), (x2, y2), (103, 117, 110), 1)
            label(f'{button_label}  -  {name}', x1 + 9, y1 + 20, 0.49, (245, 245, 245), 2 if name == chord else 1)
            hit_boxes.append((x1, y1, x2, y2, name))
    label(f"Tracking {state['fps']:.1f} FPS  |  Motion {state['speed']:.2f}", sx, 463, 0.45, (145, 215, 240))
    label('Q quit  |  SPACE mute  |  [ ] motion sensitivity', sx, 481, 0.37)
    return (screen, hit_boxes)  # Show the finished screen and interactive chord buttons.

def main():  # Bring the camera, hand tracker, buttons and speaker together.
    cv2.setNumThreads(1)
    recordings = load_guitar_samples()
    camera = None
    tracker = None
    audio = None
    chord_buttons = None
    try:
        audio = GuitarAudio(recordings)
        camera = PiCameraStream()
        camera.start()
        tracker = HandWorker(camera)
        tracker.start()
        chord_buttons = ChordButtonReader()
        print('GPIO buttons ready (internal pull-ups):')
        for number, pin in GPIO_BY_BUTTON.items():
            print(f'  Button {number} -> GPIO{pin}')
        print('Single: 1=C, 2=G, 3=D, 4=Am, 5=Em')
        print('Pairs: 1+2=E, 2+3=A, 3+4=Bm, 4+5=Dm, 1+3=F')
        print('Hold up 1-4 fingers to select a rhythm; MOVE to start playing.')
        print('Q/ESC=quit, SPACE=mute, [ and ]=sensitivity')
        chord = 'C'
        muted = False  # Start with the guitar audio switched on.
        last_frame_id = -1  # Avoid processing the same camera frame twice.
        hit_boxes = []  # Keep the available chord controls ready to use.
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)  # Open a window for the EYCS interface.

        def mouse_click(event, x, y, flags, param):  # Let the player select a chord on screen when needed.
            nonlocal chord
            if event == cv2.EVENT_LBUTTONDOWN:  # Only change chords when the player clicks.
                for x1, y1, x2, y2, candidate in hit_boxes:
                    if x1 <= x <= x2 and y1 <= y <= y2:  # Select the chord whose screen button was clicked.
                        chord = candidate
                        print('Selected with mouse:', chord)
                        break
        cv2.setMouseCallback(WINDOW_NAME, mouse_click)  # Allow the player to choose chords by clicking.
        while True:  # Keep checking the camera and controls until the user quits.
            now = time.monotonic()  # Use a precise clock to measure response times.
            selected_chord = chord_buttons.poll(now)
            if selected_chord is not None:
                chord = selected_chord
                print('Selected with GPIO:', chord, flush=True)
            state, error = tracker.snapshot()
            if error:
                raise RuntimeError(error)
            if now - state['updated'] > STATE_STALE_SECONDS:
                state.update({'visible': False, 'moving': False, 'selected': 0, 'landmarks': None, 'speed': 0.0})  # Clear the tracking result if the camera stalls.
            audio.update(chord, state['selected'], state['moving'] and state['visible'], muted)
            frame_id, frame, timestamp = camera.latest()
            if frame is not None and frame_id != last_frame_id:
                last_frame_id = frame_id  # Avoid processing the same camera frame twice.
                display, hit_boxes = draw_window(frame, chord, state, audio.is_playing(), muted)
                cv2.imshow(WINDOW_NAME, display)  # Display the updated camera and chord controls.
            elif timestamp and now - timestamp > 1.2:
                raise RuntimeError('Camera stream has stopped. Check rpicam-hello and restart EYCS.')
            key = cv2.waitKey(1) & 255  # Remember the selected chord, rhythm and playback state.
            if key in (ord('q'), ord('Q'), 27):  # Handle the keyboard shortcut the player pressed.
                break
            if key == ord(' '):
                muted = not muted  # Start with the guitar audio switched on.
                print('Muted:' if muted else 'Unmuted:', muted)
            if key == ord('['):
                tracker.adjust(-0.05)
            if key == ord(']'):
                tracker.adjust(+0.05)
            digit_chords = '1234567890'
            if key in map(ord, digit_chords):  # Handle the keyboard shortcut the player pressed.
                chord = CHORD_NAMES[digit_chords.index(chr(key))]
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
            time.sleep(0.003)
    finally:
        if chord_buttons:  # Check whether the pressed buttons make a valid chord.
            chord_buttons.close()
        if tracker:
            tracker.close()
        if camera:  # Check that the camera is still returning new frames.
            camera.close()
        cv2.destroyAllWindows()
        if audio:
            audio.close()
        print('EYCS closed.')
if __name__ == '__main__':
    main()
