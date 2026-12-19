# EYCS – Prototype 2 (Raspberry Pi 4)

Copy the **EYCS_prototype1** project folder, containing `eycs.py` and `sounds`, onto your Raspberry Pi. Open a terminal on the Raspberry Pi desktop.

### Step 1 – Open the project folder

*"cd ~/Downloads/EYCS_prototype1"*

### Step 2 – Install the camera, audio and system tools

*"sudo apt update"*

*"sudo apt install -y rpicam-apps ffmpeg curl alsa-utils libgl1 libglib2.0-0 libgomp1"*

### Step 3 – Check the Camera Module 2 NoIR

*"rpicam-hello -t 5000"*

### Step 4 – Install Python 3.11 for this project (without changing system Python)

*"curl -LsSf https://astral.sh/uv/install.sh | sh"*

*"$HOME/.local/bin/uv python install 3.11"*

### Step 5 – Create the virtual environment

*"$HOME/.local/bin/uv venv --python 3.11 .venv"*

*"source .venv/bin/activate"*

### Step 6 – Install all required libraries

*"$HOME/.local/bin/uv pip install numpy==1.26.4 opencv-contrib-python==4.11.0.86 mediapipe==0.10.18 pygame==2.6.1 gpiozero==2.0.1 lgpio==0.2.2.0"*

### Step 7 – Check the libraries

*"python -c 'import cv2, mediapipe, numpy, pygame, gpiozero, lgpio; print(123)'"*

### Step 8 – Test the speaker

*"speaker-test -t wav -c 2 -l 1"*

### Step 9 – Run EYCS

*"python eycs.py"*

**For the next run:** Open a terminal inside `EYCS_prototype1`, then enter *"source .venv/bin/activate"* and *"python eycs.py"*.

**Important:** Use **Raspberry Pi OS 64-bit** and the physical **Camera Module 2 NoIR**. Keep all guitar audio recordings in the `sounds` folder. The five buttons use GPIO17, GPIO27, GPIO22, GPIO23 and GPIO24, each connected through a normally open switch to GND (internal pull-ups; no external resistors). Select the correct audio output in Raspberry Pi OS if the speaker test plays through the wrong device.
