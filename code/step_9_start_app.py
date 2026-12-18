# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 10:55:41 2026

@author: Samsung
"""

import os
import subprocess
import webbrowser
import time
from pathlib import Path

PROJECT = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

PYTHON = Path(
    r"C:\Users\Samsung\AppData\Local"
    r"\landmark_ml_env\Scripts\python.exe"
)

APP = PROJECT / "step_9_landmark_tourism_app.py"

LOG = PROJECT / "step_9_streamlit_log.txt"

env = os.environ.copy()

for key in list(env):
    if key.upper().startswith(
        ("CONDA", "PYTHON", "QT_")
    ):
        env.pop(key, None)

env.pop("VIRTUAL_ENV", None)
env.pop("MPLBACKEND", None)

env["PATH"] = os.pathsep.join([
    str(PYTHON.parent),
    r"C:\Windows\System32",
    r"C:\Windows"
])

env["LANDMARK_STREAMLIT_RUNNING"] = "1"

command = [
    str(PYTHON),
    "-m", "streamlit", "run",
    str(APP),
    "--server.headless=true",
    "--server.address=127.0.0.1",
    "--server.port=8502",
    "--browser.gatherUsageStats=false"
]

with open(LOG, "w", encoding="utf-8") as log:

    process = subprocess.Popen(
        command,
        cwd=str(PROJECT),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=subprocess.STDOUT
    )

print("Starting Landmark Tourism Application...")

time.sleep(5)

if process.poll() is None:

    url = "http://127.0.0.1:8502"

    print("Application process started.")
    print("Open:", url)

    webbrowser.open(url)

else:

    print("Application failed to start.")
    print(LOG.read_text(
        encoding="utf-8",
        errors="replace"
    ))