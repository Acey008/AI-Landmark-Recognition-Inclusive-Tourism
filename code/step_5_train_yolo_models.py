# -*- coding: utf-8 -*-
"""
Created on Fri Dec 18 04:35:52 2026

@author: Samsung
"""

import os
import subprocess
from pathlib import Path

PYTHON = Path(
    r"C:\Users\Samsung\AppData\Local\landmark_ml_env\Scripts\python.exe"
)

SPYDER_PYTHON = Path(
    r"C:\Users\Samsung\AppData\Local\spyder-6\envs\spyder-runtime\python.exe"
)

PROJECT = Path(
    r"C:\Users\Samsung\OneDrive\Desktop\Landmark_Project"
)

# Remove inherited Spyder and Conda library paths

clean_env = os.environ.copy()

for key in list(clean_env):

    if key.startswith(("CONDA_", "PYTHON", "QT_")):
        clean_env.pop(key, None)

clean_env.pop("VIRTUAL_ENV", None)

windows = Path(os.environ["SystemRoot"])

clean_env["PATH"] = os.pathsep.join([
    str(PYTHON.parent),
    str(windows / "System32"),
    str(windows)
])


def test_torch():

    result = subprocess.run(
        [
            str(PYTHON),
            "-c",
            "import torch; import torchvision; "
            "import ultralytics; "
            "print('PyTorch:', torch.__version__); "
            "print('CUDA:', torch.cuda.is_available())"
        ],
        env=clean_env,
        capture_output=True,
        text=True
    )

    print(result.stdout)
    print(result.stderr)

    return result.returncode == 0


print("Testing PyTorch without Spyder's DLL paths...")

success = test_torch()

# If necessary, install compatible pinned CPU versions

if not success:

    print("Installing PyTorch 2.7.1 and Torchvision 0.22.1...")

    subprocess.run([
        str(SPYDER_PYTHON),
        "-m", "uv", "pip", "install",
        "--python", str(PYTHON),
        "--index-url",
        "https://download.pytorch.org/whl/cpu",
        "torch==2.7.1",
        "torchvision==0.22.1"
    ], check=True)

    success = test_torch()


if not success:

    raise RuntimeError(
        "PyTorch DLL compatibility issue persists."
    )


print("\n" + "=" * 60)
print("PYTORCH WORKING SUCCESSFULLY")
print("=" * 60)

print("\nStarting landmark model training...")

process = subprocess.Popen(
    [
        str(PYTHON),
        "-u",
        str(PROJECT / "step_5_train_yolo_models.py")
    ],
    cwd=str(PROJECT),
    env=clean_env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    errors="replace"
)

for line in process.stdout:
    print(line, end="", flush=True)

if process.wait() != 0:
    raise RuntimeError("Model training encountered an error.")

print("\nMODEL TRAINING COMPLETED")