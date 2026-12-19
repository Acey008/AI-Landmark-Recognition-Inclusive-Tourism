from pathlib import Path
import app_core

ROOT = Path(__file__).resolve().parent

app_core.PROJECT = ROOT
app_core.PROCESSED = ROOT
app_core.TRAINING = ROOT
app_core.EVALUATION = ROOT
app_core.XAI = ROOT
app_core.HYPOTHESES = ROOT
app_core.SAMPLES = ROOT / "samples"
 
app_core.app()
