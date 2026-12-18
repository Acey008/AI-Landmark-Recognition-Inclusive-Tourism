from pathlib import Path
import app_core

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'app_data'

app_core.PROJECT = ROOT
app_core.PROCESSED = DATA
app_core.TRAINING = DATA / 'training'
app_core.EVALUATION = DATA / 'evaluation'
app_core.XAI = DATA / 'xai'
app_core.HYPOTHESES = DATA / 'hypotheses'
app_core.SAMPLES = DATA / 'samples'

app_core.app()