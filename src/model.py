import joblib
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "klartext_model.pkl"

def load_model():
    """Lädt das gespeicherte ML-Modell."""
    model = joblib.load(MODEL_PATH)
    return model
