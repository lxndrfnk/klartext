from pathlib import Path
import os

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

from .features import extract_features

# Basis-Pfade
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "raw" / "klartext_dataset.csv"
MODELS_DIR = BASE_DIR / "models"
MODEL_FILE = MODELS_DIR / "klartext_model.pkl"


def load_data():
    """Lädt den Rohdatensatz."""
    df = pd.read_csv(DATA_PATH)
    return df


def build_feature_matrix(df: pd.DataFrame):
    """Wandelt den Text-Datensatz in eine Feature-Matrix X und Zielvariable y um."""
    # Features für jeden Text berechnen
    feature_rows = df["text"].apply(extract_features)
    X = pd.DataFrame(list(feature_rows))

    y = df["readability_score"]
    return X, y


def train_model(X, y):
    """Trainiert ein RandomForest-Regressionsmodell und gibt Modell + Scores zurück."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    return model, mae, r2


def save_model(model):
    """Speichert das trainierte Modell als .pkl."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_FILE)


def main():
    print("📥 Lade Daten...")
    df = load_data()

    print("🔧 Berechne Features...")
    X, y = build_feature_matrix(df)

    print("🤖 Trainiere Modell...")
    model, mae, r2 = train_model(X, y)

    print(f"✅ Training abgeschlossen. MAE = {mae:.2f}, R² = {r2:.2f}")

    print("💾 Speichere Modell...")
    save_model(model)
    print(f"Modell gespeichert unter: {MODEL_FILE}")


if __name__ == "__main__":
    main()
