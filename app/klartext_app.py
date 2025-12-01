import streamlit as st
import pandas as pd
import os
import sys

# ← Dieser Block ist NEU:
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.model import load_model
from src.features import extract_features


# -------------------------------------------------------
# Basis-Setup der App
# -------------------------------------------------------

st.set_page_config(page_title="Klartext – Verständlichkeit", page_icon="📝")

st.title("📝 Klartext – Textverständlichkeit analysieren")
st.write("Gib einen deutschen Text ein und erhalte eine Verständlichkeitseinschätzung sowie eine Analyse nach dem Hamburger Verständlichkeitsmodell.")

# -------------------------------------------------------
# Modell laden
# -------------------------------------------------------

@st.cache_resource
def get_model():
    return load_model()

model = get_model()

# -------------------------------------------------------
# Texteingabe
# -------------------------------------------------------

text_input = st.text_area("👉 Deinen Text hier eingeben:", height=200)

if st.button("Verständlichkeit analysieren") and text_input.strip() != "":
    
    # Features berechnen
    features = extract_features(text_input)
    X = pd.DataFrame([features])  # in DataFrame umwandeln

    # Vorhersage
    prediction = model.predict(X)[0]

    st.subheader("🔍 Verständlichkeit – Modellvorhersage")
    st.write(f"**Score: {prediction:.2f}** (0 = schwer verständlich, 100 = sehr verständlich)")

    st.markdown("---")

    # -------------------------------------------------------
    # Hamburger-Modelldimensionen (vereinfacht)
    # -------------------------------------------------------

    st.subheader("📚 Analyse nach dem Hamburger Verständlichkeitsmodell")

    # EINFACHHEIT
    simplicity = 100 - (
        features["avg_word_length"] * 10 +
        features["hard_word_ratio"] * 40 -
        features["short_word_ratio"] * 20
    )
    simplicity = max(min(simplicity, 100), 0)

    # GLIEDERUNG / ORDNUNG
    structure = 50 + (
        features["paragraph_count"] * 2 +
        features["connective_count"] * 5 -
        features["comma_count"] * 1.5
    )
    structure = max(min(structure, 100), 0)

    # KÜRZE / PRÄGNANZ
    conciseness = 100 - (
        features["filler_word_count"] * 10 +
        features["redundancy_ratio"] * 40 +
        features["word_count"] * 0.3
    )
    conciseness = max(min(conciseness, 100), 0)

    # ANREGUNG
    stimulation = (
        features["example_indicator"] * 20 +
        features["question_count"] * 10 +
        features["imagery_indicator"] * 20 +
        features["direct_address_count"] * 5
    )
    stimulation = max(min(stimulation, 100), 0)

    # Output der Dimensionen
    st.write("### 🟦 Einfachheit:", f"{simplicity:.1f}")
    st.progress(simplicity / 100)

    st.write("### 🟩 Gliederung & Ordnung:", f"{structure:.1f}")
    st.progress(structure / 100)

    st.write("### 🟧 Kürze & Prägnanz:", f"{conciseness:.1f}")
    st.progress(conciseness / 100)

    st.write("### 🟥 Anregende Zusätze:", f"{stimulation:.1f}")
    st.progress(stimulation / 100)
