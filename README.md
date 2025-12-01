# 📝 Klartext – ML-basierte Analyse der Textverständlichkeit

**Klartext** ist ein kleines Machine-Learning-Projekt, das die Verständlichkeit deutscher Texte einschätzt und die Ergebnisse anhand der vier Dimensionen des Hamburger Verständlichkeitsmodells visualisiert:

1. **Einfachheit**
2. **Gliederung / Ordnung**
3. **Kürze / Prägnanz**
4. **Anregende Zusätze**

Die Vorhersage der Verständlichkeit erfolgt mit einem Regressionsmodell (Random Forest), das auf einfachen linguistischen Merkmalen wie Wortlänge, Satzlänge, Satzzeichen, Füllwörtern und weiteren Heuristiken basiert.

---

## 🔧 Technologie-Stack

- Python
- pandas
- scikit-learn
- Streamlit
- joblib

---

## 📂 Projektstruktur

```text
klartext/
├─ app/
│  └─ klartext_app.py        # Streamlit-App
├─ src/
│  ├─ __init__.py
│  ├─ features.py            # Feature-Extraktion aus Texten
│  ├─ model.py               # Laden des trainierten Modells
│  └─ utils.py               # (optional, derzeit leer)
├─ data/
│  ├─ raw/
│  │  └─ klartext_dataset.csv  # kleiner Beispiel-Datensatz
│  └─ processed/               # für aufbereitete Daten
├─ models/
│  └─ klartext_model.pkl     # gespeichertes ML-Modell
├─ notebooks/
│  └─ 01_exploration.ipynb   # Explorative Datenanalyse & Prototyping
├─ requirements.txt
└─ README.md
