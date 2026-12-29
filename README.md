# GPS Guardian AI — Intelligent GPS Spoofing Detection System

A dark navy and neon blue cybersecurity dashboard built with **Python 3.11.9** and **Streamlit** to analyze GPS telemetry, run rule-based checks alongside **Isolation Forest** anomaly detection, and visualize spoofing threats on interactive maps and charts.

## Core Design Principles

1. **Isolation Forest ML Model:** Uses Scikit-learn's `IsolationForest` as the initial unsupervised machine learning model to detect unusual GPS telemetry patterns.
2. **Separated Rule-Based & ML Detection:** Deterministic physics/signal rules (e.g., sudden coordinate jumps, impossible speeds, signal anomalies) are kept cleanly separate from ML predictions so operators can inspect both independently.
3. **Anomaly Score vs. Detection Accuracy:** Anomaly scores (how unusual a point looks to the model) are kept clearly distinct from actual detection accuracy metrics (precision, recall, F1-score measured against labeled ground truth).
4. **Automated Testing:** Includes a dedicated `tests/` directory for unit and integration tests using `pytest`.
5. **Cybersecurity Visual Theme:** Styled with a dark navy (`#070B19` / `#0F172A`) and neon blue (`#00D4FF`) theme configured in `.streamlit/config.toml`.

## Project Structure

```text
GPS_Guardian_AI/
├── .streamlit/
│   └── config.toml        # Dark navy & neon blue Streamlit theme
├── assets/                # Logos, icons, and visual references
├── data/
│   ├── raw/               # Raw or uploaded GPS telemetry CSV files
│   └── sample/            # Sample telemetry datasets
├── models/                # Saved Isolation Forest models and scalers (.joblib)
├── src/
│   ├── __init__.py
│   ├── data_generator.py  # (Planned - Phase 2) Synthetic GPS & attack generator
│   ├── preprocessing.py   # (Planned - Phase 2) Cleaning & feature engineering
│   ├── rule_detector.py   # (Planned - Phase 3) Deterministic rule-based checks
│   ├── ml_detector.py     # (Planned - Phase 3) Isolation Forest ML detector
│   ├── visualizations.py  # (Planned - Phase 5) Plotly charts & Folium maps
│   └── ui_styles.py       # (Planned - Phase 4) Custom cybersecurity CSS
├── tests/
│   └── __init__.py        # Automated tests (pytest)
├── app.py                 # (Planned - Phase 4) Main Streamlit dashboard
├── requirements.txt       # Python package dependencies
└── README.md              # Project documentation
```

## Setup (Windows 11 + Python 3.11.9)

1. Activate the virtual environment in PowerShell:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. (Once the dashboard is built in later phases) Run the app:
   ```powershell
   streamlit run app.py
   ```
