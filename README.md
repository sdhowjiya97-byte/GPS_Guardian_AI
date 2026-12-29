# GPS Guardian AI — Intelligent GPS Spoofing Detection System

GPS Guardian AI is a Python-based research prototype designed to identify suspicious GPS trajectory patterns using rule-based detection and machine learning.

The system combines GPS kinematic analysis, simulated inertial sensor measurements, Isolation Forest anomaly detection, and an interactive monitoring dashboard.

**Project goal:** Explore intelligent detection of GPS trajectory anomalies and GPS-to-IMU inconsistencies.

## Project Dashboard

![GPS Guardian AI Dashboard](screenshots/dashboard.png)

## Key Features

- **Synthetic GPS Data Generation:** Generates simulated normal and anomalous vehicle trajectories.
- **Data Preprocessing:** Validates telemetry and extracts movement-related features.
- **Rule-Based Detection:** Identifies suspicious movement patterns using deterministic rules.
- **Machine Learning:** Uses a StandardScaler and Isolation Forest pipeline for anomaly detection.
- **Risk Assessment:** Combines rule-based and ML detection outputs into risk categories.
- **Interactive Dashboard:** Provides GPS monitoring, analytics, alerts, and history interfaces.
- **Benchmark Evaluation:** Evaluates detection performance using classification metrics.
- **Automated Testing:** Includes unit and integration tests using pytest.

## System Architecture

```text
Synthetic GPS & IMU Data
          |
          v
    Data Generation
          |
          v
   Data Preprocessing
          |
          v
   Feature Engineering
          |
          v
   +--------------------+
   |                    |
   v                    v
Rule-Based Detection  Isolation Forest
   |                    |
   v                    v
   +--------+-----------+
            |
            v
      Risk Assessment
            |
            v
    Interactive Dashboard
            |
            v
     Evaluation & Reports
```

## Technologies Used

| Category | Technology |
|---|---|
| Programming Language | Python 3.11 |
| Machine Learning | Scikit-learn |
| Algorithm | Isolation Forest |
| Data Processing | Pandas, NumPy |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Web Backend | Starlette |
| Frontend | HTML, CSS, JavaScript |
| Mapping | Leaflet |
| Testing | Pytest |
| Model Storage | Joblib |

## Project Structure

```text
GPS_Guardian_AI/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│
├── data/
│   ├── raw/
│   └── sample/
│
├── models/
│   ├── isolation_forest_bundle.joblib
│   └── isolation_forest_bundle_candidate.joblib
│
├── research_results/
│   └── phase4_benchmark/
│
├── src/
│   ├── data_generator.py
│   ├── data_splits.py
│   ├── detector.py
│   ├── evaluation.py
│   ├── preprocessing.py
│   ├── stateful_detector.py
│   ├── ui_styles.py
│   └── visualizations.py
│
├── tests/
│
├── web/
│   ├── app.js
│   ├── index.html
│   └── styles.css
│
├── app.py
├── web_server.py
├── train_model.py
├── run_benchmark.py
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sdhowjiya97-byte/GPS_Guardian_AI.git
```

### 2. Navigate to the project directory

```bash
cd GPS_Guardian_AI
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment (Windows PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## Running the Application

### Streamlit Dashboard

```bash
streamlit run app.py
```

### Web Backend

Open another terminal and activate the virtual environment.

```bash
uvicorn web_server:app --host 127.0.0.1 --port 8000
```

The backend health endpoint is:

```text
http://127.0.0.1:8000/api/health
```

## Testing

Run the automated test suite:

```bash
pytest -v
```

## Research and Evaluation

The project explores four simulated scenarios:

1. Normal GPS movement
2. GPS drift
3. Sudden location jumps (teleportation)
4. GPS and inertial sensor mismatch

The evaluation framework includes:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Scenario-level performance analysis
- Trace-level confidence intervals

## Important Research Limitations

**This project currently uses synthetic GPS and IMU datasets.**

It investigates trajectory-level and sensor-consistency anomalies that resemble selected spoofing-related patterns.

It has not been validated using real-world GNSS telemetry, RF signal recordings, or physical GPS spoofing experiments.

Therefore, its results should not be interpreted as proof of real-world RF/GNSS spoofing detection capability.

## Project Status

Academic research prototype — implemented using simulated telemetry, machine learning, rule-based detection, and interactive monitoring interfaces.

## Author

**GPS Guardian AI**

GitHub: https://github.com/sdhowjiya97-byte

---

*Smart Detection. Safer Navigation.*