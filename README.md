# CalmSense — AI Mental Health Companion

A mental health monitoring web app (Niramaya-style) built with **Python, Flask, scikit-learn (AI/ML), and GenAI (Groq/Llama 3.3)**.

## UI Theme
The app uses a dark glassmorphism theme with a fixed background image (`static/images/bg-main.jpg`).
Cards use a semi-transparent blurred background so they stay readable over the image on any screen size
(the image uses `background-size: cover` so it's cropped to fit, never stretched/distorted).
To change the background, replace `static/images/bg-main.jpg` with your own image (any resolution works).

## Pipeline Mapping (5-Stage Architecture)
This project follows the standard AI-based mental health monitoring pipeline:

| Stage | Pipeline Requirement | Implementation |
|---|---|---|
| 1. Data Collection & Monitoring | Wearables, surveys, social media | `wearable_log.html` / `/wearable-log` — self-reported stand-in for wearable API (sleep, heart rate, steps, screen time, social score). See "Using Real Datasets" below for DAIC-WOZ/CLPsych. |
| 2. Sentiment Analysis & Emotion Detection | NLP on text/speech | `models/emotion_model.py` — TF-IDF + Logistic Regression, text only (speech extension noted below) |
| 3. Predictive Modeling for Risk | ML risk classification | `models/risk_predictor.py` — Random Forest trained on wearable + mood-sentiment features → Low/Moderate/High |
| 4. Personalized Intervention Recommendations | Tailored resources/support | `utils/genai_chat.py` — GenAI (Groq/Llama 3.3) generates personalized advice + helplines page |
| 5. Telehealth Integration | Remote monitoring/support | `/telehealth` — counsellor directory + session request stub (extendable to real API) |

## Features
- 🔐 User authentication (signup/login)
- 📊 **Data Collection** — daily wearable/survey logging (sleep, heart rate, steps, screen time, social interaction)
- 🧠 **Emotion Detection** — TF-IDF + Logistic Regression ML model (with keyword-lexicon boost for Hinglish text)
- 📋 **Diagnosis Tests** — PHQ-9 (depression), GAD-7 (anxiety), PSS-10 (stress) with rule-based scoring
- ⚠️ **Predictive Risk Model** — Random Forest classifier predicts Low/Moderate/High mental health risk from behavioral + sentiment signals
- 💬 **GenAI Chat Assistant ("Dawn")** — powered by Groq API (Llama 3.3 70B), includes crisis-keyword safety layer
- 📈 **Mood Tracker** — logs entries with detected emotion, shows trend chart (Chart.js)
- 🩺 **Telehealth Stub** — counsellor directory + session booking requests
- 📄 **AI-Generated PDF Mental Health Report** — combines mood history + test scores + risk assessment + GenAI advice (ReportLab)
- ☎️ India mental health helpline directory

## Tech Stack
| Layer | Tech |
|---|---|
| Backend | Flask |
| ML | scikit-learn (TF-IDF + Logistic Regression) |
| GenAI | Groq API (Llama 3.3 70B) |
| Database | SQLite |
| PDF Report | ReportLab |
| Frontend | HTML, CSS, Chart.js |

## Setup

```bash
cd mann_mitra
pip install -r requirements.txt
```

1. Copy `.env.example` to `.env` and add your **Groq API key** (free at https://console.groq.com):
   ```
   GROQ_API_KEY=your_key_here
   FLASK_SECRET_KEY=any_random_string
   ```

2. (Optional) Retrain the emotion model — a pretrained one is already included:
   ```bash
   python models/emotion_model.py
   ```

3. Run the app:
   ```bash
   python app.py
   ```

4. Open **http://127.0.0.1:5000** in your browser.

## Project Structure
```
mann_mitra/
├── app.py                     # Main Flask app + all routes
├── database.py                 # SQLite schema + helpers
├── models/
│   └── emotion_model.py        # ML: TF-IDF + Logistic Regression emotion classifier
├── utils/
│   ├── diagnosis_tests.py      # PHQ-9, GAD-7, PSS-10 questions + scoring
│   ├── genai_chat.py           # Groq API chat + crisis detection + AI advice
│   └── report_generator.py     # PDF report generation (ReportLab)
├── data/
│   ├── emotion_dataset.csv     # Training data for emotion model
│   └── emotion_model.pkl       # Trained model (auto-generated)
├── templates/                  # All HTML pages (Jinja2)
└── static/style.css            # App styling
```

## Using Real Datasets (DAIC-WOZ / CLPsych)
The problem statement references **DAIC-WOZ** and **CLPsych** — both are real, well-known mental health research datasets, but both require a formal access request (they are not publicly downloadable):

- **DAIC-WOZ**: clinical interview transcripts + audio/video, with PHQ-8 depression scores. Access requires signing a data use agreement via USC ICT: https://dcapswoz.ict.usc.edu/
- **CLPsych**: shared-task datasets (social media posts annotated for risk), access requires agreeing to the CLPsych shared task terms: https://clpsych.org/

Since these require credentialed access, `data/wearable_behavior_dataset.csv` is a **synthetic, clearly-labeled illustrative dataset** built to mirror the *kind* of behavioral features these datasets provide (activity, sleep, and text-derived sentiment linked to a depression/risk label). To plug in the real dataset once you have access:
1. Extract features (e.g., PHQ-8 score bands, transcript sentiment) into the same column structure as `wearable_behavior_dataset.csv`.
2. Re-run `python models/risk_predictor.py` to retrain on the real data.
3. Mention in your report that the current submission uses a synthetic proxy dataset due to DAIC-WOZ/CLPsych's restricted access, with the pipeline designed to be a drop-in replacement once access is granted — this is a completely normal and expected caveat to state in an academic project.

## Notes for Project Report / Viva
- **Two separate ML models**: (1) `emotion_model.py` — TF-IDF + Logistic Regression for text emotion classification (Stage 2), and (2) `risk_predictor.py` — Random Forest for behavioral risk classification (Stage 3). Keeping them separate is intentional and worth explaining in viva: one does NLP on free text, the other does tabular classification on wearable/behavioral features.
- **GenAI component**: Uses Groq's hosted Llama 3.3 70B model via API for the conversational assistant and for generating personalized advice paragraphs in the PDF report — this is the "Gen AI" part distinct from the classical ML classifiers.
- **Safety**: The chat module includes keyword-based crisis detection that overrides the LLM and shows helpline numbers instead of a normal AI reply — important to mention in viva as a responsible-AI design choice.
- Diagnosis tests (PHQ-9/GAD-7/PSS-10) are **rule-based scoring**, not ML — these are standardized clinical screening tools, so scoring must follow fixed clinical bands rather than a trained model.
- **Telehealth integration** is a functional stub (booking requests are stored and displayed) — for a production system this would call a real telehealth API (Practo, Zoom SDK, etc.), which is out of scope for an academic demo but worth mentioning as "future work" in your report.
- You can expand `data/emotion_dataset.csv` and `data/wearable_behavior_dataset.csv` with more samples to improve both models' accuracy — both are intentionally small demo datasets, easily extendable.

## Disclaimer
This is an academic project. It is **not a substitute for professional mental health diagnosis or treatment**.
