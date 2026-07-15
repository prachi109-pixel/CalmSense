# CalmSense

CalmSense is a mental health monitoring web app I built as my project for PBEL GenAI training. The idea is simple - most mental health apps just let you log your mood, but they don't really do anything smart with that data. I wanted to build something that actually uses AI (both regular ML and GenAI) to detect emotions, predict risk, and give people some kind of support instead of just storing numbers in a database.

It's built with Python and Flask, uses scikit-learn for the ML parts, and Groq's API (Llama 3.3) for the GenAI chatbot part.

## Why I built it this way

I followed the standard AI-based mental health monitoring pipeline (data collection → emotion detection → risk prediction → personalized recommendations → telehealth), since that's the architecture we were asked to base this kind of project on. Each stage maps to something actually working in the app:

- **Data collection** - since I obviously don't have access to real wearable device APIs or clinical datasets like DAIC-WOZ/CLPsych (those need special access approval from the researchers, I looked into it), I built a manual daily log for sleep/heart rate/steps/screen time as a stand-in. The structure is built so it could plug into a real Fitbit/Google Fit API later.
- **Emotion detection** - this is the actual ML part. TF-IDF + Logistic Regression trained on a small labeled dataset I made, plus a keyword lexicon so it still works okay on short Hinglish text.
- **Risk prediction** - a separate Random Forest model that takes the wearable data + mood sentiment and predicts Low/Moderate/High risk. Kept this separate from emotion detection on purpose since one's NLP and the other is just tabular classification.
- **Personalized advice / chatbot** - this is the GenAI part, using Groq's Llama 3.3 model. The chatbot ("Dawn") talks to the user and also generates a short personalized advice paragraph for the PDF report.
- **Telehealth** - just a booking stub for now (fake counsellor list + request form saved to DB). Didn't have time/access to hook up a real telehealth API.

## Features

- Signup/login
- Mood tracker - type how you're feeling, ML detects the emotion
- Wearable/survey data logging (manual, see note above)
- PHQ-9, GAD-7, PSS-10 - standard clinical screening tests, scored using their actual clinical bands (not ML, these have fixed scoring rules)
- Risk assessment page - runs the Random Forest model on your recent data
- Chat with Dawn - GenAI chatbot, has a basic safety check that shows helpline numbers if it detects crisis-related keywords instead of a normal AI reply
- PDF report generator - pulls together your mood history, test scores, risk level, and AI-generated advice into one PDF
- Helplines page

## Tech stack

Flask for the backend, SQLite for the database, scikit-learn for both ML models, Groq API for the GenAI chat, ReportLab for generating the PDF reports, and Chart.js for the mood graph on the frontend.

## Running it

```
pip install -r requirements.txt
```

You'll need a free Groq API key (get one at console.groq.com). Copy `.env.example` to `.env` and put your key in:

```
GROQ_API_KEY=your_key_here
FLASK_SECRET_KEY=whatever_random_string
```

Then just run:

```
python app.py
```

and open http://127.0.0.1:5000

Note - if you get an error about `LogisticRegression` or `multi_class` attribute when running on a different machine, don't worry, the app detects that automatically now and retrains the model fresh on your own scikit-learn version. Happened to me too when I moved from one laptop to another.

## Folder structure

```
app.py                  -> all the Flask routes
database.py              -> SQLite tables
models/
  emotion_model.py       -> TF-IDF + Logistic Regression (emotion detection)
  risk_predictor.py      -> Random Forest (risk prediction)
utils/
  diagnosis_tests.py     -> PHQ-9/GAD-7/PSS-10 questions + scoring
  genai_chat.py          -> Groq API calls + crisis keyword check
  report_generator.py    -> builds the PDF report
  risk_features.py       -> turns mood logs + wearable data into model input
data/                    -> datasets + trained model files
templates/                -> HTML pages
static/                  -> CSS + background images
```

## About the datasets

The problem statement mentioned DAIC-WOZ and CLPsych, which are real datasets used in mental health research, but both need you to formally request access (DAIC-WOZ through USC ICT, CLPsych through their shared task terms) - they're not something you can just download. Since I didn't have that access in the timeframe I had, I made a synthetic dataset (`wearable_behavior_dataset.csv`) with the same kind of structure (sleep/activity/sentiment features mapped to a risk label) so the model training pipeline still works end to end. If someone gets real access later, they can swap in the real features and retrain using the same script - I built it so that would be a drop-in replacement, not a rewrite.

I'm mentioning this upfront rather than hiding it because I think it's a reasonable thing to flag in an academic project when the "ideal" dataset is access-restricted.

## A few things worth knowing for the demo/viva

- There are two separate ML models on purpose (emotion detection = NLP on free text, risk model = tabular ML on numeric features). They're not the same model doing two things.
- The GenAI part (Groq/Llama 3.3) is what makes this different from a plain ML project - it's used for the actual conversation and for writing the personalized advice text, not just for show.
- PHQ-9/GAD-7/PSS-10 scoring is rule-based, following the actual clinical scoring bands for those tests - I didn't train a model for this since these are standardized instruments and doing that would honestly be wrong to do with ML.
- The crisis-keyword check in the chatbot was something I added after thinking about what happens if someone actually types something concerning - felt important not to skip.

## Disclaimer

This is a student project, not a real diagnostic tool. Nothing in here should be used as a substitute for actually talking to a mental health professional.
