import os
from functools import wraps
from flask import Flask, render_template, request, redirect, url_for, session, flash, send_file
from werkzeug.security import generate_password_hash, check_password_hash
from dotenv import load_dotenv

from database import get_connection, init_db, now
from models.emotion_model import predict_emotion
from models.risk_predictor import predict_risk
from utils.diagnosis_tests import TESTS, score_test
from utils.genai_chat import get_chat_response, generate_personalized_advice
from utils.report_generator import generate_report
from utils.risk_features import build_feature_vector
from utils.quotes import get_random_quote

COUNSELLORS = [
    {"name": "Dr. Ananya Sharma", "specialization": "Clinical Psychologist", "mode": "Video Call"},
    {"name": "Dr. Rohan Verma", "specialization": "Psychiatrist", "mode": "Video Call / In-person"},
    {"name": "Ms. Kavya Iyer", "specialization": "Counselling Therapist", "mode": "Audio Call"},
]

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key-change-me")

init_db()


def login_required(f):
    @wraps(f)
    def wrapper(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in first.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return wrapper


# ---------- AUTH ----------

@app.route("/")
def home():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "POST":
        name = request.form["name"].strip()
        email = request.form["email"].strip().lower()
        password = request.form["password"]

        conn = get_connection()
        cur = conn.cursor()
        cur.execute("SELECT id FROM users WHERE email = ?", (email,))
        if cur.fetchone():
            flash("Email already registered. Please log in.", "danger")
            conn.close()
            return redirect(url_for("login"))

        cur.execute(
            "INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (name, email, generate_password_hash(password), now()),
        )
        conn.commit()
        user_id = cur.lastrowid
        conn.close()

        session["user_id"] = user_id
        session["user_name"] = name
        session["login_quote"] = get_random_quote()
        flash("Account created successfully!", "success")
        return redirect(url_for("dashboard"))

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"].strip().lower()
        password = request.form["password"]

        conn = get_connection()
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE email = ?", (email,))
        user = cur.fetchone()
        conn.close()

        if user and check_password_hash(user["password_hash"], password):
            session["user_id"] = user["id"]
            session["user_name"] = user["name"]
            session["login_quote"] = get_random_quote()
            return redirect(url_for("dashboard"))
        flash("Invalid email or password.", "danger")

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------- DASHBOARD ----------

@app.route("/dashboard")
@login_required
def dashboard():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT * FROM mood_logs WHERE user_id = ? ORDER BY created_at DESC LIMIT 5",
        (session["user_id"],),
    )
    recent_moods = cur.fetchall()
    cur.execute(
        "SELECT * FROM test_results WHERE user_id = ? ORDER BY created_at DESC LIMIT 3",
        (session["user_id"],),
    )
    recent_tests = cur.fetchall()
    cur.execute(
        "SELECT * FROM risk_assessments WHERE user_id = ? ORDER BY created_at DESC LIMIT 1",
        (session["user_id"],),
    )
    latest_risk = cur.fetchone()
    conn.close()
    quote = session.get("login_quote") or get_random_quote()
    return render_template(
        "dashboard.html", recent_moods=recent_moods, recent_tests=recent_tests,
        latest_risk=latest_risk, quote=quote,
    )


# ---------- MOOD TRACKER + EMOTION DETECTION ----------

@app.route("/mood-tracker", methods=["GET", "POST"])
@login_required
def mood_tracker():
    if request.method == "POST":
        text_entry = request.form["text_entry"].strip()
        emotion, confidence = predict_emotion(text_entry)

        conn = get_connection()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO mood_logs (user_id, text_entry, detected_emotion, confidence, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (session["user_id"], text_entry, emotion, confidence, now()),
        )
        conn.commit()
        conn.close()
        flash(f"Detected emotion: {emotion.title()} ({confidence*100:.0f}% confidence)", "info")
        return redirect(url_for("mood_tracker"))

    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT * FROM mood_logs WHERE user_id = ? ORDER BY created_at ASC",
        (session["user_id"],),
    )
    logs = cur.fetchall()
    conn.close()

    labels = [row["created_at"] for row in logs]
    emotion_map = {"happy": 5, "neutral": 3, "stressed": 2, "anxious": 2, "sad": 1, "angry": 1}
    values = [emotion_map.get(row["detected_emotion"], 3) for row in logs]

    return render_template("mood_tracker.html", logs=logs, labels=labels, values=values)


# ---------- DIAGNOSIS TESTS ----------

@app.route("/tests")
@login_required
def tests():
    return render_template("tests.html", tests=TESTS)


@app.route("/tests/<test_key>", methods=["GET", "POST"])
@login_required
def take_test(test_key):
    if test_key not in TESTS:
        return redirect(url_for("tests"))

    test = TESTS[test_key]

    if request.method == "POST":
        answers = [int(request.form[f"q{i}"]) for i in range(len(test["questions"]))]
        score, severity = score_test(test_key, answers)

        conn = get_connection()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO test_results (user_id, test_name, score, severity, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (session["user_id"], test["name"], score, severity, now()),
        )
        conn.commit()
        conn.close()

        return render_template("test_result.html", test=test, score=score, severity=severity)

    return render_template("take_test.html", test=test, test_key=test_key)


# ---------- GENAI CHAT ----------

@app.route("/chat", methods=["GET", "POST"])
@login_required
def chat():
    conn = get_connection()
    cur = conn.cursor()

    if request.method == "POST":
        user_message = request.form["message"].strip()

        cur.execute(
            "SELECT role, message FROM chat_history WHERE user_id = ? ORDER BY created_at ASC",
            (session["user_id"],),
        )
        history = [dict(row) for row in cur.fetchall()]

        reply = get_chat_response(user_message, history)

        cur.execute(
            "INSERT INTO chat_history (user_id, role, message, created_at) VALUES (?, ?, ?, ?)",
            (session["user_id"], "user", user_message, now()),
        )
        cur.execute(
            "INSERT INTO chat_history (user_id, role, message, created_at) VALUES (?, ?, ?, ?)",
            (session["user_id"], "assistant", reply, now()),
        )
        conn.commit()

    cur.execute(
        "SELECT * FROM chat_history WHERE user_id = ? ORDER BY created_at ASC",
        (session["user_id"],),
    )
    chat_log = cur.fetchall()
    conn.close()
    return render_template("chat.html", chat_log=chat_log)


# ---------- MENTAL HEALTH REPORT ----------

@app.route("/report")
@login_required
def report():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT * FROM mood_logs WHERE user_id = ? ORDER BY created_at DESC",
        (session["user_id"],),
    )
    mood_logs = [dict(row) for row in cur.fetchall()]
    cur.execute(
        "SELECT * FROM test_results WHERE user_id = ? ORDER BY created_at DESC",
        (session["user_id"],),
    )
    test_results = [dict(row) for row in cur.fetchall()]

    cur.execute(
        "SELECT * FROM risk_assessments WHERE user_id = ? ORDER BY created_at DESC LIMIT 1",
        (session["user_id"],),
    )
    latest_risk = cur.fetchone()
    latest_risk = dict(latest_risk) if latest_risk else None
    conn.close()

    emotion_summary = ", ".join(m["detected_emotion"] for m in mood_logs[:10]) or "no recent entries"
    test_summary = "; ".join(f"{t['test_name']}: {t['severity']}" for t in test_results[:5]) or "no tests taken"

    ai_advice = generate_personalized_advice(emotion_summary, test_summary)

    pdf_path = generate_report(session["user_name"], mood_logs, test_results, ai_advice, latest_risk)
    return send_file(pdf_path, as_attachment=True)


# ---------- STAGE 1: DATA COLLECTION (wearable/survey stand-in) ----------

@app.route("/wearable-log", methods=["GET", "POST"])
@login_required
def wearable_log():
    conn = get_connection()
    cur = conn.cursor()

    if request.method == "POST":
        cur.execute(
            "INSERT INTO wearable_logs (user_id, sleep_hours, heart_rate, steps, "
            "screen_time_hours, social_interaction_score, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                session["user_id"],
                float(request.form["sleep_hours"]),
                int(request.form["heart_rate"]),
                int(request.form["steps"]),
                float(request.form["screen_time_hours"]),
                int(request.form["social_interaction_score"]),
                now(),
            ),
        )
        conn.commit()
        flash("Daily wearable/survey data logged.", "success")
        conn.close()
        return redirect(url_for("wearable_log"))

    cur.execute(
        "SELECT * FROM wearable_logs WHERE user_id = ? ORDER BY created_at DESC LIMIT 10",
        (session["user_id"],),
    )
    logs = cur.fetchall()
    conn.close()
    return render_template("wearable_log.html", logs=logs)


# ---------- STAGE 3: PREDICTIVE RISK MODELING ----------

@app.route("/risk-assessment", methods=["GET", "POST"])
@login_required
def risk_assessment():
    conn = get_connection()
    cur = conn.cursor()

    result = None
    if request.method == "POST":
        cur.execute(
            "SELECT * FROM mood_logs WHERE user_id = ? ORDER BY created_at DESC LIMIT 20",
            (session["user_id"],),
        )
        mood_logs = [dict(row) for row in cur.fetchall()]

        cur.execute(
            "SELECT * FROM wearable_logs WHERE user_id = ? ORDER BY created_at DESC LIMIT 1",
            (session["user_id"],),
        )
        latest_wearable = cur.fetchone()

        features = build_feature_vector(mood_logs, latest_wearable)
        risk_level, confidence, breakdown = predict_risk(features)

        cur.execute(
            "INSERT INTO risk_assessments (user_id, risk_level, confidence, details, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (session["user_id"], risk_level, confidence, str(breakdown), now()),
        )
        conn.commit()
        result = {"risk_level": risk_level, "confidence": confidence, "breakdown": breakdown, "features": features}

    cur.execute(
        "SELECT * FROM risk_assessments WHERE user_id = ? ORDER BY created_at DESC LIMIT 10",
        (session["user_id"],),
    )
    history = cur.fetchall()
    conn.close()
    return render_template("risk_assessment.html", result=result, history=history)


# ---------- STAGE 5: TELEHEALTH INTEGRATION STUB ----------

@app.route("/telehealth", methods=["GET", "POST"])
@login_required
def telehealth():
    conn = get_connection()
    cur = conn.cursor()

    if request.method == "POST":
        cur.execute(
            "INSERT INTO telehealth_requests (user_id, counsellor_name, preferred_mode, "
            "preferred_time, notes, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (
                session["user_id"],
                request.form["counsellor_name"],
                request.form["preferred_mode"],
                request.form["preferred_time"],
                request.form.get("notes", ""),
                now(),
            ),
        )
        conn.commit()
        flash("Telehealth session requested! A counsellor will confirm shortly.", "success")

    cur.execute(
        "SELECT * FROM telehealth_requests WHERE user_id = ? ORDER BY created_at DESC",
        (session["user_id"],),
    )
    requests_list = cur.fetchall()
    conn.close()
    return render_template("telehealth.html", counsellors=COUNSELLORS, requests_list=requests_list)


# ---------- HELPLINES ----------

@app.route("/helplines")
@login_required
def helplines():
    return render_template("helplines.html")


if __name__ == "__main__":
    app.run(debug=True)
