"""
Computes the feature vector needed by the risk predictor model from a
user's stored mood logs (emotion detection history) and their latest
self-reported wearable/survey entry.
"""

NEGATIVE_EMOTIONS = {"sad", "anxious", "angry", "stressed"}


def compute_negative_emotion_ratio(mood_logs: list) -> float:
    """mood_logs: list of sqlite Row/dict with 'detected_emotion' key."""
    if not mood_logs:
        return 0.3  # neutral default when no history
    negative_count = sum(1 for m in mood_logs if m["detected_emotion"] in NEGATIVE_EMOTIONS)
    return round(negative_count / len(mood_logs), 3)


def compute_text_sentiment_score(mood_logs: list) -> float:
    """
    Rough positivity score: average confidence weighted by whether the
    detected emotion was positive (happy/neutral) or negative.
    Returns a value between 0 (very negative) and 1 (very positive).
    """
    if not mood_logs:
        return 0.6
    scores = []
    for m in mood_logs:
        emo = m["detected_emotion"]
        conf = m["confidence"] or 0.5
        if emo == "happy":
            scores.append(0.5 + conf / 2)
        elif emo == "neutral":
            scores.append(0.5)
        else:
            scores.append(0.5 - conf / 2)
    return round(max(0.0, min(1.0, sum(scores) / len(scores))), 3)


def build_feature_vector(mood_logs: list, latest_wearable) -> dict:
    """
    latest_wearable: sqlite Row/dict with sleep_hours, heart_rate, steps,
    screen_time_hours, social_interaction_score — or None if not logged yet.
    """
    if latest_wearable:
        sleep_hours = latest_wearable["sleep_hours"]
        heart_rate = latest_wearable["heart_rate"]
        steps = latest_wearable["steps"]
        screen_time_hours = latest_wearable["screen_time_hours"]
        social_interaction_score = latest_wearable["social_interaction_score"]
    else:
        # sensible neutral defaults when the user hasn't logged wearable data yet
        sleep_hours, heart_rate, steps = 7.0, 75, 6000
        screen_time_hours, social_interaction_score = 4.0, 5

    return {
        "sleep_hours": sleep_hours,
        "heart_rate": heart_rate,
        "steps": steps,
        "screen_time_hours": screen_time_hours,
        "social_interaction_score": social_interaction_score,
        "negative_emotion_ratio": compute_negative_emotion_ratio(mood_logs),
        "text_sentiment_score": compute_text_sentiment_score(mood_logs),
    }
