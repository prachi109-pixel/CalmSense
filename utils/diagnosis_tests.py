"""
Standard clinical screening questionnaires (rule-based scoring, not ML):
- PHQ-9 : Patient Health Questionnaire (Depression)
- GAD-7 : Generalized Anxiety Disorder scale (Anxiety)
- PSS-10: Perceived Stress Scale (Stress) - simplified 10 item version
"""

OPTIONS = [
    ("0", "Not at all"),
    ("1", "Several days"),
    ("2", "More than half the days"),
    ("3", "Nearly every day"),
]

TESTS = {
    "phq9": {
        "name": "PHQ-9 (Depression Screening)",
        "questions": [
            "Little interest or pleasure in doing things",
            "Feeling down, depressed, or hopeless",
            "Trouble falling or staying asleep, or sleeping too much",
            "Feeling tired or having little energy",
            "Poor appetite or overeating",
            "Feeling bad about yourself, or that you are a failure",
            "Trouble concentrating on things",
            "Moving or speaking slowly, or being fidgety/restless",
            "Thoughts that you would be better off not being here",
        ],
        "options": OPTIONS,
        "bands": [
            (0, 4, "Minimal depression"),
            (5, 9, "Mild depression"),
            (10, 14, "Moderate depression"),
            (15, 19, "Moderately severe depression"),
            (20, 27, "Severe depression"),
        ],
    },
    "gad7": {
        "name": "GAD-7 (Anxiety Screening)",
        "questions": [
            "Feeling nervous, anxious, or on edge",
            "Not being able to stop or control worrying",
            "Worrying too much about different things",
            "Trouble relaxing",
            "Being so restless that it is hard to sit still",
            "Becoming easily annoyed or irritable",
            "Feeling afraid as if something awful might happen",
        ],
        "options": OPTIONS,
        "bands": [
            (0, 4, "Minimal anxiety"),
            (5, 9, "Mild anxiety"),
            (10, 14, "Moderate anxiety"),
            (15, 21, "Severe anxiety"),
        ],
    },
    "pss10": {
        "name": "PSS-10 (Perceived Stress Scale)",
        "questions": [
            "Been upset because of something unexpected",
            "Felt unable to control important things in your life",
            "Felt nervous and stressed",
            "Felt confident about handling personal problems (reverse scored)",
            "Felt things were going your way (reverse scored)",
            "Found you could not cope with all the things you had to do",
            "Been able to control irritations in your life (reverse scored)",
            "Felt on top of things (reverse scored)",
            "Been angered by things outside your control",
            "Felt difficulties were piling up too high to overcome",
        ],
        "options": OPTIONS,
        "bands": [
            (0, 13, "Low stress"),
            (14, 26, "Moderate stress"),
            (27, 40, "High perceived stress"),
        ],
    },
}


def score_test(test_key: str, answers: list[int]) -> tuple[int, str]:
    test = TESTS[test_key]
    score = sum(answers)
    for low, high, label in test["bands"]:
        if low <= score <= high:
            return score, label
    return score, "Unknown"
