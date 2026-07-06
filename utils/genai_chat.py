"""
GenAI Chat Module
------------------
Uses Groq API (Llama 3.3 70B) to power the supportive chat assistant.
Includes a basic keyword-based crisis detection layer that overrides
the LLM response with helpline info when self-harm risk language is found.
"""

import os
import requests
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = (
    "You are Dawn, a warm and supportive mental wellness companion inside the "
    "Mann-Mitra app. You are NOT a licensed therapist and must never diagnose "
    "any condition. Listen empathetically, validate feelings, ask gentle "
    "follow-up questions, and suggest simple coping techniques (breathing, "
    "journaling, grounding exercises). If the user describes severe distress, "
    "gently encourage them to reach out to a mental health professional or a "
    "helpline. Keep responses concise (3-5 sentences), warm, and non-clinical."
)

CRISIS_KEYWORDS = [
    "suicide", "kill myself", "end my life", "self harm", "self-harm",
    "want to die", "no reason to live", "hurt myself", "cutting myself",
]

CRISIS_MESSAGE = (
    "I'm really concerned about what you just shared, and I want you to know "
    "you don't have to go through this alone. Please reach out right now to "
    "the iCall helpline at 9152987821, or AASRA at 91-9820466726 — they are "
    "available to talk. If you're in immediate danger, please contact a "
    "local emergency service or go to the nearest hospital."
)


def check_crisis(text: str) -> bool:
    text_lower = text.lower()
    return any(keyword in text_lower for keyword in CRISIS_KEYWORDS)


def get_chat_response(user_message: str, history: list[dict]) -> str:
    """
    history: list of {"role": "user"/"assistant", "message": "..."}
    Returns the assistant's reply text.
    """
    if check_crisis(user_message):
        return CRISIS_MESSAGE

    if not GROQ_API_KEY:
        return (
            "(GenAI not configured) Please add your GROQ_API_KEY in the .env "
            "file to enable AI-powered chat responses."
        )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history[-10:]:
        role = "assistant" if turn["role"] == "assistant" else "user"
        messages.append({"role": role, "content": turn["message"]})
    messages.append({"role": "user", "content": user_message})

    try:
        response = requests.post(
            GROQ_URL,
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": MODEL,
                "messages": messages,
                "temperature": 0.7,
                "max_tokens": 300,
            },
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"Sorry, I couldn't connect to the AI service right now. ({e})"


def generate_personalized_advice(emotion_summary: str, test_summary: str) -> str:
    """Uses GenAI to generate a short personalized advice paragraph for the report."""
    if not GROQ_API_KEY:
        return (
            "Personalized AI advice unavailable — add GROQ_API_KEY in .env to "
            "enable this feature."
        )

    prompt = (
        f"Based on this user's recent mood pattern: {emotion_summary}, and "
        f"screening test results: {test_summary}, write a short, warm, "
        f"non-clinical paragraph (4-5 sentences) with practical, actionable "
        f"self-care suggestions. Do not diagnose. Encourage professional help "
        f"if the results indicate moderate to severe concern."
    )

    try:
        response = requests.post(
            GROQ_URL,
            headers={
                "Authorization": f"Bearer {GROQ_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": MODEL,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.6,
                "max_tokens": 250,
            },
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        return f"Could not generate AI advice right now. ({e})"
