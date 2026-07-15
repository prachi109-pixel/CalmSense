"""
A small collection of original, supportive mental-health-themed quotes.
One is picked at random each time the dashboard loads, so it changes
every time the user logs in.

Note: these are written originally for this app (not quoted from any
external author) to keep things simple and avoid misattribution.
"""

import random

QUOTES = [
    "Healing isn't linear, and that's okay. Small steps still count as progress.",
    "You don't have to have it all figured out today. One step is enough for now.",
    "Rest is not something you earn. It's something you need.",
    "Your feelings are valid, even on the days you can't explain them.",
    "Progress looks different every day — some days it's a big leap, some days it's just getting up.",
    "Being kind to yourself is not a luxury, it's a necessity.",
    "It's okay to not be okay. What matters is that you're still here, trying.",
    "You are allowed to take up space, rest, and ask for help.",
    "Every small act of self-care adds up more than you realize.",
    "You've survived every hard day so far. That's worth acknowledging.",
    "Growth is quiet most of the time — don't mistake stillness for standing still.",
    "You don't need to be productive to be worthy of rest.",
    "Difficult days don't erase the good ones. Both are part of the same story.",
    "Asking for help is not weakness — it's one of the bravest things you can do.",
    "Your mind deserves the same care you'd give a friend who was struggling.",
    "It's okay to outgrow habits, people, and versions of yourself that no longer serve you.",
    "Some days survival is the achievement. That's enough.",
    "You're not behind in life. You're exactly where your journey has taken you.",
    "Taking a break doesn't mean you're giving up.",
    "Be patient with yourself — unlearning takes time, just like learning did.",
    "Your worth isn't measured by your productivity today.",
    "Feelings are visitors — let them come and go without judging yourself for hosting them.",
    "You are more resilient than the thoughts that tell you otherwise.",
    "One small win today is still a win.",
    "You don't have to pour from an empty cup — filling your own is not selfish.",
    "Peace doesn't mean the absence of struggle. It means finding calm within it.",
    "Not every day will be good, but there is something good in every day.",
    "You are doing better than you think you are.",
    "It's okay to move at your own pace — comparison steals the present moment.",
    "The fact that you're trying already says a lot about your strength.",
]


def get_random_quote() -> str:
    return random.choice(QUOTES)
