import json
import re
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FEEDBACK_FILE = ROOT / "data" / "feedbacks.json"

POS_WORDS = {
    "super", "excellent", "genial", "génial", "clair", "claire", "parfait", "utile",
    "pratique", "top", "adore", "adoré", "aime", "aimé", "facile", "compris", "enrichissant",
    "great", "awesome", "clear", "helpful", "amazing", "best", "love", "loved", "easy", "good"
}

NEG_WORDS = {
    "nul", "mauvais", "difficile", "complique", "compliqué", "ennuyeux", "theorique", "théorique",
    "perdu", "decroche", "décroché", "inutile", "lent", "flou", "decevant", "décevant", "dur",
    "bad", "hard", "boring", "confusing", "useless", "slow", "difficult", "worst", "hate", "poor"
}

NEGATIONS = {"pas", "ne", "n", "jamais", "aucun", "rien", "not", "never", "no"}


def analyze_sentiment(text: str) -> dict:
    """Analyse une phrase de retour étudiant et retourne un score entre -1 et +1."""
    tokens = re.findall(r"[a-zà-ÿ]+", text.lower())
    if not tokens:
        return {"score": 0.0, "label": "Neutre", "emoji": "😐"}

    score = 0.0
    for i, word in enumerate(tokens):
        negated = any(tokens[j] in NEGATIONS for j in range(max(0, i - 2), i))
        if word in POS_WORDS:
            score += -0.8 if negated else 1.0
        elif word in NEG_WORDS:
            score += 0.5 if negated else -1.0

    # Normalisation entre -1.0 et +1.0
    norm_score = max(-1.0, min(1.0, score / max(1, len(tokens) * 0.35)))
    norm_score = round(norm_score, 2)

    if norm_score >= 0.2:
        return {"score": norm_score, "label": "Positif", "emoji": "😊"}
    elif norm_score <= -0.2:
        return {"score": norm_score, "label": "Négatif", "emoji": "😞"}
    return {"score": norm_score, "label": "Neutre", "emoji": "😐"}


def save_feedback(course_id: int, course_title: str, comment: str) -> dict:
    """Analyse et enregistre l'avis dans data/feedbacks.json."""
    sentiment = analyze_sentiment(comment)
    entry = {
        "course_id": int(course_id),
        "course_title": course_title,
        "comment": comment.strip(),
        "sentiment_score": sentiment["score"],
        "sentiment_label": sentiment["label"],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    data = load_feedbacks()
    data.append(entry)
    FEEDBACK_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return entry


def load_feedbacks() -> list:
    if not FEEDBACK_FILE.exists():
        return []
    return json.loads(FEEDBACK_FILE.read_text(encoding="utf-8"))


def get_course_sentiment_bonuses() -> dict:
    """Calcule un multiplicateur moyen par course_id (ex: 1.15 si très aimé, 0.80 si critiqué)."""
    data = load_feedbacks()
    scores_by_course = {}
    for item in data:
        scores_by_course.setdefault(item["course_id"], []).append(item["sentiment_score"])

    bonuses = {}
    for cid, scores in scores_by_course.items():
        avg = sum(scores) / len(scores)
        # Un avis très positif (+1) donne un bonus de +15% (1.15), négatif (-1) donne -20% (0.80)
        bonuses[cid] = round(1.0 + (0.15 * avg if avg >= 0 else 0.20 * avg), 3)
    return bonuses