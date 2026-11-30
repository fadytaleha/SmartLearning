"""
Baseline : le point de comparaison « bête » que le moteur doit battre.

Méthode : pour chaque compétence manquante, on cherche les cours dont le titre ou la liste
de compétences contient un mot-clé (ex : « sql »), et on prend le mieux noté.
Pas d'IA, pas de prérequis, pas de couverture multiple.

Pour être honnête, la baseline reçoit le même filtre de niveau que le moteur
(un débutant ne reçoit pas de cours « Advanced ») : on compare des méthodes, pas des handicaps.
"""
import re


def baseline_path(engine, profile: dict):
    gap = engine.skill_gap(profile)
    courses = engine.courses
    haystack = (courses["title"] + " " + courses["skills"].fillna("")).str.lower()
    allowed = courses["level_key"].map(
        lambda lvl: not (profile.get("level", "Beginner") == "Beginner" and lvl == "Advanced")
    )
    chosen = []
    for skill in gap["missing"]:
        pattern = "|".join(rf"\b{re.escape(k.lower())}\b" for k in engine.skills[skill]["keywords"])
        mask = haystack.str.contains(pattern, regex=True) & allowed & ~courses.index.isin(chosen)
        hits = courses[mask].sort_values(["rating", "n_reviews"], ascending=False, na_position="last")
        if len(hits):
            chosen.append(hits.index[0])
    return [
        {"course_id": int(courses.at[i, "course_id"]), "title": courses.at[i, "title"],
         "url": courses.at[i, "url"], "level": courses.at[i, "level"], "hours": float(courses.at[i, "hours"])}
        for i in chosen
    ]


if __name__ == "__main__":
    from core.engine import SmartLearningEngine
    e = SmartLearningEngine()
    for c in baseline_path(e, {"target_job": "data_scientist", "known_skills": ["python"], "level": "Beginner"}):
        print(c["title"], "|", c["level"], "|", c["hours"], "h")
