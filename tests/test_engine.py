"""
Tests automatiques du moteur. Lancer : python -m pytest tests -q
(ou simplement : python tests/test_engine.py)

Ils vérifient les règles qu'on annonce au jury, pas seulement que « ça tourne ».
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.encoder import TfidfEncoder  # noqa: E402
from core.engine import SmartLearningEngine  # noqa: E402

ENGINE = SmartLearningEngine(encoder=TfidfEncoder())


def profile(job, known=(), level="Beginner", hours=8):
    return {"target_job": job, "known_skills": list(known), "level": level, "hours_per_week": hours}


def test_tri_topologique_respecte_les_prerequis():
    order = ENGINE.topological_sort()
    pos = {s: i for i, s in enumerate(order)}
    for s, v in ENGINE.skills.items():
        for p in v["prerequisites"]:
            assert pos[p] < pos[s], f"{p} doit passer avant {s}"


def test_une_boucle_dans_le_graphe_est_detectee():
    tmp = Path(tempfile.mkdtemp())
    for f in ["jobs.json", "courses.csv"]:
        shutil.copy(ROOT / "data" / f, tmp / f)
    skills = json.loads((ROOT / "data" / "skills.json").read_text(encoding="utf-8"))
    skills["skills"]["python"]["prerequisites"] = ["machine_learning"]  # boucle volontaire
    (tmp / "skills.json").write_text(json.dumps(skills), encoding="utf-8")
    try:
        SmartLearningEngine(encoder=TfidfEncoder(), data_dir=tmp)
        raise AssertionError("La boucle aurait dû être détectée")
    except ValueError as exc:
        assert "Boucle" in str(exc)


def test_lacunes_et_prerequis_caches():
    gap = ENGINE.skill_gap(profile("data_scientist", known=["python", "sql"]))
    assert "python" not in gap["missing"] and "sql" not in gap["missing"]
    assert "machine_learning" in gap["missing"]
    # Métier fictif qui ne demande que le deep learning : ses prérequis doivent être ajoutés
    ENGINE.jobs["_test"] = {"label_fr": "test", "skills": ["deep_learning"]}
    gap = ENGINE.skill_gap(profile("_test"))
    assert {"machine_learning", "python", "statistics", "linear_algebra"} <= set(gap["added_prerequisites"])
    del ENGINE.jobs["_test"]


def test_parcours_dans_le_bon_ordre_pour_chaque_metier():
    for job in ENGINE.jobs:
        res = ENGINE.recommend(profile(job))
        assert res["path"], f"Parcours vide pour {job}"
        for item in res["path"]:
            assert not item["prerequisite_warning"], f"{job} : {item['title']} arrive trop tôt"


def test_un_debutant_ne_recoit_pas_de_cours_avances():
    for job in ENGINE.jobs:
        res = ENGINE.recommend(profile(job, level="Beginner"))
        assert all(i["level"] != "Advanced" for i in res["path"])


def test_planning_respecte_les_heures_disponibles():
    res = ENGINE.recommend(profile("data_analyst", hours=6))
    total = sum(i["hours"] for w in res["plan"] for i in w["items"])
    assert abs(total - res["total_hours"]) < 0.5
    assert all(sum(i["hours"] for i in w["items"]) <= 6 + 1e-6 for w in res["plan"])


def test_competences_deja_acquises_donnent_un_parcours_plus_court():
    debut = ENGINE.recommend(profile("web_developer"))
    avance = ENGINE.recommend(profile("web_developer", known=["html_css", "javascript", "git"]))
    assert avance["total_hours"] < debut["total_hours"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("OK ", name)
