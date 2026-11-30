"""
Le moteur SmartLearning : profil -> lacunes -> cours -> parcours ordonné -> planning.

    profil étudiant
         │
         ▼
  [1] Lacunes          compétences du métier visé, moins celles déjà acquises,
         │             plus les prérequis manquants (ex : ML exige Python)
         ▼
  [2] Recommandation   pour chaque lacune, les cours dont le texte est le plus proche
         │             (embeddings + similarité cosinus), puis sélection gloutonne :
         │             à chaque tour, le cours qui couvre le plus de lacunes restantes
         ▼
  [3] Parcours         tri topologique du graphe des prérequis :
         │             chaque compétence passe après celles dont elle dépend
         ▼
  [4] Planning         on remplit les semaines dans l'ordre, selon les heures disponibles

Contrat d'interface (ce que le moteur reçoit) :
    profile = {
        "target_job": "data_scientist",          # identifiant de jobs.json
        "known_skills": ["python", "excel"],     # identifiants de skills.json
        "level": "Beginner",                     # Beginner | Intermediate | Advanced
        "hours_per_week": 8,
        "prefer_practice": False,                # privilégier les projets pratiques
        "interests": "santé, sport"              # texte libre, optionnel
    }
Ce qu'il renvoie : voir la méthode recommend().
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .encoder import get_encoder

from .sentiment import get_course_sentiment_bonuses

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CACHE = ROOT / "cache"

LEVELS = ["Beginner", "Intermediate", "Advanced"]

# Adéquation entre le niveau de l'étudiant (ligne) et celui du cours (colonne).
# 0 = cours exclu. "unknown" = niveau non renseigné dans le catalogue.
LEVEL_FIT = {
    "Beginner":     {"Beginner": 1.00, "Intermediate": 0.75, "Advanced": 0.00, "unknown": 0.90},
    "Intermediate": {"Beginner": 0.90, "Intermediate": 1.00, "Advanced": 0.80, "unknown": 0.90},
    "Advanced":     {"Beginner": 0.75, "Intermediate": 0.95, "Advanced": 1.00, "unknown": 0.90},
}

TOP_K = 25          # nombre de cours candidats gardés par compétence
REL_THRESHOLD = 0.70  # un cours « couvre » une compétence s'il atteint 70 % du meilleur score
BAYES_M = 50        # poids de la moyenne générale dans la note bayésienne (en nombre d'avis)


class SmartLearningEngine:
    def __init__(self, encoder=None, data_dir: Path = DATA, cache_dir: Path = CACHE):
        self.data_dir = Path(data_dir)
        self.cache_dir = Path(cache_dir)
        self.skills = json.loads((self.data_dir / "skills.json").read_text(encoding="utf-8"))["skills"]
        self.jobs = json.loads((self.data_dir / "jobs.json").read_text(encoding="utf-8"))["jobs"]
        self._check_referential()
        self.topo_order = self.topological_sort()          # lève une erreur si le graphe a une boucle
        self.topo_index = {s: i for i, s in enumerate(self.topo_order)}

        self.courses = pd.read_csv(self.data_dir / "courses.csv")
        self._add_quality()

        self.encoder = encoder or get_encoder()
        self.encoder.fit(list(self.courses["text"]) + [v["query"] for v in self.skills.values()])
        self.course_vecs = self._encode_courses()
        self.skill_ids = list(self.skills)
        skill_vecs = self.encoder.encode([self.skills[s]["query"] for s in self.skill_ids])
        # Matrice de similarité cosinus : une ligne par compétence, une colonne par cours
        self.sim = skill_vecs @ self.course_vecs.T
        self.best = self.sim.max(axis=1)  # meilleur score atteint par chaque compétence

    # ------------------------------------------------------------------ données
    def _check_referential(self):
        for sid, s in self.skills.items():
            for p in s["prerequisites"]:
                if p not in self.skills:
                    raise ValueError(f"Prérequis inconnu '{p}' pour la compétence '{sid}'")
        for jid, j in self.jobs.items():
            for s in j["skills"]:
                if s not in self.skills:
                    raise ValueError(f"Compétence inconnue '{s}' dans le métier '{jid}'")

    def _add_quality(self):
        """Note bayésienne : un 5/5 sur 3 avis ne doit pas battre un 4,7 sur 20 000 avis.
        note_bayes = (n * note + m * moyenne) / (n + m)"""
        c = self.courses
        mean = c["rating"].mean()
        n = c["n_reviews"].where(c["rating"].notna(), 0)
        r = c["rating"].fillna(mean)
        c["rating_bayes"] = (n * r + BAYES_M * mean) / (n + BAYES_M)
        c["level_key"] = c["level"].fillna("unknown")
        c["practical"] = (
            (c["type"] == "guided_project")
            | (c["schedule"] == "Hands-on learning")
            | c["text"].str.contains(r"\b(?:project|hands-on|lab)\b", case=False, regex=True)
        )

    def _encode_courses(self) -> np.ndarray:
        """Encoder 4 000 textes prend 1 à 2 minutes avec le modèle : on garde le résultat en cache."""
        if "tf-idf" in self.encoder.name:
            return self.encoder.encode(self.courses["text"])
        key = hashlib.md5((self.encoder.name + "".join(self.courses["text"])).encode()).hexdigest()[:12]
        path = self.cache_dir / f"course_embeddings_{key}.npy"
        if path.exists():
            return np.load(path)
        vecs = self.encoder.encode(self.courses["text"])
        self.cache_dir.mkdir(exist_ok=True)
        np.save(path, vecs)
        return vecs

    # ------------------------------------------------------------ [3] graphe
    def topological_sort(self, priority=None):
        """Algorithme de Kahn : on place d'abord une compétence sans prérequis,
        puis on « débloque » celles dont tous les prérequis sont placés.
        `priority` départage les compétences prêtes en même temps
        (on suit l'ordre de la fiche métier, plus naturel pour un étudiant)."""
        priority = priority or []
        rank = {s: (priority.index(s) if s in priority else len(priority), s) for s in self.skills}
        remaining = {s: set(v["prerequisites"]) for s, v in self.skills.items()}
        order = []
        while remaining:
            ready = [s for s, pre in remaining.items() if not pre]
            if not ready:
                raise ValueError(f"Boucle dans le graphe des prérequis : {sorted(remaining)}")
            s = min(ready, key=rank.get)
            order.append(s)
            del remaining[s]
            for pre in remaining.values():
                pre.discard(s)
        return order

    # ------------------------------------------------------------ [1] lacunes
    def skill_gap(self, profile: dict) -> dict:
        job = self.jobs[profile["target_job"]]
        known = set(profile.get("known_skills", []))
        required = list(job["skills"])
        missing = [s for s in required if s not in known]

        # Prérequis cachés : une compétence manquante peut exiger une compétence hors du métier
        added = []
        stack = list(missing)
        while stack:
            for p in self.skills[stack.pop()]["prerequisites"]:
                if p not in known and p not in missing and p not in added:
                    added.append(p)
                    stack.append(p)
        return {
            "required": required,
            "already_known": [s for s in required if s in known],
            "missing": missing + added,
            "added_prerequisites": added,
        }

    # ------------------------------------------------------- [2] recommandation
    def _course_factors(self, profile: dict) -> pd.DataFrame:
        """Facteurs qui ne dépendent pas des lacunes : qualité, niveau, profondeur, préférences."""
        c = self.courses
        f = pd.DataFrame(index=c.index)
        f["quality"] = c["rating_bayes"] / 5
        level_table = LEVEL_FIT[profile.get("level", "Beginner")]
        f["level"] = c["level_key"].map(level_table)
        # Un projet de 2 h ne suffit pas à acquérir une compétence : malus sous 10 h
        f["depth"] = np.minimum(1.0, 0.5 + c["hours"] / 20)
        # Contexte métier : bonus si le cours est classé dans un domaine du métier visé
        domains = self.jobs[profile["target_job"]].get("domains", [])
        f["domain"] = np.where(
            c["categories"].fillna("").map(lambda cats: any(d in cats for d in domains)), 1.1, 1.0
        )
        bonuses = get_course_sentiment_bonuses()
        f["community_feedback"] = c["course_id"].map(lambda cid: bonuses.get(int(cid), 1.0))
        prefer = bool(profile.get("prefer_practice", False))
        f["practice"] = np.where(c["practical"] & prefer, 1.2, 1.0)
        f["interest"] = 1.0
        interests = (profile.get("interests") or "").strip()
        if interests:
            s = self.encoder.encode([interests]) @ self.course_vecs.T
            s = np.clip(s[0] / max(s.max(), 1e-9), 0, 1)
            f["interest"] = 1 + 0.15 * s
        return f

    def _coverage(self, missing):
        """Pour chaque compétence manquante : {index du cours: score relatif entre 0 et 1}."""
        cover = {}
        for s in missing:
            i = self.skill_ids.index(s)
            row = self.sim[i]
            top = np.argsort(-row)[:TOP_K]
            cover[s] = {int(c): float(row[c] / self.best[i])
                        for c in top if row[c] >= REL_THRESHOLD * self.best[i] and row[c] > 0}
        return cover

    def select_courses(self, profile: dict, missing):
        """Couverture d'ensemble gloutonne (greedy set cover)."""
        factors = self._course_factors(profile)
        multiplier = factors.prod(axis=1)
        cover = self._coverage(missing)
        uncovered = set(missing)
        chosen = []
        while uncovered:
            best_c, best_score, best_skills = None, 0.0, {}
            candidates = {c for s in uncovered for c in cover[s]} - {x["idx"] for x in chosen}
            for c in candidates:
                skills_c = {s: cover[s][c] for s in uncovered if c in cover[s]}
                gain = sum(skills_c.values())
                score = gain * multiplier[c]
                if score > best_score:
                    best_c, best_score, best_skills = c, score, skills_c
            if best_c is None:
                break  # aucune compétence restante n'a de cours adapté (ex : niveau exclu)
            chosen.append({
                "idx": best_c, "score": round(best_score, 3), "skills": best_skills,
                "factors": {k: round(float(v), 3) for k, v in factors.loc[best_c].items()},
            })
            uncovered -= set(best_skills)
        return chosen, sorted(uncovered, key=self.topo_index.get)

    # ------------------------------------------------------------ [3] parcours
    def order_path(self, chosen, known, topo_index):
        """Un cours se place au rang de la compétence la plus avancée qu'il enseigne
        (s'il couvre React et back-end, il se place au rang du back-end, donc après SQL).
        Ainsi tous les prérequis de ses compétences sont, en principe, vus avant lui."""
        for x in chosen:
            x["primary_skill"] = max(x["skills"], key=topo_index.get)
        level_rank = {lvl: i for i, lvl in enumerate(LEVELS)}
        path = sorted(chosen, key=lambda x: (
            topo_index[x["primary_skill"]],
            level_rank.get(self.courses.at[x["idx"], "level"], 1),
            -x["score"],
        ))
        # Vérification : chaque prérequis est-il acquis, vu dans un cours précédent,
        # ou enseigné par ce même cours ?
        acquired = set(known)
        for x in path:
            own = set(x["skills"])
            needed = {p for s in own for p in self.skills[s]["prerequisites"]}
            x["warning"] = sorted(needed - acquired - own, key=topo_index.get)
            acquired.update(own)
        return path

    # ------------------------------------------------------------- [4] planning
    @staticmethod
    def build_plan(path_items, hours_per_week: float):
        """Remplissage séquentiel : chaque semaine reçoit hours_per_week heures, dans l'ordre du parcours."""
        weeks, week, capacity = [], {"week": 1, "items": [], "milestones": []}, hours_per_week
        for item in path_items:
            left = float(item["hours"])
            while left > 1e-9:
                take = min(left, capacity)
                week["items"].append({"course_id": item["course_id"], "title": item["title"],
                                      "hours": round(take, 1)})
                left -= take
                capacity -= take
                if left <= 1e-9:
                    week["milestones"].append(f"Fin du cours : {item['title']}")
                if capacity <= 1e-9:
                    weeks.append(week)
                    week = {"week": week["week"] + 1, "items": [], "milestones": []}
                    capacity = hours_per_week
        if week["items"]:
            weeks.append(week)
        return weeks

    # ---------------------------------------------------------------- tout
    def recommend(self, profile: dict) -> dict:
        if profile.get("target_job") not in self.jobs:
            raise ValueError(f"Métier inconnu : {profile.get('target_job')}")
        hpw = float(profile.get("hours_per_week", 0))
        if hpw <= 0:
            raise ValueError("hours_per_week doit être supérieur à 0")

        gap = self.skill_gap(profile)
        topo = self.topological_sort(priority=self.jobs[profile["target_job"]]["skills"])
        topo_index = {s: i for i, s in enumerate(topo)}
        gap["missing"] = sorted(gap["missing"], key=topo_index.get)
        chosen, uncovered = self.select_courses(profile, gap["missing"])
        path = self.order_path(chosen, profile.get("known_skills", []), topo_index)

        items = []
        for rank, x in enumerate(path, start=1):
            row = self.courses.loc[x["idx"]]
            items.append({
                "order": rank,
                "course_id": int(row["course_id"]),
                "title": row["title"],
                "url": row["url"],
                "type": row["type"],
                "level": row["level"] if isinstance(row["level"], str) else "Non précisé",
                "hours": float(row["hours"]),
                "rating": None if pd.isna(row["rating"]) else float(row["rating"]),
                "n_reviews": int(row["n_reviews"]),
                "rating_bayes": round(float(row["rating_bayes"]), 2),
                "skills_covered": list(x["skills"]),
                "primary_skill": x["primary_skill"],
                "coverage_scores": {s: round(v, 2) for s, v in x["skills"].items()},
                "score": x["score"],
                "factors": x["factors"],
                "prerequisite_warning": x["warning"],
            })
        plan = self.build_plan(items, hpw)
        return {
            "job": profile["target_job"],
            "encoder": self.encoder.name,
            "gap": gap,
            "path": items,
            "uncovered_skills": uncovered,
            "plan": plan,
            "total_hours": round(sum(i["hours"] for i in items), 1),
            "total_weeks": len(plan),
        }

    # ------------------------------------------------------------- utilitaires
    def label(self, skill_id: str) -> str:
        return self.skills[skill_id]["label_fr"]
