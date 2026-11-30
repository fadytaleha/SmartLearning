"""
Brique 1 : préparation des données.

Entrée  : data/CourseraDataset-Clean.csv (Kaggle, elvinrustam)
Sortie  : data/courses.csv (un cours par ligne, colonnes propres)

Ce que fait le nettoyage, et pourquoi :
1. Doublons : le même cours apparaît une fois par catégorie de recherche
   (8 370 lignes pour ~6 100 cours). On garde une ligne par URL.
2. Note 0.0 : ce n'est pas une mauvaise note, c'est « aucun avis ».
   On la remplace par une valeur vide, sinon ces cours seraient classés derniers à tort.
3. Type : les Specializations et Professional Certificates regroupent des cours
   déjà présents dans la liste. On les écarte pour éviter les doublons dans un parcours.
4. Langue : quelques cours sont en espagnol, portugais, etc. On garde l'anglais.
5. Colonne `text` : titre + compétences + objectifs + modules, c'est le texte
   que la partie IA compare aux compétences recherchées.

Utilisation : python -m core.data_prep
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "CourseraDataset-Clean.csv"
OUT = ROOT / "data" / "courses.csv"

KEPT_TYPES = {"course", "guided_project"}

# Petits mots très fréquents : sert à deviner la langue sans bibliothèque externe.
EN_WORDS = set("the and of to in for with you your how this that is are be will from on by an learn using".split())
OTHER_WORDS = set(
    "de la el los las para con una del que por como em um uma das dos na no os "
    "le les des et pour une du est sur avec und der die das mit für ein eine il di per gli della".split()
)


def course_type(url: str) -> str:
    if "/specializations/" in url:
        return "specialization"
    if "/professional-certificates/" in url:
        return "professional_certificate"
    if "/projects/" in url:
        return "guided_project"
    if "/learn/" in url:
        return "course"
    return "other"


def looks_english(text: str) -> bool:
    """Heuristique simple : plus de petits mots anglais que de petits mots d'autres langues."""
    text = str(text)
    if re.search(r"[Ѐ-ӿ؀-ۿ぀-ヿ一-鿿]", text):
        return False  # cyrillique, arabe, japonais, chinois
    words = re.findall(r"[a-zà-ÿ]+", text.lower())
    en = sum(w in EN_WORDS for w in words)
    other = sum(w in OTHER_WORDS for w in words)
    return en >= other


def prepare(raw_path: Path = RAW, out_path: Path = OUT) -> pd.DataFrame:
    df = pd.read_csv(raw_path)

    # 1. Doublons : on fusionne les catégories avant de supprimer les lignes en double
    cats = df.groupby("Course Url")["Keyword"].apply(lambda s: ", ".join(sorted(set(s))))
    d = df.drop_duplicates("Course Url").copy()
    d["Keyword"] = d["Course Url"].map(cats)

    d = d.rename(columns={
        "Course Title": "title", "Rating": "rating", "Level": "level", "Schedule": "schedule",
        "What you will learn": "learn", "Skill gain": "skills", "Modules": "modules",
        "Instructor": "instructor", "Offered By": "offered_by", "Keyword": "categories",
        "Course Url": "url", "Duration to complete (Approx.)": "hours", "Number of Review": "n_reviews",
    })
    d["title"] = d["title"].str.strip()

    # 2. Note 0 = pas d'avis
    d["rating"] = d["rating"].replace(0, np.nan)
    d["n_reviews"] = d["n_reviews"].fillna(0).astype(int)

    # Niveau : "Beginner level" -> "Beginner", "Not specified" -> vide
    d["level"] = d["level"].replace("Not specified", np.nan).str.replace(" level", "", regex=False)

    for col in ["learn", "skills", "modules"]:
        d[col] = d[col].replace("Not specified", "").fillna("")
    d["modules"] = d["modules"].replace("Learn step-by-step", "")

    # 3. Type de contenu
    d["type"] = d["url"].map(course_type)
    d = d[d["type"].isin(KEPT_TYPES)]

    # 5. Texte utilisé par l'IA
    d["text"] = (d["title"] + ". " + d["skills"] + ". " + d["learn"] + ". " + d["modules"])
    d["text"] = d["text"].str.replace(r"(\.\s*){2,}", ". ", regex=True).str.strip(" .")

    # 4. Langue
    d = d[d["text"].map(looks_english)]

    d = d.reset_index(drop=True)
    d.insert(0, "course_id", range(1, len(d) + 1))
    cols = ["course_id", "title", "type", "level", "hours", "rating", "n_reviews", "skills",
            "learn", "modules", "offered_by", "categories", "schedule", "url", "text"]
    d = d[cols]
    d.to_csv(out_path, index=False)
    return d


if __name__ == "__main__":
    out = prepare()
    print(f"{len(out)} cours écrits dans {OUT}")
    print(out["type"].value_counts().to_string())
    sys.exit(0)
