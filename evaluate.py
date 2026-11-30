"""
Brique 4 : évaluation à l'aveugle du moteur contre la baseline.

Étape 1 :  python evaluate.py prepare
    -> eval/fiche_notation.csv : pour chaque profil, les 5 premiers cours du moteur ET
       les 5 premiers de la baseline, mélangés, sans dire qui a proposé quoi.
    -> eval/cle_secrete.csv : qui a proposé quel cours. NE PAS L'OUVRIR avant d'avoir noté.

Étape 2 :  deux personnes remplissent les colonnes juge_1 et juge_2 de la fiche
    (1 = cours pertinent pour ce profil, 0 = pas pertinent), chacune sans regarder l'autre.
    La fiche s'ouvre dans Excel (séparateur « ; »).

Étape 3 :  python evaluate.py score
    -> precision@5 de chaque système, accord entre les deux juges, détail par profil.

Precision@5 : sur les 5 premiers cours proposés (ou moins si le parcours est plus court),
    la part jugée pertinente.
Accord inter-juges (kappa de Cohen) : les deux juges sont-ils d'accord au-delà du hasard ?
    > 0,6 = bon accord ; < 0,4 = critère « pertinent » trop flou, à préciser.
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

from core.baseline import baseline_path
from core.engine import SmartLearningEngine

ROOT = Path(__file__).resolve().parent
EVAL = ROOT / "eval"
SHEET = EVAL / "fiche_notation.csv"
KEY = EVAL / "cle_secrete.csv"
K = 5
CSV = {"sep": ";", "encoding": "utf-8-sig"}


def describe(engine, p):
    known = ", ".join(engine.label(s) for s in p["known_skills"]) or "rien"
    txt = f"{p['description']} | vise : {engine.jobs[p['target_job']]['label_fr']} | niveau : {p['level']} | sait déjà : {known}"
    if p.get("interests"):
        txt += f" | intérêts : {p['interests']}"
    return txt


def prepare():
    engine = SmartLearningEngine()
    profiles = json.loads((EVAL / "test_profiles.json").read_text(encoding="utf-8"))["profiles"]
    rows, key, stats = [], [], []
    rng = random.Random(42)
    for p in profiles:
        res = engine.recommend(p)
        ours = res["path"][:K]
        base = baseline_path(engine, p)[:K]
        items = {}
        for system, lst in (("moteur", ours), ("baseline", base)):
            for rank, c in enumerate(lst, start=1):
                it = items.setdefault(c["course_id"], {"course": c, "systems": {}})
                it["systems"][system] = rank
        order = list(items.values())
        rng.shuffle(order)
        for it in order:
            c = it["course"]
            item_id = f"{p['id']}-{c['course_id']}"
            rows.append({"item": item_id, "profil_id": p["id"], "profil": describe(engine, p),
                         "cours": c["title"], "niveau_cours": c["level"], "duree_h": c["hours"],
                         "lien": c["url"], "juge_1": "", "juge_2": ""})
            key.append({"item": item_id, "profil_id": p["id"],
                        "rang_moteur": it["systems"].get("moteur", ""),
                        "rang_baseline": it["systems"].get("baseline", "")})
        stats.append({"profil": p["id"], "cours_moteur": len(res["path"]), "heures_moteur": res["total_hours"],
                      "non_couvertes_moteur": len(res["uncovered_skills"]),
                      "cours_baseline": len(baseline_path(engine, p))})
    pd.DataFrame(rows).to_csv(SHEET, index=False, **CSV)
    pd.DataFrame(key).to_csv(KEY, index=False, **CSV)
    print(f"Moteur utilisé : {engine.encoder.name}")
    print(f"{len(rows)} cours à noter dans {SHEET.name} (clé dans {KEY.name}, à ne pas ouvrir).")
    print(pd.DataFrame(stats).to_string(index=False))


def cohen_kappa(a, b):
    a, b = list(a), list(b)
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def score():
    sheet = pd.read_csv(SHEET, **CSV)
    key = pd.read_csv(KEY, **CSV)
    for j in ("juge_1", "juge_2"):
        if sheet[j].isna().any():
            sys.exit(f"Colonne {j} incomplète : remplir 1 ou 0 pour chaque ligne.")
        sheet[j] = sheet[j].astype(int)
    df = sheet.merge(key, on=["item", "profil_id"])
    df["pertinence"] = (df["juge_1"] + df["juge_2"]) / 2  # 1, 0.5 ou 0

    detail = []
    for pid, g in df.groupby("profil_id"):
        row = {"profil": pid}
        for system in ("moteur", "baseline"):
            sel = g[g[f"rang_{system}"].notna() & (g[f"rang_{system}"].astype(str) != "")]
            # On divise par le nombre de cours réellement proposés (un parcours court n'est pas pénalisé)
            row[f"precision@5_{system}"] = round(sel["pertinence"].mean(), 2) if len(sel) else None
        detail.append(row)
    detail = pd.DataFrame(detail)
    detail.to_csv(EVAL / "resultats.csv", index=False, **CSV)

    print(detail.to_string(index=False))
    print("\nPrecision@5 moyenne")
    for system in ("moteur", "baseline"):
        print(f"  {system:9s}: {detail[f'precision@5_{system}'].mean():.2f}")
    agree = (df["juge_1"] == df["juge_2"]).mean()
    print(f"\nAccord entre juges : {agree:.0%} · kappa de Cohen : {cohen_kappa(df['juge_1'], df['juge_2']):.2f}")
    wins = (detail["precision@5_moteur"] > detail["precision@5_baseline"]).sum()
    ties = (detail["precision@5_moteur"] == detail["precision@5_baseline"]).sum()
    print(f"Le moteur fait mieux sur {wins} profils, égalité sur {ties}, moins bien sur {len(detail) - wins - ties}.")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("prepare", "score"):
        sys.exit("Usage : python evaluate.py prepare | score")
    prepare() if sys.argv[1] == "prepare" else score()
