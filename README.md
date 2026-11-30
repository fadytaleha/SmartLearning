<<<<<<< HEAD
---
title: SmartLearning
emoji: 👁
colorFrom: pink
colorTo: red
sdk: static
pinned: false
license: mit
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
=======
# SmartLearning

Système de recommandation de parcours d'apprentissage : l'étudiant indique le métier qu'il vise,
ce qu'il sait déjà et ses heures disponibles ; le système détecte ses lacunes, choisit des cours
Coursera, les met dans le bon ordre et construit un planning semaine par semaine.

## 1. Installation (une seule fois)

Python 3.10 ou plus récent.

```bash
cd smartlearning
python -m venv .venv
# Windows : .venv\Scripts\activate      Mac/Linux : source .venv/bin/activate
pip install -r requirements.txt
pip install sentence-transformers        # la partie IA (environ 1 Go avec PyTorch)
```

Si `sentence-transformers` ne s'installe pas, **tout fonctionne quand même** : le moteur bascule
automatiquement sur TF-IDF (moins intelligent, mais la démo tourne). L'application affiche
en haut quel moteur est utilisé.

Au premier lancement, le modèle `paraphrase-multilingual-MiniLM-L12-v2` (≈ 470 Mo) se télécharge,
puis les 4 237 cours sont encodés (1 à 2 minutes). Le résultat est gardé dans `cache/` :
les lancements suivants sont immédiats. **Faites ce premier lancement avant la soutenance.**

## 2. Utilisation

| Commande | Rôle |
|---|---|
| `streamlit run app.py` | lance l'application de démonstration dans le navigateur |
| `python -m pytest tests -q` | lance les 7 tests automatiques du moteur |
| `python evaluate.py prepare` | prépare la fiche de notation à l'aveugle |
| `python evaluate.py score` | calcule les résultats une fois la fiche remplie |
| `python -m core.data_prep` | régénère `data/courses.csv` depuis le fichier Kaggle |

## 3. Architecture

```
data/CourseraDataset-Clean.csv ──[1 data_prep.py]──> data/courses.csv
                                                          │
data/skills.json (compétences + prérequis) ──┐            │
data/jobs.json   (5 métiers)  ───────────────┤            │
                                             ▼            ▼
profil étudiant ──────────────────────> [core/engine.py] ◄── [core/encoder.py] (IA)
                                             │
                     lacunes → cours → parcours ordonné → planning
                                             │
                         ┌───────────────────┴───────────────────┐
                         ▼                                       ▼
                 [5 app.py] démo                  [4 evaluate.py] vs [core/baseline.py]
```

| Brique | Fichier | Ce qu'elle fait | Notion clé à savoir expliquer |
|---|---|---|---|
| 1. Données | `core/data_prep.py` | 8 370 lignes Kaggle → 4 237 cours anglais uniques | doublons, note 0 = pas d'avis, filtre de langue |
| 2. Métiers et lacunes | `data/skills.json`, `data/jobs.json`, `engine.skill_gap` | compétences du métier − compétences acquises + prérequis cachés | référentiel de compétences, différence d'ensembles |
| 3. Moteur | `core/encoder.py`, `engine.select_courses`, `engine.order_path` | trouve les cours proches de chaque lacune, en choisit le moins possible, les ordonne | embeddings, similarité cosinus, couverture gloutonne, tri topologique |
| 4. Évaluation | `evaluate.py`, `core/baseline.py` | compare le moteur à une recherche par mots-clés, à l'aveugle | baseline, precision@5, kappa de Cohen |
| 5. Interface et planning | `app.py`, `engine.build_plan` | démo interactive, planning semaine par semaine | remplissage séquentiel, jalons |

## 4. Comment le moteur décide

1. **Lacunes** : compétences du métier visé, moins celles cochées par l'étudiant. Si une
   compétence manquante a un prérequis non maîtrisé hors de la fiche métier, il est ajouté.
2. **Cours candidats** : chaque compétence a une description (`query`). On calcule la similarité
   cosinus entre cette description et le texte de chaque cours (titre + compétences + objectifs
   + modules). Un cours « couvre » une compétence s'il est dans les 25 meilleurs et atteint au moins
   70 % du meilleur score.
3. **Sélection (couverture gloutonne)** : à chaque tour, on prend le cours qui couvre le plus de
   lacunes restantes, pondéré par :
   - la qualité (note bayésienne : un 5/5 sur 3 avis ne bat pas un 4,7 sur 20 000 avis) ;
   - l'adéquation au niveau (un débutant ne reçoit jamais de cours « Advanced ») ;
   - la profondeur (un projet de 2 h ne suffit pas à acquérir une compétence) ;
   - le domaine du métier, la préférence pour la pratique et les centres d'intérêt (petits bonus).
4. **Ordre (tri topologique)** : algorithme de Kahn sur le graphe des prérequis ; un cours qui
   couvre plusieurs compétences se place au rang de la plus avancée. Un test vérifie
   qu'aucun cours n'arrive avant ses prérequis.
5. **Planning** : on remplit chaque semaine avec les heures disponibles, dans l'ordre du parcours ;
   chaque fin de cours est un jalon.

## 5. Évaluation (à faire par le groupe)

1. `python evaluate.py prepare` crée `eval/fiche_notation.csv` (85 cours environ pour 10 profils).
2. Deux personnes, chacune de son côté, mettent 1 (pertinent pour ce profil) ou 0 dans
   `juge_1` et `juge_2`. **Ne pas ouvrir `eval/cle_secrete.csv` avant.**
3. `python evaluate.py score` affiche la precision@5 du moteur et de la baseline, et l'accord
   entre les juges.

Les profils de test sont dans `eval/test_profiles.json` : vous pouvez les modifier avant l'étape 1.

## 6. Limites connues (à dire au jury)

- Le référentiel métiers (`data/jobs.json`) est fait à la main : à comparer avec ESCO.
- 37 % des cours n'ont pas de liste de compétences ; pour certains, le texte se réduit à
  « Module 1, Module 2… », et ils sont alors mal retrouvés.
- Les prérequis entre compétences sont fixés à la main (27 compétences, 20 liens).
- Les durées Coursera sont des estimations de la plateforme.
- Sans historique d'utilisateurs, pas de filtrage collaboratif : le moteur est basé sur le contenu.
>>>>>>> 5951775 (Version finale de SmartLearning AI avec interface moderne)
