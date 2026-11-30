"""
La partie IA : transformer un texte en vecteur de nombres (embedding).

Deux textes de même sens donnent des vecteurs proches. On mesure cette proximité
avec la similarité cosinus (1 = même sens, 0 = aucun rapport).

Deux encodeurs possibles, même interface (fit + encode) :
- SentenceEncoder : modèle de langage pré-entraîné (sentence-transformers).
  Il comprend que « SQL queries » et « relational databases » sont proches.
  C'est l'encodeur visé pour la démo.
- TfidfEncoder : méthode statistique sur les mots (TF-IDF). Il ne voit que les
  mots en commun. Sert de secours si sentence-transformers n'est pas installé.

get_encoder() choisit automatiquement le meilleur disponible.
"""
import numpy as np

DEFAULT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"


class SentenceEncoder:
    """Embeddings sémantiques. Modèle multilingue : accepte du français et de l'anglais."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        from sentence_transformers import SentenceTransformer  # import ici : dépendance optionnelle
        self.model = SentenceTransformer(model_name)
        self.name = f"sentence-transformers/{model_name}"

    def fit(self, texts):
        return self  # rien à apprendre : le modèle est déjà entraîné

    def encode(self, texts) -> np.ndarray:
        return self.model.encode(
            list(texts), batch_size=64, show_progress_bar=False, normalize_embeddings=True
        )


class TfidfEncoder:
    """Secours : TF-IDF (Term Frequency - Inverse Document Frequency).
    Un mot pèse lourd s'il est fréquent dans le texte mais rare dans le catalogue."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(
            stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True
        )
        self.name = "tf-idf (secours)"

    def fit(self, texts):
        self.vectorizer.fit(list(texts))
        return self

    def encode(self, texts) -> np.ndarray:
        # TfidfVectorizer normalise déjà chaque vecteur (norme L2)
        return self.vectorizer.transform(list(texts)).toarray().astype(np.float32)


def get_encoder(prefer: str = "auto", model_name: str = DEFAULT_MODEL):
    """prefer = 'auto' (modèle si possible, sinon TF-IDF), 'sentence' ou 'tfidf'."""
    if prefer in ("auto", "sentence"):
        try:
            return SentenceEncoder(model_name)
        except Exception as exc:  # bibliothèque absente ou modèle non téléchargeable
            if prefer == "sentence":
                raise
            print(f"[SmartLearning] Modèle d'embeddings indisponible ({exc.__class__.__name__}), "
                  "utilisation de TF-IDF.")
    return TfidfEncoder()
