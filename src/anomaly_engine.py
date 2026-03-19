from __future__ import annotations

from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors


class AnomalyDetector:
    def __init__(self, reference_csv: str = "master_text_dataset_enriched.csv", text_column: str = "texte_final"):
        self.project_root = Path(__file__).resolve().parents[1]
        self.data_dir = self.project_root / "data_processed"
        self.reference_path = self.data_dir / reference_csv
        self.text_column = text_column

        self.df_reference = None
        self.vectorizer = None
        self.matrix = None
        self.nn_model = None

    def load_reference_data(self) -> None:
        if not self.reference_path.exists():
            raise FileNotFoundError(
                f"Fichier de référence introuvable : {self.reference_path}\n"
                f"Vérifie que {self.reference_path.name} existe dans data_processed."
            )

        df = pd.read_csv(self.reference_path)

        if self.text_column not in df.columns:
            raise ValueError(
                f"Colonne '{self.text_column}' absente du fichier {self.reference_path.name}."
            )

        df = df.dropna(subset=[self.text_column]).copy()
        df = df[df[self.text_column].astype(str).str.strip() != ""].copy()

        self.df_reference = df

    def fit(self) -> None:
        self.load_reference_data()

        texts = self.df_reference[self.text_column].astype(str).tolist()

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words=None,
            ngram_range=(1, 2),
            max_features=5000
        )

        self.matrix = self.vectorizer.fit_transform(texts)

        self.nn_model = NearestNeighbors(metric="cosine", n_neighbors=3)
        self.nn_model.fit(self.matrix)

    def analyse_text(self, text: str) -> dict:
        if self.nn_model is None or self.vectorizer is None:
            self.fit()

        if not isinstance(text, str) or not text.strip():
            return {
                "anomaly_score": 1.0,
                "anomaly_label": "Inhabituel",
                "nearest_distance": None,
                "nearest_examples": [],
            }

        query_vec = self.vectorizer.transform([text])
        distances, indices = self.nn_model.kneighbors(query_vec)

        nearest_distance = float(distances[0][0])

        nearest_examples = []
        for idx in indices[0]:
            row = self.df_reference.iloc[int(idx)]
            nearest_examples.append({
                "ticket_id": row.get("ticket_id"),
                "equipment_id": row.get("Numéro d'équipement"),
                "texte_final": row.get(self.text_column, "")[:250],
            })

        # plus la distance cosine est grande, plus c'est inhabituel
        anomaly_score = round(nearest_distance, 3)

        if anomaly_score >= 0.90:
            anomaly_label = "Très inhabituel"
        elif anomaly_score >= 0.75:
            anomaly_label = "Inhabituel"
        else:
            anomaly_label = "Plutôt connu"

        return {
            "anomaly_score": anomaly_score,
            "anomaly_label": anomaly_label,
            "nearest_distance": nearest_distance,
            "nearest_examples": nearest_examples,
        }


if __name__ == "__main__":
    detector = AnomalyDetector()
    result = detector.analyse_text("fuite importante sur le vérin hydraulique avec bruit anormal")
    print(result)