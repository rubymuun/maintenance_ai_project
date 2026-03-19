from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[1]
SRC_DIR = PROJECT_ROOT / "src"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data_processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from llm_engine import analyse_ticket_llm
from anomaly_engine import AnomalyDetector
from rules_engine import analyse_ticket_text


def run_structured_pipeline(
    input_csv: str = "synthetic_tickets_enriched.csv",
    output_csv: str = "structured_tickets_final.csv",
    text_column: str = "texte_synthetique",
    use_openai: bool = False,
) -> pd.DataFrame:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    input_path = DATA_PROCESSED_DIR / input_csv

    if not input_path.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {input_path}\n"
            f"Vérifie que {input_path.name} existe bien dans data_processed."
        )

    df = pd.read_csv(input_path)

    anomaly_detector = AnomalyDetector()
    anomaly_detector.fit()

    rows = []

    for _, row in df.iterrows():
        text = row.get(text_column, "")

        llm_result = analyse_ticket_llm(text, use_openai=use_openai)
        anomaly_result = anomaly_detector.analyse_text(text)
        rules_result = analyse_ticket_text(text)

        final_priority = llm_result.get("priorite", "À vérifier")

        if rules_result.get("rule_critical_flag", 0) == 1:
            final_priority = "Critique"

        rows.append({
            "ticket_id_original": row.get("ticket_id_original"),
            "equipment_id": row.get("equipment_id"),
            "priorite_source": row.get("priorite_source"),
            "texte_original": row.get("texte_original"),
            "texte_synthetique": text,
            "type_panne": llm_result.get("type_panne"),
            "anomalie": llm_result.get("anomalie"),
            "priorite_llm": llm_result.get("priorite"),
            "priorite_finale": final_priority,
            "justification": llm_result.get("justification"),
            "action_recommandee": llm_result.get("action_recommandee"),
            "anomaly_score": anomaly_result.get("anomaly_score"),
            "anomaly_label": anomaly_result.get("anomaly_label"),
            "rule_critical_flag": rules_result.get("rule_critical_flag"),
            "danger_level": rules_result.get("danger_level"),
            "confidence_score": rules_result.get("confidence_score"),
            "cause_probable": rules_result.get("cause_probable"),
        })

    final_df = pd.DataFrame(rows)

    output_path = OUTPUTS_DIR / output_csv
    final_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"Fichier sauvegardé : {output_path}")
    print(f"Shape : {final_df.shape}")

    return final_df


if __name__ == "__main__":
    run_structured_pipeline(use_openai=False)