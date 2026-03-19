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


def main(use_openai: bool = False):
    input_path = DATA_PROCESSED_DIR / "new_test_tickets.csv"
    output_path = OUTPUTS_DIR / "new_test_tickets_results.csv"

    df = pd.read_csv(input_path)

    detector = AnomalyDetector()
    detector.fit()

    rows = []

    for _, row in df.iterrows():
        text = row["ticket_text"]

        llm_result = analyse_ticket_llm(text, use_openai=use_openai)
        anomaly_result = detector.analyse_text(text)
        rules_result = analyse_ticket_text(text)

        final_priority = "Critique" if rules_result.get("rule_critical_flag", 0) == 1 else llm_result.get("priorite")

        rows.append({
            "ticket_text": text,
            "llm_mode": llm_result.get("llm_mode"),
            "type_panne": llm_result.get("type_panne"),
            "anomalie": llm_result.get("anomalie"),
            "priorite_llm": llm_result.get("priorite"),
            "priorite_finale": final_priority,
            "anomaly_label": anomaly_result.get("anomaly_label"),
            "anomaly_score": anomaly_result.get("anomaly_score"),
            "danger_level": rules_result.get("danger_level"),
            "confidence_score": rules_result.get("confidence_score"),
            "cause_probable": rules_result.get("cause_probable"),
            "justification": llm_result.get("justification"),
            "action_recommandee": llm_result.get("action_recommandee"),
        })

    result_df = pd.DataFrame(rows)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("Résultats sauvegardés :", output_path)
    print(result_df)


if __name__ == "__main__":
    main(use_openai=False)