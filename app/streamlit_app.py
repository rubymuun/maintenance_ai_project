from __future__ import annotations

import sys
from pathlib import Path
import json
import pandas as pd
import streamlit as st

CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parents[0]
SRC_DIR = PROJECT_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.append(str(SRC_DIR))

from llm_engine import analyse_ticket_llm
from anomaly_engine import AnomalyDetector
from rules_engine import analyse_ticket_text


def make_json_safe(obj):
    if isinstance(obj, dict):
        return {k: make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_json_safe(v) for v in obj]
    if hasattr(obj, "item"):
        try:
            return obj.item()
        except Exception:
            return str(obj)
    return obj


st.set_page_config(page_title="Maintenance AI Assistant", layout="wide")

st.title("Assistant IA de Maintenance Industrielle")
st.write("Classification, détection d’anomalies inhabituelles et priorisation des interventions.")

if "detector" not in st.session_state:
    st.session_state.detector = AnomalyDetector()
    st.session_state.detector.fit()

user_text = st.text_area(
    "Entrez un ticket ou une description de panne :",
    height=180,
    placeholder="Exemple : fuite importante au niveau du vérin hydraulique avec bruit anormal...",
)

use_openai = st.checkbox("Utiliser OpenAI API si disponible", value=False)

if st.button("Analyser le ticket"):
    llm_result = analyse_ticket_llm(user_text, use_openai=use_openai)
    anomaly_result = st.session_state.detector.analyse_text(user_text)
    rules_result = analyse_ticket_text(user_text)

    final_result = {
        "llm_mode": llm_result.get("llm_mode", "fallback_local"),
        "type_panne": llm_result.get("type_panne"),
        "anomalie": llm_result.get("anomalie"),
        "priorite_llm": llm_result.get("priorite"),
        "priorite_finale": "Critique" if rules_result.get("rule_critical_flag", 0) == 1 else llm_result.get("priorite"),
        "anomaly_label": anomaly_result.get("anomaly_label"),
        "anomaly_score": anomaly_result.get("anomaly_score"),
        "danger_level": rules_result.get("danger_level"),
        "confidence_score": rules_result.get("confidence_score"),
        "cause_probable": rules_result.get("cause_probable"),
        "justification": llm_result.get("justification"),
        "action_recommandee": llm_result.get("action_recommandee"),
        "nearest_examples": anomaly_result.get("nearest_examples"),
    }

    safe_final_result = make_json_safe(final_result)

    st.subheader("Résultat structuré")
    st.json(safe_final_result)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("1. Classification")
        st.write(f"**Mode LLM :** {safe_final_result['llm_mode']}")
        st.write(f"**Type de panne :** {safe_final_result['type_panne']}")
        st.write(f"**Cause probable :** {safe_final_result['cause_probable']}")

        st.subheader("2. Détection d’anomalie")
        st.write(f"**Statut anomalie :** {safe_final_result['anomaly_label']}")
        st.write(f"**Score anomalie :** {safe_final_result['anomaly_score']}")

    with col2:
        st.subheader("3. Priorisation")
        st.write(f"**Priorité proposée par le LLM :** {safe_final_result['priorite_llm']}")
        st.write(f"**Priorité finale :** {safe_final_result['priorite_finale']}")
        st.write(f"**Niveau de danger :** {safe_final_result['danger_level']}")
        st.write(f"**Score de confiance :** {safe_final_result['confidence_score']}")

    st.subheader("Décision explicable")
    st.write(f"**Justification :** {safe_final_result['justification']}")
    st.write(f"**Action recommandée :** {safe_final_result['action_recommandee']}")

    st.subheader("Cas historiques les plus proches")
    for i, ex in enumerate(safe_final_result["nearest_examples"], start=1):
        st.write(f"**Cas {i}** — ticket_id={ex.get('ticket_id')} | equipment={ex.get('equipment_id')}")
        st.write(ex.get("texte_final"))

    export_df = pd.DataFrame([safe_final_result])

    st.download_button(
        label="Télécharger résultat CSV",
        data=export_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="analyse_ticket_finale.csv",
        mime="text/csv",
    )

    st.download_button(
        label="Télécharger résultat JSON",
        data=json.dumps(safe_final_result, ensure_ascii=False, indent=2),
        file_name="analyse_ticket_finale.json",
        mime="application/json",
    )