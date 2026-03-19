from __future__ import annotations

import json
import os
from pathlib import Path

from dotenv import load_dotenv

from rules_engine import analyse_ticket_text

try:
    from openai import OpenAI
except Exception:
    OpenAI = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(ENV_PATH)


def build_prompt(ticket_text: str) -> str:
    return f"""
Tu es un assistant de maintenance industrielle.

Analyse le ticket suivant et retourne uniquement un JSON valide avec les clés suivantes :
- type_panne
- anomalie
- priorite
- justification
- action_recommandee

Règles importantes :
- Réponds uniquement avec un objet JSON.
- Ne mets aucun texte avant ou après le JSON.
- La priorité doit être l'une de ces valeurs : "Faible", "À vérifier", "Critique".
- "anomalie" doit être "Oui" ou "Non".

Ticket :
{ticket_text}
""".strip()


def _safe_json_parse(content: str) -> dict:
    try:
        data = json.loads(content)

        return {
            "type_panne": data.get("type_panne", "Inconnu"),
            "anomalie": data.get("anomalie", "Oui"),
            "priorite": data.get("priorite", "À vérifier"),
            "justification": data.get("justification", "Analyse générée par le LLM."),
            "action_recommandee": data.get("action_recommandee", "Analyse manuelle nécessaire"),
        }
    except Exception:
        return {
            "type_panne": "Inconnu",
            "anomalie": "Oui",
            "priorite": "À vérifier",
            "justification": f"Réponse non JSON du modèle : {content[:300]}",
            "action_recommandee": "Analyse manuelle nécessaire",
        }


def analyse_ticket_with_openai(ticket_text: str, model: str = "gpt-4.1-mini") -> dict:
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise ValueError("OPENAI_API_KEY absent du fichier .env")

    if OpenAI is None:
        raise ImportError("Le package openai n'est pas installé.")

    client = OpenAI(api_key=api_key)
    prompt = build_prompt(ticket_text)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Tu réponds uniquement en JSON valide."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
    )

    content = response.choices[0].message.content.strip()
    result = _safe_json_parse(content)
    result["llm_mode"] = "openai"
    return result


def analyse_ticket_with_fallback(ticket_text: str) -> dict:
    result = analyse_ticket_text(ticket_text)
    result["llm_mode"] = "fallback_local"
    return result


def analyse_ticket_llm(ticket_text: str, use_openai: bool = False) -> dict:
    if use_openai:
        try:
            return analyse_ticket_with_openai(ticket_text)
        except Exception as e:
            fallback_result = analyse_ticket_with_fallback(ticket_text)
            fallback_result["justification"] = (
                fallback_result.get("justification", "")
                + f" | Fallback local activé après erreur OpenAI: {str(e)}"
            )
            fallback_result["llm_mode"] = "fallback_local"
            return fallback_result

    result = analyse_ticket_with_fallback(ticket_text)
    result["llm_mode"] = "fallback_local"
    return result


if __name__ == "__main__":
    test_text = "moteur chauffe avec fumée et odeur de brûlé"

    print("=== TEST FALLBACK ===")
    print(analyse_ticket_llm(test_text, use_openai=False))

    print("\n=== TEST OPENAI ===")
    print(analyse_ticket_llm(test_text, use_openai=True))