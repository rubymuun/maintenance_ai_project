from __future__ import annotations


CRITICAL_KEYWORDS = [
    "fumée",
    "brûlé",
    "brule",
    "feu",
    "incendie",
    "explosion",
    "fuite importante",
    "surchauffe",
    "température élevée",
    "danger",
    "bloqué",
    "bloque",
    "cassé",
    "casse",
    "rupture",
    "perte huile",
    "écoulement",
    "claquement",
    "grondement",
    "bruit anormal",
    "odeur de brûlé",
    "odeur de brule",
    "arrêt machine",
    "arret machine",
]

HYDRAULIC_WORDS = [
    "hydraulique",
    "vérin",
    "verin",
    "huile",
    "fuite",
    "pression hydraulique",
    "vanne",
    "pompe",
    "circuit",
]

THERMAL_WORDS = [
    "moteur",
    "chauffe",
    "surchauffe",
    "température",
    "fumée",
    "brûlé",
    "brule",
    "odeur de brûlé",
    "odeur de brule",
]

MECHANICAL_WORDS = [
    "frein",
    "braquage",
    "direction",
    "suspension",
    "roue",
    "pneu",
    "transmission",
    "réducteur",
    "reducteur",
    "claquement",
    "grondement",
    "bruit",
]

ELECTRICAL_WORDS = [
    "capteur",
    "électrique",
    "electrique",
    "défaut électrique",
    "defaut electrique",
    "batterie",
    "câble",
    "cable",
    "alarme",
    "court-circuit",
    "court circuit",
    "signal",
    "sonde",
]

PREVENTIVE_WORDS = [
    "inspection",
    "contrôle",
    "controle",
    "check",
    "préventif",
    "preventif",
    "maintenance préventive",
    "maintenance preventive",
]


def _normalize_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    return text.lower().strip()


def detect_critical_rule(text: str) -> int:
    t = _normalize_text(text)

    # mots critiques directs
    for kw in CRITICAL_KEYWORDS:
        if kw in t:
            return 1

    # règles contextuelles supplémentaires
    if "fuite" in t and any(k in t for k in ["huile", "fuel", "carburant", "hydraulique"]):
        return 1

    if "pression" in t and any(k in t for k in ["alarme", "défaut", "defaut", "capteur", "arrêt", "arret"]):
        return 1

    if "moteur" in t and any(k in t for k in ["fumée", "fumee", "brûlé", "brule", "chauffe", "surchauffe"]):
        return 1

    return 0


def detect_type_panne(text: str) -> str:
    t = _normalize_text(text)

    # priorité capteurs / électrique avant hydraulique
    if any(k in t for k in ELECTRICAL_WORDS):
        return "Électrique / Capteurs"

    if any(k in t for k in HYDRAULIC_WORDS):
        return "Hydraulique"

    if any(k in t for k in THERMAL_WORDS):
        return "Moteur / Thermique"

    if any(k in t for k in MECHANICAL_WORDS):
        return "Mécanique"

    if any(k in t for k in PREVENTIVE_WORDS):
        return "Inspection / Préventif"

    return "Autre"


def detect_cause_probable(text: str, type_panne: str) -> str:
    t = _normalize_text(text)

    if type_panne == "Électrique / Capteurs":
        if "capteur" in t and "pression" in t:
            return "Probable défaut du capteur de pression ou du câblage associé"
        if "alarme" in t:
            return "Probable défaut de capteur, signal d’alarme ou alimentation"
        return "Probable défaut capteur, alimentation ou câblage"

    if type_panne == "Hydraulique":
        if "fuite" in t or "écoulement" in t:
            return "Probable fuite ou défaut d’étanchéité du circuit hydraulique"
        if "pression" in t:
            return "Probable anomalie de pression du circuit hydraulique"
        if "vanne" in t:
            return "Probable défaillance de vanne ou d’organe hydraulique"
        return "Probable défaillance d’un organe hydraulique"

    if type_panne == "Moteur / Thermique":
        if "fumée" in t or "fumee" in t or "brûlé" in t or "brule" in t:
            return "Probable surchauffe moteur ou échauffement anormal"
        if "chauffe" in t or "surchauffe" in t:
            return "Probable élévation anormale de température moteur"
        return "Probable anomalie thermique ou moteur"

    if type_panne == "Mécanique":
        if "bruit" in t or "claquement" in t or "grondement" in t:
            return "Probable usure, desserrage ou choc sur un composant mécanique"
        if "roue" in t or "pneu" in t:
            return "Probable anomalie sur train roulant ou organe mécanique associé"
        return "Probable anomalie mécanique"

    if type_panne == "Inspection / Préventif":
        return "Intervention de contrôle ou maintenance préventive"

    return "Cause probable à confirmer par expert"


def compute_confidence(text: str, critical_flag: int, type_panne: str) -> float:
    t = _normalize_text(text)
    score = 0.35

    if len(t) > 20:
        score += 0.10
    if critical_flag == 1:
        score += 0.20
    if type_panne != "Autre":
        score += 0.20

    keyword_hits = 0
    for kw in CRITICAL_KEYWORDS:
        if kw in t:
            keyword_hits += 1

    score += min(keyword_hits * 0.05, 0.15)

    if "capteur" in t and "pression" in t:
        score += 0.05

    return round(min(score, 0.95), 2)


def compute_danger_level(critical_flag: int, text: str) -> str:
    t = _normalize_text(text)

    if critical_flag == 1 and any(
        k in t for k in ["feu", "incendie", "explosion", "fumée", "fumee", "brûlé", "brule"]
    ):
        return "Très élevé"

    if critical_flag == 1:
        return "Élevé"

    if any(k in t for k in ["bruit", "claquement", "inspection", "controle", "contrôle", "capteur", "pression"]):
        return "Modéré"

    return "Faible"


def build_justification_and_action(text: str, critical_flag: int, type_panne: str) -> tuple[str, str]:
    t = _normalize_text(text)

    if critical_flag == 1:
        justification = "Présence d’indices critiques dans le texte de maintenance."
        prior_action = "Inspection immédiate et escalade maintenance."
    else:
        justification = "Aucun mot-clé critique détecté automatiquement, analyse complémentaire recommandée."
        prior_action = "Planifier vérification technique."

    if type_panne == "Hydraulique":
        action = "Contrôler le circuit hydraulique, les vérins, les vannes et les fuites."
    elif type_panne == "Moteur / Thermique":
        action = "Contrôler moteur, température, odeur de brûlé et signes de surchauffe."
    elif type_panne == "Électrique / Capteurs":
        action = "Contrôler capteurs, alimentation, câblage, signaux et alarmes."
    elif type_panne == "Mécanique":
        action = "Contrôler organes mécaniques, pièces mobiles, jeu et usure."
    elif type_panne == "Inspection / Préventif":
        action = "Planifier inspection préventive et contrôle standard."
    else:
        action = prior_action

    if "fuite" in t or "écoulement" in t:
        justification += " Le texte mentionne une fuite ou un écoulement."
    if "fumée" in t or "fumee" in t or "brûlé" in t or "brule" in t:
        justification += " Le texte mentionne fumée ou brûlé."
    if "claquement" in t or "bruit" in t or "grondement" in t:
        justification += " Le texte mentionne un bruit anormal."
    if "capteur" in t and "pression" in t:
        justification += " Le texte mentionne un capteur de pression, ce qui oriente vers un défaut instrumenté/électrique."

    return justification, action


def analyse_ticket_text(text: str) -> dict:
    critical_flag = detect_critical_rule(text)
    type_panne = detect_type_panne(text)
    priorite = "Critique" if critical_flag == 1 else "À vérifier"
    anomalie = "Oui" if isinstance(text, str) and text.strip() else "Non"

    justification, action = build_justification_and_action(text, critical_flag, type_panne)
    cause_probable = detect_cause_probable(text, type_panne)
    confidence = compute_confidence(text, critical_flag, type_panne)
    danger_level = compute_danger_level(critical_flag, text)

    return {
        "type_panne": type_panne,
        "anomalie": anomalie,
        "priorite": priorite,
        "danger_level": danger_level,
        "confidence_score": confidence,
        "cause_probable": cause_probable,
        "justification": justification,
        "action_recommandee": action,
        "rule_critical_flag": critical_flag,
    }


if __name__ == "__main__":
    test_cases = [
        "fuite importante sur le vérin hydraulique avec bruit anormal",
        "défaut électrique sur capteur pression",
        "inspection préventive mensuelle du système de freinage",
        "moteur chauffe avec fumée et odeur de brûlé",
    ]

    for text in test_cases:
        print("=" * 80)
        print("Ticket :", text)
        print(analyse_ticket_text(text))