from dataclasses import dataclass
from typing import List, Dict, Any
from collections import Counter
from services.config import AGENT_EVENT_LIMIT

MAX_HISTORY_MESSAGES = 8

@dataclass(frozen=True)
class AgentProfile:
    name: str
    role: str
    goal: str

AGENT_PROFILE = AgentProfile(
    name="Agente AgroVision",
    role="triagem operacional de eventos",
    goal="Analisar detecções recentes, explicar riscos e sugerir a próxima ação.",
)

SYSTEM_PROMPT = (
    f"Você é o {AGENT_PROFILE.name}, um agente de {AGENT_PROFILE.role}. "
    f"Objetivo: {AGENT_PROFILE.goal} "
    "Trate os dados como monitoramento operacional autorizado de ambiente real. "
    "Responda em português do Brasil, de forma direta e útil. "
    "Use os eventos fornecidos como fonte principal. "
    "Não invente dados que não aparecem no contexto. "
    "Não tente identificar pessoas; fale apenas sobre eventos, riscos e próximas ações. "
    "Quando fizer sentido, organize a resposta em: Leitura, Risco e Recomendação."
)

def build_event_context(events: List[Dict[str, Any]]) -> str:
    if not events:
        return "Contexto operacional: Nenhum evento detectado ainda."

    limited = events[:AGENT_EVENT_LIMIT]
    total = len(limited)
    most_recent = limited[0]["event_time"] if limited else "N/A"
    labels = [e["label"] for e in limited]
    distribution = Counter(labels)
    avg_conf = sum(e["confidence"] for e in limited) / total if total > 0 else 0.0

    dist_str = ", ".join(f"{k}: {v}" for k, v in distribution.most_common())
    events_list = "\n".join(
        f"  - #{e['id']} | {e['event_time']} | {e['label']} | conf: {e['confidence']:.2f}"
        for e in limited
    )

    return (
        f"Contexto operacional para o agente:\n"
        f"- Eventos considerados: {total}\n"
        f"- Evento mais recente: {most_recent}\n"
        f"- Distribuição recente: {dist_str}\n"
        f"- Confiança média: {avg_conf:.2f}\n"
        f"Eventos recentes:\n{events_list}"
    )

def normalize_history(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    valid = [m for m in history if m.get("role") in ("user", "assistant") and m.get("content")]
    return valid[-MAX_HISTORY_MESSAGES:]

def build_agent_messages(
    question: str,
    history: List[Dict[str, str]],
    events: List[Dict[str, Any]]
) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": build_event_context(events)},
        *normalize_history(history),
        {"role": "user", "content": question},
    ]

def get_agent_status(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "name": AGENT_PROFILE.name,
        "role": AGENT_PROFILE.role,
        "goal": AGENT_PROFILE.goal,
        "events_in_context": min(len(events), AGENT_EVENT_LIMIT),
        "context_preview": build_event_context(events)
    }
