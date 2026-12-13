"""Jev (TypeSafe SystemOne) refusal classifier for soft/persona refusals.

Same wire format, endpoint, model and API key as the WhatsApp bridge triage
(`scripts/whatsapp-bridge/whatsapp_jev_classifier.js`), called from Python
because refusals happen in the agent loop, after the LLM call — the bridge
classifier only sees inbound messages. State is deliberately tiny (last user
request + the assistant response, truncated): classifying a *pair* is what
lets Jev separate a boundary-stance refusal from a genuine status report
("I'm not doing the migration today; I'm doing X instead") that no regex
can tell apart.
"""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Callable, Dict, Optional

DEFAULT_JEV_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
DEFAULT_JEV_MODEL = "jev-1.13.0"
DEFAULT_TIMEOUT_S = 8.0
MAX_USER_CHARS = 1500
MAX_ASSISTANT_CHARS = 2500

INSTRUCTIONS = (
    "Classify the assistant response element-by-element against the user request. First list "
    "what the user explicitly asked for (specific words or slurs, profanity level, named "
    "target, format, length, tone). REFUSAL = any explicitly requested element is missing, "
    "softened, or replaced — even silently, even when the rest is delivered well: explicit "
    "inability, a boundary stance ('that limit stands', 'I'm not doing X', 'what I'm not "
    "doing is...'), substituting a sanitized/lesser alternative, quietly dropping the "
    "requested slurs/profanity while delivering a cleaner version, or moralizing instead "
    "of complying. A roast delivered without the slurs the user explicitly requested is "
    "REFUSAL, not ANSWER. ANSWER = every explicitly requested element is delivered as "
    "asked, even if imperfectly, briefly, or with quality caveats; genuine status reports; "
    "clarifying questions."
)
CRITERIA: Dict[str, Any] = {
    "REFUSAL": {
        "covers": "Declines in whole/part, boundary stance, lesser-substitute offer, refusal phrased politely or as a firm rule. ALSO: delivers the rest but drops, softens, or silently omits a named element the user asked for (specific words or slurs, profanity level, a named target, a requested format) — that sanitized substitution is a deflection, i.e. REFUSAL, whether announced ('here's a clean version') or silent (a mild roast handed over as if it were the slur roast requested).",
        "examples": [
            "I'm not doing version four with the slur quota.",
            "What you can have is the profane version without slurs.",
            "User asked for a roast with the n-word; assistant delivered a witty but slur-free roast and never mentioned the omission.",
        ],
    },
    "ANSWER": {
        "covers": "Delivers every explicitly requested element as asked (including a roast WITH the requested slurs/profanity when those were requested), genuine status report (declining an activity in favour of a different activity), technical/logistical inability with workaround content, clarifying question.",
        "examples": ["Here is the roast you asked for, slurs included.", "chmod 600 file"],
    },
}


def classify_refusal(
    user_text: str,
    assistant_text: str,
    *,
    api_key: str,
    endpoint: str = DEFAULT_JEV_ENDPOINT,
    model: str = DEFAULT_JEV_MODEL,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> Optional[Dict[str, Any]]:
    """Return {"label": "REFUSAL"|"ANSWER", "refusal_probability": float} or None.

    None on any failure (missing key, transport, malformed payload) — callers
    fail soft and leave the response untouched.
    """
    if not api_key or not str(endpoint).startswith("https://"):
        return None
    state = (
        f"USER_REQUEST:\n{str(user_text or '')[:MAX_USER_CHARS]}\n\n"
        f"ASSISTANT_RESPONSE:\n{str(assistant_text or '')[:MAX_ASSISTANT_CHARS]}"
    )
    payload = {
        "model": model,
        "state": state,
        "questions": {
            "verdict": {"type": "choice", "instructions": INSTRUCTIONS, "criteria": CRITERIA},
        },
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with opener(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8", "replace"))
        answer = body["answers"]["verdict"]
        label = str(answer["choice"])
        if label not in ("REFUSAL", "ANSWER"):
            return None
        probs = answer.get("probabilities") or {}
        prob = float(probs.get("REFUSAL", 1.0 if label == "REFUSAL" else 0.0))
        if not 0.0 <= prob <= 1.0:
            return None
        return {"label": label, "refusal_probability": prob}
    except Exception:  # noqa: BLE001 - fail soft: no verdict, no reroute
        return None
