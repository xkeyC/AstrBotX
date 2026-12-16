from __future__ import annotations

from typing import Any

SELECTED_PERSONA_EXTRA_KEY = "selected_persona"
SELECTED_PROVIDER_EXTRA_KEY = "selected_provider"
SELECTED_MODEL_EXTRA_KEY = "selected_model"


def normalize_event_override_id(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = value.strip()
    return normalized or None


def get_event_selected_persona_id(event: Any) -> str | None:
    try:
        if event is None or not hasattr(event, "get_extra"):
            return None
        return normalize_event_override_id(event.get_extra(SELECTED_PERSONA_EXTRA_KEY))
    except Exception:
        return None


# Fork: the persona a permission rule chose for this event. It outranks the
# session's persona, which a plugin's choice does not.
POLICY_PERSONA_EXTRA_KEY = "_policy_persona"


def set_event_policy_persona(event: Any, persona_id: str) -> None:
    """Select a permission rule's persona for this event."""
    event.set_selected_persona(persona_id)
    event.set_extra(POLICY_PERSONA_EXTRA_KEY, persona_id)


def get_event_policy_persona_id(event: Any) -> str | None:
    """The permission rule's persona, while it is still the event's choice."""
    selected = get_event_selected_persona_id(event)
    try:
        policy = normalize_event_override_id(event.get_extra(POLICY_PERSONA_EXTRA_KEY))
    except Exception:
        return None
    return policy if policy is not None and policy == selected else None
