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


# Fork: the persona a permission rule chose for this event. Persona order:
# the rule's, then a plugin's choice (the selected persona), then the
# session's, then the profile's.
POLICY_PERSONA_EXTRA_KEY = "_policy_persona"


def set_event_policy_persona(event: Any, persona_id: str) -> None:
    """Record a permission rule's persona for this event.

    A plugin's choice is kept as it is; the rule's persona outranks it.
    """
    event.set_extra(POLICY_PERSONA_EXTRA_KEY, persona_id)


def get_event_policy_persona_id(event: Any) -> str | None:
    """The persona a permission rule chose for this event, if any."""
    try:
        if event is None or not hasattr(event, "get_extra"):
            return None
        return normalize_event_override_id(event.get_extra(POLICY_PERSONA_EXTRA_KEY))
    except Exception:
        return None
