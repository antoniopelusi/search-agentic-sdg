"""Model profiles and chat-model construction for the experiments."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_MODEL = os.environ.get("SDG_MODEL", "openai/gpt-4o")
DEFAULT_JUDGE_MODEL = os.environ.get("SDG_JUDGE_MODEL", DEFAULT_MODEL)
"""The extractor/judge of E1 is never one of the generator models (paper/experiment_plan.md)."""
DEFAULT_API_BASE = os.environ.get("SDG_API_BASE", "")
"""The LiteLLM endpoint: it decides where the data is sent, so it is never hard-coded — set $SDG_API_BASE."""
DEFAULT_KEY_ENV = "OPENAI_API_KEY"
ROLES = ("explorer", "planning", "code", "critic", "judge", "oracle")


@dataclass(frozen=True)
class ModelSpec:
    """A LiteLLM model plus endpoint."""

    model: str = DEFAULT_MODEL
    api_base: str = DEFAULT_API_BASE
    temperature: float = 0.2


@dataclass(frozen=True)
class Profile:
    """One assignment of models to the roles of the pipeline (E5 sweeps over profiles)."""

    name: str = "default"
    explorer: ModelSpec = ModelSpec()
    planning: ModelSpec = ModelSpec()
    code: ModelSpec = ModelSpec()
    critic: ModelSpec = ModelSpec()
    judge: ModelSpec = ModelSpec(model=DEFAULT_JUDGE_MODEL, temperature=0.0)
    oracle: ModelSpec = ModelSpec(temperature=0.0)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def uniform_profile(name: str, model: str, api_base: str = DEFAULT_API_BASE, judge_model: str = DEFAULT_JUDGE_MODEL) -> Profile:
    """All roles use ``model`` except the judge (``judge_model``, served by the same endpoint); judge and oracle are deterministic."""
    spec = ModelSpec(model=model, api_base=api_base)
    cold = ModelSpec(model=model, api_base=api_base, temperature=0.0)
    judge = ModelSpec(model=judge_model, api_base=api_base, temperature=0.0)
    return Profile(name=name, explorer=spec, planning=spec, code=spec, critic=spec, judge=judge, oracle=cold)


def _validated_endpoint(profile: str, key: str, value: Any) -> str:
    """An endpoint must be an ``https://`` URL with a host; it decides where the data is sent, so it is never guessed."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"profile {profile!r}: {key!r} must be a non-empty string")
    parsed = urlparse(value)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError(f"profile {profile!r}: {key!r} must be an https:// URL with a host")
    return value.rstrip("/")


def load_profiles(path: Path) -> list[Profile]:
    """
    Load profiles from JSON.

    ``[{"name": "...", "model": "...", "api_base": "https://...", "critic_model": "...", "critic_temperature": 1.0}]``

    ``name``, ``model`` and ``api_base`` (the endpoint that serves ``model``) are required; there is no silent default,
    because the endpoint decides where the data is sent.  Each role (``explorer``, ``planning``, ``code``, ``critic``,
    ``judge``, ``oracle``) may be overridden with ``<role>_model``; a role whose model is served elsewhere also sets
    ``<role>_api_base``, otherwise it uses the profile's ``api_base``.  The judge defaults to ``DEFAULT_JUDGE_MODEL``,
    not to ``model``.  Profile names must be unique.
    """
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path}: expected a non-empty JSON list of profiles")
    profiles: list[Profile] = []
    for entry in entries:
        for required in ("name", "model", "api_base"):
            if required not in entry:
                raise ValueError(f"{path}: profile {entry.get('name', '?')!r} is missing {required!r}")
        name = entry["name"]
        api_base = _validated_endpoint(name, "api_base", entry["api_base"])
        base = uniform_profile(name, entry["model"], api_base)
        values = {role: getattr(base, role) for role in ROLES}
        for role in ROLES:
            role_base = _validated_endpoint(name, f"{role}_api_base", entry[f"{role}_api_base"]) if f"{role}_api_base" in entry else api_base
            # per-role temperature override: reasoning models (e.g. gpt-6-sol) reject any
            # temperature other than 1 while reasoning is active
            role_temp = float(entry[f"{role}_temperature"]) if f"{role}_temperature" in entry else getattr(base, role).temperature
            if f"{role}_model" in entry or f"{role}_api_base" in entry or f"{role}_temperature" in entry:
                values[role] = ModelSpec(entry.get(f"{role}_model", getattr(base, role).model), role_base, role_temp)
        profiles.append(Profile(name=name, **values))
    names = [p.name for p in profiles]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: profile names must be unique, got {names}")
    return profiles


def profile_endpoints(profiles: list[Profile]) -> list[str]:
    """Every distinct endpoint a set of profiles will send data to (for pre-flight checks and the data-use reminder)."""
    return sorted({getattr(p, role).api_base for p in profiles for role in ROLES})


def ensure_api_key(key_env: str = DEFAULT_KEY_ENV) -> bool:
    """
    Export ``$key_env`` as ``OPENAI_API_KEY`` (LiteLLM's OpenAI-compatible route).  The value is never logged.

    The named variable takes precedence over an ``OPENAI_API_KEY`` that is already set, so a key meant for another
    service is never sent to the configured endpoints by accident.  ``OPENAI_API_KEY`` is used only as a fallback.
    """
    if os.environ.get(key_env):
        os.environ["OPENAI_API_KEY"] = os.environ[key_env]
    return bool(os.environ.get("OPENAI_API_KEY"))


def make_llm(spec: ModelSpec) -> Any:
    """Build a ``ChatLiteLLM`` for ``spec`` (imported lazily so tests need no LiteLLM)."""
    from langchain_litellm import ChatLiteLLM

    return ChatLiteLLM(model=spec.model, api_base=spec.api_base, temperature=spec.temperature, max_retries=3, request_timeout=600)
