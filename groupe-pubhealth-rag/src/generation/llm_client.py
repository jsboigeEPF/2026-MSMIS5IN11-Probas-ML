"""Client minimal pour l'API chat completions d'OpenRouter."""

import httpx

from src.config import (
    OPENROUTER_API_KEY,
    OPENROUTER_API_URL,
    OPENROUTER_MODEL,
    OPENROUTER_TIMEOUT_SECONDS,
    OPENROUTER_TEMPERATURE,
)


class LLMClientError(RuntimeError):
    """Erreur de configuration ou d'appel au fournisseur LLM."""


def chat_completion(messages: list[dict[str, str]]) -> str:
    """Envoie des messages à OpenRouter et retourne le texte de la réponse."""
    if not OPENROUTER_API_KEY:
        raise LLMClientError("Variable KEY_OPENROUTER absente ou vide.")
    if not OPENROUTER_MODEL:
        raise LLMClientError("Variable OPENROUTER_MODEL absente ou vide.")

    try:
        response = httpx.post(
            OPENROUTER_API_URL,
            headers={
                "Authorization": f"Bearer {OPENROUTER_API_KEY}",
                "Content-Type": "application/json",
            },
            json={
                "model": OPENROUTER_MODEL,
                "messages": messages,
                "temperature": OPENROUTER_TEMPERATURE,
            },
            timeout=OPENROUTER_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
    except httpx.TimeoutException:
        raise LLMClientError("L'appel OpenRouter a dépassé le délai autorisé.") from None
    except httpx.HTTPStatusError as exc:
        raise LLMClientError(
            f"OpenRouter a répondu avec le statut HTTP {exc.response.status_code}."
        ) from None
    except httpx.RequestError:
        raise LLMClientError("Impossible de joindre OpenRouter.") from None

    try:
        content = response.json()["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError):
        raise LLMClientError("Réponse OpenRouter mal formée ou sans choix.") from None

    if not isinstance(content, str) or not content.strip():
        raise LLMClientError("Réponse OpenRouter vide ou non textuelle.")
    return content.strip()
