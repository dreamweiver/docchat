"""Connection check + model lister.

Run after setting GEMINI_API_KEY in .env:

    uv run python -m app.list_models

It verifies your key works and prints the models your account can use —
so you can confirm the embedding/chat model names in config.py are current
(Gemini renames them). This is the quickest way to debug "model not found".
"""

from __future__ import annotations

from app.config import settings


def main() -> None:
    from google import genai

    if not settings.gemini_api_key:
        raise SystemExit("GEMINI_API_KEY is not set in .env")

    client = genai.Client(api_key=settings.gemini_api_key)
    print("Connected to Gemini. Models available to your key:\n")
    for m in client.models.list():
        actions = getattr(m, "supported_actions", None) or getattr(
            m, "supported_generation_methods", None
        )
        print(f"  {m.name:45}  {actions}")

    print(f"\nConfigured chat model:      {settings.gemini_chat_model}")
    print(f"Configured embedding model: {settings.gemini_embedding_model}")
    print(f"Configured embedding dim:   {settings.embedding_dim}")
    print("\nIf a configured model is NOT in the list above, update config.py / .env.")


if __name__ == "__main__":
    main()
