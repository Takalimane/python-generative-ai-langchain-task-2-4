from dataclasses import dataclass
import os


@dataclass(frozen=True)
class AppConfig:
    provider: str
    chat_model: str
    embedding_provider: str
    tavily_key: str | None
    openrouter_key: str | None = None
    openai_key: str | None = None
    gemini_key: str | None = None

    @classmethod
    def from_env(cls) -> "AppConfig":
        explicit = os.getenv("AI_PROVIDER")
        if explicit:
            provider = explicit.strip().lower()
        elif os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
            provider = "gemini"
        elif os.getenv("OPENROUTER_API_KEY"):
            provider = "openrouter"
        elif os.getenv("OPENAI_API_KEY"):
            provider = "openai"
        else:
            provider = "gemini"
        if provider not in {"openai", "gemini", "openrouter"}:
            raise ValueError("AI_PROVIDER must be 'gemini', 'openrouter', or 'openai'")
        gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None
        openrouter_key = os.getenv("OPENROUTER_API_KEY") or None
        openai_key = os.getenv("OPENAI_API_KEY") or None
        if gemini_key or openrouter_key:
            default_embeddings = "gemini"
        elif openai_key:
            default_embeddings = "openai"
        else:
            default_embeddings = "local"
        embedding_provider = os.getenv("EMBEDDING_PROVIDER", default_embeddings).strip().lower()
        if embedding_provider not in {"openai", "gemini", "local"}:
            raise ValueError("EMBEDDING_PROVIDER must be 'openai', 'gemini' or 'local'")
        if provider == "openai":
            chat_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        elif provider == "openrouter":
            chat_model = os.getenv("OPENROUTER_MODEL", "openrouter/free")
        else:
            chat_model = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
        return cls(
            provider=provider,
            chat_model=chat_model,
            embedding_provider=embedding_provider,
            tavily_key=os.getenv("TAVILY_API_KEY") or None,
            openrouter_key=openrouter_key,
            openai_key=openai_key,
            gemini_key=gemini_key,
        )
