import hashlib
import math
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.embeddings import Embeddings

from .config import AppConfig
from .diagnostics import ConfigError, sanitize_key


class LocalHashEmbeddings(Embeddings):
    dimensions: int = 256

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=32).digest()
        vector = [(value - 127.5) / 127.5 for value in digest] + [0.0] * (
            self.dimensions - 32
        )
        for token in re.findall(r"\w+", text.lower()):
            token_hash = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
            vector[int.from_bytes(token_hash, "big") % self.dimensions] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def build_chat_model(config: AppConfig) -> BaseChatModel:
    if config.provider == "openrouter":
        from langchain_openai import ChatOpenAI

        key = sanitize_key(config.openrouter_key)
        if not key:
            raise ConfigError("OpenRouter API key is required")
        if not key.startswith("sk-or-"):
            raise ConfigError("OpenRouter key format is invalid")
        return ChatOpenAI(
            model=config.chat_model,
            temperature=0,
            streaming=True,
            api_key=key,
            base_url="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "https://github.com/Takalimane/python-generative-ai-langchain-task-2-4",
                "X-Title": "Knowledge Studio",
            },
        )

    if config.provider == "openai":
        from langchain_openai import ChatOpenAI

        key = sanitize_key(config.openai_key)
        if not key:
            raise ConfigError("OpenAI API key is required")
        return ChatOpenAI(model=config.chat_model, temperature=0, streaming=True, api_key=key)

    from langchain_google_genai import ChatGoogleGenerativeAI

    key = sanitize_key(config.gemini_key)
    if not key:
        raise ConfigError("Gemini API key is required")
    return ChatGoogleGenerativeAI(
        model=config.chat_model,
        temperature=0,
        streaming=True,
        google_api_key=key,
    )


def build_embeddings(config: AppConfig) -> Embeddings:
    if config.embedding_provider == "openai":
        key = sanitize_key(config.openai_key)
        if key:
            from langchain_openai import OpenAIEmbeddings

            return OpenAIEmbeddings(api_key=key)
        return LocalHashEmbeddings()

    if config.embedding_provider == "gemini":
        key = sanitize_key(config.gemini_key)
        if key:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            return GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001",
                google_api_key=key,
            )
        return LocalHashEmbeddings()

    return LocalHashEmbeddings()
