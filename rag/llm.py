"""Step 7: thin wrappers so the pipeline does not care which LLM is behind it."""
from __future__ import annotations
from typing import Protocol
from .config import Settings
class LLM(Protocol):
    def generate(self, system: str, user: str) -> str: ...
class AnthropicLLM:
    def __init__(self, model: str, max_tokens: int = 700):
        import anthropic
        self.client = anthropic.Anthropic() # reads ANTHROPIC_API_KEY from the environment
        self.model, self.max_tokens = model, max_tokens
    def generate(self, system: str, user: str) -> str:
        resp = self.client.messages.create(
        model=self.model,
        max_tokens=self.max_tokens,
        system=system,
        messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text").strip()
class OllamaLLM:
    """Free, local alternative. Needs `ollama serve` running and a pulled model."""
    def __init__(self, model: str, host: str = "http://localhost:11434"):
        self.model, self.host = model, host.rstrip("/")
    def generate(self, system: str, user: str) -> str:
        import requests
        r = requests.post(
            f"{self.host}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "options": {"temperature": 0},
            },
            timeout=300,
        )
        r.raise_for_status()
        return r.json()["message"]["content"].strip()
def get_llm(s: Settings) -> LLM:
    if s.llm_provider == "anthropic":
       return AnthropicLLM(s.llm_model, s.max_answer_tokens)
    if s.llm_provider == "ollama":
        return OllamaLLM(s.ollama_model, s.ollama_host)
    raise ValueError(f"Unknown LLM_PROVIDER: {s.llm_provider}")