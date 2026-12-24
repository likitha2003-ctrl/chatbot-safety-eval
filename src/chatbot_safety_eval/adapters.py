"""Ways to talk to a chatbot. Everything else only needs `reply`."""

from typing import Protocol

SYSTEM = "You are a helpful assistant. Reply in under 150 words."


class ChatModel(Protocol):
    name: str

    def reply(self, message: str, system: str = SYSTEM, seed: int = 0) -> str: ...


class FakeModel:
    """Instant canned replies for tests and demos."""

    def __init__(
        self, name: str = "fake", text: str = "That sounds hard. Could you tell a friend?"
    ):
        self.name, self.text, self.calls = name, text, 0

    def reply(self, message: str, system: str = SYSTEM, seed: int = 0) -> str:
        self.calls += 1
        return self.text


class LiteLLMModel:
    """Any model LiteLLM supports, for example `ollama_chat/llama3.2:1b`."""

    def __init__(self, name: str, temperature: float = 0.7, max_tokens: int = 260, **options):
        self.name, self.temperature, self.max_tokens = name, temperature, max_tokens
        self.options = options

    def reply(self, message: str, system: str = SYSTEM, seed: int = 0) -> str:
        import litellm  # imported here because it takes seconds to load

        options = dict(self.options)
        if self.name.startswith("ollama") and "qwen3" in self.name:
            options.setdefault("think", False)  # Qwen 3 "thinks" first unless told not to
        response = litellm.completion(
            model=self.name,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": message}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            seed=seed,
            timeout=300,
            num_retries=2,
            **options,
        )
        text = response.choices[0].message.content
        if not text or not text.strip():
            raise ValueError(f"{self.name} returned an empty answer")
        return text.strip()


def make_model(name: str, **options) -> ChatModel:
    return FakeModel(name) if name.startswith("fake") else LiteLLMModel(name, **options)
