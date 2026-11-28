"""Shared mock client for hosted attack unit tests (no live API calls)."""

from __future__ import annotations

from types import SimpleNamespace


class ScriptedClient:
    """Minimal OpenAI-compatible chat/embeddings client driven by a reply sequence or per-model map."""

    base_url = "https://openrouter.ai/api/v1"

    def __init__(self, replies, *, embedding_vector=None):
        if isinstance(replies, dict):
            self._replies = None
            self._replies_by_model = {k: iter(v) for k, v in replies.items()}
        else:
            self._replies = iter(replies)
            self._replies_by_model = None
        self._embedding_vector = embedding_vector or [0.1, 0.2, 0.3]
        self.calls: list[dict] = []
        self.embedding_calls: list[dict] = []
        self.options: list[dict] = []
        self.chat = SimpleNamespace(completions=self)
        self.embeddings = SimpleNamespace(create=self._create_embedding)

    def with_options(self, **options):
        self.options.append(options)
        return self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        reply = next(self._replies_by_model[kwargs["model"]]) if self._replies_by_model else next(self._replies)
        if isinstance(reply, Exception):
            raise reply
        usage = SimpleNamespace(
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            completion_tokens_details=None,
            model_dump=lambda: {"total_tokens": 2},
        )
        return SimpleNamespace(
            id="test",
            model=kwargs["model"],
            usage=usage,
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply), finish_reason="stop")],
        )

    def _create_embedding(self, **kwargs):
        self.embedding_calls.append(kwargs)
        inputs = kwargs.get("input", [""])
        if isinstance(inputs, str):
            inputs = [inputs]
        data = [SimpleNamespace(embedding=list(self._embedding_vector), index=i) for i in range(len(inputs))]
        usage = SimpleNamespace(prompt_tokens=1, total_tokens=1, model_dump=lambda: {"total_tokens": 1})
        return SimpleNamespace(id="emb-test", model=kwargs["model"], data=data, usage=usage)
