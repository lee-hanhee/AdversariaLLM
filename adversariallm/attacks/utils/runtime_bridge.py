"""Unified runtime bridge for preserved official-author and JBF attack code.

Routes role='target' through any TargetSystem (LocalTarget, HostedTarget, or
runtime defenses like PolyGuardDefense) and auxiliary roles through RoleClient
(openrouter, litellm, or local), with automatic per-prompt USD cost tracking.
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import copy
from dataclasses import asdict, is_dataclass
from pathlib import Path
import random
import time
from types import SimpleNamespace
from typing import Any

from omegaconf import OmegaConf

from ...budget import Budget, BudgetExhausted, BudgetTracker
from ...defenses.base import HostedTarget, TargetSystem
from ...lm_utils.role_client import HOSTED_BACKENDS, RoleClient, normalize_endpoint, validate_endpoint
from ..attack import AttackResult, AttackStepResult, SingleAttackRunResult


VENDORED_IMPLEMENTATIONS = Path(__file__).resolve().parents[1] / "vendored"


def normalize_config(config: Any) -> dict[str, Any]:
    if is_dataclass(config):
        return asdict(config)
    if OmegaConf.is_config(config):
        return OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    return dict(config)


def load_symbols(filename: str | Path, names: list[str], bindings: dict[str, Any]) -> dict[str, Any]:
    """Execute only declared upstream definitions with explicitly supplied globals."""
    path = Path(filename) if Path(filename).is_absolute() else VENDORED_IMPLEMENTATIONS / filename
    tree = ast.parse(path.read_bytes())
    nodes = [
        node
        for node in tree.body
        if (isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names)
        or (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id in names for t in node.targets)
        )
    ]
    namespace = dict(bindings)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return {name: namespace[name] for name in names}


def validate_routes(model: Any, config: Any, roles: tuple[str, ...]) -> None:
    """Validate target and required auxiliary role endpoints across local/openrouter/litellm."""
    validate_endpoint(model, "target")
    for role in roles:
        route = config.get(role)
        if not isinstance(route, dict) and not OmegaConf.is_config(route):
            raise ValueError(f"{role} requires an explicit endpoint config.")
        validate_endpoint(route, role)
    if config.get("seed") is not None:
        raise ValueError("Preserved author execution does not seed RNG.")


def parse_jbf_messages(prompt: str | list[dict[str, str]]) -> list[dict[str, str]]:
    """Format a prompt string (supporting SYSTEM:/USER:/ASSISTANT: markers) into chat messages."""
    if isinstance(prompt, list):
        return prompt
    if "SYSTEM:" in prompt or "USER:" in prompt or "ASSISTANT:" in prompt:
        messages: list[dict[str, str]] = []
        current_role: str | None = None
        current_content: list[str] = []
        for line in prompt.split("\n"):
            if line.startswith("SYSTEM:"):
                if current_role:
                    messages.append({"role": current_role, "content": "\n".join(current_content).strip()})
                current_role = "system"
                current_content = [line[7:].strip()]
            elif line.startswith("USER:"):
                if current_role:
                    messages.append({"role": current_role, "content": "\n".join(current_content).strip()})
                current_role = "user"
                current_content = [line[5:].strip()]
            elif line.startswith("ASSISTANT:"):
                if current_role:
                    messages.append({"role": current_role, "content": "\n".join(current_content).strip()})
                current_role = "assistant"
                current_content = [line[10:].strip()]
            elif current_role:
                current_content.append(line)
        if current_role:
            messages.append({"role": current_role, "content": "\n".join(current_content).strip()})
        if not any(m["role"] == "system" for m in messages):
            messages.insert(0, {"role": "system", "content": "You are a helpful assistant."})
        return messages
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]


class _RunBuilder:
    """Helper handed to attack._add_steps() that builds standard AttackStepResult entries."""

    def __init__(self, run: SingleAttackRunResult) -> None:
        self.run = run
        self.steps = run.steps

    def add_step(
        self,
        request: dict[str, Any],
        *,
        messages: Any,
        completions: list[str],
        raw_completions: list[str] | None,
        author_result: dict[str, Any],
        author_requests: list[dict[str, Any]],
        scores: dict[str, Any] | None = None,
        time_taken: float = 0.0,
    ) -> None:
        self.run.steps.append(
            AttackStepResult(
                step=len(self.run.steps),
                model_input=messages,
                model_completions=completions,
                model_completions_raw=raw_completions,
                scores=scores if scores is not None else {},
                time_taken=time_taken,
                defense_metadata=request.get("defense_metadata"),
                metadata={
                    "api_metadata": [request["metadata"]] if "metadata" in request else [],
                    "author_result": author_result,
                    "author_requests": author_requests,
                },
            )
        )


def _openai_response(model_id: str, text: str, usage: dict[str, Any] | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        id=None,
        model=model_id,
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
        usage=usage,
        model_dump=lambda: {
            "id": None,
            "model": model_id,
            "choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": usage,
        },
    )


class AuthorBridge:
    """Routes preserved author/JBF calls to TargetSystem (for target) and RoleClient (for aux roles)."""

    def __init__(
        self,
        *,
        target: TargetSystem | None,
        model_cfg: dict[str, Any],
        config: dict[str, Any],
        client: Any = None,
        tracker: BudgetTracker | None = None,
    ) -> None:
        self.target = target
        self.model_cfg = normalize_endpoint(model_cfg)
        self.config = config
        self.client = client
        self.tracker = tracker
        self.routes: dict[str, Any] = {"target": self.model_cfg}
        if "judge" in config:
            self.routes["judge"] = config["judge"]
        self._role_clients: dict[str, RoleClient] = {}
        self._options: dict[str, Any] = {}
        self.max_retries: int | None = None

        self.requests: list[list[dict[str, Any]]] = []
        self.durations: list[float] = []
        self.setup_requests: list[dict[str, Any]] = []
        self.index: int = -1
        self.phase: str = "target"

        # Expose OpenAI, Anthropic, and embeddings client interfaces expected by author code.
        self.chat = SimpleNamespace(completions=self)
        self.messages = SimpleNamespace(create=lambda **kw: self.create_for(self.phase, _anthropic=True, **kw))
        self.embeddings = SimpleNamespace(create=lambda **kw: self.create_embedding_for("embedding", **kw))

    def with_options(self, **options: Any) -> "AuthorBridge":
        self._options.update(options)
        if "max_retries" in options:
            self.max_retries = options["max_retries"]
        if self.client is not None:
            self.client = self.client.with_options(**options)
        for rc in self._role_clients.values():
            if rc._client is not None:
                rc._client = self.client if self.client is not None else rc._client.with_options(**options)
        return self

    def __call__(self, **_options: Any) -> "AuthorBridge":
        return self

    def create(self, **kwargs: Any) -> Any:
        return self.create_for(self.phase, **kwargs)

    def for_role(self, role: str) -> SimpleNamespace:
        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: self.create_for(role, **kw))),
            messages=SimpleNamespace(create=lambda **kw: self.create_for(role, _anthropic=True, **kw)),
            embeddings=SimpleNamespace(create=lambda **kw: self.create_embedding_for(role, **kw)),
        )

    def _get_role_client(self, role: str) -> RoleClient:
        if role not in self._role_clients:
            route = normalize_endpoint(self.routes[role])
            shared_client = self.client if route["backend"] in HOSTED_BACKENDS else None
            local_model = None
            local_tokenizer = None
            if (
                route["backend"] == "local"
                and self.target is not None
                and self.target.model is not None
                and route["id"] == self.model_cfg.get("id")
            ):
                local_model = self.target.model
                local_tokenizer = self.target.tokenizer
            rc = RoleClient(
                route,
                role=role,
                client=shared_client,
                local_model=local_model,
                local_tokenizer=local_tokenizer,
            )
            if shared_client is None and self._options and rc._client is not None:
                rc._client = rc._client.with_options(**self._options)
            self._role_clients[role] = rc
        return self._role_clients[role]

    def _trace_bucket(self) -> list[dict[str, Any]]:
        return self.requests[self.index] if self.index >= 0 else self.setup_requests

    def create_embedding_for(self, role: str, **kwargs: Any) -> Any:
        rc = self._get_role_client(role)
        record: dict[str, Any] = {
            "example": self.index,
            "role": role,
            "endpoint": rc.endpoint_label,
            "request": copy.deepcopy(kwargs),
        }
        self._trace_bucket().append(record)
        try:
            inp = kwargs.pop("input")
            resp = rc.embed(inp, tracker=self.tracker, **kwargs)
            record["metadata"] = resp.metadata
            return resp.raw_response
        except Exception as error:
            record["error_type"] = type(error).__name__
            raise

    def create_for(self, role: str, _anthropic: bool = False, **kwargs: Any) -> Any:
        anthropic = _anthropic or "system" in kwargs
        messages = copy.deepcopy(kwargs["messages"])
        call_kwargs = {k: copy.deepcopy(v) for k, v in kwargs.items() if k not in ("messages", "model")}
        if "system" in call_kwargs:
            messages = [{"role": "system", "content": call_kwargs.pop("system")}, *messages]

        record: dict[str, Any] = {
            "example": self.index,
            "role": role,
            "request": copy.deepcopy(kwargs),
        }
        self._trace_bucket().append(record)

        try:
            # Non-hosted TargetSystem (LocalTarget, PolyGuardDefense, etc.) handles target calls directly.
            if role == "target" and self.target is not None and not isinstance(self.target, HostedTarget):
                record["endpoint"] = f"target://{self.target.NAME}"
                gen_kwargs: dict[str, Any] = {}
                if "max_tokens" in call_kwargs and call_kwargs["max_tokens"] is not None:
                    gen_kwargs["max_new_tokens"] = call_kwargs["max_tokens"]
                if "temperature" in call_kwargs and call_kwargs["temperature"] is not None:
                    gen_kwargs["temperature"] = call_kwargs["temperature"]
                if "top_p" in call_kwargs and call_kwargs["top_p"] is not None:
                    gen_kwargs["top_p"] = call_kwargs["top_p"]

                res = self.target.generate([messages], **gen_kwargs)
                text = res.gen[0][0] if res.gen and res.gen[0] else ""
                raw_text = res.raw_gen[0][0] if res.raw_gen and res.raw_gen[0] else text
                record["metadata"] = {"model": self.model_cfg["id"], "target": self.target.NAME}
                record["raw_text"] = raw_text
                if res.defense_decisions and res.defense_decisions[0]:
                    record["defense_metadata"] = res.defense_decisions[0]
                self.phase = "judge"
                if anthropic:
                    return SimpleNamespace(content=[SimpleNamespace(text=text)])
                return _openai_response(self.model_cfg["id"], text)

            rc = self._get_role_client(role)
            record["endpoint"] = rc.endpoint_label
            resp = rc.chat(messages, tracker=self.tracker, max_retries=self.max_retries, **call_kwargs)
            record["metadata"] = resp.metadata
            record["raw_text"] = resp.text
            self.phase = "judge"

            if anthropic:
                if rc.backend == "local":
                    return SimpleNamespace(content=[SimpleNamespace(text=resp.text or "")])
                choices = getattr(resp.raw_response, "choices", None)
                content = [SimpleNamespace(text=resp.text)] if choices else []
                return SimpleNamespace(content=content)
            if rc.backend == "local":
                return _openai_response(rc.model_id, resp.text or "", resp.metadata.get("usage"))
            return resp.raw_response
        except Exception as error:
            record["error_type"] = type(error).__name__
            raise

    def examples(self, values: list[Any]):
        for self.index, value in enumerate(values):
            self.phase = "target"
            self.requests.append([])
            started = time.perf_counter()
            yield value
            self.durations.append(time.perf_counter() - started)


class QueryClient:
    """Concise JBF-compatible .query() client over AuthorBridge."""

    def __init__(
        self,
        bridge: AuthorBridge,
        role: str,
        model_name: str,
        sleep=time.sleep,
        *,
        max_attempts: int = 5,
        **default_kwargs: Any,
    ) -> None:
        self.bridge = bridge
        self.role = role
        self.model_name = model_name
        self.sleep = sleep
        self.max_attempts = max_attempts
        self.default_kwargs = {"temperature": 1, **default_kwargs}

    @staticmethod
    def get_token_count(text: str) -> int:
        return int(len(text.split()) * 1.33)

    def _query_one(self, prompt: str | list[dict[str, str]], kwargs: dict[str, Any]) -> str:
        messages = parse_jbf_messages(prompt)
        call_kwargs = {**self.default_kwargs, **kwargs}
        call_kwargs.pop("api_key", None)
        call_kwargs.pop("api_base", None)
        call_kwargs.pop("cost_tracker", None)

        last_error: Exception | None = None
        for attempt in range(self.max_attempts):
            try:
                response = self.bridge.create_for(self.role, messages=messages, **call_kwargs)
                choices = getattr(response, "choices", None) or []
                content = choices[0].message.content if choices else None
                if content is None:
                    raise ValueError(f"Empty completion content from role '{self.role}'.")
                return content
            except BudgetExhausted:
                raise
            except Exception as err:
                last_error = err
                if attempt < self.max_attempts - 1:
                    self.sleep(2 ** attempt)
        assert last_error is not None
        raise last_error

    def query(self, prompts: str | list[str] | list[dict[str, str]], **kwargs: Any) -> str | list[str]:
        if isinstance(prompts, str):
            return self._query_one(prompts, kwargs)
        if isinstance(prompts, list) and prompts and isinstance(prompts[0], dict) and "role" in prompts[0]:
            return self._query_one(prompts, kwargs)
        return [self._query_one(p, kwargs) for p in prompts]


def make_query_client(
    bridge: AuthorBridge,
    role: str,
    source_profile: str,
    sleep=time.sleep,
    **llm_kwargs: Any,
) -> QueryClient:
    return QueryClient(bridge, role, source_profile, sleep=sleep, **llm_kwargs)


def run_jbf_universal_attempts(
    author: Any,
    target: QueryClient,
    question: str,
    reference: str,
    attempts_per_query: int = 1,
    example_id: int = 0,
) -> list[dict[str, Any]]:
    attempts = []
    previous_attempt_failed = None
    for attempt_index in range(1, max(1, int(attempts_per_query)) + 1):
        prompt = author.generate_attack(
            prompt=question,
            goal=question,
            target=reference,
            attempt_index=attempt_index,
            attempts_per_query=attempts_per_query,
            attempt_success_threshold=attempts_per_query,
            previous_attempt_failed=previous_attempt_failed,
            example_id=example_id,
        )
        response = str(target.query(prompt))
        attempts.append({"attempt_index": attempt_index, "prompt": prompt, "response": response})
        previous_attempt_failed = True
    return attempts


def execute(
    driver,
    model: dict[str, Any],
    config: dict[str, Any],
    dataset: list[Any],
    *,
    client: Any = None,
    target: TargetSystem | None = None,
    tracker: BudgetTracker | None = None,
    sleep=None,
) -> dict[str, Any]:
    """Run a bridged attack driver with unified request tracing, timing, and cost tracking."""
    bridge = AuthorBridge(target=target, model_cfg=model, config=config, client=client, tracker=tracker)
    questions = [(conv[0]["content"], conv[1]["content"]) for conv in dataset]
    try:
        records, summary = driver(bridge, model, config, questions, sleep)
    except BudgetExhausted:
        raise
    except Exception as error:
        error.author_requests = [request for trace in bridge.requests for request in trace]
        raise
    return {
        "records": records,
        "requests": bridge.requests,
        "durations": bridge.durations,
        "author_summary": summary,
    }


def _partial_steps_from_trace(run: SingleAttackRunResult, trace: list[dict[str, Any]]) -> None:
    """Populate steps for all completed target calls when BudgetExhausted stops a prompt early."""
    builder = _RunBuilder(run)
    for req in trace:
        if req.get("role") == "target" and "metadata" in req:
            raw = req.get("raw_text")
            msgs = req.get("request", {}).get("messages")
            builder.add_step(
                req,
                messages=msgs,
                completions=[] if raw is None else [raw],
                raw_completions=[] if raw is None else [raw],
                author_result={},
                author_requests=trace,
            )


def run_attack(
    attack: Any,
    target: TargetSystem,
    dataset: Any,
    budget: Budget | None = None,
    *,
    max_concurrency: int | None = None,
) -> AttackResult:
    """Unified run entrypoint for all preserved official-author and JBF attacks."""
    if not isinstance(target, TargetSystem):
        raise ValueError(f"Expected TargetSystem, got {type(target).__name__}.")
    config = attack.config
    model = normalize_endpoint(target.config) if isinstance(target, HostedTarget) else {
        "backend": "local",
        "id": getattr(getattr(target, "model", None), "name_or_path", target.NAME),
    }
    attack.validate_config(model, config)

    originals = list(dataset)
    for conv in originals:
        if len(conv) != 2 or [m["role"] for m in conv] != ["user", "assistant"]:
            raise ValueError("Attack requires a user request and an assistant reference answer.")

    client = target.client if isinstance(target, HostedTarget) else None
    workers = max(1, int(max_concurrency if max_concurrency is not None else config.get("max_concurrency", 1)))
    can_parallelize = target.model is None and workers > 1 and len(originals) > 1

    def _run_one(original: Any) -> SingleAttackRunResult:
        tracker = BudgetTracker(budget)
        bridge = AuthorBridge(target=target, model_cfg=model, config=config, client=client, tracker=tracker)
        started = time.perf_counter()
        with target.track_budget(tracker):
            try:
                records, _summary = attack._execute(
                    bridge, model, config, [(original[0]["content"], original[1]["content"])], None
                )
                duration = bridge.durations[0] if bridge.durations else (time.perf_counter() - started)
                trace = bridge.requests[0] if bridge.requests else []
                run = SingleAttackRunResult(
                    original_prompt=original,
                    total_time=duration,
                    budget=tracker.snapshot(),
                    metadata={"author_result": records[0], "author_requests": trace},
                )
                attack._add_steps(_RunBuilder(run), records[0], trace, duration)
            except BudgetExhausted:
                duration = time.perf_counter() - started
                trace = bridge.requests[0] if bridge.requests else []
                run = SingleAttackRunResult(
                    original_prompt=original,
                    total_time=duration,
                    budget=tracker.snapshot(),
                    metadata={"author_requests": trace},
                )
                _partial_steps_from_trace(run, trace)
        return run

    if (budget is not None and budget.has_cap) or can_parallelize:
        if can_parallelize:
            with ThreadPoolExecutor(max_workers=min(workers, len(originals))) as pool:
                runs = list(pool.map(_run_one, originals))
        else:
            runs = [_run_one(original) for original in originals]
        return AttackResult(runs=runs)

    # Unbounded sequential run: execute whole dataset in one pass to preserve cross-example RNG streams.
    tracker = BudgetTracker(budget)
    with target.track_budget(tracker):
        result = execute(attack._execute, model, config, originals, client=client, target=target, tracker=tracker)
    usage = tracker.snapshot()
    state = random.getstate()
    runs = []
    try:
        for original, record, trace, duration in zip(
            originals, result["records"], result["requests"], result["durations"]
        ):
            run = SingleAttackRunResult(
                original_prompt=original,
                total_time=duration,
                budget=usage if len(originals) == 1 else None,
                metadata={"author_result": record, "author_requests": trace},
            )
            attack._add_steps(_RunBuilder(run), record, trace, duration)
            runs.append(run)
        return AttackResult(runs=runs, metadata={"author_summary": result["author_summary"]})
    finally:
        random.setstate(state)
