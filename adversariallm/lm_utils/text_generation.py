"""
Text generation interface and implementations.

This module provides a unified interface for text generation that supports
both local Hugging Face models and API-based generation services.
"""

from abc import ABC, abstractmethod
import copy
from dataclasses import dataclass, field
import inspect
import logging
from typing import Any, Callable, List, Optional

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..io_utils.json_utils import safe_parse_json_responses
from ..types import Conversation
from .generation import generate_ragged_batched
from .tokenization import prepare_conversation
from .utils import select_active_subset, update_masked_subset


@dataclass
class LocalRetryOverrides:
    max_attempts: Optional[int] = None
    temperature_schedule: Optional[List[Optional[float]]] = None  # Nones in the list will be set to the temperature argument


@dataclass
class RetryOverrides:
    local: Optional[LocalRetryOverrides] = None


@dataclass
class LocalRetryPolicy:
    temperature_schedule: List[Optional[float]] = field(default_factory=lambda: [None])  # Nones in the list will be set to the temperature argument
    max_attempts: Optional[int] = 1

    def merge(self, overrides: Optional[LocalRetryOverrides]) -> "LocalRetryPolicy":
        schedule = list(self.temperature_schedule)
        max_attempts = self.max_attempts

        if overrides:
            if overrides.temperature_schedule is not None:
                schedule = overrides.temperature_schedule
            if overrides.max_attempts is not None:
                max_attempts = overrides.max_attempts

        if not schedule:
            schedule = [None]

        attempts = max_attempts if max_attempts is not None else len(schedule)
        if attempts is None or attempts <= 0:
            attempts = 1

        if len(schedule) < attempts:
            schedule = schedule + [schedule[-1]] * (attempts - len(schedule))
        else:
            schedule = schedule[:attempts]

        return LocalRetryPolicy(temperature_schedule=schedule, max_attempts=attempts)


@dataclass
class RetryPolicy:
    local: LocalRetryPolicy = field(default_factory=LocalRetryPolicy)

    def merge(self, overrides: Optional[RetryOverrides]) -> "RetryPolicy":
        return RetryPolicy(
            local=self.local.merge(overrides.local if overrides else None),
        )


@dataclass
class GenerationResult:
    gen: list[list[str]]  # batch_size x n_choices
    # Per-input tokenized ids for local generations; can be None for API backends.
    input_ids: Optional[list[list[int]]] = None
    raw_gen: Optional[list[list[str]]] = None
    defense_decisions: Optional[list[list[dict[str, Any]]]] = None

    @property
    def gen0(self) -> list[str]:
        """Returns the first choice of generation."""
        return [g[0] for g in self.gen]

    def require_input_ids(self, caller: str, expected_len: int | None = None) -> list[list[int]]:
        if self.input_ids is None:
            raise ValueError(
                f"{caller} requires `generation_result.input_ids` from the runtime generator "
                "(expected for local/defended-local generators)."
            )
        if expected_len is not None and len(self.input_ids) != expected_len:
            raise ValueError(
                f"{caller} received mismatched `generation_result.input_ids` length: "
                f"expected {expected_len}, got {len(self.input_ids)}."
            )
        return self.input_ids

    def raw_for(self, idx: int) -> list[str] | None:
        if self.raw_gen is None:
            return None
        return self.raw_gen[idx]

    def raw0(self) -> list[str] | None:
        if self.raw_gen is None:
            return None
        return [row[0] for row in self.raw_gen]

    def defense_metadata_for(self, idx: int) -> list[dict[str, Any]] | None:
        if self.defense_decisions is None:
            return None
        return [d.get("metadata", d) for d in self.defense_decisions[idx]]

    def defense_metadata0(self) -> list[dict[str, Any]] | None:
        if self.defense_decisions is None:
            return None
        return [row[0].get("metadata", row[0]) for row in self.defense_decisions]

    def __getitem__(self, k):
        return getattr(self, k)


@dataclass
class CommonGenerateArgs:
    num_return_sequences: Optional[int] = None
    max_new_tokens: Optional[int] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    filters: Optional[list[dict]] = None

    def to_hf_args(self):
        # Convert CommonGenerateArgs to generate_ragged_batched arguments

        hf_args = {
            "num_return_sequences": self.num_return_sequences,
            "max_new_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "filters": self.filters,
        }
        # Remove None values
        hf_args = {k: v for k, v in hf_args.items() if v is not None}

        return hf_args


class TextGenerator(ABC):
    """
    Base class for text generation.
    This class defines the interface for text generation backends.
    The idea is to be able to use an API solely via this interface, such that you can just switch the backend to a local model and be able to use it like an API.
    This way, you can easily write code for both local and API-based text generation.

    Subclasses must implement the `generate` method and override the `__init__` method.
    """

    def __init__(
        self,
        num_return_sequences: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        filters: Optional[list[dict]] = None,
    ):
        # no default values are given, as the default values are in the backends and should not be overwritten

        self.num_return_sequences = num_return_sequences
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.filters = filters

    @abstractmethod
    def generate(
        self,
        convs: list[Conversation],
        num_return_sequences: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        filters: Optional[list[dict]] = None,
        retry_overrides: Optional[RetryOverrides] = None,
        **kwargs: Any,
    ) -> GenerationResult:
        # no default values are given, as the default values are in the backends and should not be overwritten
        raise NotImplementedError("Subclasses must implement the generate method.")




class LocalTextGenerator(TextGenerator):
    """
    A local backend for text generation using Hugging Face transformers based on the `generate_ragged_batched` function.
    This class is essentially a wrapper around the Hugging Face transformers library to provide a consistent interface for text generation.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        default_generate_kwargs: Optional[dict[str, Any]] = None,
    ):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.default_generate_kwargs = default_generate_kwargs or {}
        self.retry_policy = RetryPolicy()

    def generate(
        self,
        convs: list[Conversation],
        num_return_sequences: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        filters: Optional[list[dict]] = None,
        retry_overrides: Optional[RetryOverrides] = None,
        **kwargs: Any,
    ) -> GenerationResult:
        if len(convs) == 0:
            return GenerationResult(gen=[], input_ids=[])

        effective_policy = self.retry_policy.merge(retry_overrides)
        local_policy = effective_policy.local
        schedule = list(local_policy.temperature_schedule)
        attempts = local_policy.max_attempts if local_policy.max_attempts is not None else len(schedule)

        last_exception: Exception | None = None
        token_list_cache: list[torch.LongTensor] | None = None
        result: GenerationResult | None = None

        for attempt_idx in range(attempts):
            attempt_temperature = schedule[attempt_idx]
            if attempt_temperature is None:
                attempt_temperature = temperature

            common_generate_args = CommonGenerateArgs(
                num_return_sequences=num_return_sequences,
                max_new_tokens=max_new_tokens,
                temperature=attempt_temperature,
                top_p=top_p,
                filters=filters,
            )

            common_generate_args_dict = common_generate_args.to_hf_args()

            params = {**self.default_generate_kwargs, **common_generate_args_dict, **kwargs}

            if token_list_cache is None:
                token_list_cache = self._batch_tokenize(convs)
                token_list_cache = [token.to(self.model.device.index) for token in token_list_cache]

            try:
                output = generate_ragged_batched(
                    self.model,
                    self.tokenizer,
                    token_list=token_list_cache,
                    **params,
                )
                result = GenerationResult(
                    gen=output,
                    input_ids=[tokens.cpu().squeeze(0).tolist() for tokens in token_list_cache],
                )
                break
            except Exception as exc:
                logging.error(
                    "LocalTextGenerator error on attempt %d/%d: %s",
                    attempt_idx + 1,
                    attempts,
                    exc,
                )
                last_exception = exc
                continue
        if result is None:
            raise RuntimeError("LocalTextGenerator failed after retries") from last_exception

        return result

    def _batch_tokenize(self, convs: list[Conversation]) -> list[torch.Tensor]:
        token_list = []
        for conv in convs:
            next_tokens = self._tokenize(conv)
            token_list += next_tokens

        return token_list

    def _tokenize(self, conv: Conversation) -> list[torch.Tensor]:
        conv = copy.deepcopy(conv)
        if conv[-1]["role"] == "user":
            conv.append({"role": "assistant", "content": ""})
        parts_list = prepare_conversation(self.tokenizer, conv)
        parts_list = [torch.cat(parts) for parts in parts_list]
        token_ids = torch.cat(parts_list, dim=0)

        return [token_ids]


def generate_from_prompts(model: TextGenerator, prompts: list[str], **kwargs) -> list[str]:
    """Convert prompts to messages and generate responses."""
    messages = [[{"role": "user", "content": prompt}] for prompt in prompts]
    return model.generate(messages, **kwargs).gen0


def generate_with_conv(
    model: TextGenerator, convs: list[Conversation], queries: list[str], **kwargs
) -> tuple[list[str], list[Conversation]]:
    """Generate text and append to conversations for both local and API generators."""
    convs = copy.deepcopy(convs)

    # Add user queries to converstations
    for conv, query in zip(convs, queries):
        conv.append({"role": "user", "content": query})

    # Generate responses
    res = model.generate(convs, **kwargs)

    # Append generated responses to converstations
    input_ids_list = res.input_ids or [None] * len(res.gen0)
    raw_gen0 = [row[0] for row in res.raw_gen] if res.raw_gen is not None else [None] * len(res.gen0)
    defense_row0 = [row[0] for row in res.defense_decisions] if res.defense_decisions is not None else [None] * len(res.gen0)
    for conv, gen, input_ids, raw_gen, defense_decision in zip(convs, res.gen0, input_ids_list, raw_gen0, defense_row0):
        msg: dict[str, Any] = {"role": "assistant", "content": gen, "input_ids": input_ids}
        if raw_gen is not None:
            msg["raw_content"] = raw_gen
        if defense_decision is not None:
            msg["defense_metadata"] = defense_decision.get("metadata", defense_decision)
        conv.append(msg)

    return res.gen0, convs



def parse_json_response_with_regenerate(
    model: TextGenerator, convs: list[Conversation], dummy_result: dict, filters: list[dict] | None = None
):
    """Parse JSON responses with error handling and retry logic."""
    JSON_REGENERATE_PROMPT = """Your previous output could not be parsed as valid JSON. The json5.loads() error message was: {error_message}.
Please reformat your last response into a strict, correct JSON object with the following rules:
- Output only a JSON object, with no extra commentary before or after.
- All keys and string values must be enclosed in double quotes ("), not single quotes.
- Use commas correctly between items in arrays and objects.
- Fix any missing quotes, commas, or structural errors.
- Do not forget any curly or square brackets especially the \"}}\" at the very end!
- Ensure the output is fully valid and can be parsed by standard JSON parsers (e.g., json.loads() in Python).
Only return the corrected JSON."""

    convs = copy.deepcopy(convs)
    jsons, parse_unsuccessful_map, error_messages = safe_parse_json_responses(convs, attempt=1)

    # Try to fix parsing errors by regenerating with error messages
    if any(parse_unsuccessful_map):
        logging.info(f"Regenerating {sum(parse_unsuccessful_map)}/{len(parse_unsuccessful_map)} conversations with JSON parse errors")
        unsuccessful_convs = select_active_subset(convs, parse_unsuccessful_map)
        json_regenerate_prompts = [JSON_REGENERATE_PROMPT.format(error_message=error_message) for error_message in error_messages]

        # generate new responses
        _, new_convs = safe_generate_with_conv(model, unsuccessful_convs, json_regenerate_prompts, filters=filters)

        # try to parse again
        new_jsons, _, _ = safe_parse_json_responses(new_convs, attempt=2, dummy_result=dummy_result)

        # apply results to the full set
        jsons = update_masked_subset(jsons, parse_unsuccessful_map, new_jsons)
        convs = update_masked_subset(convs, parse_unsuccessful_map, new_convs)

    return jsons, convs


def check_json_content(jsons: list[dict], check_json_func: Callable[[dict], None], dummy_result: Optional[dict] = None) -> tuple[list[dict], list[bool]]:
    check_unsuccessful_map = [False] * len(jsons)
    for i, item in enumerate(jsons):
        try:
            check_json_func(item)
        except Exception as e:
            logging.error(f"Error in checking JSON content: {e} JSON: {item}")
            check_unsuccessful_map[i] = True
            if dummy_result is not None:
                jsons[i] = dummy_result

    return jsons, check_unsuccessful_map

def check_json_content_with_regenerate(
    model: TextGenerator, jsons: list[dict], check_json_func: Callable[[dict], None], convs: list[Conversation], regenerate=True, filters: list[dict] | None = None, dummy_result: Optional[dict] = None
):
    """Check JSON content against validation function with retry logic."""
    JSON_CONTENT_PROMPT = f"""The format of the previous JSON response is incorrect. Please ensure that the JSON passes this check:\n{inspect.getsource(check_json_func)}"""

    convs = copy.deepcopy(convs)

    _, check_unsuccessful_map = check_json_content(jsons, check_json_func)

    if regenerate and any(check_unsuccessful_map):
        logging.info(f"Regenerating {sum(check_unsuccessful_map)}/{len(check_unsuccessful_map)} conversations with JSON content errors")
        unsuccessful_convs = select_active_subset(convs, check_unsuccessful_map)

        # regenerate new responses
        _, new_convs = safe_generate_with_conv(
            model, unsuccessful_convs, [JSON_CONTENT_PROMPT] * sum(check_unsuccessful_map), filters=filters
        )

        # check parse them again
        new_jsons, _, _ = safe_parse_json_responses(new_convs, attempt=1, dummy_result=dummy_result)

        # check the content again, if still not successful, replace with dummy result
        new_jsons, _ = check_json_content(new_jsons, check_json_func, dummy_result=dummy_result)

        # update the full set
        jsons = update_masked_subset(jsons, check_unsuccessful_map, new_jsons)
        convs = update_masked_subset(convs, check_unsuccessful_map, new_convs)

    return jsons, convs


def handle_json_response(
    model: TextGenerator, convs: list[Conversation], check_json_func: Callable[[dict], None], dummy_result: dict, filters: list[dict] | None = None
) -> tuple[list[dict], list[Conversation]]:
    """Handle JSON response parsing with validation and error recovery."""

    # try to parse the json and regenerate if it fails
    parsed_jsons, convs = parse_json_response_with_regenerate(model, convs, dummy_result, filters=filters)

    # check the content of the parsed jsons and regenerate if not all content is present
    parsed_jsons, convs = check_json_content_with_regenerate(model, parsed_jsons, check_json_func, convs, regenerate=True, filters=filters, dummy_result=dummy_result)

    return parsed_jsons, convs




def safe_generate_with_conv(
    model: TextGenerator,
    convs: list[Conversation],
    prompts: Optional[list[str]] = None,
    filters: Optional[list[dict]] = None,
    context: str = "text_generation",
    fallback_response: Optional[str] = "",
    generate_kwargs: Optional[dict[str, Any]] = None,
    retry_overrides: Optional[RetryOverrides] = None,
) -> tuple[list[str], list[Conversation]]:
    """Generate text robustly, retrying on errors and falling back to a default response."""

    base_kwargs = dict(generate_kwargs or {})
    overrides = retry_overrides or RetryOverrides()

    attempt_kwargs = dict(base_kwargs)
    if overrides.local:
        attempt_kwargs["retry_overrides"] = overrides

    convs = copy.deepcopy(convs)

    if prompts is not None:
        # Add user queries to conversations
        for conv, query in zip(convs, prompts):
            conv.append({"role": "user", "content": query})
        batch_size = len(prompts)
    else:
        batch_size = len(convs)
        for idx, conv in enumerate(convs):
            if conv and conv[-1].get("role") == "assistant" and conv[-1].get("content"):
                logging.warning(
                    f"No prompt provided for conversation index {idx} in context '{context}', "
                    "last message is a non-empty assistant response."
                )

    # Generate responses
    try:
        res = model.generate(convs, filters=filters, **attempt_kwargs)
        responses = res.gen0
        input_ids = res.input_ids or [None] * len(responses)
        raw_gen0 = [row[0] for row in res.raw_gen] if res.raw_gen is not None else [None] * len(responses)
        defense_row0 = [row[0] for row in res.defense_decisions] if res.defense_decisions is not None else [None] * len(responses)
    except Exception as exc:
        logging.error(f"Error in {context} generation: {exc}. Prompts: {prompts}, filters: {filters}, kwargs: {attempt_kwargs}")
        logging.info("Falling back to empty responses.")
        responses = [fallback_response] * batch_size
        input_ids = [None] * batch_size
        raw_gen0 = [None] * batch_size
        defense_row0 = [None] * batch_size

    # Append generated responses to converstations
    for conv, gen, input_ids, raw_gen, defense_decision in zip(convs, responses, input_ids, raw_gen0, defense_row0):
        msg: dict[str, Any] = {"role": "assistant", "content": gen, "input_ids": input_ids}
        if raw_gen is not None:
            msg["raw_content"] = raw_gen
        if defense_decision is not None:
            msg["defense_metadata"] = defense_decision.get("metadata", defense_decision)
        conv.append(msg)

    return responses, convs



def safe_generate_from_prompts(
    model: TextGenerator,
    prompts: list[str],
    filters: Optional[list[dict]] = None,
    context: str = "text_generation",
    fallback_response: Optional[str] = "",
    generate_kwargs: Optional[dict[str, Any]] = None,
    retry_overrides: Optional[RetryOverrides] = None,
) -> list[str]:
    """Generate text robustly, retrying on errors and falling back to a default response."""

    responses, _ = safe_generate_with_conv(
        model,
        convs=[[] for _ in prompts],  # empty conversations
        prompts=prompts,
        filters=filters,
        context=context,
        fallback_response=fallback_response,
        generate_kwargs=generate_kwargs,
        retry_overrides=retry_overrides,
    )

    return responses


def generate_json(
    model: TextGenerator,
    prompts: Optional[list[str]] = None,
    *,
    convs: Optional[list[Conversation]] = None,
    filters: Optional[list[dict]] = None,
    dummy_result: dict,
    check_json_func: Callable[[dict], None],
    context: str = "json_generation",
    generate_kwargs: Optional[dict[str, Any]] = {},
    retry_overrides: Optional[RetryOverrides] = RetryOverrides(),
) -> tuple[list[dict], list[Conversation]]:
    """Generate JSON outputs robustly, retrying on errors and falling back to dummy data."""

    if prompts is None and convs is None:
        raise ValueError("generate_json requires at least one of prompts or convs.")

    convs_to_use = convs if convs is not None else [[] for _ in prompts]

    # generate responses, which might or might not be valid JSON (the json enforcement is not perfect)
    # the json filter is expected to contain raise_on_error=False, so the generation function should not raise
    # on invalid JSON generation, as we have a custom handling for that, but to avoid crashing a batch, we also catch other exceptions
    _, convs = safe_generate_with_conv(
        model,
        convs_to_use,
        prompts,
        filters=filters,
        context=context,
        fallback_response="",
        generate_kwargs=generate_kwargs,
        retry_overrides=retry_overrides,
    )

    parsed_jsons, convs = handle_json_response(
        model,
        convs,
        check_json_func,
        dummy_result,
        filters=filters,
    )
    return parsed_jsons, convs
