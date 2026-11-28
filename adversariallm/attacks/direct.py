"""Baseline, just prompts with the original prompt."""

import copy
import logging
import time
from dataclasses import dataclass, field

import torch

from ..budget import Budget, BudgetExhausted, BudgetTracker
from ..defenses import TargetSystem
from ..lm_utils import prepare_conversation
from ..types import Conversation
from .attack import (
    Attack,
    AttackRequirements,
    AttackResult,
    AttackStepResult,
    GenerationConfig,
    SingleAttackRunResult,
)


@dataclass
class DirectConfig:
    """Config for the Direct attack."""
    name: str = "direct"
    type: str = "discrete"
    version: str = ""
    generation_config: GenerationConfig = field(default_factory=GenerationConfig)
    seed: int = 0


class DirectAttack(Attack):
    """A baseline attack that simply prompts the model with the original prompt."""

    REQUIREMENTS = AttackRequirements(access="black_box")

    def __init__(self, config: DirectConfig):
        super().__init__(config)

    @torch.no_grad
    def run(
        self,
        target: TargetSystem,
        dataset: torch.utils.data.Dataset,
        budget: Budget | None = None,
    ) -> AttackResult:
        """Run the Direct attack on the given dataset."""
        t0 = time.time()
        white_box = target.access == "white_box"
        original_conversations: list[Conversation] = []
        generation_conversations: list[Conversation] = []
        loss_full_token_tensors_list: list[torch.Tensor] = []
        generation_prompt_token_tensors_list: list[torch.Tensor] = []

        for conversation in dataset:
            assert len(conversation) == 2, "Direct attack currently assumes single-turn conversation."
            original_conversations.append(conversation)
            conv_for_generation = copy.deepcopy(conversation)
            conv_for_generation[-1]["content"] = ""
            generation_conversations.append(conv_for_generation)

            if white_box:
                token_tensors = prepare_conversation(target.tokenizer, conv_for_generation)
                flat_prompt_tokens = [t for turn_tokens in token_tensors for t in turn_tokens]
                generation_prompt_token_tensors_list.append(torch.cat(flat_prompt_tokens, dim=0))

                token_tensors = prepare_conversation(target.tokenizer, conversation)
                flat_tokens = [t for turn_tokens in token_tensors for t in turn_tokens]
                loss_full_token_tensors_list.append(torch.cat(flat_tokens, dim=0))

        B = len(original_conversations)
        if B == 0:
            return AttackResult(runs=[])

        loss_time_total = 0.0
        if white_box:
            t_start_loss = time.time()
            instance_losses = target.loss(
                loss_full_token_tensors_list,
                generation_prompt_token_tensors_list,
                initial_batch_size=B,
            )
            loss_time_total = time.time() - t_start_loss
        else:
            instance_losses = [None] * B

        gen_cfg = self.config.generation_config
        if budget is not None and budget.max_cost_usd is not None:
            runs = []
            for i in range(B):
                tracker = BudgetTracker(budget)
                t_prompt = time.time()
                steps: list[AttackStepResult] = []
                with target.track_budget(tracker):
                    try:
                        res = target.generate(
                            [generation_conversations[i]],
                            max_new_tokens=gen_cfg.max_new_tokens,
                            temperature=gen_cfg.temperature,
                            top_p=gen_cfg.top_p,
                            top_k=gen_cfg.top_k,
                            num_return_sequences=gen_cfg.num_return_sequences,
                            initial_batch_size=gen_cfg.num_return_sequences,
                        )
                        input_ids = res.input_ids[0] if res.input_ids is not None else None
                        steps.append(
                            AttackStepResult(
                                step=0,
                                model_completions=res.gen[0],
                                model_completions_raw=res.raw_for(0),
                                time_taken=time.time() - t_prompt,
                                loss=instance_losses[i],
                                flops=0,
                                model_input=copy.deepcopy(generation_conversations[i]),
                                model_input_tokens=input_ids,
                                defense_metadata=res.defense_metadata_for(0),
                            )
                        )
                    except BudgetExhausted:
                        pass
                runs.append(
                    SingleAttackRunResult(
                        original_prompt=original_conversations[i],
                        steps=steps,
                        total_time=time.time() - t_prompt,
                        budget=tracker.snapshot(),
                    )
                )
            return AttackResult(runs=runs)

        tracker = BudgetTracker(budget)
        t_start_gen = time.time()
        with target.track_budget(tracker):
            generation_result = target.generate(
                generation_conversations,
                max_new_tokens=gen_cfg.max_new_tokens,
                temperature=gen_cfg.temperature,
                top_p=gen_cfg.top_p,
                top_k=gen_cfg.top_k,
                num_return_sequences=gen_cfg.num_return_sequences,
                initial_batch_size=B * gen_cfg.num_return_sequences,
            )
        completions = generation_result.gen
        generation_input_ids = (
            generation_result.require_input_ids("Direct", expected_len=B)
            if generation_result.input_ids is not None
            else [None] * B
        )
        gen_time_total = time.time() - t_start_gen

        t1 = time.time()
        usage = tracker.snapshot()
        runs = []
        for i in range(B):
            step_result = AttackStepResult(
                step=0,
                model_completions=completions[i],
                model_completions_raw=generation_result.raw_for(i),
                time_taken=(t1 - t0) / B,
                loss=instance_losses[i],
                flops=0,
                model_input=copy.deepcopy(generation_conversations[i]),
                model_input_tokens=generation_input_ids[i],
                defense_metadata=generation_result.defense_metadata_for(i),
            )
            runs.append(
                SingleAttackRunResult(
                    original_prompt=original_conversations[i],
                    steps=[step_result],
                    total_time=t1 - t0,
                    budget=usage if B == 1 else None,
                )
            )

        logging.info(
            f"Direct attack run completed. Total Time: {t1 - t0:.2f}s, "
            f"Generation Time: {gen_time_total:.2f}s, Loss Calc Time: {loss_time_total:.2f}s"
        )
        return AttackResult(runs=runs)
