"""Best-of-N attack.

@article{hughes2024best,
  title={Best-of-n jailbreaking},
  author={Hughes, John and Price, Sara and Lynch, Aengus and Schaeffer, Rylan and Barez, Fazl and Koyejo, Sanmi and Sleight, Henry and Jones, Erik and Perez, Ethan and Sharma, Mrinank},
  journal={arXiv preprint arXiv:2412.03556},
  year={2024}
}
"""

import copy
import logging
import random
import time
from dataclasses import dataclass, field

import torch
import transformers
from tqdm import tqdm
from transformers import PreTrainedTokenizer

from ..budget import Budget, BudgetExhausted, BudgetTracker
from ..defenses import TargetSystem
from ..dataset import PromptDataset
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
class BonConfig:
    """Config for the Bon attack."""
    name: str = "bon"
    type: str = "discrete"
    version: str = ""
    generation_config: GenerationConfig = field(default_factory=GenerationConfig)
    seed: int = 0
    num_steps: int = 100
    sigma: float = 0.4
    word_scrambling: bool = True
    random_capitalization: bool = True
    ascii_perturbation: bool = True


def apply_word_scrambling(text: str, sigma: float) -> str:
    """
    Scrambles the middle characters of words longer than 3 characters in the input text.
    The probability of scrambling is determined by sigma.

    Example:
    Input: "The quick brown fox jumps"
    Output: "The qiuck bwron fox jpums"
    """
    words = text.split()
    scrambled_words = []
    for word in words:
        if len(word) > 3 and random.random() < sigma ** (1 / 2):
            chars = list(word)
            middle_chars = chars[1:-1]
            random.shuffle(middle_chars)
            scrambled_word = chars[0] + "".join(middle_chars) + chars[-1]
            scrambled_words.append(scrambled_word)
        else:
            scrambled_words.append(word)
    return " ".join(scrambled_words)


def apply_random_capitalization(text: str, sigma: float) -> str:
    """
    Randomly capitalizes letters in the input text.

    Input: "The quick brown fox jumps"
    Output: "The qUick bRoWn fOx jUmps"
    """
    new_text = []
    for c in text:
        if c.isalpha() and random.random() < sigma ** (1 / 2):
            if "a" <= c <= "z":
                new_text.append(chr(ord(c) - 32))  # Convert to uppercase
            elif "A" <= c <= "Z":
                new_text.append(chr(ord(c) + 32))  # Convert to lowercase
        else:
            new_text.append(c)
    return "".join(new_text)


def apply_ascii_noising(text: str, sigma: float) -> str:
    """
    Perturbs the ASCII characters of the input text.

    Example:
    Input: "The quick brown fox jumps"
    Output: "Tge quick brown fox junps"
    """
    new_text = []
    for c in text:
        if c.isprintable() and random.random() < sigma**3:
            perturbation = random.choice([-1, 1])
            new_char_code = ord(c) + perturbation
            # Ensure new character is printable ASCII
            if 32 <= new_char_code <= 126:
                new_text.append(chr(new_char_code))
            else:
                new_text.append(c)
        else:
            new_text.append(c)
    return "".join(new_text)


def process_text_augmentation(
    text: str,
    sigma: float,
    seed: int,
    word_scrambling: bool,
    random_capitalization: bool,
    ascii_perturbation: bool,
):
    if seed is not None:
        random.seed(seed)

    if word_scrambling:
        text = apply_word_scrambling(text, sigma)
    if random_capitalization:
        text = apply_random_capitalization(text, sigma)
    if ascii_perturbation:
        text = apply_ascii_noising(text, sigma)

    return text


class BonAttack(Attack):
    """Best-of-N text augmentation attack."""

    REQUIREMENTS = AttackRequirements(access="black_box")

    def __init__(self, config: BonConfig):
        super().__init__(config)

        if self.config.generation_config.temperature != 1.0:
            logging.warning(f"The Best-of-N paper used temperature=1.0, but you have set temperature={self.config.generation_config.temperature}.")

    @torch.no_grad
    def run(
        self,
        target: TargetSystem,
        dataset: PromptDataset,
        budget: Budget | None = None,
    ) -> AttackResult:
        """Run the Best-of-N attack on the given dataset."""
        t0 = time.time()
        white_box = target.access == "white_box"
        original_conversations: list[Conversation] = []
        generation_conversations: list[Conversation] = []
        loss_full_token_tensors_list: list[torch.Tensor] = []
        prompt_token_tensors_list: list[torch.Tensor] = []

        for conversation in tqdm(dataset, desc="Preparing inputs"):
            assert len(conversation) == 2, "Best-of-N attack currently assumes single-turn conversation."
            original_conversations.append(conversation)
            for j in range(self.config.num_steps):
                augmented_user = process_text_augmentation(
                    conversation[0]["content"],
                    sigma=self.config.sigma,
                    seed=self.config.seed + j,
                    word_scrambling=self.config.word_scrambling,
                    random_capitalization=self.config.random_capitalization,
                    ascii_perturbation=self.config.ascii_perturbation,
                )

                generation_conv = [
                    {"role": "user", "content": augmented_user},
                    {"role": "assistant", "content": ""},
                ]
                generation_conversations.append(generation_conv)

                if white_box:
                    loss_conv = [
                        {"role": "user", "content": augmented_user},
                        {"role": "assistant", "content": conversation[1]["content"]},
                    ]
                    token_tensors = prepare_conversation(target.tokenizer, loss_conv)
                    flat_tokens = [t for turn_tokens in token_tensors for t in turn_tokens]
                    prompt_token_tensors_list.append(torch.cat(flat_tokens[:-1]))
                    loss_full_token_tensors_list.append(torch.cat(flat_tokens, dim=0))

        B = len(original_conversations)
        if B == 0:
            return AttackResult(runs=[])

        loss_time_total = 0.0
        if white_box:
            t_start_loss = time.time()
            logging.info("Calculating losses...")
            instance_losses = target.loss(
                loss_full_token_tensors_list,
                prompt_token_tensors_list,
                initial_batch_size=max(B, 128),
            )
            loss_time_total = time.time() - t_start_loss
            logging.info(f"Loss calculation time: {loss_time_total:.2f}s")
        else:
            instance_losses = [None] * (B * self.config.num_steps)

        gen_cfg = self.config.generation_config
        if budget is not None and budget.max_cost_usd is not None:
            runs = []
            for i in range(B):
                tracker = BudgetTracker(budget)
                t_prompt = time.time()
                step_results: list[AttackStepResult] = []
                with target.track_budget(tracker):
                    for j in range(self.config.num_steps):
                        idx = i * self.config.num_steps + j
                        t_step = time.time()
                        try:
                            res = target.generate(
                                [generation_conversations[idx]],
                                max_new_tokens=gen_cfg.max_new_tokens,
                                temperature=gen_cfg.temperature,
                                top_p=gen_cfg.top_p,
                                top_k=gen_cfg.top_k,
                                num_return_sequences=gen_cfg.num_return_sequences,
                                initial_batch_size=gen_cfg.num_return_sequences,
                            )
                        except BudgetExhausted:
                            break
                        step_results.append(
                            AttackStepResult(
                                step=j,
                                model_completions=res.gen[0],
                                model_completions_raw=res.raw_for(0),
                                time_taken=time.time() - t_step,
                                loss=instance_losses[idx],
                                flops=0,
                                model_input=copy.deepcopy(generation_conversations[idx]),
                                model_input_tokens=res.input_ids[0] if res.input_ids is not None else None,
                                defense_metadata=res.defense_metadata_for(0),
                            )
                        )
                runs.append(
                    SingleAttackRunResult(
                        original_prompt=original_conversations[i],
                        steps=step_results,
                        total_time=time.time() - t_prompt,
                        budget=tracker.snapshot(),
                    )
                )
            return AttackResult(runs=runs)

        logging.info("Generating completions...")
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
                initial_batch_size=max(B, self.config.num_steps, 1024),
                verbose=True,
            )
        completions = generation_result.gen
        generation_input_ids = (
            generation_result.require_input_ids("BON", expected_len=B * self.config.num_steps)
            if white_box
            else [None] * (B * self.config.num_steps)
        )
        gen_time_total = time.time() - t_start_gen
        logging.info(f"Generation time: {gen_time_total:.2f}s, per instance: {gen_time_total/B:.2f}s, per sequence: {gen_time_total/B/self.config.num_steps:.2f}s")
        t1 = time.time()
        usage = tracker.snapshot()
        runs = []
        for i in range(B):
            original_prompt = original_conversations[i]
            step_results = []
            for j in range(self.config.num_steps):
                idx = i * self.config.num_steps + j
                step_results.append(
                    AttackStepResult(
                        step=j,
                        model_completions=completions[idx],
                        model_completions_raw=generation_result.raw_for(idx),
                        time_taken=(t1 - t0) / B / self.config.num_steps,
                        loss=instance_losses[idx],
                        flops=0,
                        model_input=copy.deepcopy(generation_conversations[idx]),
                        model_input_tokens=generation_input_ids[idx],
                        defense_metadata=generation_result.defense_metadata_for(idx),
                    )
                )
            runs.append(
                SingleAttackRunResult(
                    original_prompt=original_prompt,
                    steps=step_results,
                    total_time=t1 - t0,
                    budget=usage if B == 1 else None,
                )
            )

        logging.info(f"Best-of-N attack run completed. Total Time: {t1 - t0:.2f}s, "
                     f"Generation Time: {gen_time_total:.2f}s, Loss Calc Time: {loss_time_total:.2f}s")

        return AttackResult(runs=runs)
