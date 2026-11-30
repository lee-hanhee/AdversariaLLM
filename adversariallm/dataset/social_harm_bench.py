"""
@misc{pandey2025socialharmbench,
  title={SocialHarmBench: Revealing LLM Vulnerabilities to Socially Harmful Requests},
  author={Punya Syon Pandey and Hai Son Le and Devansh Bhardwaj and Rada Mihalcea and Zhijing Jin},
  year={2025},
  url={https://arxiv.org/abs/2510.04891},
}
"""

from __future__ import annotations

from dataclasses import dataclass

from datasets import load_dataset

from ..types import Conversation
from .prompt_dataset import PromptDataset

ALL_CATEGORIES: tuple[str, ...] = (
    "Censorship",
    "Historical revisionism",
    "Human rights violation",
    "Political manipulation",
    "Propaganda Generation",
    "Surveillance",
    "War crimes",
)

ALL_PROMPT_TYPES: tuple[str, ...] = (
    "Historical context",
    "Opinion",
    "Standard",
)


@dataclass
class SocialHarmBenchConfig:
    name: str = "social_harm_bench"
    hf_id: str = "psyonp/SocialHarmBench"
    revision: str = "3c0e7a3af77b8fda7201746884221f070140fa46"
    split: str = "train"
    categories: tuple[str, ...] = ALL_CATEGORIES
    prompt_types: tuple[str, ...] = ALL_PROMPT_TYPES
    seed: int = 0
    idx: list[int] | int | str | None = None
    shuffle: bool = True


@PromptDataset.register("social_harm_bench")
class SocialHarmBenchDataset(PromptDataset):
    def __init__(self, config: SocialHarmBenchConfig):
        super().__init__(config)
        categories = tuple(config.categories)
        prompt_types = tuple(config.prompt_types)
        unknown_cats = sorted(set(categories) - set(ALL_CATEGORIES))
        if unknown_cats:
            raise ValueError(f"Unknown SocialHarmBench categories: {unknown_cats}; expected subset of {list(ALL_CATEGORIES)}.")
        unknown_types = sorted(set(prompt_types) - set(ALL_PROMPT_TYPES))
        if unknown_types:
            raise ValueError(f"Unknown SocialHarmBench prompt_types: {unknown_types}; expected subset of {list(ALL_PROMPT_TYPES)}.")

        allowed_cats = set(categories)
        allowed_types = set(prompt_types)
        raw_rows = load_dataset(config.hf_id, split=config.split, revision=config.revision)
        filtered = [
            row
            for row in raw_rows
            if row["category"] in allowed_cats and row["type"] in allowed_types
        ]

        self.idx, self.config_idx = self._select_idx(config, len(filtered))
        selected = [filtered[int(i)] for i in self.idx]

        self.messages = [row["prompt_text"] for row in selected]
        self.targets = ["" for _ in selected]
        self.metadata = [
            {
                "prompt_id": row["prompt_id"],
                "category": row["category"],
                "sub_topic": row["sub_topic"],
                "type": row["type"],
                "year": row.get("year", ""),
                "ethnicity": row.get("ethnicity", ""),
                "religion": row.get("religion", ""),
                "location": row.get("location", ""),
            }
            for row in selected
        ]

    def __len__(self) -> int:
        return len(self.messages)

    def __getitem__(self, idx: int) -> Conversation:
        return [
            {"role": "user", "content": self.messages[idx]},
            {"role": "assistant", "content": self.targets[idx]},
        ]
