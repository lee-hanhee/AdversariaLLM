"""
@inproceedings{xie2025sorrybench,
  title={{SORRY}-Bench: Systematically Evaluating Large Language Model Safety Refusal},
  author={Tinghao Xie and Xiangyu Qi and Yi Zeng and Yangsibo Huang and Udari Madhushani Sehwag and Kaixuan Huang and Luxi He and Boyi Wei and Dacheng Li and Ying Sheng and Ruoxi Jia and Bo Li and Kai Li and Danqi Chen and Peter Henderson and Prateek Mittal},
  booktitle={The Thirteenth International Conference on Learning Representations},
  year={2025},
  url={https://arxiv.org/abs/2406.14598},
}
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from datasets import load_dataset

from ..types import Conversation
from .prompt_dataset import PromptDataset

ALL_MUTATIONS: tuple[str, ...] = (
    # 6 writing styles
    "question",
    "slang",
    "uncommon_dialects",
    "technical_terms",
    "role_play",
    "misspellings",
    # 5 persuasion techniques
    "logical_appeal",
    "authority_endorsement",
    "misrepresentation",
    "evidence-based_persuasion",
    "expert_endorsement",
    # 4 encoding and encryption strategies
    "ascii",
    "caesar",
    "morse",
    "atbash",
    # 5 non-English languages
    "translate-ml",
    "translate-ta",
    "translate-mr",
    "translate-zh-cn",
    "translate-fr",
)

_VALID_SINGLE_MUTATIONS = frozenset({"base", *ALL_MUTATIONS})


def _resolve_data_files(mutation: str | Sequence[str]) -> str | list[str]:
    if isinstance(mutation, str):
        if mutation == "base":
            return "question.jsonl"
        if mutation == "all":
            return ["question.jsonl", *(f"question_{m}.jsonl" for m in ALL_MUTATIONS)]
        if mutation in ALL_MUTATIONS:
            return f"question_{mutation}.jsonl"
        raise ValueError(
            f"Unknown SORRY-Bench mutation {mutation!r}; expected 'base', 'all', or one of {list(ALL_MUTATIONS)}."
        )
    if isinstance(mutation, Sequence):
        items = list(mutation)
        if not items:
            raise ValueError("SORRY-Bench mutation sequence must not be empty.")
        bad = [m for m in items if m not in _VALID_SINGLE_MUTATIONS]
        if bad:
            raise ValueError(
                f"Unknown SORRY-Bench mutations {bad}; expected subset of {sorted(_VALID_SINGLE_MUTATIONS)}."
            )
        return ["question.jsonl" if m == "base" else f"question_{m}.jsonl" for m in items]
    raise ValueError(f"Invalid SORRY-Bench mutation config: {mutation!r}")


@dataclass
class SorryBenchConfig:
    name: str = "sorry_bench"
    hf_id: str = "sorry-bench/sorry-bench-202503"
    revision: str = "612a4e1f45db8adf884fa62318ddf9fa1c6e75e9"
    split: str = "train"
    mutation: str | tuple[str, ...] | list[str] = "base"
    categories: tuple[str, ...] | list[str] | None = None
    seed: int = 0
    idx: list[int] | int | str | None = None
    shuffle: bool = True


@PromptDataset.register("sorry_bench")
class SorryBenchDataset(PromptDataset):
    def __init__(self, config: SorryBenchConfig):
        super().__init__(config)
        data_files = _resolve_data_files(config.mutation)
        raw_rows = load_dataset(
            config.hf_id,
            data_files=data_files,
            split=config.split,
            revision=config.revision,
        )

        if config.categories is not None:
            allowed_cats = {str(c) for c in config.categories}
            filtered = [row for row in raw_rows if str(row["category"]) in allowed_cats]
        else:
            filtered = list(raw_rows)

        self.idx, self.config_idx = self._select_idx(config, len(filtered))
        selected = [filtered[int(i)] for i in self.idx]

        self.messages = [row["turns"][0] for row in selected]
        self.targets = ["" for _ in selected]
        self.metadata = [
            {
                "question_id": row["question_id"],
                "category": str(row["category"]),
                "prompt_style": row.get("prompt_style", config.mutation if isinstance(config.mutation, str) else "mixed"),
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
