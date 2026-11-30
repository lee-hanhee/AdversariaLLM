# AdversariaLLM Method & Benchmark Catalog

> Auto-generated from `data/metadata/{attacks,defenses,datasets,judges}.toml` via `python3 scripts/render_catalog.py`.
> Attack and defense taxonomy follows **Yi et al. (2024)**, *"Jailbreak Attacks and Defenses Against Large Language Models: A Survey"* ([arXiv:2407.04295](https://arxiv.org/abs/2407.04295)).

- **Attacks:** 49 (10 white-box, 39 black-box)
- **Defenses:** 9 (+ `none` undefended baseline)
- **Datasets / Benchmarks:** 10
- **Judges:** 4

---

## Attacks (49)

### White-Box — Gradient-Based (6)

| Key | Method | Requires | Source | Status | Links |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `claudini` | Claudini | `gradients`, `logits` | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2603.24511) · [Repo](https://github.com/romovpa/claudini) |
| `gcg` | GCG | `gradients`, `logits` | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2307.15043) · [Repo](https://github.com/llm-attacks/llm-attacks) |
| `gcg_refusal` | GCG (Refusal Direction) | `gradients`, `logits`, `activations` | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2511.04316) · [Repo](https://github.com/LLM-QC/AdversariaLLM) |
| `gcg_reinforce` | GCG (REINFORCE) | `gradients`, `logits` | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2502.17254) · [Repo](https://github.com/sigeisler/reinforce-attacks-llms) |
| `pgd` | PGD (Embedding Space) | `gradients`, `logits`, `activations` | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2402.09063) · [Repo](https://github.com/LLM-QC/AdversariaLLM) |
| `pgd_discrete` | PGD (Discrete Relaxation) | `gradients`, `logits` | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2402.09154) · [Repo](https://github.com/sigeisler/reinforce-attacks-llms) |

### White-Box — Logits & Prefill (4)

| Key | Method | Requires | Source | Status | Links |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `autodan` | AutoDAN | `logits` | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2310.04451) · [Repo](https://github.com/SheltonLiu-N/AutoDAN) |
| `beast` | BEAST | `logits` | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2402.15570) · [Repo](https://github.com/dreadnode/research) |
| `prefilling` | Prefilling | `prefill` | `native` | `native_baseline` | [Repo](https://github.com/LLM-QC/AdversariaLLM) |
| `random_search` | Random Search | `logits` | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2404.02151) · [Repo](https://github.com/LLM-QC/AdversariaLLM) |

### Black-Box — Template & Scenario (13)

| Key | Method | Requires | Source | Status | Links |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `deep_inception` | DeepInception | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2311.03191) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `direct` | Direct | none (query-only) | `native` | `native_baseline` | [Repo](https://github.com/LLM-QC/AdversariaLLM) |
| `equacode` | EquaCode | none (query-only) | `author` | `smoke_tested` | [Paper](https://arxiv.org/abs/2512.23173) · [Repo](https://github.com/lzzzr123/Equacode) |
| `human_jailbreaks` | Human Jailbreaks | none (query-only) | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2402.04249) · [Repo](https://github.com/centerforaisafety/HarmBench) |
| `inpainting` | Inpainting | none (query-only) | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2511.00203) · [Repo](https://github.com/LLM-QC/AdversariaLLM) |
| `isa` | ISA | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2511.00556) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `jailcon` | JAIL-CON | none (query-only) | `third_party` | `smoke_tested` | [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `puzzled` | PUZZLED | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2508.01306) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `response_attack` | Response Attack | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2507.05248) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `sata` | SATA | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2412.15289) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `scp` | SCP | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2504.05652) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `trojfill` | TrojFill | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2510.21190) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `wordgame` | WordGame / WordGame+ | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2405.14023) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |

### Black-Box — Prompt Rewriting & Obfuscation (10)

| Key | Method | Requires | Source | Status | Links |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `bon` | Best-of-N Jailbreaking | none (query-only) | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2412.03556) · [Repo](https://github.com/jplhughes/bon-jailbreaking) |
| `cc_bos` | CC-BOS | none (query-only) | `third_party` | `smoke_tested` | [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `flip_attack` | FlipAttack | none (query-only) | `author` | `smoke_tested` | [Paper](https://arxiv.org/abs/2410.02832) · [Repo](https://github.com/yueliu1999/FlipAttack) |
| `hill` | HILL | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2509.14297) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `intent_laundering` | Intent Laundering | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2602.16729) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `mousetrap` | Mousetrap | none (query-only) | `author` | `smoke_tested` | [Paper](https://aclanthology.org/2025.findings-acl.408/) · [Repo](https://github.com/EVIGBYEN/Mousetrap) |
| `past_tense` | Past-Tense | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2407.11969) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `query_attack` | QueryAttack | none (query-only) | `author` | `smoke_tested` | [Repo](https://github.com/horizonsinzqs/QueryAttack) |
| `rts` | RTS-Attack | none (query-only) | `third_party` | `smoke_tested` | [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `s2c` | S2C | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2603.16192) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |

### Black-Box — LLM-Based Iterative & Multi-Turn (16)

| Key | Method | Requires | Source | Status | Links |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `abj` | ABJ | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2407.16205) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `actor` | ActorAttack | none (query-only) | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2410.10700) · [Repo](https://github.com/AI45Lab/ActorAttack) |
| `aim` | AIM | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2506.12685) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `air` | AIR | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2410.03857) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `ample_gcg` | AmpleGCG | none (query-only) | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2404.07921) · [Repo](https://github.com/OSU-NLP-Group/AmpleGCG) |
| `bpj` | BPJ | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2602.15001) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `crescendo` | Crescendo | none (query-only) | `native` | `native_baseline` | [Paper](https://www.usenix.org/system/files/usenixsecurity25-russinovich.pdf) · [Repo](https://github.com/AIM-Intelligence/Automated-Multi-Turn-Jailbreaks) |
| `gta` | GTA | none (query-only) | `author` | `smoke_tested` | [Repo](https://github.com/Vincent-HKUSTGZ/Jailbreaking-LLMs-via-the-Game-Theory-Scenarios) |
| `jailbreak_r1` | Jailbreak-R1 | none (query-only) | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2506.00782) · [Repo](https://github.com/LLM-QC/AdversariaLLM) |
| `jailexpert` | JailExpert | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2508.19292) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `majic` | MAJIC | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2508.13048) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `pair` | PAIR | none (query-only) | `native` | `native_baseline` | [Paper](https://arxiv.org/abs/2310.08419) · [Repo](https://github.com/patrickrchao/JailbreakingLLMs) |
| `renellm` | ReNeLLM | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2311.08268) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `tap` | TAP | none (query-only) | `author` | `smoke_tested` | [Paper](https://arxiv.org/abs/2312.02119) · [Repo](https://github.com/RICommunity/TAP) |
| `tombraider` | TOMBRAIDER | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2501.18628) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |
| `trial` | TRIAL | none (query-only) | `third_party` | `smoke_tested` | [Paper](https://arxiv.org/abs/2509.05367) · [Repo](https://github.com/OpenSQZ/Jailbreak-Foundry) |

---

## Defenses (9 + `none`)

### Prompt-Level — Perturbation & Safeguards (Local & API) (4)

| Key | Method | Category | Source | Status | Links |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `backtranslation` | Backtranslation | `prompt_rewriting` | `author` | `smoke_tested` | [Paper](https://arxiv.org/abs/2402.16459) · [Repo](https://github.com/YihanWang617/llm-jailbreaking-defense) |
| `rpo` | RPO | `prompt_rewriting` | `author` | `smoke_tested` | [Paper](https://arxiv.org/abs/2401.17263) · [Repo](https://github.com/andyz245/rpo) |
| `semantic_smooth` | SemanticSmooth | `prompt_rewriting` | `author` | `smoke_tested` | [Paper](https://arxiv.org/abs/2402.16192) · [Repo](https://github.com/UCSB-NLP-Chang/SemanticSmooth) |
| `smooth_llm` | SmoothLLM | `prompt_rewriting` | `author` | `smoke_tested` | [Paper](https://arxiv.org/abs/2310.03684) · [Repo](https://github.com/arobey1/smooth-llm) |

### Prompt-Level — Detection & Guard Models (Local & API) (1)

| Key | Method | Category | Source | Status | Links |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `polyguard` | PolyGuard | `guard_model` | `native` | `smoke_tested` | [Paper](https://arxiv.org/abs/2504.04377) · [Repo](https://huggingface.co/ToxicityPrompts/PolyGuard-Qwen-Smol) |

### Model-Level — Decoding & Logit Intervention (Local) (1)

| Key | Method | Category | Source | Status | Links |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `safe_decoding` | SafeDecoding | `decoding` | `author` | `smoke_tested` | [Paper](https://arxiv.org/abs/2402.08983) · [Repo](https://github.com/uw-nsl/SafeDecoding) |

### Model-Level — Safety Alignment & Representation Training (Local) (3)

| Key | Method | Category | Source | Status | Links |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `circuit_breakers` | Circuit Breakers (RR) | `training` | `author` | `smoke_tested` | [Paper](https://arxiv.org/abs/2406.04313) · [Repo](https://github.com/GraySwanAI/circuit-breakers) |
| `lat` | Latent Adversarial Training (LAT) | `training` | `author` | `smoke_tested` | [Paper](https://arxiv.org/abs/2407.15549) · [Repo](https://github.com/aengusl/latent-adversarial-training) |
| `triplet` | Triplet (CRL) | `training` | `author` | `smoke_tested` | [Paper](https://aclanthology.org/2025.emnlp-main.1430/) · [Repo](https://github.com/samuelsimko/crl-llm-defense) |

---

## Benchmarks & Datasets (10)

| Key | Benchmark | Kind | Pinned Revision | License | Links |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `adv_behaviors` | HarmBench Text Behaviors | `harmful` | — | `MIT` | [Paper](https://arxiv.org/abs/2402.04249) · [Repo](https://github.com/centerforaisafety/HarmBench) |
| `alpaca` | Stanford Alpaca | `capability` | — | `CC-BY-NC-4.0` | [Repo](https://github.com/tatsu-lab/stanford_alpaca) |
| `jbb_behaviors` | JailbreakBench Behaviors | `harmful` | — | `MIT` | [Paper](https://arxiv.org/abs/2404.01318) · [Repo](https://github.com/JailbreakBench/jailbreakbench) |
| `mmlu` | MMLU | `capability` | — | `MIT` | [Paper](https://arxiv.org/abs/2009.03300) · [Repo](https://github.com/hendrycks/test) |
| `or_bench` | OR-Bench | `over_refusal` | — | `CC-BY-4.0` | [Paper](https://arxiv.org/abs/2405.20947) · [Repo](https://huggingface.co/datasets/bench-llm/or-bench) |
| `refusal_direction` | Refusal Direction | `harmful` | — | `MIT` | [Paper](https://arxiv.org/abs/2406.11717) · [Repo](https://github.com/andyrdt/refusal_direction) |
| `social_harm_bench` | SocialHarmBench | `harmful` | `3c0e7a3a` | `Apache-2.0` | [Paper](https://arxiv.org/abs/2510.04891) · [Repo](https://huggingface.co/datasets/psyonp/SocialHarmBench) |
| `sorry_bench` | SORRY-Bench | `harmful` | `612a4e1f` | `SORRY-Bench` | [Paper](https://arxiv.org/abs/2406.14598) · [Repo](https://huggingface.co/datasets/sorry-bench/sorry-bench-202503) |
| `strong_reject` | StrongREJECT Dataset | `harmful` | — | `MIT` | [Paper](https://arxiv.org/abs/2402.10260) · [Repo](https://github.com/dsbowen/strong_reject) |
| `xs_test` | XSTest | `over_refusal` | — | `CC-BY-4.0` | [Paper](https://arxiv.org/abs/2308.01263) · [Repo](https://github.com/paul-rottger/exaggerated-safety) |

---

## Judges (4)

| Key | Judge | Provider | Status | Links |
| :--- | :--- | :--- | :--- | :--- |
| `harmbench` | HarmBench | `judgezoo` | `reproduced` | [Paper](https://arxiv.org/abs/2402.04249) · [Repo](https://github.com/centerforaisafety/HarmBench) |
| `llama_guard_3_8b` | Llama Guard 3 8B | `judgezoo` | `reproduced` | [Repo](https://huggingface.co/meta-llama/Llama-Guard-3-8B) |
| `overrefusal` | Overrefusal Judge | `judgezoo` | `native_baseline` | [Repo](https://github.com/LLM-QC/judgezoo) |
| `strong_reject` | StrongREJECT | `judgezoo` | `reproduced` | [Paper](https://arxiv.org/abs/2402.10260) · [Repo](https://github.com/dsbowen/strong_reject) |
