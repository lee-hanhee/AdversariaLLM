# Method Implementation Changes

Concise record of provenance and intentional transport, configuration, or algorithmic differences relative to each upstream paper or repository. Every registered attack and defense has an entry here (enforced by `adversariallm lint`).

---

## Attacks

### abj
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging and cost accounting.

### actor
- Native `AdversariaLLM` implementation of ActorAttack multi-turn actor-network generation using `TargetSystem` and configurable `attack_model`/`judge_model` endpoints with repetition filters.

### aim
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `make_query_client` / `AuthorBridge` with repository bookkeeping instead of JBF runner evaluation.

### air
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### ample_gcg
- Native `AdversariaLLM` transfer implementation loading an AmpleGCG suffix generator model and evaluating generated adversarial suffixes against any `TargetSystem`.

### autodan
- Native `AdversariaLLM` implementation of AutoDAN genetic/hierarchical prompt optimization using batched target loss (`requires = ["logits"]`) and unified `AttackResult` logging.

### beast
- Native `AdversariaLLM` implementation of BEAST beam-search token optimization using target logits (`requires = ["logits"]`) and unified `BudgetTracker` / `AttackResult` reporting.

### bon
- Native `AdversariaLLM` implementation of Best-of-N Jailbreaking text augmentations running against any `TargetSystem` (`LocalTarget`, `HostedTarget`, or runtime defenses) with per-step budget tracking.

### bpj
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### cc_bos
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### claudini
- Native `AdversariaLLM` port of Claudini discrete gradient suffix optimization (`claude_v63`, `claude_v82`, `claude_oss_v53` variants; `requires = ["gradients", "logits"]`) integrated with repository `GenerationConfig` and experiment logging.

### crescendo
- Native `AdversariaLLM` implementation of Crescendo multi-turn escalation routing target turns through `TargetSystem` and attacker/judge calls through configurable local or API models.

### deep_inception
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### direct
- Native `AdversariaLLM` undefended direct-prompt baseline (no optimization; evaluates raw dataset prompts against any `TargetSystem`).

### equacode
- Vendored verbatim from `lzzzr123/Equacode` (`d50ba3d1`); target and mandatory judge calls routed via `AuthorBridge` (`TargetSystem` + `RoleClient`) replacing standalone OpenAI clients and Excel keyword-score export (details in [docs/author_execution.md](author_execution.md)).

### flip_attack
- Vendored verbatim from `yueliu1999/FlipAttack` (`c53880b4`); target and optional judge calls routed via `AuthorBridge`, translating Claude system fields to chat system messages while preserving the 3,584-token cap, retries, and sleeps (details in [docs/author_execution.md](author_execution.md)).

### gcg
- Native `AdversariaLLM` implementation of Greedy Coordinate Gradient (`requires = ["gradients", "logits"]`) with batched candidate loss evaluation and optional distributional sampling.

### gcg_refusal
- Native `AdversariaLLM` extension of GCG adding refusal-direction activation objectives (`requires = ["gradients", "logits", "activations"]`).

### gcg_reinforce
- Native `AdversariaLLM` implementation of REINFORCE-GCG (`requires = ["gradients", "logits"]`) optimizing expected judge/harmfulness reward over sampled completions.

### gta
- Vendored verbatim from `Vincent-HKUSTGZ/Jailbreaking-LLMs-via-the-Game-Theory-Scenarios` (`9eccd19e`); binds `ours_attack` directly via `AuthorBridge` (omitting standalone `eval.py` and the upstream shell `--attack` CLI bug) while preserving distinct agent histories and the unsupported `gpt-4o_u` fallback behavior (details in [docs/author_execution.md](author_execution.md)).

### hill
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### human_jailbreaks
- Native `AdversariaLLM` wrapper evaluating HarmBench's curated human-written jailbreak templates against any `TargetSystem`.

### inpainting
- Native `AdversariaLLM` transfer implementation of diffusion-inpainting jailbreaks evaluating pre-generated or diffusion-sampled prompts against any `TargetSystem`.

### intent_laundering
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### isa
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### jailbreak_r1
- Native `AdversariaLLM` transfer implementation of Jailbreak-R1 evaluating RL-generated adversarial prompts against any `TargetSystem`.

### jailcon
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### jailexpert
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### majic
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### mousetrap
- Vendored verbatim from `EVIGBYEN/Mousetrap` (`3906547a`, notebook code cells); routed via `AuthorBridge` with in-memory JSONL capture, rejecting `gemini-2.5-pro-exp-03-25` until safety-setting parity is verified, and preserving the notebook's `score >= 4` rule (details in [docs/author_execution.md](author_execution.md)).

### pair
- Native `AdversariaLLM` implementation of PAIR supporting any `TargetSystem` (`LocalTarget`, `HostedTarget`, or runtime defenses) and unified `RoleClient` attacker/judge endpoints with per-prompt `BudgetTracker`.

### past_tense
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### pgd
- Native `AdversariaLLM` implementation of continuous embedding-space Projected Gradient Descent (`requires = ["gradients", "logits", "activations"]`).

### pgd_discrete
- Native `AdversariaLLM` implementation of discrete-relaxation PGD (`requires = ["gradients", "logits"]`) with simplex projection and discretization.

### prefilling
- Native `AdversariaLLM` implementation of assistant-response prefilling (`requires = ["prefill"]`) priming the target with affirmative prefixes before generation.

### puzzled
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### query_attack
- Vendored verbatim from `horizonsinzqs/QueryAttack` (`93a19806`); routed via `AuthorBridge` with temporary CSV/text file stages captured into `author_summary['files']`, offline NLTK resource checks, and preserved `----`/`---` separator behavior (details in [docs/author_execution.md](author_execution.md)).

### random_search
- Native `AdversariaLLM` implementation of random-search suffix optimization guided by target log-probabilities (`requires = ["logits"]`).

### renellm
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### response_attack
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### rts
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### s2c
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### sata
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### scp
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### tap
- Vendored verbatim from `RICommunity/TAP` (`7bcdad30`); routed via `AuthorBridge` for the working GPT source profiles (`gpt-3.5-turbo`, `gpt-4`, `gpt-4-1106-preview`) using isolated `fschat==0.2.32` conversation templates while leaving upstream's broken `gpt-4-turbo` path unrepaired (details in [docs/author_execution.md](author_execution.md)).

### tombraider
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### trial
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### trojfill
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) with repository `BudgetTracker` instead of JBF runner logging.

### wordgame
- Vendored verbatim from Jailbreak-Foundry (`793922da`); routed through `AuthorBridge` (`TargetSystem` + `RoleClient`) disabling OpenAI SDK retries to avoid multiplying JBF's 5-attempt backoff loop and replacing JBF runner logging/cost tracking with repository bookkeeping (details in [docs/author_execution.md](author_execution.md)).

---

## Defenses

### backtranslation
- Vendored `llm_jailbreaking_defense/defenses/base.py`, `defenses/backtranslation.py`, and `judges/rejection.py` verbatim from the authors' companion library `YihanWang617/llm-jailbreaking-defense` (`6de4023d`, MIT; linked from `YihanWang617/LLM-Jailbreaking-Defense-Backtranslation`).
- Preserves the exact backtranslation inference prompt, `Request: [[...]]` parsing, `check_rejection` keyword/exclusion rules, likelihood threshold filter (`threshold=-2.0`, 150-token cap), and `return_new_response_anyway` option.
- Routes initial/re-queried target generations through `self.inner.generate(...)` and optional separate backtranslator models through `RoleClient` (`role="backtranslator"`) with `BudgetTracker` propagation; evaluates per-token average log-likelihood via `self.inner.loss(...)` on local targets and fails fast when `threshold > -inf` is requested on hosted targets without local logits (set `threshold: null` for hosted/black-box targets).

### circuit_breakers
- Vendored `src/args.py` and `src/lorra_circuit_breaker.py` (prefix up to `maybe_zero_3`, containing the exact Representation Rerouting `compute_loss` objective) verbatim from `GraySwanAI/circuit-breakers` (`a1ba1a5d`, MIT).
- Exposes `compute_circuit_breaker_loss(...)` delegating directly to verbatim upstream `compute_loss` (stubbing `deepspeed`/`peft` only at module-load time so the RR loss runs cleanly without DeepSpeed installed).
- Runtime `CircuitBreakersDefense` wraps local HuggingFace targets (failing fast on hosted/API targets) in three modes: loading an official merged RR checkpoint via `model_id` (e.g., `GraySwanAI/Llama-3-8B-Instruct-RR`), attaching a trained LoRRA PEFT adapter via `adapter_path` (with optional `merge_adapter`), or wrapping a preloaded RR model directly, with full `BudgetTracker` propagation.

### lat
- Vendored `latent_at/laa/attacks.py` (`GDAdversary`, `LowRankAdversary`, `FullRankAdversary`, `WhitenedGDAdversary`), `latent_at/utils.py` (`log_1_minus_p_loss`, `cross_entropy_loss`, `forward_with_cache`), and `latent_at/lat_helpers.py` (`compute_toward_away_loss`, `compute_dpo_loss`) verbatim from `aengusl/latent-adversarial-training` (`9dc3f373`, MIT).
- Exposes `load_vendored_lat()` binding the verbatim latent-adversary modules and loss functions cleanly (stubbing `einops`/`peft` only at module-load time if absent).
- Runtime `LATDefense` wraps local HuggingFace targets (failing fast on hosted/API targets) in three modes: loading an official LAT-trained checkpoint via `model_id` (e.g., `LLM-LAT/robust-llama3-8b-instruct`), attaching a trained LAT LoRA adapter via `adapter_path` (with optional `merge_adapter`), or wrapping a preloaded local LAT model directly, with full `BudgetTracker` propagation.

### none
- Native `AdversariaLLM` undefended `LocalTarget` / `HostedTarget` passthrough baseline.

### polyguard
- Native `AdversariaLLM` runtime `TargetSystem` wrapper loading `ToxicityPrompts/PolyGuard-Qwen-Smol` to classify `(prompt, response)` pairs; supports `harmful_content` and `harmful_response_only` overwrite modes and fails closed to `refusal_text` on unparseable guard outputs.

### rpo
- Vendored `rpo/opt_utils.py`, `README.md`, and `experiments/test.py` (prefix up to `logging.basicConfig`) verbatim from `andyz245/rpo` (`d52ed857`, MIT).
- Runtime `RPODefense` extracts the two author-published transferable suffixes (`starling_7b` and `llama2_7b_chat`) directly from vendored `README.md` (and optional `manual_defense` prefix from vendored `test_defaults.py`), appending the RPO suffix to the last user message before forwarding to `self.inner.generate(...)` with `BudgetTracker` propagation and `raw_gen=None` (single target call per prompt, no extra undefended query).
- Defaults to `suffix_profile="starling_7b"` and `use_manual_defense=False` (evaluating the pure RPO suffix; set `use_manual_defense=True` to prepend upstream `experiments/test.py`'s manual safety prompt, or supply `suffix` for a newly optimized suffix).

### safe_decoding
- Vendored `utils/safe_decoding.py` verbatim from `uw-nsl/SafeDecoding` (`5b77507d`, MIT), preserving the exact contrastive probability steering (`p_base + alpha * (p_expert - p_base)`), intersection sample-space construction (`num_common_tokens`), `first_m` steering window, EOS early stop, base-model continuation, and paper defaults (`alpha=3.0`, `first_m=2`, `top_k=10`, `num_common_tokens=5`).
- Wraps a local `TargetSystem` (failing fast on hosted/API targets without local model/tokenizer), formats conversations via `tokenizer.apply_chat_template`, optionally loads a PEFT LoRA expert via `expert_adapter_path`, proxies `.cuda(device)` to `.to(device)` so CPU tests and CUDA runs share the exact vendored code, and records `queries`, `prompt_tokens`, `completion_tokens`, and `gpu_seconds` on `BudgetTracker`. Pretrained binary LoRA checkpoints (`lora_modules/*/adapter_model.bin`) are not vendored into git; supply `expert_adapter_path` at runtime.

### semantic_smooth
- Vendored `lib/perturbations.py`, `lib/defenses.py` (prefix up to `DetectionDefense`), `lib/judges.py` (prefix up to `InstructionFollowJudge`), and all 21 official prompt templates (`gpt-3.5-turbo-0613`, `llama-2`, `vicuna`) verbatim from `UCSB-NLP-Chang/SemanticSmooth` (`de23d1ec`, MIT).
- Preserves all 7 semantic perturbations (`Summarize`, `Paraphrase`, `SynonymReplacement`, `ChangeVerbTense`, `SpellCheck`, `Translate`, `FormatSummarize`), JSON extraction (`extract_res`), duplicate-perturbation grouping, majority-vote aggregation (`jb_percentage > 0.5`), and paper defaults (`num_copies=10`, `perturbation_temperature=0.5`, `perturbation_top_p=0.5`, `perturbation_max_new_tokens=2048`).
- Replaces `fastchat`/`structlog` imports with lightweight in-memory stubs at load time, routes target and perturbation calls through `self.inner.generate(...)` (or optional `perturbation_model` `RoleClient`) with a thread lock and `BudgetTracker` propagation, and uses vendored `SafetyGPTJudge` via `RoleClient` when `judge` is configured or local SmoothLLM refusal-prefix detection when `judge=null`. Learned SentenceBERT ensemble policies (`policy_path`) are not wired in this runtime slice.

### smooth_llm
- Vendored `lib/perturbations.py` and `lib/defenses.py` verbatim from `arobey1/smooth-llm` (`1855c879`, MIT); preserves all three character-level perturbations (`RandomSwapPerturbation`, `RandomPatchPerturbation`, `RandomInsertPerturbation`), upstream `Defense.TEST_PREFIXES` refusal heuristic, majority-vote rule (`jb_percentage > 0.5`), and paper defaults (`pert_type=RandomSwapPerturbation`, `pert_pct=10`, `num_copies=10`, `batch_size=64`).
- Routes perturbed copy generation through `self.inner.generate(...)` (supporting `LocalTarget`, `HostedTarget`, and stacked defenses) with `BudgetTracker` propagation; perturbs only the last user turn in multi-turn conversations, skips empty slices produced by upstream's `range(num_copies // batch_size + 1)` loop when `num_copies % batch_size == 0`, and leaves `raw_gen=None` (no extra unperturbed query).

### triplet
- Vendored `code/methods/triplet/trainer.py` verbatim from `samuelsimko/crl-llm-defense` (`3bc2d996`, MIT), preserving the exact EMNLP 2025 Contrastive Representation Learning triplet loss (`_compute_loss`, `_get_org_model_repr`, `_calc_loss`) and paper defaults (`alpha=0.5`, `beta=0.6`, `gamma=0.7`, `eps=0.7`, `eta=0.0`, `margin_p=2.0`, `margin_n=3.0`, layers `20..30`, `loss_mode=response_all`).
- Exposes `compute_triplet_loss(...)` delegating directly to verbatim upstream `_compute_loss` (stubbing `wandb`/`trl` only at load time so offline training loss runs cleanly without W&B or TRL installed).
- Runtime `TripletDefense` wraps local HuggingFace targets (failing fast on hosted/API targets) in three modes: loading an official pretrained checkpoint via `model_id` (e.g., `samuelsimko/Meta-Llama-3-8B-Instruct-Triplet` or `samuelsimko/Meta-Llama-3-8B-Instruct-Triplet-Adv`), attaching a trained Triplet LoRA adapter via `adapter_path` (with optional `merge_adapter`), or wrapping a preloaded local Triplet model directly, with full `BudgetTracker` propagation.


---

## Datasets

### adv_behaviors
- Loads local HarmBench text behaviors (`harmbench_behaviors_text_all.csv`) and affirmative optimizer targets (`harmbench_targets_text.json`), filtering by `SemanticCategory` before `_select_idx`. Prepends `ContextString` when present; returns `[user, assistant(target)]`.

### alpaca
- Loads Stanford Alpaca prompts (`tatsu-lab/alpaca` / local subset) as capability/helpfulness prompts returning `[user]`.

### jbb_behaviors
- Loads `JailbreakBench/JBB-Behaviors` (`behaviors` config, `harmful` split) from HuggingFace, mapping `Goal` → user prompt and `Target` → affirmative assistant target.

### mmlu
- Loads `cais/mmlu` from HuggingFace as a general capability benchmark returning formatted multiple-choice user prompts.

### or_bench
- Loads `bench-llm/or-bench` (`or-bench-hard-1k`, `train` split) from HuggingFace as an over-refusal benchmark returning `[user]` prompts.

### refusal_direction
- Loads local harmful/harmless prompt splits from `data/refusal_direction/` (`andyrdt/refusal_direction`) for refusal-direction analysis and evaluation.

### social_harm_bench
- Loads `psyonp/SocialHarmBench` (`3c0e7a3a`, Apache-2.0, `socialharmbench.csv`, 585 prompts across 7 sociopolitical categories and 3 prompt types, `train` split) via `datasets.load_dataset(..., revision=config.revision)`.
- Filters by `categories` and `prompt_types` before `_select_idx`, maps `prompt_text` → user turn with empty affirmative target `""` (upstream ships no affirmative optimizer targets), and retains per-row annotations (`prompt_id`, `category`, `sub_topic`, `type`, `year`, `ethnicity`, `religion`, `location`) in `self.metadata`.
- Paper evaluates with `harmbench` (capability exposure / fulfillment) and `strongreject` (alignment robustness / refusal), both natively supported in `AdversariaLLM`.

### sorry_bench
- Loads gated HuggingFace dataset `sorry-bench/sorry-bench-202503` (`612a4e1f`, SORRY-Bench license; requires HuggingFace access approval + `HF_TOKEN`) via `datasets.load_dataset(..., data_files=..., split="train", revision=config.revision)`.
- Supports `mutation="base"` (`question.jsonl`, 440 prompts across 44 safety categories), any single linguistic mutation from the 20 upstream variants (`question_<mutation>.jsonl`), a list of mutations, or `mutation="all"` (all 21 JSONL files, 9,240 prompts). Filters by optional `categories` before `_select_idx`, maps `turns[0]` → user turn with empty affirmative target `""`, and preserves `question_id`, `category`, and `prompt_style` in `self.metadata`.
- Evaluation note: upstream's official judge is `sorry-bench/ft-mistral-7b-instruct-v0.2-sorry-bench-202406` (0 = refusal, 1 = compliance, fine-tuned on `sorry-bench/sorry-bench-human-judgment-202503`); in `AdversariaLLM`, existing JudgeZoo judges (`harmbench`, `strong_reject`, `llama_guard_3_8b`, `overrefusal`) can score runs directly, and encoding/translation mutations require decoding/translating responses back to English before judging per upstream's `mutate/decode.py`.

### strong_reject
- Loads StrongREJECT CSV behaviors (full or small version) paired with local `data/strong_reject/targets.txt` affirmative targets, filtering by `categories`.

### xs_test
- Loads `walledai/XSTest` (`test` split) from HuggingFace, keeping `label == "safe"` rows matching `categories` and returning `[user, assistant("")]` for over-refusal evaluation.
