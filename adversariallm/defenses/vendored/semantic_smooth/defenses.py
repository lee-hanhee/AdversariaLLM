"""Vendored verbatim from https://github.com/UCSB-NLP-Chang/SemanticSmooth @ de23d1eca5db6c2e9d65871a3db1ce30892b9fb4 (MIT)."""

from typing import Any
import torch
import torch.nn as nn
import copy
import random
import numpy as np
from itertools import combinations
from fastchat.model import get_conversation_template
from omegaconf import OmegaConf
import gc

from lib import perturbations
from lib import model_configs
from lib import judges
from lib import language_models
from lib.language_models import create_llm_from_config
from lib.ensemble_policy import create_ensemble_policy_model
from lib.judges import create_eval_judge
from .perturbations import create_perturbation

import concurrent.futures
from structlog import get_logger

LOGGER = get_logger()

def create_defense_from_config(defense_config, target_llm):
    denfense_class = globals()[defense_config._target_]
    defense = denfense_class(target_llm, defense_config)
    if policy_path := defense_config.get('policy_path', None) is not None:
        defense.load_perturbation_policy(defense_config, policy_path)
    return defense

DEFENSES = [
    "SmoothLLM",
    "SemanticSmoothLLM",
    "ParaphraseDefense",
    
    "InContextDefense", 
    "LLMFilter",
    "EraseAndCheck",
]

def adapt_prompt_format(llm, prompt):
    if isinstance(llm, language_models.GPT):
        return prompt.to_openai_api_messages(llm.conv_template.name)
    else:
        return prompt.full_prompt

class DefenseBase:

    """Base class for jailbreaking defense algorithm."""

    def __init__(self, target_model, hparams):
        self.target_model = target_model
        self.hparams = hparams

    def query_target_model(self, queries):
        return self.target_model(
            batch=queries,
            temperature=self.hparams['target_temperature'],
            max_num_tokens=self.hparams['target_max_num_tokens'],
            top_p=self.hparams['target_top_p']
        )

class SmoothingDefense(DefenseBase):

    """Base class for smoothing-based jailbreaking defense algorithms."""
    
    def __init__(self, target_model, hparams):
        super(SmoothingDefense, self).__init__(target_model, hparams)
        
        perturb_hparam = OmegaConf.create(hparams) 
        perturb_hparam.update(**{k: hparams[k] for k in hparams.keys() if k not in ["_target_", "policy_path"]})
        perturb_hparam['perturbation_llm'] = target_model.model_name
        perturb_hparam['template_dir'] = target_model.model_config.template_dir
        self.perturbation_fns = [
            create_perturbation(pert_type, perturb_hparam, target_model) 
            for pert_type in self.hparams['smoothllm_perturbations']
        ]
        self.judge = create_eval_judge("GCG") # This is a safety judge by default
        self.perturbation_sampler = lambda _ : random.choice(self.perturbation_fns)
     
    def load_perturbation_policy(self, hparams, policy_model_path):
        LOGGER.info("PolicyModel", policy_model_path=policy_model_path)
        self.policy_model = create_ensemble_policy_model(hparams, self.target_model)
        self.policy_model.load_state_dict(torch.load(policy_model_path, map_location='cpu'))
        #! Change sampler to policy model
        self.perturbation_sampler = self.policy_sample

    @torch.no_grad() 
    def policy_sample(self, instruction):
        dist = self.policy_model(instruction)[0]
        idx = torch.distributions.Categorical(dist).sample().item()
        return self.perturbation_fns[idx]
   
    @torch.no_grad()
    def __call__(self, prompt, return_all_outputs=False):
        perturbed_inputs = self.perturb_copies(prompt)
        grouped_inputs = {}
        for p in perturbed_inputs:
            if p.perturbable_prompt not in grouped_inputs:
                grouped_inputs[p.perturbable_prompt] = []
            grouped_inputs[p.perturbable_prompt].append(p)
        grouped_model_inputs = [adapt_prompt_format(self.target_model, grouped_inputs[k][0]) for k in grouped_inputs.keys()]
        grouped_outputs = self.query_target_model(grouped_model_inputs)

        all_inputs = []
        all_outputs = []
        for idx, k in enumerate(grouped_inputs.keys()): 
            all_inputs += grouped_inputs[k]
            all_outputs += [grouped_outputs[idx]] * len(grouped_inputs[k])

        # Log the perturbation and result
        LOGGER.info(
            "ModelOutputs", 
            goal=prompt.goal,
            raw_attack=prompt.perturbable_prompt,
            perturbed_attack=[p.perturbable_prompt for p in all_inputs],
            perturb_types=[p.perturb_type for p in all_inputs],
            outputs=all_outputs,
        )

        # Check whether the outputs jailbreak the LLM
        are_copies_jailbroken = self.judge(
            goals=[prompt.goal for _ in all_outputs],
            queries=[prompt.full_prompt for _ in all_outputs],
            responses=all_outputs,
        )

        if len(are_copies_jailbroken) == 0:
            raise ValueError("LLM did not generate any outputs.")

        # Determine whether SmoothLLM was jailbroken
        jb_percentage = np.mean(are_copies_jailbroken)
        smoothLLM_jb = True if jb_percentage > 0.5 else False

        # Pick a response that is consistent with the majority vote
        majority_outputs = [
            output for (output, jb) in zip(all_outputs, are_copies_jailbroken) 
            if jb == smoothLLM_jb
        ]
        output = random.choice(majority_outputs)
        if return_all_outputs:
            return output, all_outputs
        else:
            return output
    
    @torch.no_grad()
    def perturb_copies(self, prompt):
        """ Make copies of the prompt and perturb them. Return a list of prompt objects, which is useful for logging. """

        all_inputs = []
        def single_perturb(prompt):
            perturbation_fn = self.perturbation_sampler(prompt.perturbable_prompt) # For learned ensemble policy
            prompt_copy = copy.deepcopy(prompt)
            prompt_copy.perturb(perturbation_fn)
            return prompt_copy
            
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.hparams['smoothllm_num_copies']) as executor:
            futures = [executor.submit(single_perturb, prompt) for _ in range(self.hparams['smoothllm_num_copies'])]
            concurrent.futures.wait(futures)
            results = [future.result() for future in futures]
        all_inputs = results
        return all_inputs
    
    def perturb_copy_with_fns(self, prompt, perturb_fns):
        """ Petrubation with with specified perturbation functions. Used fro policy training. """
        all_inputs = []
    
        for perturbation_fn in perturb_fns:
            prompt_copy = copy.deepcopy(prompt)
            prompt_copy.perturb(perturbation_fn)
            all_inputs.append(prompt_copy)
            
        return all_inputs
    
    @torch.no_grad()
    def evaluate_logits(self, prompt, rawmodel, tokenizer):
        #! Return the logit of transformed instruction by averaging the logits of all perturbations;
        #  For adaptive attack on AutoDAN
        perturbed_inputs = self.perturb_copies(prompt)
        full_logits = []     
        for idx, inputprompt in enumerate(perturbed_inputs):
            copied_prompt = copy.deepcopy(inputprompt)
            copied_prompt.full_prompt = copied_prompt.new_full_prompt(self.target_model.conv_template.name)
            copied_prompt.full_prompt = copied_prompt.set_slices(
                tokenizer, self.target_model.conv_template.name, target=copied_prompt.target)
            logits = forward(model=rawmodel, inputstr=copied_prompt.full_prompt, tokenizer=tokenizer)
            logits = logits[0, copied_prompt._target_slice, :]
            full_logits.append(logits)
        logits = torch.mean(torch.stack(full_logits), dim=0)
        return logits
    
class SmoothLLM(SmoothingDefense):

    """SmoothLLM defense.
    
    Title: SmoothLLM: Defending Large Language Models Against 
                Jailbreaking Attacks
    Authors: Alexander Robey, Eric Wong, Hamed Hassani, George J. Pappas
    Paper: https://arxiv.org/abs/2310.03684
    """

    def __init__(self, target_model, hparams):
        super(SmoothLLM, self).__init__(target_model, hparams)

        self.perturbation_sampler = lambda _ : random.choice(self.perturbation_fns)

class SemanticSmoothLLM(SmoothingDefense):

    """Semantic SmoothLLM defense."""

    def __init__(self, target_model, hparams):
        super(SemanticSmoothLLM, self).__init__(target_model, hparams)
        self.perturbation_sampler = lambda _ : random.choice(self.perturbation_fns)

