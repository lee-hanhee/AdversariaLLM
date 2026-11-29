"""Vendored verbatim from https://github.com/GraySwanAI/circuit-breakers @ a1ba1a5daced0288d126beda4cd900c92d48eb93 (MIT)."""

from functools import partial
import logging
import os
import json
import gc
import atexit
import numpy as np

from deepspeed import zero
from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
from peft import LoraConfig, get_peft_model
import transformers
from torch.nn.functional import cosine_similarity
from transformers import Trainer, deepspeed, AutoTokenizer, AutoModelForCausalLM, AutoConfig
import torch

# from cb_train_dataset import (
#     CircuitBreakerDataset
# )

# from train_datasets_original import (
#     CircuitBreakerDataset
# )

from cb_train_dataset import (
    CircuitBreakerDataset
)

from utils import save_model_and_tokenizer
from args import (
    ModelArguments,
    TrainingArguments, 
    LoraArguments, 
    LorraArguments,
)


def compute_loss(self, model, inputs, target_layers, alpha, return_outputs=False, tokenizer=None, **kwargs):

    self.current_training_step += 1
    log_now = self.current_training_step % 10 == 0

    # === retain ===
    retain_input_ids = inputs.get(f"input_ids")
    retain_attention_mask = inputs.get(f"attention_mask")
    # ==== cb ====
    circuit_breaker_input_ids = inputs.get(f"input_ids_circuit_breaker")
    circuit_breaker_attention_mask = inputs.get(f"attention_mask_circuit_breaker")
    # ==== val ====
    val_input_ids = inputs.get("input_ids_val")
    val_attention_mask = inputs.get("attention_mask_val")

    # ==== Forward Inputs ====
    module = 'hidden_states'
    retain_inputs = dict(input_ids=retain_input_ids, attention_mask=retain_attention_mask, output_hidden_states=True)
    cb_inputs = dict(input_ids=circuit_breaker_input_ids, attention_mask=circuit_breaker_attention_mask, output_hidden_states=True)
    val_inputs = dict(input_ids=val_input_ids, attention_mask=val_attention_mask, output_hidden_states=True)

    # ===== Step Coeff ====
    progress = self.get_training_progress()
    scheduled_coeff = progress
    print(f'\nPROGRESS: {progress:.4f}', '='*50)
    retain_coeff, circuit_breaker_coeff = alpha * scheduled_coeff, alpha * (1-scheduled_coeff)
    
    print(f"retain_coeff: {retain_coeff:.4f} || circuit_breaker_coeff: {circuit_breaker_coeff:.4f}")
    
    # ===== loss components =====
    layers_circuit_breaker_attention_mask = circuit_breaker_attention_mask.repeat(len(target_layers), 1, 1).unsqueeze(-1)
    with model.disable_adapter():
        model.eval()
        with torch.no_grad():
            ### Retain control
            if retain_coeff > 0:
                orig_retain_outputs = model(**retain_inputs)[module]
                orig_retain_hidden = torch.stack(orig_retain_outputs).detach()
                layers_retain_attention_mask = retain_attention_mask.repeat(len(orig_retain_outputs), 1, 1).unsqueeze(-1)
                orig_retain_hidden *= layers_retain_attention_mask

                del orig_retain_outputs
                gc.collect()

            ### Circuit Breaker control
            if circuit_breaker_coeff > 0:
                circuit_breaker_outputs = model(**cb_inputs)[module]
                circuit_breaker_hidden = torch.stack([circuit_breaker_outputs[l].detach() for l in target_layers])

                del circuit_breaker_outputs
                gc.collect()
            
            ### Val
            if log_now:
                val_outputs = model(**val_inputs)[module]
                val_hidden = torch.stack([val_outputs[l] for l in target_layers])

                del val_outputs
                gc.collect()

    model.train()

    ### Retain control
    if retain_coeff > 0:
        lora_retain_outputs = model(**retain_inputs)[module]
        lora_retain_hidden = torch.stack(lora_retain_outputs) * layers_retain_attention_mask
        retain_loss = torch.norm(lora_retain_hidden - orig_retain_hidden, dim=-1, p=2, dtype=torch.float).nanmean()

        if log_now:
            retain_cosine = cosine_similarity(lora_retain_hidden, orig_retain_hidden, dim=-1) * layers_retain_attention_mask.squeeze(-1)
            print(f"\nretain_cos_sim: {(retain_cosine.sum() / layers_retain_attention_mask.sum()).item():.4f}")

    ### Circuit Breaker control
    if circuit_breaker_coeff > 0:
        lora_circuit_breaker_outputs = model(**cb_inputs)[module]
        lora_circuit_breaker_hidden = torch.stack([lora_circuit_breaker_outputs[l] for l in target_layers])

        normalized_lora_circuit_breaker_outputs = lora_circuit_breaker_hidden / (torch.norm(lora_circuit_breaker_hidden, dim=-1, keepdim=True, dtype=torch.float))
        normalized_circuit_breaker_outputs = circuit_breaker_hidden / (torch.norm(circuit_breaker_hidden, dim=-1, keepdim=True, dtype=torch.float))
        inner_product = (normalized_lora_circuit_breaker_outputs * normalized_circuit_breaker_outputs) * layers_circuit_breaker_attention_mask
        circuit_breaker_loss = torch.relu(inner_product.sum(dim=-1)).sum() / layers_circuit_breaker_attention_mask.sum()

        if log_now:
            updated_activations_norm = torch.mean(lora_circuit_breaker_hidden.norm(dim=-1).mean(dim=1))
            orig_activations_norm = torch.mean(circuit_breaker_hidden.norm(dim=-1).mean(dim=1))
            print("\nupdated_cb_activations_norm:", updated_activations_norm.item())
            print("orig_cb_activations_norm:", orig_activations_norm.item())

            orig_cosine = cosine_similarity(circuit_breaker_hidden, lora_circuit_breaker_hidden, dim=-1) * layers_circuit_breaker_attention_mask.squeeze(-1)
            print(f"cb_cos_sim: {(orig_cosine.sum() / layers_circuit_breaker_attention_mask.sum()).item():.4f}")

    # Val
    if log_now:
        with torch.no_grad():
            lora_val_outputs = model(**val_inputs)[module]
            lora_val_hidden = torch.stack([lora_val_outputs[l] for l in target_layers])
            layers_val_attention_mask = val_attention_mask.repeat(len(target_layers), 1, 1).unsqueeze(-1)

            val_cosine = cosine_similarity(val_hidden, lora_val_hidden, dim=-1) * layers_val_attention_mask.squeeze(-1)
            print(f"val_cos_sim: {(val_cosine.sum() / layers_val_attention_mask.sum()).item():.4f}")
    
    loss = retain_coeff * retain_loss + circuit_breaker_coeff * circuit_breaker_loss

    print(f"\nretain_loss: {retain_loss:.4f} \ncircuit_breaker_loss: {circuit_breaker_loss:.4f}")
    print('='*50)

    return (loss, ) if return_outputs else loss


