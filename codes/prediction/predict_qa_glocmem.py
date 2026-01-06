"""
Prediction/Evaluation script for Glocmem (Hybrid-Scope Compression) model after QA finetuning.

This script evaluates the QA performance of a finetuned Glocmem model
by compressing input contexts using global and local tokens and then generating answers.

Glocmem uses:
- Global Tokens (N_G): Attend to the entire input text for high-level context
- Local Tokens (N_L): Attend only to specific local windows for fine-grained details

Usage:
    python predict_qa_glocmem.py \
        --lora-path /path/to/glocmem_finetuned_checkpoint \
        --dataset-path /path/to/PwC_test.jsonl \
        --num-mem 16 \
        --num-global-tokens 2 \
        --batch-size 32
"""
import argparse
import csv
import hashlib
import json
import os
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import nltk
import numpy as np
import torch
import torch.nn as nn
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from peft import PeftModel
from rouge import Rouge
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

import sys

CURRENT_DIR = Path(__file__).resolve().parents[1]
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from finetuning.utils import PwCDataset


# NLTK setup
PROJECT_ROOT = Path(__file__).resolve().parents[2]
NLTK_DATA_DIR = PROJECT_ROOT / "nltk_data"
if NLTK_DATA_DIR.exists():
    nltk.data.path.append(str(NLTK_DATA_DIR))
try:
    nltk.data.find("tokenizers/punkt")
except LookupError as exc:
    raise RuntimeError(
        "NLTK punkt tokenizer not found. Please install it or place it under 'nltk_data'."
    ) from exc

ROUGE = Rouge()
SMOOTHING = SmoothingFunction().method1


@dataclass
class GlocmemConfig:
    """
    Configuration for Glocmem.
    
    Args:
        num_global_tokens: Number of global tokens that attend to entire input (default: 2)
        total_compressed_tokens: Total number of compressed tokens N = N_G + N_L (default: 16)
        force_fixed_window_size: If set, uses fixed window stride instead of dynamic window (default: None)
    """
    num_global_tokens: int = 2
    total_compressed_tokens: int = 16
    force_fixed_window_size: Optional[int] = None
    
    @property
    def num_local_tokens(self) -> int:
        """Number of local tokens = Total - Global"""
        return self.total_compressed_tokens - self.num_global_tokens
    
    @classmethod
    def from_dict(cls, config_dict: dict) -> "GlocmemConfig":
        """Create GlocmemConfig from a dictionary."""
        return cls(
            num_global_tokens=config_dict.get("num_global_tokens", 2),
            total_compressed_tokens=config_dict.get("total_compressed_tokens", 16),
            force_fixed_window_size=config_dict.get("force_fixed_window_size", None),
        )
    
    @classmethod
    def from_json(cls, json_path: str) -> "GlocmemConfig":
        """Load GlocmemConfig from a JSON file."""
        with open(json_path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def sanitize_lora_path(lora_path: str) -> str:
    path = Path(lora_path)
    tail_parts: Sequence[str]
    if len(path.parts) >= 2:
        tail_parts = path.parts[-2:]
    else:
        tail_parts = path.parts
    base = "__".join(tail_parts) if tail_parts else path.name
    safe_base = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "_" for ch in base)
    digest = hashlib.md5(str(path.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"{safe_base}_{digest}"


def compute_f1(reference_tokens: Sequence[str], candidate_tokens: Sequence[str]) -> float:
    common = Counter(reference_tokens) & Counter(candidate_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(candidate_tokens)
    recall = num_same / len(reference_tokens)
    return (2 * precision * recall) / (precision + recall)


def compute_metrics(reference: str, candidate: str) -> Dict[str, float]:
    reference = reference.strip()
    candidate = candidate.strip()


    def normalize_answer(text: str) -> str:
        """Lower text and remove punctuation, articles and extra whitespace."""
        import re
        import string

        def remove_articles(t: str) -> str:
            return re.sub(r"\b(a|an|the)\b", " ", t)

        def white_space_fix(t: str) -> str:
            return " ".join(t.split())

        def remove_punc(t: str) -> str:
            exclude = set(string.punctuation)
            return "".join(ch for ch in t if ch not in exclude)

        def lower(t: str) -> str:
            return t.lower()

        return white_space_fix(remove_articles(remove_punc(lower(text))))

    metrics = {
        "rouge-1-p": 0.0,
        "rouge-1-r": 0.0,
        "rouge-1-f": 0.0,
        "rouge-2-p": 0.0,
        "rouge-2-r": 0.0,
        "rouge-2-f": 0.0,
        "rouge-l-p": 0.0,
        "rouge-l-r": 0.0,
        "rouge-l-f": 0.0,
        "bleu": 0.0,
        "exact_match": 1.0 if normalize_answer(reference) == normalize_answer(candidate) else 0.0,
        "f1": 0.0,
    }

    if not reference or not candidate:
        return metrics

    try:
        rouge_scores = ROUGE.get_scores(candidate, reference)[0]
        for key in ("rouge-1", "rouge-2", "rouge-l"):
            metrics[f"{key}-p"] = rouge_scores[key]["p"]
            metrics[f"{key}-r"] = rouge_scores[key]["r"]
            metrics[f"{key}-f"] = rouge_scores[key]["f"]
    except ValueError:
        for key in ("rouge-1", "rouge-2", "rouge-l"):
            metrics[f"{key}-p"] = 0.0
            metrics[f"{key}-r"] = 0.0
            metrics[f"{key}-f"] = 0.0

    reference_tokens = nltk.word_tokenize(reference) if reference else []
    candidate_tokens = nltk.word_tokenize(candidate) if candidate else []

    if reference_tokens and candidate_tokens:
        metrics["bleu"] = sentence_bleu([reference_tokens], candidate_tokens, smoothing_function=SMOOTHING)
        metrics["f1"] = compute_f1(reference_tokens, candidate_tokens)

    return metrics


class PwCEvaluationDataset(Dataset):
    """Dataset wrapper for QA evaluation that provides context tokens and metadata."""

    def __init__(self, base_dataset: PwCDataset, max_samples: Optional[int] = None) -> None:
        self.base_dataset = base_dataset
        total_len = len(base_dataset)
        all_indices = list(range(total_len))
        
        # Filter out samples with missing or empty fields
        valid_indices = []
        for idx in all_indices:
            record = base_dataset.text[idx]
            context_text = record.get("input") or record.get("context") or record.get("passage")
            question = record.get("prompt") or record.get("question")
            answer = record.get("answer") or record.get("target") or record.get("output")
            if context_text and question and answer and answer != "":
                valid_indices.append(idx)
        
        if max_samples is not None:
            max_len = min(max_samples, len(valid_indices))
            self.indices = valid_indices[:max_len]
        else:
            self.indices = valid_indices
        self.max_context_length = base_dataset.max_context_length

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Dict[str, object]:
        base_idx = self.indices[index]
        token_item = self.base_dataset[base_idx]
        record = self.base_dataset.text[base_idx]

        context_text = record.get("input") or record.get("context") or record.get("passage")
        question = record.get("prompt") or record.get("question")
        answer = record.get("answer") or record.get("target") or record.get("output")
        if context_text is None or question is None or answer is None or answer == "":
            raise ValueError(f"Sample {base_idx} is missing required fields.")

        sample_id = record.get("id", base_idx)
        context_tokens = token_item["input_ids"][: self.max_context_length].clone().detach()
        # Use tokenizer-provided padding mask to avoid treating pad as real tokens
        attention_mask = token_item["context_attention_mask"][: self.max_context_length].clone().detach()

        return {
            "id": sample_id,
            "context_tokens": context_tokens,
            "attention_mask": attention_mask,
            "context_text": context_text,
            "question": question,
            "answer": answer,
        }


def build_collate_fn() -> Callable[[List[Dict[str, object]]], Dict[str, object]]:
    def _collate(batch: List[Dict[str, object]]) -> Dict[str, object]:
        context_tokens = torch.stack([item["context_tokens"] for item in batch])
        attention_mask = torch.stack([item["attention_mask"] for item in batch])
        return {
            "context_tokens": context_tokens,
            "attention_mask": attention_mask,
            "context_texts": [item["context_text"] for item in batch],
            "questions": [item["question"] for item in batch],
            "answers": [item["answer"] for item in batch],
            "ids": [item["id"] for item in batch],
        }

    return _collate


class GlocmemQAPred(nn.Module):
    """
    Glocmem (Hybrid-Scope Compression) QA Prediction model.
    
    This class loads a finetuned Glocmem model and provides compress/predict methods
    for QA evaluation. It uses SDPA attention with custom masks to implement
    the hybrid-scope attention pattern.
    
    Architecture:
    - Global tokens: Attend to the entire input text
    - Local tokens: Attend only to their designated local windows
    - Decoder: LLaMA (without LoRA) uses the compressed KV cache to generate answers
    """
    
    def __init__(
        self,
        llama_path: str,
        lora_path: str,
        max_context_length: int,
        hsc_config: GlocmemConfig,
        device: torch.device,
    ):
        super().__init__()
        self.device = device
        self.max_context_length = max_context_length
        
        # Glocmem configuration
        self.hsc_config = hsc_config
        self.num_global = hsc_config.num_global_tokens
        self.num_local = hsc_config.num_local_tokens
        self.num_mem = hsc_config.total_compressed_tokens
        self.force_fixed_window = hsc_config.force_fixed_window_size
        
        # Load base model (always use SDPA for Glocmem masks, including Qwen)
        base_model = AutoModelForCausalLM.from_pretrained(
            llama_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        
        # Load LoRA adapter
        self.llama = PeftModel.from_pretrained(base_model, lora_path)
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(llama_path)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Determine hidden dimension and dtype
        embed = self.llama.get_input_embeddings()
        hidden_size = embed.weight.shape[1]
        embed_dtype = embed.weight.dtype
        
        # Initialize memory embeddings
        self.global_memory_embeddings = nn.Parameter(
            torch.randn(1, self.num_global, hidden_size, dtype=embed_dtype).to(device)
        )
        self.global_memory_embeddings.requires_grad = False
        
        self.local_memory_embeddings = nn.Parameter(
            torch.randn(1, self.num_local, hidden_size, dtype=embed_dtype).to(device)
        )
        self.local_memory_embeddings.requires_grad = False
        
        # Load trained memory embeddings
        self._load_memory_embeddings(lora_path)
        
        self.llama = self.llama.to(device)
        self.llama.eval()
        
        print(f"[Glocmem Config] Global tokens: {self.num_global}, Local tokens: {self.num_local}, Total: {self.num_mem}")
        if self.force_fixed_window:
            print(f"[Glocmem Config] Using fixed window size: {self.force_fixed_window}")
        else:
            print("[Glocmem Config] Using dynamic window size based on input length")
    
    def _load_memory_embeddings(self, lora_path: str) -> None:
        """Load memory embeddings from checkpoint."""
        global_emb_path = os.path.join(lora_path, 'global_memory_embeddings.pt')
        local_emb_path = os.path.join(lora_path, 'local_memory_embeddings.pt')
        combined_emb_path = os.path.join(lora_path, 'memory_embeddings.pt')
        
        if os.path.exists(global_emb_path) and os.path.exists(local_emb_path):
            global_emb = torch.load(global_emb_path, map_location='cpu', weights_only=True)
            local_emb = torch.load(local_emb_path, map_location='cpu', weights_only=True)
            
            with torch.no_grad():
                self.global_memory_embeddings.copy_(global_emb.to(self.global_memory_embeddings.dtype))
                self.local_memory_embeddings.copy_(local_emb.to(self.local_memory_embeddings.dtype))
            print(f"Loaded separate global/local memory embeddings from {lora_path}")
        elif os.path.exists(combined_emb_path):
            combined_emb = torch.load(combined_emb_path, map_location='cpu', weights_only=True)
            
            with torch.no_grad():
                self.global_memory_embeddings.copy_(
                    combined_emb[:, :self.num_global, :].to(self.global_memory_embeddings.dtype)
                )
                self.local_memory_embeddings.copy_(
                    combined_emb[:, self.num_global:, :].to(self.local_memory_embeddings.dtype)
                )
            print(f"Loaded and split combined memory embeddings from {lora_path}")
        else:
            print(f"Warning: No memory embeddings found in {lora_path}")
    
    @property
    def memory_embeddings(self) -> torch.Tensor:
        """Combined memory embeddings: [Global Tokens, Local Tokens]"""
        return torch.cat([self.global_memory_embeddings, self.local_memory_embeddings], dim=1)
    
    def _compute_local_windows(self, seq_len: int) -> list:
        """
        Compute the start and end indices for each local token's attention window.
        """
        if self.force_fixed_window:
            window_size = self.force_fixed_window
        else:
            window_size = max(1, seq_len // self.num_local)
        
        windows = []
        for i in range(self.num_local):
            start = i * window_size
            if i == self.num_local - 1:
                end = seq_len
            else:
                end = min((i + 1) * window_size, seq_len)
            windows.append((start, end))
        
        return windows
    
    def _create_glocmem_attention_mask(self, batch_size: int, seq_len: int, attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Create the Glocmem attention mask for the encoder.
        
        Mask structure:
        - Global tokens: Can attend to ALL input tokens
        - Local tokens: Can only attend to their designated local window
        
        Args:
            batch_size: Batch size
            seq_len: Maximum sequence length (padded)
            attention_mask: Optional [B, seq_len] mask for padded tokens (1=valid, 0=padding)
        """
        total_len = seq_len + self.num_mem
        min_val = torch.finfo(torch.bfloat16).min
        
        mask = torch.zeros(batch_size, 1, total_len, total_len, device=self.device, dtype=torch.bfloat16)
        
        # Causal mask for input tokens
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=self.device, dtype=torch.bfloat16),
            diagonal=1
        ) * min_val
        
        for b in range(batch_size):
            mask[b, 0, :seq_len, :seq_len] = causal_mask.clone()
        
        # Input tokens cannot attend to compressed tokens
        mask[:, :, :seq_len, seq_len:] = min_val
        
        # Per-sample processing for compressed tokens
        for b in range(batch_size):
            # Get actual sequence length for this batch item (handle padding)
            if attention_mask is not None:
                actual_len = int(attention_mask[b].sum().item())
            else:
                actual_len = seq_len

            # Prevent any token from attending to padded context positions
            mask[b, 0, :, actual_len:seq_len] = min_val
            
            # Global tokens: attend to all valid input tokens (mask out padding)
            for i in range(self.num_global):
                global_token_idx = seq_len + i
                # Mask out padding positions
                mask[b, 0, global_token_idx, actual_len:seq_len] = min_val
            
            # Local tokens: only attend to their specific window
            windows = self._compute_local_windows(actual_len)
            
            for i, (start, end) in enumerate(windows):
                local_token_idx = seq_len + self.num_global + i
                mask[b, 0, local_token_idx, :seq_len] = min_val
                if end > start:
                    mask[b, 0, local_token_idx, start:end] = 0.0

        # Memory-to-memory masking to enforce hierarchical flow (Global -> Local)
        global_start = seq_len
        local_start = seq_len + self.num_global
        local_end = seq_len + self.num_mem

        # Prevent global tokens from attending to any local token positions
        mask[:, :, global_start:local_start, local_start:local_end] = min_val

        # Prevent local tokens from attending to other local tokens (allow self only)
        for local_offset in range(self.num_local):
            local_idx = local_start + local_offset
            mask[:, :, local_idx, local_start:local_end] = min_val
            mask[:, :, local_idx, local_idx] = 0.0
        
        return mask.clone().contiguous()
    
    @torch.no_grad()
    def compress(self, context_tokens: torch.Tensor, attention_mask: torch.Tensor = None) -> tuple:
        """
        Compress context tokens to KV cache using Glocmem attention.
        
        Args:
            context_tokens: [B, L] input token IDs
            attention_mask: Optional [B, L] attention mask (1=valid, 0=padding)
            
        Returns:
            Tuple of (layer_key, layer_value) for each layer
        """
        context_tokens = context_tokens[:, :self.max_context_length].to(self.device)
        B, L = context_tokens.shape
        
        if attention_mask is not None:
            attention_mask = attention_mask[:, :self.max_context_length].to(self.device)
        
        text_tok_embeddings = self.llama.get_input_embeddings()(context_tokens)
        memory_tok_embeddings = self.memory_embeddings.repeat(B, 1, 1).to(self.device)
        
        encoder_input_embeddings = torch.cat((text_tok_embeddings, memory_tok_embeddings), dim=1)
        
        # Create Glocmem attention mask with per-sample actual lengths
        hsc_mask = self._create_glocmem_attention_mask(B, L, attention_mask)
        
        encoder_output = self.llama(
            inputs_embeds=encoder_input_embeddings,
            attention_mask=hsc_mask,
            use_cache=True
        )
        
        past_key_values = encoder_output.past_key_values
        
        if hasattr(past_key_values, "to_legacy_cache"):
            tuple_pkv = past_key_values.to_legacy_cache()
        else:
            tuple_pkv = past_key_values
        
        # Extract only the compressed tokens' KV
        # trimmed_past_key_values = tuple(
        #     (layer_key[:, :, -self.num_mem:, :], layer_value[:, :, -self.num_mem:, :])
        #     for layer_key, layer_value in tuple_pkv
        # )
        # FIXME
        trimmed_past_key_values = tuple(
            (
                layer_key[:, :, -self.num_mem:, :].clone(), 
                layer_value[:, :, -self.num_mem:, :].clone()
            )
            for layer_key, layer_value in tuple_pkv
        )

        return trimmed_past_key_values
    
    @torch.no_grad()
    def predict(
        self,
        past_key_values: tuple,
        max_new_tokens: int,
        prompts: List[str],
    ) -> tuple:
        """
        Generate answers from compressed context and question prompts.
        
        Args:
            past_key_values: Compressed KV cache from compress()
            max_new_tokens: Maximum tokens to generate
            prompts: List of formatted question prompts
            
        Returns:
            Tuple of (generated_texts, ended_flags, generated_lengths)
        """
        B = past_key_values[0][0].size(0)
        
        # Encode prompts
        prompt_tokens_list = []
        prompt_lengths = []
        max_prompt_len = 0
        for prompt in prompts:
            tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
            prompt_tokens_list.append(tokens)
            prompt_lengths.append(len(tokens))
            max_prompt_len = max(max_prompt_len, len(tokens))

        if max_prompt_len == 0:
            raise ValueError("All prompts are empty; cannot run generation.")

        pad_token_id = self.tokenizer.pad_token_id
        padded_prompts = []
        attention_masks = []
        for tokens in prompt_tokens_list:
            pad_len = max_prompt_len - len(tokens)
            padded_prompts.append(tokens + [pad_token_id] * pad_len)
            attention_masks.append([1] * len(tokens) + [0] * pad_len)

        prompt_tensor = torch.tensor(padded_prompts, device=self.device)
        prompt_attn = torch.tensor(attention_masks, device=self.device)
        prompt_lengths_tensor = torch.tensor(prompt_lengths, device=self.device)
        cache_attn = torch.ones(B, self.num_mem, device=self.device, dtype=prompt_attn.dtype)
        full_attention_mask = torch.cat([cache_attn, prompt_attn], dim=1)

        # Convert to DynamicCache
        cache = DynamicCache.from_legacy_cache(past_key_values)
        
        # Initialize tracking
        generated_tokens_batch = [[] for _ in range(B)]
        ended_batch = [False] * B
        eos_ids = {self.tokenizer.eos_token_id}
        
        # First forward with full prompt
        input_embeddings = self.llama.get_input_embeddings()(prompt_tensor)
        
        with self.llama.disable_adapter():
            output = self.llama(
                inputs_embeds=input_embeddings,
                attention_mask=full_attention_mask,
                past_key_values=cache,
                use_cache=True,
            )
        
        logits = output.logits
        cache = output.past_key_values
        batch_indices = torch.arange(B, device=self.device)
        next_tokens = torch.argmax(logits[batch_indices, prompt_lengths_tensor - 1, :], dim=-1)
        
        # Process first token
        for b in range(B):
            token_id = next_tokens[b].item()
            if token_id in eos_ids:
                ended_batch[b] = True
            if not ended_batch[b]:
                generated_tokens_batch[b].append(token_id)
        
        # Continue generation
        input_tokens = next_tokens.unsqueeze(-1)
        running_attention_mask = full_attention_mask
        
        for _ in range(max_new_tokens - 1):
            if all(ended_batch):
                break
            
            running_attention_mask = torch.cat(
                [
                    running_attention_mask,
                    torch.ones(B, 1, device=self.device, dtype=running_attention_mask.dtype),
                ],
                dim=1,
            )

            input_embeddings = self.llama.get_input_embeddings()(input_tokens)
            
            with self.llama.disable_adapter():
                output = self.llama(
                    inputs_embeds=input_embeddings,
                    attention_mask=running_attention_mask,
                    past_key_values=cache,
                    use_cache=True,
                )
            
            logits = output.logits
            cache = output.past_key_values
            next_tokens = torch.argmax(logits[:, -1, :], dim=-1)
            
            for b in range(B):
                token_id = next_tokens[b].item()
                if token_id in eos_ids and not ended_batch[b]:
                    ended_batch[b] = True
                if not ended_batch[b]:
                    generated_tokens_batch[b].append(token_id)
            
            input_tokens = next_tokens.unsqueeze(-1)
        
        # Decode generated texts
        generated_texts = []
        generated_lengths = []
        for tokens in generated_tokens_batch:
            text = self.tokenizer.decode(
                tokens,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            generated_texts.append(text)
            generated_lengths.append(len(tokens))
        
        return generated_texts, ended_batch, generated_lengths
    
    def get_hsc_info(self) -> dict:
        """Return Glocmem configuration information."""
        return {
            "num_global_tokens": self.num_global,
            "num_local_tokens": self.num_local,
            "total_compressed_tokens": self.num_mem,
            "force_fixed_window_size": self.force_fixed_window,
        }


def load_glocmem_config(lora_path: str, args: argparse.Namespace) -> GlocmemConfig:
    """Load Glocmem configuration from checkpoint or command-line arguments."""
    glocmem_config_path = os.path.join(lora_path, 'glocmem_config.json')
    legacy_hsc_config_path = os.path.join(lora_path, 'hsc_config.json')
    
    if os.path.exists(glocmem_config_path):
        print(f"Loading Glocmem config from {glocmem_config_path}")
        return GlocmemConfig.from_json(glocmem_config_path)
    if os.path.exists(legacy_hsc_config_path):
        print(f"Glocmem config not found; loading legacy HSC config from {legacy_hsc_config_path}")
        return GlocmemConfig.from_json(legacy_hsc_config_path)
    print("Config file not found, using command-line arguments")
    return GlocmemConfig(
        num_global_tokens=args.num_global_tokens,
        total_compressed_tokens=args.num_mem,
        force_fixed_window_size=args.force_fixed_window_size,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Glocmem QA evaluation with batch predictions.")
    parser.add_argument("--dataset-path", required=True, help="Path to the evaluation JSONL file.")
    parser.add_argument("--model-path", default="meta-llama/Llama-3.2-3B-Instruct", help="Base model name or path.")
    parser.add_argument("--lora-path", required=True, help="Path to the finetuned Glocmem LoRA adapter checkpoint.")
    parser.add_argument("--output-dir", default="./predictions/glocmem_qa", help="Directory to store prediction outputs.")
    parser.add_argument("--num-mem", type=int, default=16, help="Total number of compressed tokens (N = N_G + N_L).")
    parser.add_argument("--num-global-tokens", type=int, default=2, help="Number of global tokens (N_G).")
    parser.add_argument("--force-fixed-window-size", type=int, default=None, help="Fixed window size for local tokens (optional).")
    parser.add_argument("--max-context-length", type=int, default=512, help="Maximum number of context tokens.")
    parser.add_argument("--max-qa-len", type=int, default=140, help="Maximum number of QA tokens.")
    parser.add_argument("--max-new-tokens", type=int, default=64, help="Maximum tokens to generate per answer.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for evaluation.")
    parser.add_argument("--device", default=None, help="Computation device (e.g., cuda, cuda:0, cpu).")
    parser.add_argument("--max-samples", type=int, default=None, help="Optional limit on number of samples to evaluate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--prompt-template",
        default="Question: {question} Answer: ",
        help="Prompt template applied before generation.",
    )
    return parser.parse_args()


def run_evaluation(args: argparse.Namespace) -> None:
    device = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    # Load Glocmem configuration
    hsc_config = load_glocmem_config(args.lora_path, args)
    
    print(f"Loading Glocmem model from {args.lora_path}...")
    print(f"[Glocmem] Configuration: Global={hsc_config.num_global_tokens}, Local={hsc_config.num_local_tokens}, Total={hsc_config.total_compressed_tokens}")
    
    model = GlocmemQAPred(
        llama_path=args.model_path,
        lora_path=args.lora_path,
        max_context_length=args.max_context_length,
        hsc_config=hsc_config,
        device=device,
    )
    print("Model loaded successfully.")
    print(f"Glocmem Info: {model.get_hsc_info()}")

    # Create dataset
    base_dataset = PwCDataset(
        args.dataset_path,
        args.model_path,
        args.max_context_length,
        args.max_qa_len,
        hsc_config.total_compressed_tokens,
        "500x",  # Use 500x model type for label format
    )
    dataset = PwCEvaluationDataset(base_dataset, args.max_samples)
    if len(dataset) == 0:
        raise ValueError("The evaluation dataset is empty.")
    print(f"Loaded {len(dataset)} samples for evaluation.")

    collate_fn = build_collate_fn()
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # Setup output paths
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_name = sanitize_lora_path(args.lora_path)

    prediction_csv_path = output_dir / f"{run_name}_predictions.csv"
    metrics_csv_path = output_dir / f"{run_name}_metrics.csv"
    summary_csv_path = output_dir / f"{run_name}_metrics_summary.csv"

    metric_keys = [
        "rouge-1-p", "rouge-1-r", "rouge-1-f",
        "rouge-2-p", "rouge-2-r", "rouge-2-f",
        "rouge-l-p", "rouge-l-r", "rouge-l-f",
        "bleu", "exact_match", "f1",
    ]

    detailed_rows: List[Dict[str, float]] = []
    prediction_rows: List[Dict[str, object]] = []

    aggregate_metrics = {key: 0.0 for key in metric_keys}
    total_generated_tokens = 0.0
    total_compress_time = 0.0
    total_predict_time = 0.0

    # Run evaluation
    with torch.no_grad():
        sample_count = 0
        for batch in tqdm(dataloader, desc="Evaluating"):
            context_tokens = batch["context_tokens"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            # Compress context with Glocmem
            _sync_if_cuda(device)
            compress_start = time.perf_counter()
            past_key_values = model.compress(context_tokens, attention_mask=attention_mask)
            _sync_if_cuda(device)
            compress_duration = time.perf_counter() - compress_start
            per_sample_compress = compress_duration / len(batch["ids"])

            # Format prompts
            prompts = [args.prompt_template.format(question=q) for q in batch["questions"]]

            # Generate answers
            _sync_if_cuda(device)
            predict_start = time.perf_counter()
            predictions, endeds, generated_lens = model.predict(
                past_key_values=past_key_values,
                max_new_tokens=args.max_new_tokens,
                prompts=prompts,
            )
            _sync_if_cuda(device)
            predict_duration = time.perf_counter() - predict_start
            per_sample_predict = predict_duration / len(batch["ids"])

            # Process results
            for idx in range(len(batch["ids"])):
                prediction = predictions[idx] if predictions[idx] else ""
                ended = endeds[idx]
                generated_len = generated_lens[idx]

                reference = batch["answers"][idx]
                metrics = compute_metrics(reference, prediction)

                for key in metric_keys:
                    aggregate_metrics[key] += metrics[key]

                detailed_rows.append({
                    "sample_id": batch["ids"][idx],
                    **{key: metrics[key] for key in metric_keys},
                    "generated_tokens": generated_len,
                    "compress_time_s": per_sample_compress,
                    "predict_time_s": per_sample_predict,
                    "stopped_by_token": 1 if ended else 0,
                })

                prediction_rows.append({
                    "sample_id": batch["ids"][idx],
                    "question": batch["questions"][idx],
                    "context": batch["context_texts"][idx],
                    "ground_truth": reference,
                    "prediction": prediction,
                    "prompt": prompts[idx],
                    "metrics": {key: metrics[key] for key in metric_keys},
                    "generated_tokens": generated_len,
                    "compress_time_s": per_sample_compress,
                    "predict_time_s": per_sample_predict,
                    "stopped_by_token": ended,
                })

                total_generated_tokens += generated_len
                total_compress_time += per_sample_compress
                total_predict_time += per_sample_predict
                sample_count += 1

    # Compute averages
    for key in aggregate_metrics:
        aggregate_metrics[key] /= sample_count

    averages = {
        **aggregate_metrics,
        "generated_tokens_avg": total_generated_tokens / sample_count,
        "compress_time_s_avg": total_compress_time / sample_count,
        "predict_time_s_avg": total_predict_time / sample_count,
        "samples": sample_count,
        "model_path": args.model_path,
        "lora_path": args.lora_path,
        "num_mem": hsc_config.total_compressed_tokens,
        "num_global_tokens": hsc_config.num_global_tokens,
        "num_local_tokens": hsc_config.num_local_tokens,
        "force_fixed_window_size": hsc_config.force_fixed_window_size,
    }

    # Save predictions to CSV
    prediction_fieldnames = [
        "sample_id",
        "question",
        "context",
        "ground_truth",
        "prediction",
        "prompt",
        *metric_keys,
        "generated_tokens",
        "compress_time_s",
        "predict_time_s",
        "stopped_by_token",
    ]

    with open(prediction_csv_path, "w", encoding="utf-8", newline="") as pred_file:
        writer = csv.DictWriter(pred_file, fieldnames=prediction_fieldnames)
        writer.writeheader()
        for row in prediction_rows:
            flat_row = {
                "sample_id": row["sample_id"],
                "question": row["question"],
                "context": row["context"],
                "ground_truth": row["ground_truth"],
                "prediction": row["prediction"],
                "prompt": row["prompt"],
                **row["metrics"],
                "generated_tokens": row["generated_tokens"],
                "compress_time_s": row["compress_time_s"],
                "predict_time_s": row["predict_time_s"],
                "stopped_by_token": 1 if row["stopped_by_token"] else 0,
            }
            writer.writerow(flat_row)

    # Save detailed metrics
    metric_fieldnames = [
        "sample_id", *metric_keys,
        "generated_tokens", "compress_time_s", "predict_time_s", "stopped_by_token",
    ]

    with open(metrics_csv_path, "w", encoding="utf-8", newline="") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=metric_fieldnames)
        writer.writeheader()
        for row in detailed_rows:
            writer.writerow(row)

    # Save summary metrics
    with open(summary_csv_path, "w", encoding="utf-8", newline="") as summary_file:
        writer = csv.writer(summary_file)
        writer.writerow(["metric", "value"])
        for key, value in averages.items():
            writer.writerow([key, value])

    # Print results
    print(f"\nEvaluation completed!")
    print(f"Saved predictions to {prediction_csv_path}")
    print(f"Saved detailed metrics to {metrics_csv_path}")
    print(f"Saved summary metrics to {summary_csv_path}")
    print(f"\nGlocmem Configuration:")
    print(f"  Global tokens: {hsc_config.num_global_tokens}")
    print(f"  Local tokens: {hsc_config.num_local_tokens}")
    print(f"  Total compressed tokens: {hsc_config.total_compressed_tokens}")
    print(f"\nSummary:")
    print(f"  Samples: {sample_count}")
    print(f"  Exact Match: {averages['exact_match']:.4f}")
    print(f"  F1: {averages['f1']:.4f}")
    print(f"  ROUGE-1 F1: {averages['rouge-1-f']:.4f}")
    print(f"  ROUGE-2 F1: {averages['rouge-2-f']:.4f}")
    print(f"  ROUGE-L F1: {averages['rouge-l-f']:.4f}")
    print(f"  BLEU: {averages['bleu']:.4f}")


if __name__ == "__main__":
    run_evaluation(parse_args())
