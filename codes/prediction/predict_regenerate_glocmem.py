"""
Prediction/Evaluation script for Glocmem (Hybrid-Scope Compression) model.

This script evaluates the text regeneration performance of a trained Glocmem model
by compressing input texts and then regenerating them from the compressed representation.

Usage:
    python predict_regenerate_glocmem.py \
        --lora_path /path/to/glocmem_checkpoint \
        --data_path /path/to/dataset \
        --dataset_name pile \
        --num_texts 1000 \
        --batch_size 8
"""

import csv
import hashlib
import json
import os
import random
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import nltk
import numpy as np
import torch
from datasets import load_dataset, load_from_disk
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from peft import PeftModel
from rouge import Rouge
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, HfArgumentParser

from glocmem_pred import GlocmemPred, GlocmemConfig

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


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def sanitize_model_path(model_path: str) -> str:
    path = Path(model_path)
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
        "exact_match": 1.0 if reference == candidate else 0.0,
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


@dataclass
class PredictionArguments:
    """Arguments for Glocmem prediction/evaluation."""
    lora_path: str = field(metadata={"help": "Path to the trained Glocmem model checkpoint"})
    data_path: Optional[str] = field(default=None, metadata={"help": "Path to evaluation data"})
    dataset_name: str = field(default="arxiv_eval", metadata={"help": "Dataset to use: 'pile' or 'arxiv'"})
    output_dir: str = field(default="predictions/glocmem", metadata={"help": "Directory to save prediction results"})
    run_name: str = field(default=None, metadata={"help": "A name for this prediction run (auto-generated if None)"})
    max_length: int = field(default=512, metadata={"help": "Maximum number of tokens in the input text"})
    
    # Glocmem-specific arguments (will be overridden by glocmem_config.json if present)
    num_mem: int = field(default=16, metadata={"help": "Total number of compressed tokens (N_G + N_L)"})
    num_global_tokens: int = field(default=2, metadata={"help": "Number of global tokens (N_G)"})
    force_fixed_window_size: Optional[int] = field(default=None, metadata={"help": "Fixed window size for local tokens"})
    
    max_new_tokens: int = field(default=512, metadata={"help": "Maximum number of new tokens to generate"})
    batch_size: int = field(default=8, metadata={"help": "Batch size for prediction"})
    num_texts: int = field(default=10, metadata={"help": "Number of texts to process from the dataset"})
    llama_path: str = field(default="meta-llama/Llama-3.2-3B-Instruct", metadata={"help": "Path to base LLM"})
    prompt: str = field(default="bos", metadata={"help": "Prompt token used for decoding"})
    seed: int = field(default=42, metadata={"help": "Random seed for reproducibility"})


class RegenerationDataset(Dataset):
    """Dataset wrapper for regeneration evaluation."""

    def __init__(
        self,
        texts: List[str],
        tokenizer: AutoTokenizer,
        max_length: int,
    ) -> None:
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> Dict[str, object]:
        text = self.texts[index]
        tokenized = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_ids = tokenized.input_ids.squeeze(0)
        
        # Decode truncated text as target
        target_text = self.tokenizer.decode(
            input_ids,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        
        return {
            "id": index,
            "input_ids": input_ids,
            "original_text": text,
            "target_text": target_text,
        }


def build_collate_fn(tokenizer: AutoTokenizer, max_length: int) -> Callable[[List[Dict[str, object]]], Dict[str, object]]:
    def _collate(batch: List[Dict[str, object]]) -> Dict[str, object]:
        # Pad input_ids to max_length
        input_ids_list = [item["input_ids"] for item in batch]
        padded_input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids_list,
            batch_first=True,
            padding_value=tokenizer.pad_token_id,
        )
        # Ensure all sequences have max_length
        if padded_input_ids.shape[1] < max_length:
            padding = torch.full(
                (padded_input_ids.shape[0], max_length - padded_input_ids.shape[1]),
                tokenizer.pad_token_id,
                dtype=padded_input_ids.dtype,
            )
            padded_input_ids = torch.cat([padded_input_ids, padding], dim=1)
        else:
            padded_input_ids = padded_input_ids[:, :max_length]
        
        # Create attention mask (1 for valid tokens, 0 for padding)
        attention_mask = (padded_input_ids != tokenizer.pad_token_id).long()
        
        return {
            "input_ids": padded_input_ids,
            "attention_mask": attention_mask,
            "ids": [item["id"] for item in batch],
            "original_texts": [item["original_text"] for item in batch],
            "target_texts": [item["target_text"] for item in batch],
        }

    return _collate


def load_evaluation_dataset(args: PredictionArguments) -> List[str]:
    """Load evaluation dataset based on dataset_name."""
    dataset_name = args.dataset_name.lower()

    if dataset_name == "pile":
        test_file = os.path.join(args.data_path, "test.jsonl.zst")
        dataset = load_dataset(
            "json",
            data_files={"test": test_file},
            split="test",
        )
        if args.num_texts and len(dataset) > args.num_texts:
            dataset = dataset.select(range(args.num_texts))
        texts = [item["text"] for item in dataset if item.get("text")]
    elif dataset_name == "arxiv":
        dataset = load_from_disk(args.data_path)
        required_splits = {"test"}
        missing = required_splits.difference(dataset.keys())
        if missing:
            raise ValueError(f"ArXiv dataset at {args.data_path} is missing splits: {missing}")

        test_dataset = dataset["test"]
        if "text" not in test_dataset.column_names:
            if "abstract" in test_dataset.column_names:
                test_dataset = test_dataset.rename_column("abstract", "text")
            else:
                raise ValueError("Test split must contain a 'text' or 'abstract' column")

        if args.num_texts and len(test_dataset) > args.num_texts:
            test_dataset = test_dataset.select(range(args.num_texts))
        texts = [item["text"] for item in test_dataset if item.get("text")]

    elif dataset_name == "arxiv_eval":
        dataset = load_dataset("json", data_files=args.data_path)
        # test_dataset = dataset  # Directly use as Dataset
        test_dataset = dataset['train']
        if "text" not in test_dataset.column_names:
            if "abstract" in test_dataset.column_names:
                test_dataset = test_dataset.rename_column("abstract", "text")
            else:
                raise ValueError("Dataset must contain a 'text' or 'abstract' column")

        if args.num_texts and len(test_dataset) > args.num_texts:
            test_dataset = test_dataset.select(range(args.num_texts))
        texts = [item["text"] for item in test_dataset if item.get("text")]

    else:
        raise ValueError(f"Unsupported dataset_name: {args.dataset_name}")

    return texts


def load_glocmem_config(lora_path: str, args: PredictionArguments) -> GlocmemConfig:
    """
    Load Glocmem configuration from the checkpoint directory.
    Falls back to command-line arguments if config file is not found.
    """
    glocmem_config_path = os.path.join(lora_path, 'glocmem_config.json')
    legacy_hsc_config_path = os.path.join(lora_path, 'hsc_config.json')
    
    if os.path.exists(glocmem_config_path):
        print(f"Loading Glocmem config from {glocmem_config_path}")
        glocmem_config = GlocmemConfig.from_json(glocmem_config_path)
    elif os.path.exists(legacy_hsc_config_path):
        print(f"Glocmem config not found; loading legacy HSC config from {legacy_hsc_config_path}")
        glocmem_config = GlocmemConfig.from_json(legacy_hsc_config_path)
    else:
        print("Config file not found; using command-line arguments")
        glocmem_config = GlocmemConfig(
            num_global_tokens=args.num_global_tokens,
            total_compressed_tokens=args.num_mem,
            force_fixed_window_size=args.force_fixed_window_size,
        )
    
    return glocmem_config


def run_evaluation(args: PredictionArguments) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    if not args.data_path:
        raise ValueError("--data_path is required for evaluation.")

    # Generate run_name if not provided
    if args.run_name is None:
        run_name = sanitize_model_path(args.lora_path)
    else:
        run_name = args.run_name

    os.makedirs(args.output_dir, exist_ok=True)

    # Load Glocmem configuration from checkpoint
    hsc_config = load_glocmem_config(args.lora_path, args)
    print(f"[Glocmem] Using config: Global={hsc_config.num_global_tokens}, Local={hsc_config.num_local_tokens}, Total={hsc_config.total_compressed_tokens}")
    if hsc_config.force_fixed_window_size:
        print(f"[Glocmem] Fixed window size: {hsc_config.force_fixed_window_size}")

    # Load the base model (always use SDPA for Glocmem attention masks, including Qwen)
    print("Loading model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.llama_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    
    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.llama_path)
    tokenizer.pad_token = tokenizer.eos_token

    # Load the PEFT model (adapter)
    model_peft = PeftModel.from_pretrained(base_model, args.lora_path)

    # Create the GlocmemPred model instance
    model = GlocmemPred(
        model=model_peft,
        tokenizer=tokenizer,
        max_length=args.max_length,
        hsc_config=hsc_config,
        device=device,
    )
    
    # Load the trained memory embeddings
    # Try to load separate global/local embeddings first, fall back to combined
    global_emb_path = os.path.join(args.lora_path, 'global_memory_embeddings.pt')
    local_emb_path = os.path.join(args.lora_path, 'local_memory_embeddings.pt')
    combined_emb_path = os.path.join(args.lora_path, 'memory_embeddings.pt')
    
    if os.path.exists(global_emb_path) and os.path.exists(local_emb_path):
        print("Loading separate global and local memory embeddings...")
        # Load without weights_only to handle nn.Parameter objects saved by train_glocmem.py
        global_emb = torch.load(global_emb_path, map_location='cpu')
        local_emb = torch.load(local_emb_path, map_location='cpu')
        # Handle both nn.Parameter and Tensor cases
        if hasattr(global_emb, 'data'):
            model.global_memory_embeddings.data = global_emb.data.clone()
        else:
            model.global_memory_embeddings.data = global_emb.clone()
        if hasattr(local_emb, 'data'):
            model.local_memory_embeddings.data = local_emb.data.clone()
        else:
            model.local_memory_embeddings.data = local_emb.clone()
        print(f"  Global embeddings shape: {model.global_memory_embeddings.shape}")
        print(f"  Local embeddings shape: {model.local_memory_embeddings.shape}")
    elif os.path.exists(combined_emb_path):
        print("Loading combined memory embeddings...")
        combined_emb = torch.load(combined_emb_path, map_location='cpu')
        # Handle both nn.Parameter and Tensor cases
        if hasattr(combined_emb, 'data'):
            combined_emb = combined_emb.data
        # Split combined embeddings into global and local
        model.global_memory_embeddings.data = combined_emb[:, :hsc_config.num_global_tokens, :].clone()
        model.local_memory_embeddings.data = combined_emb[:, hsc_config.num_global_tokens:, :].clone()
        print(f"  Combined embeddings shape: {combined_emb.shape}")
        print(f"  Global embeddings shape: {model.global_memory_embeddings.shape}")
        print(f"  Local embeddings shape: {model.local_memory_embeddings.shape}")
    else:
        raise FileNotFoundError(f"Memory embeddings not found in {args.lora_path}")
    
    model = model.to(device)
    model.eval()
    print("Model loaded successfully.")
    print(f"Glocmem Info: {model.get_hsc_info()}")

    # Load dataset
    print(f"Loading {args.dataset_name} dataset...")
    texts = load_evaluation_dataset(args)
    print(f"Loaded {len(texts)} texts for evaluation.")

    # Create dataset and dataloader
    dataset = RegenerationDataset(texts, tokenizer, args.max_length)
    collate_fn = build_collate_fn(tokenizer, args.max_length)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # Output paths
    prediction_csv_path = os.path.join(args.output_dir, f"{run_name}_predictions.csv")
    metrics_csv_path = os.path.join(args.output_dir, f"{run_name}_metrics.csv")
    summary_csv_path = os.path.join(args.output_dir, f"{run_name}_metrics_summary.csv")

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
    auto_stop_count = 0
    sample_count = 0

    # Run evaluation
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            input_ids = batch["input_ids"].to(device)  # [B, max_length]
            batch_size_actual = input_ids.shape[0]

            # Compress (batch) with Glocmem attention
            # Pass attention_mask for per-sample local window computation
            attention_mask = batch["attention_mask"].to(device)
            _sync_if_cuda(device)
            compress_start = time.perf_counter()
            past_key_values = model.compress(text_tokens=input_ids, attention_mask=attention_mask)
            _sync_if_cuda(device)
            compress_duration = time.perf_counter() - compress_start
            per_sample_compress = compress_duration / batch_size_actual

            # Predict (batch)
            _sync_if_cuda(device)
            predict_start = time.perf_counter()
            predictions, endeds, generated_lens = model.predict(
                past_key_values=past_key_values,
                max_new_tokens=args.max_new_tokens,
                prompt=args.prompt,
            )
            _sync_if_cuda(device)
            predict_duration = time.perf_counter() - predict_start
            per_sample_predict = predict_duration / batch_size_actual

            # Process each sample in batch
            for idx in range(batch_size_actual):
                sample_id = batch["ids"][idx]
                prediction = predictions[idx] if predictions[idx] is not None else ""
                ended = endeds[idx]
                generated_len = generated_lens[idx]
                target_text = batch["target_texts"][idx]
                original_text = batch["original_texts"][idx]

                if ended:
                    auto_stop_count += 1

                # Compute metrics
                metrics = compute_metrics(target_text, prediction)

                for key in metric_keys:
                    aggregate_metrics[key] += metrics[key]

                detailed_rows.append({
                    "sample_id": sample_id,
                    **{key: metrics[key] for key in metric_keys},
                    "generated_tokens": generated_len,
                    "compress_time_s": per_sample_compress,
                    "predict_time_s": per_sample_predict,
                    "stopped_by_token": 1 if ended else 0,
                })

                prediction_rows.append({
                    "sample_id": sample_id,
                    "original_text": original_text,
                    "target_text": target_text,
                    "prediction": prediction,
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
        "auto_stop_ratio": auto_stop_count / sample_count,
        "samples": sample_count,
        "model_path": args.llama_path,
        "lora_path": args.lora_path,
        "num_mem": hsc_config.total_compressed_tokens,
        "num_global_tokens": hsc_config.num_global_tokens,
        "num_local_tokens": hsc_config.num_local_tokens,
        "force_fixed_window_size": hsc_config.force_fixed_window_size,
        "max_length": args.max_length,
        "max_new_tokens": args.max_new_tokens,
    }

    # Save predictions to CSV
    prediction_fieldnames = [
        "sample_id",
        "original_text",
        "target_text",
        "prediction",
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
            # Flatten metrics dict into row
            flat_row = {
                "sample_id": row["sample_id"],
                "original_text": row["original_text"],
                "target_text": row["target_text"],
                "prediction": row["prediction"],
                **row["metrics"],
                "generated_tokens": row["generated_tokens"],
                "compress_time_s": row["compress_time_s"],
                "predict_time_s": row["predict_time_s"],
                "stopped_by_token": 1 if row["stopped_by_token"] else 0,
            }
            writer.writerow(flat_row)

    # Save detailed metrics to CSV
    metric_fieldnames = [
        "sample_id",
        *metric_keys,
        "generated_tokens",
        "compress_time_s",
        "predict_time_s",
        "stopped_by_token",
    ]

    with open(metrics_csv_path, "w", encoding="utf-8", newline="") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=metric_fieldnames)
        writer.writeheader()
        for row in detailed_rows:
            writer.writerow(row)

    # Save summary metrics to CSV
    with open(summary_csv_path, "w", encoding="utf-8", newline="") as summary_file:
        writer = csv.writer(summary_file)
        writer.writerow(["metric", "value"])
        for key, value in averages.items():
            writer.writerow([key, value])

    print(f"\nEvaluation completed!")
    print(f"Saved predictions to {prediction_csv_path}")
    print(f"Saved detailed metrics to {metrics_csv_path}")
    print(f"Saved summary metrics to {summary_csv_path}")
    print(f"\nHSC Configuration:")
    print(f"  Global tokens: {hsc_config.num_global_tokens}")
    print(f"  Local tokens: {hsc_config.num_local_tokens}")
    print(f"  Total compressed tokens: {hsc_config.total_compressed_tokens}")
    print(f"  Fixed window size: {hsc_config.force_fixed_window_size}")
    print(f"\nSummary:")
    print(f"  Samples: {sample_count}")
    print(f"  Auto-stop ratio: {averages['auto_stop_ratio']:.4f}")
    print(f"  ROUGE-1 F1: {averages['rouge-1-f']:.4f}")
    print(f"  ROUGE-2 F1: {averages['rouge-2-f']:.4f}")
    print(f"  ROUGE-L F1: {averages['rouge-l-f']:.4f}")
    print(f"  BLEU: {averages['bleu']:.4f}")
    print(f"  F1: {averages['f1']:.4f}")


if __name__ == "__main__":
    parser = HfArgumentParser(PredictionArguments)
    args = parser.parse_args_into_dataclasses()[0]
    run_evaluation(args)
