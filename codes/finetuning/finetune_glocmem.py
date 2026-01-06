import json
import torch
import numpy as np
from peft import LoraConfig
from glocmem_qa import GlocmemQA, GlocmemConfig
from transformers import TrainingArguments, Trainer, HfArgumentParser
from dataclasses import dataclass, field
from typing import Optional
import os
from utils import PwCDataset
from datetime import datetime 
from torch.utils.data import Subset


class GlocmemFtTrainer(Trainer):
    """
    Custom Trainer for Glocmem finetuning.
    Saves LoRA parameters and both global/local memory embeddings.
    """
    def _save(self, output_dir: str | None = None, state_dict=None):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        print(f"Saving model checkpoint to {output_dir}")
        
        # Save LoRA parameters
        self.model.llama.save_pretrained(output_dir)
        
        # Save global and local memory embeddings separately
        torch.save(self.model.global_memory_embeddings, os.path.join(output_dir, 'global_memory_embeddings.pt'))
        torch.save(self.model.local_memory_embeddings, os.path.join(output_dir, 'local_memory_embeddings.pt'))
        
        # Also save combined for backward compatibility
        torch.save(self.model.memory_embeddings, os.path.join(output_dir, 'memory_embeddings.pt'))
        
        # Save Glocmem config
        glocmem_config_dict = {
            "num_global_tokens": self.model.num_global,
            "num_local_tokens": self.model.num_local,
            "total_compressed_tokens": self.model.num_mem,
            "force_fixed_window_size": self.model.force_fixed_window
        }
        with open(os.path.join(output_dir, 'glocmem_config.json'), 'w') as f:
            json.dump(glocmem_config_dict, f, indent=2)


@dataclass
class ScriptArguments:
    """
    Arguments for Glocmem finetuning script
    """
    # Model configurations
    model_path: str = field(
        default="meta-llama/Llama-3.1-8B-Instruct",
        metadata={"help": "Path to pretrained model"}
    )
    num_mem: int = field(
        default=16,
        metadata={"help": "Total number of compressed tokens (N = N_G + N_L)"}
    )
    output_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Directory to save the results (required)"}
    )
    run_name: str = field(
        default="glocmem_finetune",
        metadata={"help": "Name of the run"}
    )
    max_context_length: int = field(
        default=512,
        metadata={"help": "Maximum number of context tokens to be compressed"}
    )
    max_qa_len: int = field(
        default=140,
        metadata={"help": "Maximum number of QA tokens"}
    )

    # Glocmem-specific hyperparameters
    num_global_tokens: int = field(
        default=2,
        metadata={"help": "Number of global tokens that attend to entire input (N_G)"}
    )
    force_fixed_window_size: Optional[int] = field(
        default=None,
        metadata={"help": "If set, uses fixed window stride instead of dynamic window. E.g., 128 for fixed 128-token windows"}
    )

    # Project and paths
    project_name: str = field(
        default="prompt_compression",
        metadata={"help": "Name of the project"}
    )
    train_text_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to training jsonl file (required)"}
    )
    test_text_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to test jsonl file (required)"}
    )
    lora_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to pretrained Glocmem LoRA parameters and memory embeddings (required)"}
    )
    deepspeed_config: Optional[str] = field(
        default=None,
        metadata={"help": "Path to deepspeed configuration"}
    )
    logging_dir: str = field(
        default="logs",
        metadata={"help": "Directory for logging"}
    )
    resume_from_checkpoint: str = field(
        default=None,
        metadata={"help": "Path to checkpoint to resume training from"}
    )

    # Training parameters
    num_train_epochs: int = field(
        default=4,
        metadata={"help": "Number of training epochs"}
    )
    per_device_train_batch_size: int = field(
        default=2,
        metadata={"help": "Training batch size per device"}
    )
    per_device_eval_batch_size: int = field(
        default=16,
        metadata={"help": "Evaluation batch size per device"}
    )
    save_strategy: str = field(
        default="steps",
        metadata={"help": "When to save checkpoints"}
    )
    save_steps: int = field(
        default=500,
        metadata={"help": "Number of steps between checkpoints"}
    )
    eval_strategy: str = field(
        default="steps",
        metadata={"help": "When to run evaluation"}
    )
    eval_steps: int = field(
        default=100,
        metadata={"help": "Number of steps between evaluations"}
    )
    eval_accumulation_steps: int = field(
        default=4,
        metadata={"help": "Number of eval steps to accumulate"}
    )
    logging_steps: int = field(
        default=1,
        metadata={"help": "Number of steps between logging"}
    )
    learning_rate: float = field(
        default=5e-5,
        metadata={"help": "Learning rate"}
    )
    save_total_limit: int = field(
        default=40,
        metadata={"help": "Maximum number of checkpoints to keep"}
    )
    lr_scheduler_type: str = field(
        default="constant_with_warmup",
        metadata={"help": "Type of learning rate scheduler"}
    )
    warmup_steps: int = field(
        default=300,
        metadata={"help": "Number of warmup steps"}
    )


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == "__main__":
    # Set random seed for reproducibility
    set_seed(42)
    parser = HfArgumentParser(ScriptArguments)
    args = parser.parse_args_into_dataclasses()[0]
    device = torch.device(f"cuda") if torch.cuda.is_available() else torch.device("cpu")

    required_args = {
        "train_text_path": args.train_text_path,
        "test_text_path": args.test_text_path,
        "lora_path": args.lora_path,
        "output_dir": args.output_dir,
    }
    missing = [name for name, value in required_args.items() if not value]
    if missing:
        raise ValueError(f"Missing required argument(s): {', '.join(missing)}")

    # Create the train and test datasets
    train_dataset = PwCDataset(
        args.train_text_path, 
        args.model_path, 
        args.max_context_length, 
        args.max_qa_len, 
        args.num_mem
    )
    test_dataset = PwCDataset(
        args.test_text_path, 
        args.model_path, 
        args.max_context_length, 
        args.max_qa_len, 
        args.num_mem
    )
    subset_indices = list(range(3000))
    test_dataset = Subset(test_dataset, subset_indices)
    print("Dataset created.")
    
    # LoRA configurations
    lora_config = LoraConfig(
        r=64,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    # ====================
    # Glocmem Configuration
    # ====================
    glocmem_config = GlocmemConfig(
        num_global_tokens=args.num_global_tokens,
        total_compressed_tokens=args.num_mem,
        force_fixed_window_size=args.force_fixed_window_size
    )
    print(f"[Glocmem] Configuration: {glocmem_config}")
    print(f"[Glocmem] Global tokens: {glocmem_config.num_global_tokens}")
    print(f"[Glocmem] Local tokens: {glocmem_config.num_local_tokens}")
    print(f"[Glocmem] Total compressed tokens: {glocmem_config.total_compressed_tokens}")
    if glocmem_config.force_fixed_window_size:
        print(f"[Glocmem] Fixed window size: {glocmem_config.force_fixed_window_size}")
    else:
        print(f"[Glocmem] Dynamic window size: input_length / {glocmem_config.num_local_tokens}")

    # ====================
    # Glocmem compression model for QA
    # ====================
    print("Loading Glocmem model + LoRA + base model ...")
    model = GlocmemQA(
        model_path=args.model_path,
        max_context_length=args.max_context_length,
        lora_path=args.lora_path,
        lora_config=lora_config,
        glocmem_config=glocmem_config,
        device=device
    )
    print("Number of trainable parameters in the model: ", sum(p.numel() for p in model.parameters() if p.requires_grad))
    if torch.cuda.is_available():
        print("Model is on CUDA device:", torch.cuda.current_device())
    else:
        print("CUDA not available; running on CPU")
    model.config = model.llama.config
    print("model.llama.config: ", model.llama.config)
    print("Glocmem model + LoRA loaded successfully.")

    # ====================
    # Training
    # ====================
    # Disable anomaly detection for performance
    torch.autograd.set_detect_anomaly(False)

    now = datetime.now().strftime("%m%d_%H%M")
    # Include Glocmem config in output directory name for easy identification
    output_dir = os.path.join(
        args.output_dir, 
        f'{args.run_name}_g{args.num_global_tokens}_l{glocmem_config.num_local_tokens}_m{args.num_mem}_{now}'
    )
    
    # Training parameters
    training_args = TrainingArguments(
        output_dir=output_dir,          
        overwrite_output_dir=False,
        num_train_epochs=args.num_train_epochs,              
        per_device_train_batch_size=args.per_device_train_batch_size,   
        per_device_eval_batch_size=args.per_device_eval_batch_size, 
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,      
        eval_strategy=args.eval_strategy,    
        eval_steps=args.eval_steps, 
        eval_accumulation_steps=args.eval_accumulation_steps,
        logging_dir=args.logging_dir,    
        logging_steps=args.logging_steps,
        # deepspeed=args.deepspeed_config,
        learning_rate=args.learning_rate,
        save_total_limit=args.save_total_limit,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=args.warmup_steps,
        report_to="wandb",
        remove_unused_columns=False,
        bf16=True,
        gradient_accumulation_steps=4,
    )

    class CustomDataCollator:
        """Custom collator that handles context_attention_mask"""
        def __call__(self, batch):
            input_ids = torch.stack([item["input_ids"] for item in batch])
            labels = torch.stack([item["labels"] for item in batch])
            context_attention_mask = torch.stack([item["context_attention_mask"] for item in batch])
            return {
                "input_ids": input_ids,
                "labels": labels,
                "context_attention_mask": context_attention_mask,
            }
    
    trainer = GlocmemFtTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        data_collator=CustomDataCollator(),
    )

    # If the resume path is not none
    # continue from the provided checkpoint
    if args.resume_from_checkpoint == None:
        trainer.train()
    else:
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    
    evaluation_results = trainer.evaluate()
    print("evaluation_results: ", evaluation_results)
