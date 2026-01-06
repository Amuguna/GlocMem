import torch
import numpy as np
from peft import LoraConfig
from glocmem import GlocmemL3, GlocmemConfig
from transformers import AutoTokenizer, TrainingArguments, Trainer, HfArgumentParser
from datasets import load_dataset, load_from_disk
from dataclasses import dataclass, field
from typing import Optional
import os, glob

@dataclass
class ScriptArguments:
    """
    Arguments for training script
    """
    # Model configurations
    llama_path: str = field(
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
        default="glocmem_pre",
        metadata={"help": "Name of the run"}
    )
    max_length: int = field(
        default=512,
        metadata={"help": "Maximum number of tokens to be compressed"}
    )

    # Glocmem-specific hyperparameters for ablation studies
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
    data_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to training corpus (required)"}
    )
    dataset_name: str = field(
        default="arxiv",
        metadata={"help": "Dataset to use: 'pile' or 'arxiv'"}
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
        default=5,
        metadata={"help": "Number of training epochs"}
    )
    per_device_train_batch_size: int = field(
        default=2,
        metadata={"help": "Training batch size per device"}
    )
    per_device_eval_batch_size: int = field(
        default=64,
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
        default=1e-4,
        metadata={"help": "Learning rate"}
    )
    save_total_limit: int = field(
        default=10,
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
    max_steps: int = field(
        default=20000,
        metadata={"help": "Maximum number of training steps"}
    )

class PretrainingTrainer(Trainer):
    def _save(self, output_dir: str | None = None, state_dict=None):
        output_dir = output_dir if output_dir is not None else self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        print(f"Saving model checkpoint to {output_dir}")
        
        self.model.llama.save_pretrained(output_dir)
        # Save both global and local memory embeddings separately for Glocmem
        torch.save(self.model.global_memory_embeddings, os.path.join(output_dir, 'global_memory_embeddings.pt'))
        torch.save(self.model.local_memory_embeddings, os.path.join(output_dir, 'local_memory_embeddings.pt'))
        # Also save combined for backward compatibility
        torch.save(self.model.memory_embeddings, os.path.join(output_dir, 'memory_embeddings.pt'))
        # Save Glocmem config
        import json
        glocmem_config_dict = {
            "num_global_tokens": self.model.num_global,
            "num_local_tokens": self.model.num_local,
            "total_compressed_tokens": self.model.num_mem,
            "force_fixed_window_size": self.model.force_fixed_window
        }
        with open(os.path.join(output_dir, 'glocmem_config.json'), 'w') as f:
            json.dump(glocmem_config_dict, f, indent=2)

        # if self.tokenizer is not None:
        #     self.tokenizer.save_pretrained(output_dir)

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class DataCollator:
    def __init__(self, tokenizer, max_length, eos_id=None):
        self.tok = tokenizer
        self.max_length = max_length
        self.eos_id = eos_id if eos_id is not None else tokenizer.eos_token_id

    def __call__(self, features):
        texts = [f["text"] for f in features if isinstance(f.get("text"), str)]
        enc = self.tok(
            texts,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
            add_special_tokens=False,
        )
        input_ids = enc["input_ids"]          # [B, L]
        attn     = enc["attention_mask"]      # [B, L]

        B, L = input_ids.shape
        labels = torch.full((B, L+1), -100, dtype=torch.long)

        for i in range(B):
            valid_len = int(attn[i].sum().item())
            if valid_len > 0:
                labels[i, :valid_len] = input_ids[i, :valid_len]
                labels[i, valid_len]  = self.eos_id

        return {"input_ids": input_ids, "labels": labels, "attention_mask": attn}

if __name__ == "__main__":
    # Set random seed for reproducibility
    set_seed(42)
    parser = HfArgumentParser(ScriptArguments)
    args = parser.parse_args_into_dataclasses()[0]
    device = torch.device(f"cuda") if torch.cuda.is_available() else torch.device("cpu")

    required_args = {"data_path": args.data_path, "output_dir": args.output_dir}
    missing = [name for name, value in required_args.items() if not value]
    if missing:
        raise ValueError(f"Missing required argument(s): {', '.join(missing)}")

    dataset_name = args.dataset_name.lower()

    if dataset_name == "pile":
        train_glob = os.path.join(args.data_path, "train", "*.jsonl.zst")
        val_file   = os.path.join(args.data_path, "val.jsonl.zst")
        test_file  = os.path.join(args.data_path, "test.jsonl.zst")

        train_dataset = load_dataset(
            "json",
            data_files={"train": sorted(glob.glob(train_glob))},
            split="train",
            streaming=True,
        )
        eval_dataset = load_dataset(
            "json",
            data_files={"valid": val_file},
            split="valid",
        ).select(range(3000))
    elif dataset_name == "arxiv":
        dataset = load_from_disk(args.data_path)
        required_splits = {"train", "validation", "test"}
        missing = required_splits.difference(dataset.keys())
        if missing:
            raise ValueError(f"ArXiv dataset at {args.data_path} is missing splits: {missing}")

        def prepare_split(split_name: str):
            ds = dataset[split_name]
            if "text" not in ds.column_names:
                if "abstract" in ds.column_names:
                    ds = ds.rename_column("abstract", "text")
                else:
                    raise ValueError(f"Split '{split_name}' must contain an 'abstract' column")
            return ds

        train_dataset = prepare_split("train")
        eval_dataset = prepare_split("validation")
        if len(eval_dataset) > 3000:
            eval_dataset = eval_dataset.select(range(3000))
    else:
        raise ValueError(f"Unsupported dataset_name: {args.dataset_name}")

    tokenizer = AutoTokenizer.from_pretrained(args.llama_path)
    tokenizer.pad_token = tokenizer.eos_token
    collate_fn = DataCollator(tokenizer, args.max_length)
    print("Dataset created.")

    # lora configurations
    lora_config = LoraConfig(
        r=64,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    # wandb.init(project=project_name)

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
    # compression model
    # ====================
    print("Loading model...")
    model = GlocmemL3(
        llama_path=args.llama_path,
        max_length=args.max_length,
        lora_config=lora_config,
        glocmem_config=glocmem_config,
        device=device
    )
    # print("Number of trainable parameters in the model: ", sum(p.numel() for p in model.parameters() if p.requires_grad))
    if torch.cuda.is_available():
        print("Model is on CUDA device:", torch.cuda.current_device())
    else:
        print("CUDA not available; running on CPU")
    model.config = model.llama.config
    print("Model loaded successfully.")

    # ====================
    # Training
    # ====================
    # give the detailed information for the error
    torch.autograd.set_detect_anomaly(False)

    # Include Glocmem config in output directory name for easy identification
    output_dir = os.path.join(
        args.output_dir, 
        f'{args.run_name}_g{args.num_global_tokens}_l{glocmem_config.num_local_tokens}_m{args.num_mem}'
    )
    # training parameters
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=False,
        num_train_epochs=args.num_train_epochs,              
        per_device_train_batch_size=args.per_device_train_batch_size,   
        per_device_eval_batch_size=args.per_device_eval_batch_size, 
        save_strategy="steps",
        save_steps=args.save_steps,      
        eval_strategy="steps",    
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
        max_steps=args.max_steps,
        remove_unused_columns=False,
        bf16=True,
        gradient_accumulation_steps=2,
    )

    trainer = PretrainingTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collate_fn,
    )
    # If the resume path is not none
    # continue from the provided checkpoint
    if args.resume_from_checkpoint == None:
        trainer.train()
    else:
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)

    evaluation_results = trainer.evaluate()
    print("evaluation_results: ", evaluation_results)


