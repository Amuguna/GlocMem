GlocMem (Glocal Memory)
==================================

This project contains pretraining, finetuning, and prediction code for GlocMem (Glocal Memory) models built on Hugging Face Transformers and PEFT LoRA. GlocMem introduces global and local memory tokens to compress long contexts while preserving both coarse and fine-grained information.

Repository layout
-----------------
- codes/pretraining/: Glocmem pretraining
- codes/finetuning/: Glocmem QA finetuning
- codes/prediction/: Inference for regeneration and QA

Environment
-----------
- Python 3.10+ recommended
- Key packages: torch (bfloat16 capable GPU advised), transformers, peft, datasets, nltk, rouge, tqdm
- For QA eval: download NLTK punkt data to `./nltk_data` or run `python -m nltk.downloader punkt`

Setup
-----
1) Create and activate an environment (example):
	 ```bash
	 conda create -n glocmem python=3.10 -y
	 conda activate glocmem
	 ```
2) Install dependencies (adjust CUDA wheel as needed):
	 ```bash
	 pip install -r requirements.txt
	 ```
3) (Optional) Place model/data under your own paths; no hardcoded personal paths are required.

Pretraining (compression)
-------------------------
Script: [codes/pretraining/train_glocmem.py](codes/pretraining/train_glocmem.py)

Example (arXiv split on disk):
```bash
python codes/pretraining/train_glocmem.py \
	--llama_path meta-llama/Llama-3.1-8B-Instruct \
	--data_path /path/to/arxiv_dataset \
	--dataset_name arxiv \
	--output_dir /path/to/outputs/pretrain \
	--num_mem 16 --num_global_tokens 2
```
Outputs: LoRA weights plus global/local memory embeddings and `glocmem_config.json` in the run directory.

Finetuning (QA)
---------------
Script: [codes/finetuning/finetune_glocmem.py](codes/finetuning/finetune_glocmem.py)

Example:
```bash
python codes/finetuning/finetune_glocmem.py \
	--model_path meta-llama/Llama-3.1-8B-Instruct \
	--train_text_path /path/to/train.jsonl \
	--test_text_path /path/to/valid.jsonl \
	--lora_path /path/to/pretrained_lora_dir \
	--output_dir /path/to/outputs/finetune \
	--num_mem 16 --num_global_tokens 2
```
Outputs: LoRA adapter, memory embeddings, `glocmem_config.json`, and evaluation metrics.

Prediction / Evaluation
-----------------------
Regeneration: [codes/prediction/predict_regenerate_glocmem.py](codes/prediction/predict_regenerate_glocmem.py)

```bash
python codes/prediction/predict_regenerate_glocmem.py \
	--lora_path /path/to/finetuned_or_pretrained_lora \
	--data_path /path/to/dataset \
	--dataset_name arxiv_eval \
```

QA: [codes/prediction/predict_qa_glocmem.py](codes/prediction/predict_qa_glocmem.py)

```bash
python codes/prediction/predict_qa_glocmem.py \
	--lora-path /path/to/finetuned_lora \
	--dataset-path /path/to/PwC_test.jsonl or /path/to/QA_benchmark \
	--model-path meta-llama/Llama-3.1-8B-Instruct \
	--num-mem 16 --num-global-tokens 2
```

Both scripts save predictions and metrics CSVs under `./predictions/...` by default. They first try to load `glocmem_config.json`.

Troubleshooting
---------------
- CUDA not available: scripts log and proceed on CPU, but training/inference will be slow.
- Tokenizer BOS missing (e.g., some Qwen variants): the code attempts to set `<|im_start|>`; otherwise it raises a clear error.
- Missing NLTK data: install `punkt` as noted above.
- Memory embeddings not found: prediction scripts expect `global_memory_embeddings.pt` and `local_memory_embeddings.pt` (or `memory_embeddings.pt`) in the LoRA directory.

License
-------
See [LICENSE](LICENSE).
