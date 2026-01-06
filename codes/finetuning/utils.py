import json
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

def read_jsonl_file(file_path):
    """
    Load QA pairs from PwC/MRQA-style JSONL.

    Supports two layouts:
    1) Flattened records with keys "input", "prompt", "answer" (legacy).
    2) MRQA-style records with "context" and list of "qas" entries, each
       containing "question" and "answers" (list). For this case we expand
       each QA into a separate example with keys input/prompt/answer.
    """
    examples = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            record = json.loads(line.strip())

            # Legacy flat format passthrough
            if all(k in record for k in ("input", "prompt", "answer")):
                examples.append(record)
                continue

            # MRQA-style format expansion
            context = record.get("context", "")
            for qa in record.get("qas", []):
                question = qa.get("question", "")
                answers = qa.get("answers", []) or [""]
                # Pick the first non-empty answer if available
                first_answer = next((a for a in answers if isinstance(a, str) and a.strip()), "")
                examples.append({
                    "input": context,
                    "prompt": question,
                    "answer": first_answer,
                })
    return examples

class PwCDataset(Dataset):
    def __init__(
        self, 
        text_file, 
        model_path, 
        max_context_length, 
        max_qa_len, 
        num_mem,
        model_type="500x"
    ):
        """
        Create the training or evaluation dataset.

        Args:
            text_file (str): Path for lines of texts.
            model_path (str): Path for the base LLM.
            max_context_length (int): Max number of tokens to be compressed.
            max_qa_len (int): Max number of tokens in each QA pair.
            num_mem (int): Number of compressed tokens.
            model_type (str): Type of model, "500x" or "icae".
        """
        self.text = read_jsonl_file(text_file)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_context_length = max_context_length
        self.max_qa_len = max_qa_len
        self.num_mem = num_mem
        self.model_type = model_type

    def __len__(self):
        return len(self.text)

    def __getitem__(self, idx):
        # context tokens (padding)
        context_enc = self.tokenizer(
            self.text[idx]["input"],
            truncation=True,
            padding="max_length",
            max_length=self.max_context_length,
            return_tensors="pt",
            add_special_tokens=False,
            return_attention_mask=True,
        )
        c_tokens = context_enc.input_ids.squeeze()

        # question tokens
        question = self.text[idx]["prompt"]
        q_tokens = self.tokenizer(f"Question: {question} Answer: ", 
                                    return_tensors="pt",
                                    add_special_tokens=False).input_ids.squeeze()

        # answer tokens
        a_tokens = self.tokenizer(self.text[idx]["answer"], 
                                    return_tensors="pt",
                                    add_special_tokens=False).input_ids.squeeze()
        if a_tokens.shape == torch.Size([]):
            a_tokens = self.tokenizer(self.text[idx]["answer"], 
                                        return_tensors="pt",
                                        add_special_tokens=False).input_ids.reshape(1)
        
        # input tokens: context (padding) + question + answer
        qa_tokens = torch.cat((q_tokens, a_tokens), dim=0)
        if len(qa_tokens) > self.max_qa_len:
            qa_tokens = qa_tokens[:self.max_qa_len]
        input_ids = torch.full((self.max_context_length+self.max_qa_len,), self.tokenizer.eos_token_id, dtype=torch.long) # [max_context_length + max_qa_len]
        input_ids[:self.max_context_length] = c_tokens
        input_ids[self.max_context_length:self.max_context_length+len(qa_tokens)] = qa_tokens  

        # target tokens: answer for the question
        if self.model_type == "icae":
            target_tokens = torch.full((self.num_mem + self.max_qa_len,), -100, dtype=torch.long) # [num_mem + max_qa_len]
            label_start = self.num_mem + len(q_tokens) - 1
        else:
            target_tokens = torch.full((self.max_qa_len,), -100, dtype=torch.long) # [max_qa_len]
            label_start = len(q_tokens) - 1
        label_end = min(len(qa_tokens) if self.model_type == "500x" else self.num_mem + len(qa_tokens), label_start + len(a_tokens) + 1)
        if label_end > label_start:
            labels = torch.cat((a_tokens, torch.tensor([self.tokenizer.eos_token_id])), dim=0)[:label_end - label_start]
            target_tokens[label_start:label_end] = labels

        # Create attention mask for context tokens (1 for valid, 0 for padding)
        # Note: context_attention_mask is used only for the first max_context_length tokens
        context_attention_mask = context_enc.attention_mask.squeeze().to(dtype=torch.long)
        
        return {
            "input_ids": input_ids, 
            "labels": target_tokens,
            "context_attention_mask": context_attention_mask,
        }