import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from transformers.cache_utils import DynamicCache
import os
import json
from dataclasses import dataclass
from typing import Optional


@dataclass
class GlocmemConfig:
    """
    Configuration for Glocmem.
    
    Args:
        num_global_tokens: Number of global tokens that attend to entire input (default: 2)
        total_compressed_tokens: Total number of compressed tokens N = N_G + N_L (default: 16)
        force_fixed_window_size: If set, ignores total count and uses fixed window stride (default: None)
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


class GlocmemPred(nn.Module):
    """
    Glocmem (Hybrid-Scope Compression) model for prediction/inference.
    
    This is a simplified version of the Glocmem model that loads a pre-trained model
    (base LLM + LoRA adapter + memory embeddings) for inference only.
    """
    
    def __init__(
        self,
        model: PeftModel,
        tokenizer: AutoTokenizer,
        max_length: int,
        hsc_config: GlocmemConfig,
        device: torch.device,
    ):
        """
        Create the Glocmem prediction model.

        Args:
            model (PeftModel): The PEFT model with LoRA layers.
            tokenizer (AutoTokenizer): The tokenizer for the model.
            max_length (int): Max number of tokens to be compressed.
            hsc_config (GlocmemConfig): Glocmem configuration.
            device (torch.device): CPU or GPU.
        """
        super(GlocmemPred, self).__init__()
        self.llama = model
        self.tokenizer = tokenizer
        print("llama tokenizer loaded.")
        # For qwen
        if self.tokenizer.bos_token_id is None:
            if "<|im_start|>" in self.tokenizer.get_vocab():
                self.tokenizer.bos_token_id = self.tokenizer.convert_tokens_to_ids("<|im_start|>")
                print(f"Set bos_token_id to <|im_start|>: {self.tokenizer.bos_token_id}")
            else:
                raise ValueError(
                    "Error: Tokenizer has no default 'bos_token_id' and '<|im_start|>' token was not found. "
                    "Cannot determine a valid start token for this model."
                )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.max_length = max_length
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100)
        
        # Glocmem configuration
        self.hsc_config = hsc_config
        self.num_global = hsc_config.num_global_tokens
        self.num_local = hsc_config.num_local_tokens
        self.num_mem = hsc_config.total_compressed_tokens
        self.force_fixed_window = hsc_config.force_fixed_window_size
        
        # Determine hidden dimension and dtype from model embeddings
        embed = self.llama.get_input_embeddings()
        hidden_size = embed.weight.shape[1]
        embed_dtype = embed.weight.dtype
        
        # Separate learnable embeddings for global and local tokens
        self.global_memory_embeddings = nn.Parameter(
            torch.randn(1, self.num_global, hidden_size, dtype=embed_dtype).to(device)
        )
        self.global_memory_embeddings.requires_grad = False
        
        self.local_memory_embeddings = nn.Parameter(
            torch.randn(1, self.num_local, hidden_size, dtype=embed_dtype).to(device)
        )
        self.local_memory_embeddings.requires_grad = False
        
        self.device = device
        
        print(f"[Glocmem Config] Global tokens: {self.num_global}, Local tokens: {self.num_local}, Total: {self.num_mem}")
        if self.force_fixed_window:
            print(f"[Glocmem Config] Using fixed window size: {self.force_fixed_window}")
        else:
            print("[Glocmem Config] Using dynamic window size based on input length")

    @property
    def memory_embeddings(self) -> torch.Tensor:
        """Combined memory embeddings: [Global Tokens, Local Tokens]"""
        return torch.cat([self.global_memory_embeddings, self.local_memory_embeddings], dim=1)

    def _compute_local_windows(self, seq_len: int, attention_mask: torch.Tensor = None) -> list:
        """
        Compute the start and end indices for each local token's attention window.
        
        For dynamic window: Window Size ≈ Input Length / N_L
        Each local token attends to a distinct, non-overlapping slice.
        
        Args:
            seq_len: Length of the input sequence
            attention_mask: Optional attention mask to get actual (non-padded) length per sample
            
        Returns:
            List of (start, end) tuples for each local token
        """
        if self.force_fixed_window:
            # Fixed window mode: each local token covers force_fixed_window tokens
            window_size = self.force_fixed_window
        else:
            # Dynamic window: divide input evenly among local tokens
            window_size = max(1, seq_len // self.num_local)
        
        windows = []
        for i in range(self.num_local):
            start = i * window_size
            # Last local token extends to the end of sequence
            if i == self.num_local - 1:
                end = seq_len
            else:
                end = min((i + 1) * window_size, seq_len)
            windows.append((start, end))
        
        return windows

    def _create_glocmem_attention_mask(self, batch_size: int, seq_len: int, attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        Create the Glocmem attention mask for the encoder.
        
        The mask has shape [B, total_seq_len, total_seq_len] where:
        total_seq_len = seq_len (input) + num_mem (compressed tokens)
        
        Mask structure (for compressed tokens attending to input):
        - Global tokens (0 ~ num_global-1): Can attend to ALL input tokens
        - Local tokens (num_global ~ num_mem-1): Can only attend to their local window
        
        Note: We need to construct a 4D mask for multi-head attention: [B, 1, Q, K]
        
        Args:
            batch_size: Batch size
            seq_len: Input sequence length
            attention_mask: Optional [B, seq_len] mask for padded tokens
            
        Returns:
            attention_mask: [B, 1, total_seq_len, total_seq_len] mask for encoder
        """
        total_len = seq_len + self.num_mem
        device = self.device
        min_val = torch.finfo(torch.bfloat16).min
        
        # Create mask for each batch item independently to avoid memory aliasing
        # Initialize with zeros (can attend)
        mask = torch.zeros(batch_size, 1, total_len, total_len, device=device, dtype=torch.bfloat16)
        
        # For input tokens (0 ~ seq_len-1): standard causal attention among themselves
        # Create causal mask (upper triangular = cannot attend)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bfloat16),
            diagonal=1
        ) * min_val
        
        # Apply causal mask to all batches
        for b in range(batch_size):
            mask[b, 0, :seq_len, :seq_len] = causal_mask.clone()
        
        # Input tokens cannot attend to compressed tokens (future positions)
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
            windows = self._compute_local_windows(actual_len, attention_mask)
            
            for i, (start, end) in enumerate(windows):
                local_token_idx = seq_len + self.num_global + i
                
                # First, mask out all input positions for this local token
                mask[b, 0, local_token_idx, :seq_len] = min_val
                
                # Then, unmask only the window positions
                if end > start:  # Valid window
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

        # Clone to ensure contiguous memory layout
        return mask.clone().contiguous()

    def compress(self, text_tokens: torch.Tensor, attention_mask: torch.Tensor = None):
        """
        Compress input tokens to KV cache using Glocmem attention.
        
        Args:
            text_tokens: [B, L] input token IDs
            attention_mask: [B, L] optional padding mask
            
        Returns:
            Tuple of (layer_key, layer_value) for each layer (legacy format)
        """
        text_tokens = text_tokens.to(self.device)
        B, L = text_tokens.shape
        
        text_tok_embeddings = self.llama.get_input_embeddings()(text_tokens)
        memory_tok_embeddings = self.memory_embeddings.repeat(B, 1, 1).to(self.device)
        
        encoder_input_embeddings = torch.cat((text_tok_embeddings, memory_tok_embeddings), dim=1)
        
        # Create Glocmem attention mask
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
        trimmed_past_key_values = tuple(
            (layer_key[:, :, -self.num_mem:, :], layer_value[:, :, -self.num_mem:, :])
            for layer_key, layer_value in tuple_pkv
        )

        return trimmed_past_key_values

    def predict(self, past_key_values, max_new_tokens: int, prompt: str = "bos"):
        """
        Generate text from compressed representations with batch support.
        
        Args:
            past_key_values: Compressed KV cache from compress()
            max_new_tokens: Maximum number of tokens to generate
            prompt: "bos" for BOS token or a string prompt
            
        Returns:
            generated_texts: List of generated strings (one per batch)
            ended_batch: List of booleans indicating if generation stopped by EOS
            generated_lengths: List of generated token counts
        """
        B = past_key_values[0][0].size(0)  # batch size
        
        # Prepare prompt tokens with left padding
        # This ensures the last token (index -1) is always the actual end of the prompt,
        # not a padding token, so the model continues generating from the question.
        if prompt == "bos":
            prompt_tokens = [[self.tokenizer.bos_token_id]]
        else:
            prompt_tokens = self.tokenizer.encode(
                prompt,
                return_tensors="pt",
                add_special_tokens=False
            ).tolist()
        
        input_tokens = torch.tensor(prompt_tokens, device=self.device).repeat(B, 1)

        # Track generated tokens per batch sample
        generated_tokens_batch = [[] for _ in range(B)]
        ended_batch = [False] * B
        

        # prompt_attention_mask = (prompt_tensor != pad_token_id).long()
        # cache_mask = torch.ones(B, self.num_mem, device=self.device, dtype=torch.long)
        # combined_attention_mask = torch.cat([cache_mask, prompt_attention_mask], dim=1)

        cache = DynamicCache.from_legacy_cache(past_key_values)
        
        # EOS token ids to check
        eos_ids = {self.tokenizer.eos_token_id}

        for _ in range(max_new_tokens):
            input_embeddings = self.llama.get_input_embeddings()(input_tokens)

            with self.llama.disable_adapter():
                output = self.llama(
                    inputs_embeds=input_embeddings,
                    past_key_values=cache,
                    # attention_mask=combined_attention_mask
                )
            logits = output.logits
            cache = output.past_key_values

            next_tokens = torch.argmax(logits[:, -1, :], dim=-1)  # [B]

            # Process each sample in batch
            for b in range(B):
                token_id = next_tokens[b].item()
                if token_id in eos_ids and not ended_batch[b]:
                    ended_batch[b] = True
                if not ended_batch[b]:
                    generated_tokens_batch[b].append(token_id)

            # Stop if all sequences have ended
            if all(ended_batch):
                break

            input_tokens = next_tokens.unsqueeze(-1)  # [B, 1]

        # Decode generated texts
        generated_texts = []
        generated_lengths = []
        for tokens in generated_tokens_batch:
            text = self.tokenizer.decode(
                tokens,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False
            )
            generated_texts.append(text)
            generated_lengths.append(len(tokens))

        return generated_texts, ended_batch, generated_lengths

    def forward(self, input_ids, labels, attention_mask=None):
        """
        Forward pass (for completeness, mainly used for validation loss computation).
        """
        text_tokens = input_ids
        target_tokens = labels
        B, L = text_tokens.shape
        
        text_tok_embeddings = self.llama.get_input_embeddings()(text_tokens).to(self.device)
        memory_tok_embeddings = self.memory_embeddings.repeat(B, 1, 1).to(self.device)
        encoder_input_embeddings = torch.cat((text_tok_embeddings, memory_tok_embeddings), dim=1)
        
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
            
        trimmed_past_key_values = tuple(
            (layer_key[:, :, -self.num_mem:, :], layer_value[:, :, -self.num_mem:, :])
            for layer_key, layer_value in tuple_pkv
        )
        cache = DynamicCache.from_legacy_cache(trimmed_past_key_values)

        # Decoder
        prompt_tokens = [self.tokenizer.bos_token_id]
        prompt_tokens = torch.tensor(prompt_tokens, device=self.device)
        prompt_tok_embeddings = self.llama.get_input_embeddings()(prompt_tokens)
        prompt_tok_embeddings = prompt_tok_embeddings.repeat(B, 1, 1)

        decoder_input_embeddings = torch.cat((prompt_tok_embeddings, text_tok_embeddings), dim=1)
        
        with self.llama.disable_adapter():
            decoder_output = self.llama(
                inputs_embeds=decoder_input_embeddings,
                past_key_values=cache,
                use_cache=True
            )
        
        all_logits = decoder_output.logits
        loss = self.criterion(all_logits.view(-1, all_logits.size(-1)), target_tokens.view(-1))

        return {'loss': loss, 'logits': all_logits}

    def get_hsc_info(self) -> dict:
        """Return Glocmem configuration information."""
        return {
            "num_global_tokens": self.num_global,
            "num_local_tokens": self.num_local,
            "total_compressed_tokens": self.num_mem,
            "force_fixed_window_size": self.force_fixed_window,
        }
