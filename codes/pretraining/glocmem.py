import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import get_peft_model
from transformers.cache_utils import DynamicCache
from dataclasses import dataclass
from typing import Optional


@dataclass
class GlocmemConfig:
    """
    Configuration for Glocmem (Hybrid-Scope Compression).

    Args:
        num_global_tokens: Number of global tokens that attend to entire input (default: 2)
        total_compressed_tokens: Total number of compressed tokens N = N_G + N_L (default: 16)
        force_fixed_window_size: If set, ignores total count and uses fixed window stride (default: None)
    """
    num_global_tokens: int = 2
    total_compressed_tokens: int = 16
    force_fixed_window_size: Optional[int] = None  # e.g., 128 for fixed stride

    @property
    def num_local_tokens(self) -> int:
        """Number of local tokens = Total - Global"""
        return self.total_compressed_tokens - self.num_global_tokens


class GlocmemL3(nn.Module):
    def __init__(
        self,
        llama_path,
        max_length,
        lora_config,
        glocmem_config: GlocmemConfig,
        device
    ):
        """
        Create the Glocmem (Hybrid-Scope Compression) model: LLM-LoRA (Encoder) + LLM (Decoder).

        Glocmem splits compressed tokens into:
        - Global Tokens (N_G): Attend to the entire input text
        - Local Tokens (N_L): Attend only to specific local windows of the input
        
        This preserves both high-level context (global) and fine-grained details (local).

        Args:
            llama_path (str): Path for the base LLM.
            max_length (int): Max number of tokens to be compressed.
            lora_config (LoraConfig): LoRA configurations.
            glocmem_config (GlocmemConfig): Glocmem hyperparameters for ablation studies.
            device (torch.device): CPU or GPU.
        """
        super().__init__()

        # Store Glocmem configuration
        self.glocmem_config = glocmem_config
        self.num_global = glocmem_config.num_global_tokens
        self.num_local = glocmem_config.num_local_tokens
        self.num_mem = glocmem_config.total_compressed_tokens
        self.force_fixed_window = glocmem_config.force_fixed_window_size
        
        # load the original base LLaMA model with SDPA for custom attention masks
        llama = AutoModelForCausalLM.from_pretrained(
            llama_path, 
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        # add LoRA parameters to the LLM
        self.llama = get_peft_model(llama, lora_config)
        # only LoRA parameters are trainable
        for name, param in self.llama.named_parameters():
            param.requires_grad = False
            if 'lora' in name:
                param.requires_grad = True
        print(f"Total parameters of llama: {sum(p.numel() for p in self.llama.parameters())}")
        # load the LLaMA tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(llama_path)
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
            
        # set the padding token
        self.tokenizer.pad_token = self.tokenizer.eos_token
        # max number of tokens to be compressed
        self.max_length = max_length
        self.criterion = nn.CrossEntropyLoss(ignore_index=-100)
        
        # determine hidden dimension and dtype from model embeddings
        embed = self.llama.get_input_embeddings()
        hidden_size = embed.weight.shape[1]
        embed_dtype = embed.weight.dtype
        # Keep a single source of truth for dtype so masks/cache match the base model
        self.embed_dtype = embed_dtype
        
        # Separate learnable embeddings for global and local tokens
        # Global tokens: indices 0 ~ num_global-1
        self.global_memory_embeddings = nn.Parameter(
            torch.randn(1, self.num_global, hidden_size, dtype=embed_dtype).to(device)
        )
        self.global_memory_embeddings.requires_grad = True
        
        # Local tokens: indices num_global ~ num_mem-1
        self.local_memory_embeddings = nn.Parameter(
            torch.randn(1, self.num_local, hidden_size, dtype=embed_dtype).to(device)
        )
        self.local_memory_embeddings.requires_grad = True
        
        self.device = device
        
        print(f"[Glocmem Config] Global tokens: {self.num_global}, Local tokens: {self.num_local}, Total: {self.num_mem}")
        if self.force_fixed_window:
            print(f"[Glocmem Config] Using fixed window size: {self.force_fixed_window}")
        else:
            print(f"[Glocmem Config] Using dynamic window size based on input length")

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
        min_val = torch.finfo(self.embed_dtype).min
        
        # Create mask for each batch item independently to avoid memory aliasing
        # Initialize with zeros (can attend)
        mask = torch.zeros(batch_size, 1, total_len, total_len, device=device, dtype=self.embed_dtype)
        
        # For input tokens (0 ~ seq_len-1): standard causal attention among themselves
        # Create causal mask (upper triangular = cannot attend)
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=self.embed_dtype),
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
            
            # Global tokens: attend to all valid input tokens (mask out padding)
            for i in range(self.num_global):
                global_token_idx = seq_len + i
                # Mask out padding positions
                mask[b, 0, global_token_idx, actual_len:seq_len] = min_val
            
            # Local tokens: only attend to their specific window
            windows = self._compute_local_windows(actual_len)
            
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

    @property  
    def memory_embeddings(self) -> torch.Tensor:
        """
        Combined memory embeddings: [Global Tokens, Local Tokens]
        This maintains backward compatibility and ensures positional stability.
        Global tokens at indices 0 ~ num_global-1
        Local tokens at indices num_global ~ num_mem-1
        """
        return torch.cat([self.global_memory_embeddings, self.local_memory_embeddings], dim=1)

    def forward(self, input_ids, labels, attention_mask=None):
        """
        Forward pass with Glocmem (Hybrid-Scope Compression).

        The encoder uses custom attention masking:
        - Global compressed tokens attend to all input tokens
        - Local compressed tokens attend only to their designated windows
        
        Args:
            input_ids: [B, L] input token IDs
            labels: [B, L+1] target token IDs (input + EOS)
            attention_mask: [B, L] optional padding mask
        """
        ####################
        # Encoder - llama+lora with Glocmem attention
        ####################
        text_tokens = input_ids  # [B, L]
        target_tokens = labels   # [B, L+1]
        B, L = text_tokens.shape
        
        # Get text token embeddings
        text_tok_embeddings = self.llama.get_input_embeddings()(text_tokens).to(self.device)  # [B, L, H]
        
        # Get compressed token embeddings (Global first, then Local)
        memory_tok_embeddings = self.memory_embeddings.repeat(B, 1, 1).to(self.device)  # [B, num_mem, H]
        
        # Encoder input: [text tokens, global tokens, local tokens]
        encoder_input_embeddings = torch.cat((text_tok_embeddings, memory_tok_embeddings), dim=1)  # [B, L+num_mem, H]
        
        # Create Glocmem attention mask for SDPA [B, 1, total_len, total_len]
        # Global tokens: attend to all input tokens
        # Local tokens: attend only to their designated window (block-diagonal pattern)
        glocmem_mask = self._create_glocmem_attention_mask(B, L, attention_mask)
        encoder_output = self.llama(
            inputs_embeds=encoder_input_embeddings, 
            attention_mask=glocmem_mask,
            use_cache=True
        )
        
        # Get the K V values for the encoder output
        past_key_values = encoder_output.past_key_values

        # Convert cache into legacy format
        if hasattr(past_key_values, "to_legacy_cache"):           
            tuple_pkv = past_key_values.to_legacy_cache()
        else:                                          
            tuple_pkv = past_key_values
            
        # Get the K V values for the compressed tokens only
        trimmed_past_key_values = tuple(
            (layer_key[:, :, -self.num_mem:, :], layer_value[:, :, -self.num_mem:, :]) 
            for layer_key, layer_value in tuple_pkv
        )
        # Reconvert to DynamicCache
        cache = DynamicCache.from_legacy_cache(trimmed_past_key_values)

        ####################
        # Decoder - llama (without LoRA)
        ####################
        # BOS token
        prompt_tokens = [self.tokenizer.bos_token_id]
        prompt_tokens = torch.tensor(prompt_tokens, device=self.device)
        prompt_tok_embeddings = self.llama.get_input_embeddings()(prompt_tokens)  # [1, 1, H]
        prompt_tok_embeddings = prompt_tok_embeddings.repeat(B, 1, 1)  # [B, 1, H]

        # Decoder input: BOS token + text tokens
        decoder_input_embeddings = torch.cat((prompt_tok_embeddings, text_tok_embeddings), dim=1)  # [B, L+1, H]
        
        # Create decoder attention mask
        # Decoder tokens can attend to: compressed tokens (from cache) + all previous decoder tokens
        decoder_seq_len = L + 1  # BOS + text tokens
        total_decoder_len = self.num_mem + decoder_seq_len  # cache + decoder input
        
        # Create causal mask for decoder: [B, 1, decoder_seq_len, total_decoder_len]
        decoder_mask = torch.zeros(B, 1, decoder_seq_len, total_decoder_len, device=self.device, dtype=self.embed_dtype)
        
        # Decoder tokens can attend to all compressed tokens (cache positions 0 to num_mem-1)
        # decoder_mask[:, :, :, :self.num_mem] = 0  # Already 0
        
        # Causal mask for decoder attending to itself (positions num_mem onwards)
        causal_part = torch.triu(
            torch.ones(decoder_seq_len, decoder_seq_len, device=self.device, dtype=self.embed_dtype),
            diagonal=1
        ) * torch.finfo(self.embed_dtype).min
        decoder_mask[:, :, :, self.num_mem:] = causal_part
        decoder_mask = decoder_mask.clone().contiguous()
        
        # Use the original LLM without LoRA parameters
        with self.llama.disable_adapter():
            decoder_output = self.llama(
                inputs_embeds=decoder_input_embeddings, 
                attention_mask=decoder_mask,
                past_key_values=cache, 
                use_cache=True
            )
        
        # Logits for the decoder output
        all_logits = decoder_output.logits  # [B, L+1, V]

        # Calculate cross entropy loss
        loss = self.criterion(all_logits.view(-1, all_logits.size(-1)), target_tokens.view(-1))

        return {'loss': loss, 'logits': all_logits}

    def encode(self, input_ids, attention_mask=None):
        """
        Encode input tokens to compressed representations using Glocmem.
        
        Args:
            input_ids: [B, L] input token IDs
            attention_mask: [B, L] optional padding mask
            
        Returns:
            Compressed KV cache containing global and local information
        """
        B, L = input_ids.shape
        
        text_tok_embeddings = self.llama.get_input_embeddings()(input_ids).to(self.device)
        memory_tok_embeddings = self.memory_embeddings.repeat(B, 1, 1).to(self.device)
        encoder_input_embeddings = torch.cat((text_tok_embeddings, memory_tok_embeddings), dim=1)
        
        # Create Glocmem attention mask for SDPA
        glocmem_mask = self._create_glocmem_attention_mask(B, L, attention_mask)
        encoder_output = self.llama(
            inputs_embeds=encoder_input_embeddings,
            attention_mask=glocmem_mask,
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
        
        return DynamicCache.from_legacy_cache(trimmed_past_key_values)

    def get_glocmem_info(self) -> dict:
        """Return Glocmem configuration information for logging/debugging."""
        return {
            "num_global_tokens": self.num_global,
            "num_local_tokens": self.num_local,
            "total_compressed_tokens": self.num_mem,
            "force_fixed_window_size": self.force_fixed_window,
        }

