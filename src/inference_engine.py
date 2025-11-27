"""LLM Inference Engine with configurable KV-cache strategies."""
import torch
from typing import Optional, Generator, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from transformers.cache_utils import DynamicCache

from .kv_cache import get_cache, BaseKVCache
from .metrics import MetricsLogger, Timer

class InferenceEngine:
    """
    LLM inference engine with memory-efficient KV-cache management.
    
    Supports multiple cache strategies for constrained devices.
    """
    
    def __init__(self, model_name: str = "distilgpt2",
                 cache_type: str = "baseline",
                 cache_config: dict = None,
                 device: str = None,
                 dtype: torch.dtype = None,
                 quantize: bool = False):
        
        # Auto-detect device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
            
        # Auto-detect dtype for efficiency
        if dtype is None:
            if self.device == "cuda":
                self.dtype = torch.float16
            else:
                self.dtype = torch.float32
        else:
            self.dtype = dtype
            
        self.model_name = model_name
        self.cache_type = cache_type
        self.cache_config = cache_config or {}
        
        # Load model and tokenizer
        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=self.dtype,
            low_cpu_mem_usage=True
        ).to(self.device)
        self.model.eval()
        
        # Get model config for cache initialization
        self.model_config = self.model.config
        self.num_layers = self.model_config.n_layer if hasattr(self.model_config, 'n_layer') else self.model_config.num_hidden_layers
        self.num_heads = self.model_config.n_head if hasattr(self.model_config, 'n_head') else self.model_config.num_attention_heads
        self.head_dim = self.model_config.n_embd // self.num_heads if hasattr(self.model_config, 'n_embd') else self.model_config.hidden_size // self.num_heads
        
        # Initialize custom cache
        self.custom_cache: Optional[BaseKVCache] = None
        self._init_custom_cache()
        
        # Metrics logger
        self.logger = MetricsLogger()
        
        print(f"Model loaded on {self.device} with dtype {self.dtype}")
        print(f"Cache strategy: {cache_type}")
        
    def _init_custom_cache(self):
        """Initialize custom KV-cache based on configuration."""
        if self.cache_type == "baseline":
            self.custom_cache = None
            return
            
        cache_params = {
            'num_layers': self.num_layers,
            'num_heads': self.num_heads,
            'head_dim': self.head_dim,
            'max_seq_len': self.model_config.n_positions if hasattr(self.model_config, 'n_positions') else 1024,
            'dtype': self.dtype,
            **self.cache_config
        }
        
        if 'device' not in cache_params:
            cache_params['device'] = self.device
            
        self.custom_cache = get_cache(self.cache_type, **cache_params)
        
    def generate(self, prompt: str, max_new_tokens: int = 50,
                 temperature: float = 0.7, top_p: float = 0.9,
                 stream: bool = False) -> str:
        """
        Generate text from prompt.
        
        Args:
            prompt: Input text
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            stream: If True, yield tokens as generated
            
        Returns:
            Generated text
        """
        # Tokenize input
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"]
        prompt_length = input_ids.size(1)
        
        with Timer() as timer:
            with torch.no_grad():
                if self.custom_cache is None:
                    # Use standard HuggingFace generation with native cache
                    outputs = self.model.generate(
                        input_ids,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        do_sample=temperature > 0,
                        pad_token_id=self.tokenizer.pad_token_id,
                        use_cache=True
                    )
                    generated_ids = outputs[0]
                else:
                    # Use custom cache with manual generation loop
                    generated_ids = self._generate_with_custom_cache(
                        input_ids, max_new_tokens, temperature, top_p
                    )
        
        # Decode output
        generated_text = self.tokenizer.decode(
            generated_ids[prompt_length:], skip_special_tokens=True
        )
        
        # Log metrics
        cache_memory = self.custom_cache.get_memory_usage() if self.custom_cache else 0
        self.logger.log_inference(
            prompt_tokens=prompt_length,
            generated_tokens=len(generated_ids) - prompt_length,
            total_time=timer.elapsed,
            cache_memory_mb=cache_memory
        )
        
        return generated_text
    
    def _generate_with_custom_cache(self, input_ids: torch.Tensor,
                                    max_new_tokens: int,
                                    temperature: float,
                                    top_p: float) -> torch.Tensor:
        """
        Manual generation loop with custom KV-cache.
        
        This allows us to intercept and manage the cache ourselves.
        """
        self.custom_cache.clear()
        generated = input_ids.clone()
        
        # Process prompt (prefill)
        outputs = self.model(input_ids, use_cache=True)
        past_key_values = outputs.past_key_values
        
        # Store initial cache in our custom cache
        for layer_idx, (k, v) in enumerate(past_key_values):
            self.custom_cache.update(layer_idx, k, v, position=0)
        
        next_token_logits = outputs.logits[:, -1, :]
        
        # Generate tokens one by one
        for i in range(max_new_tokens):
            # Sample next token
            next_token = self._sample_token(next_token_logits, temperature, top_p)
            generated = torch.cat([generated, next_token], dim=1)
            
            # Check for EOS
            if next_token.item() == self.tokenizer.eos_token_id:
                break
            
            # Get cached KV from our custom cache
            # For now, we use the model's native cache handling
            # but track memory usage with our cache wrapper
            past_kv_list = []
            for layer_idx in range(self.num_layers):
                k, v = self.custom_cache.get(layer_idx)
                if k is not None:
                    past_kv_list.append((k, v))
            
            if past_kv_list:
                past_key_values = tuple(past_kv_list)
            
            # Forward pass for next token
            outputs = self.model(
                next_token,
                past_key_values=past_key_values,
                use_cache=True
            )
            
            # Update our custom cache
            new_past = outputs.past_key_values
            for layer_idx, (k, v) in enumerate(new_past):
                # Only update with the new token's KV
                new_k = k[:, :, -1:, :]
                new_v = v[:, :, -1:, :]
                self.custom_cache.update(
                    layer_idx, new_k, new_v, 
                    position=self.custom_cache.get_seq_length(layer_idx)
                )
            
            next_token_logits = outputs.logits[:, -1, :]
            past_key_values = outputs.past_key_values
        
        return generated[0]
    
    def _sample_token(self, logits: torch.Tensor, temperature: float,
                      top_p: float) -> torch.Tensor:
        """Sample a token using temperature and nucleus sampling."""
        if temperature <= 0:
            # Greedy
            return logits.argmax(dim=-1, keepdim=True)
        
        # Apply temperature
        logits = logits / temperature
        
        # Top-p (nucleus) sampling
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(probs, dim=-1)
        
        # Remove tokens with cumulative probability above threshold
        sorted_indices_to_remove = cumulative_probs > top_p
        sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
        sorted_indices_to_remove[:, 0] = False
        
        indices_to_remove = sorted_indices_to_remove.scatter(
            1, sorted_indices, sorted_indices_to_remove
        )
        logits[indices_to_remove] = float('-inf')
        
        # Sample
        probs = torch.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        
        return next_token
    
    def generate_stream(self, prompt: str, max_new_tokens: int = 50,
                        temperature: float = 0.7, top_p: float = 0.9
                        ) -> Generator[str, None, None]:
        """Generate text with streaming output."""
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"]
        
        with torch.no_grad():
            generated = input_ids.clone()
            past_key_values = None
            
            for i in range(max_new_tokens):
                outputs = self.model(
                    generated if past_key_values is None else generated[:, -1:],
                    past_key_values=past_key_values,
                    use_cache=True
                )
                
                next_token = self._sample_token(
                    outputs.logits[:, -1, :], temperature, top_p
                )
                generated = torch.cat([generated, next_token], dim=1)
                past_key_values = outputs.past_key_values
                
                # Yield decoded token
                token_text = self.tokenizer.decode(next_token[0], skip_special_tokens=True)
                yield token_text
                
                if next_token.item() == self.tokenizer.eos_token_id:
                    break
    
    def reset_cache(self):
        """Clear the KV cache for new conversation."""
        if self.custom_cache:
            self.custom_cache.clear()
    
    def get_cache_stats(self) -> dict:
        """Get current cache statistics."""
        if self.custom_cache is None:
            return {"cache_type": "baseline", "memory_mb": "N/A"}
        
        metrics = self.custom_cache.get_metrics()
        return {
            "cache_type": self.cache_type,
            "memory_mb": f"{metrics.memory_mb:.2f}",
            "evictions": metrics.evictions,
            "seq_length": self.custom_cache.get_seq_length()
        }
    
    def get_metrics_summary(self) -> dict:
        """Get inference metrics summary."""
        return self.logger.get_summary()
