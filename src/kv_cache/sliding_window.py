"""Sliding Window KV-Cache - stores only the last N tokens."""
from typing import Tuple, Optional
import torch
from .base import BaseKVCache

class SlidingWindowCache(BaseKVCache):
    """
    Sliding Window Cache: maintains only the most recent `window_size` tokens.
    
    Memory savings: O(window_size) instead of O(sequence_length)
    Trade-off: Model loses access to older context beyond the window.
    """
    
    def __init__(self, num_layers: int, num_heads: int, head_dim: int,
                 max_seq_len: int, window_size: int = 256,
                 dtype: torch.dtype = torch.float32):
        super().__init__(num_layers, num_heads, head_dim, max_seq_len, dtype)
        self.window_size = window_size
        self.cache = {}
        self.positions = {}  # Track position for each layer
        self._init_cache()
        
    def _init_cache(self):
        """Pre-allocate fixed-size buffers for efficiency."""
        for i in range(self.num_layers):
            self.cache[i] = {
                'key': None,
                'value': None
            }
            self.positions[i] = 0
    
    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor,
               position: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Update cache with new KV pairs, maintaining window_size limit.
        
        If cache exceeds window_size, oldest entries are dropped.
        """
        if self.cache[layer_idx]['key'] is None:
            self.cache[layer_idx]['key'] = key
            self.cache[layer_idx]['value'] = value
        else:
            # Concatenate new KV pairs
            self.cache[layer_idx]['key'] = torch.cat([
                self.cache[layer_idx]['key'], key
            ], dim=2)
            self.cache[layer_idx]['value'] = torch.cat([
                self.cache[layer_idx]['value'], value
            ], dim=2)
            
            # Trim to window size if exceeded
            current_len = self.cache[layer_idx]['key'].size(2)
            if current_len > self.window_size:
                trim_amount = current_len - self.window_size
                self.cache[layer_idx]['key'] = self.cache[layer_idx]['key'][:, :, trim_amount:]
                self.cache[layer_idx]['value'] = self.cache[layer_idx]['value'][:, :, trim_amount:]
                self.metrics.evictions += trim_amount
        
        self.positions[layer_idx] = self.cache[layer_idx]['key'].size(2)
        return self.cache[layer_idx]['key'], self.cache[layer_idx]['value']
    
    def get(self, layer_idx: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return cached KV pairs for layer."""
        return self.cache[layer_idx]['key'], self.cache[layer_idx]['value']
    
    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return current sequence length in cache."""
        if self.cache[layer_idx]['key'] is None:
            return 0
        return self.cache[layer_idx]['key'].size(2)
    
    def clear(self):
        """Reset cache."""
        self._init_cache()
        self.metrics.evictions = 0
        
    def get_memory_usage(self) -> float:
        """Calculate total cache memory in MB."""
        total_bytes = 0
        for layer_cache in self.cache.values():
            if layer_cache['key'] is not None:
                total_bytes += layer_cache['key'].element_size() * layer_cache['key'].nelement()
                total_bytes += layer_cache['value'].element_size() * layer_cache['value'].nelement()
        return total_bytes / (1024 * 1024)


class SlidingWindowCachePreallocated(BaseKVCache):
    """
    Pre-allocated Sliding Window Cache with circular buffer.
    
    More memory-efficient for long conversations as it avoids 
    repeated tensor allocations.
    """
    
    def __init__(self, num_layers: int, num_heads: int, head_dim: int,
                 max_seq_len: int, window_size: int = 256,
                 dtype: torch.dtype = torch.float32, device: str = 'cpu'):
        super().__init__(num_layers, num_heads, head_dim, max_seq_len, dtype)
        self.window_size = window_size
        self.device = device
        self.cache = {}
        self.write_positions = {}
        self.lengths = {}
        self._init_cache()
        
    def _init_cache(self):
        """Pre-allocate fixed-size circular buffers."""
        for i in range(self.num_layers):
            self.cache[i] = {
                'key': torch.zeros(1, self.num_heads, self.window_size, self.head_dim,
                                   dtype=self.dtype, device=self.device),
                'value': torch.zeros(1, self.num_heads, self.window_size, self.head_dim,
                                     dtype=self.dtype, device=self.device)
            }
            self.write_positions[i] = 0
            self.lengths[i] = 0
    
    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor,
               position: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Update cache using circular buffer strategy.
        
        New tokens overwrite oldest entries when buffer is full.
        """
        batch_size, num_heads, seq_len, head_dim = key.shape
        
        for i in range(seq_len):
            write_pos = self.write_positions[layer_idx] % self.window_size
            self.cache[layer_idx]['key'][:, :, write_pos, :] = key[:, :, i, :]
            self.cache[layer_idx]['value'][:, :, write_pos, :] = value[:, :, i, :]
            self.write_positions[layer_idx] += 1
            
        self.lengths[layer_idx] = min(self.write_positions[layer_idx], self.window_size)
        
        if self.write_positions[layer_idx] > self.window_size:
            self.metrics.evictions += seq_len
        
        # Return valid portion of cache
        length = self.lengths[layer_idx]
        return (self.cache[layer_idx]['key'][:, :, :length, :],
                self.cache[layer_idx]['value'][:, :, :length, :])
    
    def get(self, layer_idx: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return valid portion of cached KV pairs."""
        length = self.lengths[layer_idx]
        if length == 0:
            return None, None
        return (self.cache[layer_idx]['key'][:, :, :length, :],
                self.cache[layer_idx]['value'][:, :, :length, :])
    
    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return current sequence length in cache."""
        return self.lengths[layer_idx]
    
    def clear(self):
        """Reset cache positions without reallocating memory."""
        for i in range(self.num_layers):
            self.write_positions[i] = 0
            self.lengths[i] = 0
        self.metrics.evictions = 0
        
    def get_memory_usage(self) -> float:
        """Return fixed memory footprint of pre-allocated buffers."""
        bytes_per_tensor = (self.num_heads * self.window_size * self.head_dim * 
                          torch.tensor([], dtype=self.dtype).element_size())
        total_bytes = bytes_per_tensor * 2 * self.num_layers  # key + value
        return total_bytes / (1024 * 1024)
