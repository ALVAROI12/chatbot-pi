"""Base KV-Cache interface for memory-efficient Transformer inference."""
from abc import ABC, abstractmethod
from typing import Optional, Tuple
from dataclasses import dataclass
import torch

@dataclass
class CacheMetrics:
    """Metrics for cache performance tracking."""
    memory_mb: float = 0.0
    hit_rate: float = 0.0
    evictions: int = 0

class BaseKVCache(ABC):
    """Abstract base class for KV-cache implementations."""
    
    def __init__(self, num_layers: int, num_heads: int, head_dim: int, 
                 max_seq_len: int, dtype: torch.dtype = torch.float32):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.dtype = dtype
        self.metrics = CacheMetrics()
        
    @abstractmethod
    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor, 
               position: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update cache with new key-value pairs and return full cache."""
        pass
    
    @abstractmethod
    def get(self, layer_idx: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Get cached key-value pairs for a layer."""
        pass
    
    @abstractmethod
    def clear(self):
        """Clear all cached data."""
        pass
    
    @abstractmethod
    def get_memory_usage(self) -> float:
        """Return current memory usage in MB."""
        pass
    
    def get_metrics(self) -> CacheMetrics:
        """Return current cache metrics."""
        self.metrics.memory_mb = self.get_memory_usage()
        return self.metrics


class StandardKVCache(BaseKVCache):
    """Standard full KV-cache (baseline, no optimization)."""
    
    def __init__(self, num_layers: int, num_heads: int, head_dim: int,
                 max_seq_len: int, dtype: torch.dtype = torch.float32):
        super().__init__(num_layers, num_heads, head_dim, max_seq_len, dtype)
        self.cache = {}
        self._init_cache()
        
    def _init_cache(self):
        """Initialize empty cache tensors for each layer."""
        for i in range(self.num_layers):
            self.cache[i] = {
                'key': None,
                'value': None
            }
    
    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor,
               position: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Append new KV pairs to cache."""
        if self.cache[layer_idx]['key'] is None:
            self.cache[layer_idx]['key'] = key
            self.cache[layer_idx]['value'] = value
        else:
            self.cache[layer_idx]['key'] = torch.cat([
                self.cache[layer_idx]['key'], key
            ], dim=2)
            self.cache[layer_idx]['value'] = torch.cat([
                self.cache[layer_idx]['value'], value
            ], dim=2)
        return self.cache[layer_idx]['key'], self.cache[layer_idx]['value']
    
    def get(self, layer_idx: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return cached KV pairs for layer."""
        return self.cache[layer_idx]['key'], self.cache[layer_idx]['value']
    
    def clear(self):
        """Reset cache."""
        self._init_cache()
        
    def get_memory_usage(self) -> float:
        """Calculate total cache memory in MB."""
        total_bytes = 0
        for layer_cache in self.cache.values():
            if layer_cache['key'] is not None:
                total_bytes += layer_cache['key'].element_size() * layer_cache['key'].nelement()
                total_bytes += layer_cache['value'].element_size() * layer_cache['value'].nelement()
        return total_bytes / (1024 * 1024)
