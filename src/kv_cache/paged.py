"""Paged/Rotating KV-Cache - reuse pre-allocated buffers for memory efficiency."""
from typing import Tuple, Optional, List
import torch
from .base import BaseKVCache

class PagedCache(BaseKVCache):
    """
    Paged KV-Cache: manages memory in fixed-size pages.
    
    Memory strategy:
    - Pre-allocate a pool of fixed-size pages
    - Allocate pages on demand for new tokens
    - Recycle old pages when memory limit is reached
    
    Benefits:
    - Reduced memory fragmentation
    - Predictable memory footprint
    - Efficient for variable-length sequences
    """
    
    def __init__(self, num_layers: int, num_heads: int, head_dim: int,
                 max_seq_len: int, page_size: int = 64, max_pages: int = 8,
                 dtype: torch.dtype = torch.float32, device: str = 'cpu'):
        super().__init__(num_layers, num_heads, head_dim, max_seq_len, dtype)
        self.page_size = page_size
        self.max_pages = max_pages
        self.device = device
        
        # Page management per layer
        self.pages = {}  # layer_idx -> list of page tensors
        self.page_order = {}  # layer_idx -> list tracking page allocation order
        self.current_positions = {}  # layer_idx -> position within current page
        
        self._init_cache()
        
    def _init_cache(self):
        """Initialize page pools for each layer."""
        for i in range(self.num_layers):
            self.pages[i] = {
                'key': [],
                'value': []
            }
            self.page_order[i] = []
            self.current_positions[i] = 0
            
    def _allocate_page(self, layer_idx: int) -> int:
        """
        Allocate a new page for the layer.
        
        If max_pages reached, recycle the oldest page.
        Returns: index of the allocated page
        """
        key_page = torch.zeros(1, self.num_heads, self.page_size, self.head_dim,
                               dtype=self.dtype, device=self.device)
        value_page = torch.zeros(1, self.num_heads, self.page_size, self.head_dim,
                                 dtype=self.dtype, device=self.device)
        
        if len(self.pages[layer_idx]['key']) < self.max_pages:
            # Add new page
            self.pages[layer_idx]['key'].append(key_page)
            self.pages[layer_idx]['value'].append(value_page)
            page_idx = len(self.pages[layer_idx]['key']) - 1
        else:
            # Recycle oldest page (FIFO)
            oldest_page_idx = self.page_order[layer_idx].pop(0)
            self.pages[layer_idx]['key'][oldest_page_idx] = key_page
            self.pages[layer_idx]['value'][oldest_page_idx] = value_page
            page_idx = oldest_page_idx
            self.metrics.evictions += self.page_size
            
        self.page_order[layer_idx].append(page_idx)
        return page_idx
    
    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor,
               position: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Update cache with new KV pairs using paged allocation.
        """
        batch_size, num_heads, seq_len, head_dim = key.shape
        
        for i in range(seq_len):
            # Check if we need a new page
            if (not self.page_order[layer_idx] or 
                self.current_positions[layer_idx] >= self.page_size):
                self._allocate_page(layer_idx)
                self.current_positions[layer_idx] = 0
            
            # Write to current page
            current_page_idx = self.page_order[layer_idx][-1]
            pos = self.current_positions[layer_idx]
            
            self.pages[layer_idx]['key'][current_page_idx][:, :, pos, :] = key[:, :, i, :]
            self.pages[layer_idx]['value'][current_page_idx][:, :, pos, :] = value[:, :, i, :]
            
            self.current_positions[layer_idx] += 1
        
        return self.get(layer_idx)
    
    def get(self, layer_idx: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Return all cached KV pairs concatenated from pages.
        """
        if not self.pages[layer_idx]['key']:
            return None, None
        
        # Concatenate all pages in order
        key_tensors = []
        value_tensors = []
        
        for i, page_idx in enumerate(self.page_order[layer_idx]):
            if i == len(self.page_order[layer_idx]) - 1:
                # Last page: only include filled positions
                end_pos = self.current_positions[layer_idx]
            else:
                end_pos = self.page_size
                
            key_tensors.append(self.pages[layer_idx]['key'][page_idx][:, :, :end_pos, :])
            value_tensors.append(self.pages[layer_idx]['value'][page_idx][:, :, :end_pos, :])
        
        if not key_tensors:
            return None, None
            
        return (torch.cat(key_tensors, dim=2),
                torch.cat(value_tensors, dim=2))
    
    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return current sequence length."""
        if not self.page_order[layer_idx]:
            return 0
        full_pages = len(self.page_order[layer_idx]) - 1
        return full_pages * self.page_size + self.current_positions[layer_idx]
    
    def clear(self):
        """Reset all pages."""
        self._init_cache()
        self.metrics.evictions = 0
        
    def get_memory_usage(self) -> float:
        """Calculate total page memory in MB."""
        total_pages = sum(len(pages['key']) for pages in self.pages.values())
        bytes_per_page = (self.num_heads * self.page_size * self.head_dim * 
                         torch.tensor([], dtype=self.dtype).element_size() * 2)  # key + value
        return (total_pages * bytes_per_page) / (1024 * 1024)


class RotatingCache(BaseKVCache):
    """
    Rotating Cache: circular buffer with attention sink tokens.
    
    Strategy:
    - Keep first K tokens (attention sinks) permanently
    - Rotate remaining positions in a circular buffer
    
    Based on StreamingLLM paper insights about attention sinks.
    """
    
    def __init__(self, num_layers: int, num_heads: int, head_dim: int,
                 max_seq_len: int, sink_size: int = 4, window_size: int = 252,
                 dtype: torch.dtype = torch.float32, device: str = 'cpu'):
        super().__init__(num_layers, num_heads, head_dim, max_seq_len, dtype)
        self.sink_size = sink_size
        self.window_size = window_size
        self.total_size = sink_size + window_size
        self.device = device
        
        self.cache = {}
        self.filled = {}  # Track how much is filled
        self.write_pos = {}  # Position in rotating section
        self._init_cache()
        
    def _init_cache(self):
        """Pre-allocate buffers with sink + rotating sections."""
        for i in range(self.num_layers):
            self.cache[i] = {
                'key': torch.zeros(1, self.num_heads, self.total_size, self.head_dim,
                                   dtype=self.dtype, device=self.device),
                'value': torch.zeros(1, self.num_heads, self.total_size, self.head_dim,
                                     dtype=self.dtype, device=self.device)
            }
            self.filled[i] = 0
            self.write_pos[i] = 0  # Position within rotating section
    
    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor,
               position: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Update cache maintaining attention sinks and rotating recent tokens.
        """
        batch_size, num_heads, seq_len, head_dim = key.shape
        
        for i in range(seq_len):
            total_tokens = self.filled[layer_idx]
            
            if total_tokens < self.sink_size:
                # Fill sink section
                write_idx = total_tokens
            else:
                # Rotate in window section
                write_idx = self.sink_size + (self.write_pos[layer_idx] % self.window_size)
                self.write_pos[layer_idx] += 1
                
                if self.filled[layer_idx] >= self.total_size:
                    self.metrics.evictions += 1
            
            self.cache[layer_idx]['key'][:, :, write_idx, :] = key[:, :, i, :]
            self.cache[layer_idx]['value'][:, :, write_idx, :] = value[:, :, i, :]
            self.filled[layer_idx] = min(self.filled[layer_idx] + 1, self.total_size)
        
        return self.get(layer_idx)
    
    def get(self, layer_idx: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return valid portion of cache (sinks + recent window)."""
        length = self.filled[layer_idx]
        if length == 0:
            return None, None
        return (self.cache[layer_idx]['key'][:, :, :length, :],
                self.cache[layer_idx]['value'][:, :, :length, :])
    
    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return current effective sequence length."""
        return self.filled[layer_idx]
    
    def clear(self):
        """Reset cache."""
        self._init_cache()
        self.metrics.evictions = 0
        
    def get_memory_usage(self) -> float:
        """Return fixed memory footprint."""
        bytes_per_layer = (self.num_heads * self.total_size * self.head_dim * 
                          torch.tensor([], dtype=self.dtype).element_size() * 2)
        return (bytes_per_layer * self.num_layers) / (1024 * 1024)
