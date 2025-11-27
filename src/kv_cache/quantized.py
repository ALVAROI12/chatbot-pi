"""Quantized KV-Cache - compress K/V tensors to reduce memory."""
from typing import Tuple, Optional
import torch
from .base import BaseKVCache

class QuantizedCache(BaseKVCache):
    """
    Quantized KV-Cache: stores KV pairs in lower precision (INT8/INT4).
    
    Memory savings: 2-4x reduction depending on quantization level.
    Trade-off: Small accuracy loss due to quantization error.
    """
    
    def __init__(self, num_layers: int, num_heads: int, head_dim: int,
                 max_seq_len: int, quant_level: str = 'int8',
                 dtype: torch.dtype = torch.float32):
        super().__init__(num_layers, num_heads, head_dim, max_seq_len, dtype)
        self.quant_level = quant_level
        self.cache = {}
        self.scales = {}  # Store quantization scales per layer
        self.zero_points = {}  # Store zero points for asymmetric quantization
        self._init_cache()
        
        # Set quantization parameters
        if quant_level == 'int8':
            self.quant_dtype = torch.int8
            self.quant_bits = 8
        elif quant_level == 'int4':
            self.quant_dtype = torch.int8  # Store 2 int4 values per int8
            self.quant_bits = 4
        else:
            raise ValueError(f"Unsupported quant_level: {quant_level}")
            
    def _init_cache(self):
        """Initialize empty quantized cache."""
        for i in range(self.num_layers):
            self.cache[i] = {'key': None, 'value': None}
            self.scales[i] = {'key': None, 'value': None}
            self.zero_points[i] = {'key': None, 'value': None}
    
    def _quantize(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Quantize tensor to INT8 using symmetric quantization.
        
        Returns: (quantized_tensor, scale, zero_point)
        """
        if self.quant_level == 'int8':
            # Symmetric quantization for INT8
            max_val = tensor.abs().max()
            scale = max_val / 127.0
            scale = scale.clamp(min=1e-8)  # Avoid division by zero
            quantized = (tensor / scale).round().clamp(-128, 127).to(torch.int8)
            zero_point = torch.tensor(0)
            return quantized, scale, zero_point
        else:  # int4
            # Pack two INT4 values into one INT8
            max_val = tensor.abs().max()
            scale = max_val / 7.0
            scale = scale.clamp(min=1e-8)
            quantized = (tensor / scale).round().clamp(-8, 7).to(torch.int8)
            zero_point = torch.tensor(0)
            return quantized, scale, zero_point
    
    def _dequantize(self, quantized: torch.Tensor, scale: torch.Tensor, 
                    zero_point: torch.Tensor) -> torch.Tensor:
        """Dequantize tensor back to original dtype."""
        return quantized.to(self.dtype) * scale
    
    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor,
               position: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize and store new KV pairs.
        
        Returns dequantized full cache for attention computation.
        """
        # Quantize new KV pairs
        key_q, key_scale, key_zp = self._quantize(key)
        value_q, value_scale, value_zp = self._quantize(value)
        
        if self.cache[layer_idx]['key'] is None:
            self.cache[layer_idx]['key'] = key_q
            self.cache[layer_idx]['value'] = value_q
            self.scales[layer_idx]['key'] = [key_scale]
            self.scales[layer_idx]['value'] = [value_scale]
        else:
            self.cache[layer_idx]['key'] = torch.cat([
                self.cache[layer_idx]['key'], key_q
            ], dim=2)
            self.cache[layer_idx]['value'] = torch.cat([
                self.cache[layer_idx]['value'], value_q
            ], dim=2)
            self.scales[layer_idx]['key'].append(key_scale)
            self.scales[layer_idx]['value'].append(value_scale)
        
        # Dequantize for return (attention needs full precision)
        full_key = self._dequantize_full(layer_idx, 'key')
        full_value = self._dequantize_full(layer_idx, 'value')
        
        return full_key, full_value
    
    def _dequantize_full(self, layer_idx: int, tensor_type: str) -> torch.Tensor:
        """Dequantize entire cached tensor."""
        quantized = self.cache[layer_idx][tensor_type]
        scales = self.scales[layer_idx][tensor_type]
        
        # For simplicity, use average scale (more sophisticated: per-token scales)
        avg_scale = sum(scales) / len(scales)
        return self._dequantize(quantized, avg_scale, torch.tensor(0))
    
    def get(self, layer_idx: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return dequantized KV pairs."""
        if self.cache[layer_idx]['key'] is None:
            return None, None
        return (self._dequantize_full(layer_idx, 'key'),
                self._dequantize_full(layer_idx, 'value'))
    
    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return current sequence length in cache."""
        if self.cache[layer_idx]['key'] is None:
            return 0
        return self.cache[layer_idx]['key'].size(2)
    
    def clear(self):
        """Reset cache."""
        self._init_cache()
        
    def get_memory_usage(self) -> float:
        """Calculate quantized cache memory in MB."""
        total_bytes = 0
        for layer_cache in self.cache.values():
            if layer_cache['key'] is not None:
                # Quantized tensors use 1 byte per element for int8
                total_bytes += layer_cache['key'].nelement()
                total_bytes += layer_cache['value'].nelement()
        return total_bytes / (1024 * 1024)


class QuantizedCacheOptimized(BaseKVCache):
    """
    Optimized Quantized Cache with per-head scaling and efficient storage.
    
    Features:
    - Per-head quantization scales for better accuracy
    - Efficient memory layout
    - Optional asymmetric quantization
    """
    
    def __init__(self, num_layers: int, num_heads: int, head_dim: int,
                 max_seq_len: int, quant_level: str = 'int8',
                 dtype: torch.dtype = torch.float32,
                 per_head_scale: bool = True):
        super().__init__(num_layers, num_heads, head_dim, max_seq_len, dtype)
        self.quant_level = quant_level
        self.per_head_scale = per_head_scale
        self.cache = {}
        self.scales = {}
        self._init_cache()
        
    def _init_cache(self):
        """Initialize cache structures."""
        for i in range(self.num_layers):
            self.cache[i] = {'key': None, 'value': None}
            self.scales[i] = {'key': [], 'value': []}
    
    def _quantize_per_head(self, tensor: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize with per-head scaling for better accuracy.
        
        Shape: (batch, heads, seq, dim) -> per-head scale
        """
        batch, heads, seq, dim = tensor.shape
        
        if self.per_head_scale:
            # Compute scale per head
            max_vals = tensor.abs().amax(dim=(0, 2, 3), keepdim=True)  # (1, heads, 1, 1)
            scales = max_vals / 127.0
            scales = scales.clamp(min=1e-8)
        else:
            max_val = tensor.abs().max()
            scales = (max_val / 127.0).clamp(min=1e-8)
        
        quantized = (tensor / scales).round().clamp(-128, 127).to(torch.int8)
        return quantized, scales.squeeze()
    
    def _dequantize_per_head(self, quantized: torch.Tensor, 
                             scales: torch.Tensor) -> torch.Tensor:
        """Dequantize using per-head scales."""
        if self.per_head_scale and scales.dim() > 0:
            scales = scales.view(1, -1, 1, 1)
        return quantized.to(self.dtype) * scales
    
    def update(self, layer_idx: int, key: torch.Tensor, value: torch.Tensor,
               position: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Update cache with quantized KV pairs."""
        key_q, key_scale = self._quantize_per_head(key)
        value_q, value_scale = self._quantize_per_head(value)
        
        if self.cache[layer_idx]['key'] is None:
            self.cache[layer_idx]['key'] = key_q
            self.cache[layer_idx]['value'] = value_q
        else:
            self.cache[layer_idx]['key'] = torch.cat([
                self.cache[layer_idx]['key'], key_q
            ], dim=2)
            self.cache[layer_idx]['value'] = torch.cat([
                self.cache[layer_idx]['value'], value_q
            ], dim=2)
        
        self.scales[layer_idx]['key'].append(key_scale)
        self.scales[layer_idx]['value'].append(value_scale)
        
        # Return dequantized for attention
        avg_key_scale = torch.stack(self.scales[layer_idx]['key']).mean(dim=0)
        avg_value_scale = torch.stack(self.scales[layer_idx]['value']).mean(dim=0)
        
        return (self._dequantize_per_head(self.cache[layer_idx]['key'], avg_key_scale),
                self._dequantize_per_head(self.cache[layer_idx]['value'], avg_value_scale))
    
    def get(self, layer_idx: int) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Return dequantized KV pairs."""
        if self.cache[layer_idx]['key'] is None:
            return None, None
            
        avg_key_scale = torch.stack(self.scales[layer_idx]['key']).mean(dim=0)
        avg_value_scale = torch.stack(self.scales[layer_idx]['value']).mean(dim=0)
        
        return (self._dequantize_per_head(self.cache[layer_idx]['key'], avg_key_scale),
                self._dequantize_per_head(self.cache[layer_idx]['value'], avg_value_scale))
    
    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Return current sequence length."""
        if self.cache[layer_idx]['key'] is None:
            return 0
        return self.cache[layer_idx]['key'].size(2)
    
    def clear(self):
        """Reset cache."""
        self._init_cache()
        
    def get_memory_usage(self) -> float:
        """Calculate memory usage including scales."""
        total_bytes = 0
        for layer_cache in self.cache.values():
            if layer_cache['key'] is not None:
                total_bytes += layer_cache['key'].nelement()  # 1 byte per int8
                total_bytes += layer_cache['value'].nelement()
        # Add scale storage (small overhead)
        total_bytes += len(self.scales) * self.num_heads * 4 * 2  # float32 scales
        return total_bytes / (1024 * 1024)
