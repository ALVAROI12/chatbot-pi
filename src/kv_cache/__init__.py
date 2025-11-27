"""KV-Cache implementations for memory-efficient inference."""
from .base import BaseKVCache, StandardKVCache, CacheMetrics
from .sliding_window import SlidingWindowCache, SlidingWindowCachePreallocated
from .quantized import QuantizedCache, QuantizedCacheOptimized
from .paged import PagedCache, RotatingCache

__all__ = [
    'BaseKVCache',
    'StandardKVCache', 
    'CacheMetrics',
    'SlidingWindowCache',
    'SlidingWindowCachePreallocated',
    'QuantizedCache',
    'QuantizedCacheOptimized',
    'PagedCache',
    'RotatingCache',
]

def get_cache(cache_type: str, **kwargs) -> BaseKVCache:
    """Factory function to create cache instances."""
    cache_map = {
        'baseline': StandardKVCache,
        'standard': StandardKVCache,
        'sliding_window': SlidingWindowCache,
        'sliding_window_prealloc': SlidingWindowCachePreallocated,
        'quantized': QuantizedCache,
        'quantized_optimized': QuantizedCacheOptimized,
        'paged': PagedCache,
        'rotating': RotatingCache,
    }
    
    if cache_type not in cache_map:
        raise ValueError(f"Unknown cache type: {cache_type}. Available: {list(cache_map.keys())}")
    
    return cache_map[cache_type](**kwargs)
