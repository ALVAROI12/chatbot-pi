#!/usr/bin/env python3
"""
Benchmark script to compare cache strategies.

Generates performance comparison data for the project report.
"""
import sys
import json
import time
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from inference_engine import InferenceEngine
from metrics import Timer

@dataclass
class BenchmarkResult:
    cache_type: str
    config: dict
    num_runs: int
    avg_tokens_per_sec: float
    avg_latency_ms: float
    peak_memory_mb: float
    cache_memory_mb: float
    total_evictions: int

def run_single_benchmark(engine: InferenceEngine, prompts: List[str], 
                         max_tokens: int = 50) -> dict:
    """Run benchmark on a single engine configuration."""
    
    for prompt in prompts:
        engine.generate(prompt, max_new_tokens=max_tokens)
    
    summary = engine.get_metrics_summary()
    cache_stats = engine.get_cache_stats()
    
    return {
        'avg_tokens_per_sec': summary.get('avg_tokens_per_sec', 0),
        'avg_latency_ms': summary.get('avg_latency_per_token_ms', 0),
        'peak_memory_mb': summary.get('peak_memory_mb', 0),
        'cache_memory_mb': float(cache_stats.get('memory_mb', 0)) if cache_stats.get('memory_mb') != 'N/A' else 0,
        'evictions': cache_stats.get('evictions', 0)
    }

def benchmark_all_strategies(model: str = 'distilgpt2', 
                             output_file: str = 'benchmark_results.json'):
    """Benchmark all cache strategies and save results."""
    
    test_prompts = [
        "Explain what artificial intelligence is in simple terms.",
        "What are the main differences between Python and JavaScript?",
        "Write a haiku about technology.",
        "How does the internet work?",
        "What is the meaning of life?",
    ]
    
    # Cache configurations to test
    configs = [
        {'cache_type': 'baseline', 'config': {}},
        {'cache_type': 'sliding_window', 'config': {'window_size': 128}},
        {'cache_type': 'sliding_window', 'config': {'window_size': 256}},
        {'cache_type': 'sliding_window', 'config': {'window_size': 512}},
        {'cache_type': 'quantized', 'config': {'quant_level': 'int8'}},
        {'cache_type': 'paged', 'config': {'page_size': 32, 'max_pages': 8}},
        {'cache_type': 'paged', 'config': {'page_size': 64, 'max_pages': 8}},
        {'cache_type': 'rotating', 'config': {'sink_size': 4, 'window_size': 252}},
    ]
    
    results = []
    
    print("="*60)
    print("  COMPREHENSIVE BENCHMARK")
    print("="*60)
    print(f"  Model: {model}")
    print(f"  Test prompts: {len(test_prompts)}")
    print(f"  Configurations: {len(configs)}")
    print("="*60 + "\n")
    
    for i, cfg in enumerate(configs):
        cache_type = cfg['cache_type']
        cache_config = cfg['config']
        
        config_str = ', '.join(f'{k}={v}' for k, v in cache_config.items()) or 'default'
        print(f"[{i+1}/{len(configs)}] Testing: {cache_type} ({config_str})")
        
        try:
            engine = InferenceEngine(
                model_name=model,
                cache_type=cache_type,
                cache_config=cache_config
            )
            
            metrics = run_single_benchmark(engine, test_prompts)
            
            result = BenchmarkResult(
                cache_type=cache_type,
                config=cache_config,
                num_runs=len(test_prompts),
                avg_tokens_per_sec=metrics['avg_tokens_per_sec'],
                avg_latency_ms=metrics['avg_latency_ms'],
                peak_memory_mb=metrics['peak_memory_mb'],
                cache_memory_mb=metrics['cache_memory_mb'],
                total_evictions=metrics['evictions']
            )
            results.append(asdict(result))
            
            print(f"    Tokens/sec: {metrics['avg_tokens_per_sec']:.2f}")
            print(f"    Latency: {metrics['avg_latency_ms']:.2f}ms/token")
            print(f"    Memory: {metrics['peak_memory_mb']:.1f}MB")
            print(f"    Cache: {metrics['cache_memory_mb']:.2f}MB")
            print()
            
            # Clean up
            del engine
            
        except Exception as e:
            print(f"    ERROR: {e}")
            print()
    
    # Save results
    output_path = Path(__file__).parent.parent / 'logs' / output_file
    output_path.parent.mkdir(exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump({
            'model': model,
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'results': results
        }, f, indent=2)
    
    print(f"\nResults saved to: {output_path}")
    
    # Print summary table
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    print(f"{'Cache Type':<20} {'Config':<25} {'Tok/s':>8} {'Lat(ms)':>10} {'Mem(MB)':>10}")
    print("-"*80)
    for r in results:
        config_str = ', '.join(f'{k}={v}' for k, v in r['config'].items())[:22] or 'default'
        print(f"{r['cache_type']:<20} {config_str:<25} {r['avg_tokens_per_sec']:>8.2f} {r['avg_latency_ms']:>10.2f} {r['peak_memory_mb']:>10.1f}")
    print("="*80)


def benchmark_sequence_length(model: str = 'distilgpt2'):
    """Benchmark memory usage vs sequence length."""
    
    print("\n" + "="*60)
    print("  SEQUENCE LENGTH vs MEMORY BENCHMARK")
    print("="*60 + "\n")
    
    # Generate prompts of increasing length
    base_text = "The quick brown fox jumps over the lazy dog. "
    lengths = [50, 100, 200, 400, 800]
    
    cache_types = ['baseline', 'sliding_window', 'quantized']
    
    results = []
    
    for cache_type in cache_types:
        print(f"\nTesting: {cache_type}")
        
        cache_config = {}
        if cache_type == 'sliding_window':
            cache_config = {'window_size': 256}
        elif cache_type == 'quantized':
            cache_config = {'quant_level': 'int8'}
        
        engine = InferenceEngine(
            model_name=model,
            cache_type=cache_type,
            cache_config=cache_config
        )
        
        for length in lengths:
            # Create prompt of approximate length
            prompt = (base_text * (length // len(base_text.split())))[:length*5]
            
            engine.reset_cache()
            _ = engine.generate(prompt, max_new_tokens=20)
            
            cache_stats = engine.get_cache_stats()
            cache_mem = float(cache_stats.get('memory_mb', 0)) if cache_stats.get('memory_mb') != 'N/A' else 0
            
            print(f"  Length ~{length} tokens: Cache = {cache_mem:.2f}MB")
            
            results.append({
                'cache_type': cache_type,
                'seq_length': length,
                'cache_memory_mb': cache_mem
            })
        
        del engine
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run benchmarks")
    parser.add_argument('--model', default='distilgpt2', help='Model to benchmark')
    parser.add_argument('--mode', default='all', choices=['all', 'sequence'],
                        help='Benchmark mode')
    parser.add_argument('--output', default='benchmark_results.json',
                        help='Output file name')
    
    args = parser.parse_args()
    
    if args.mode == 'all':
        benchmark_all_strategies(args.model, args.output)
    elif args.mode == 'sequence':
        benchmark_sequence_length(args.model)
