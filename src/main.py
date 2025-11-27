#!/usr/bin/env python3
"""
Edge Chatbot - Memory-Efficient LLM for Raspberry Pi

Main entry point with CLI argument parsing.
"""
import argparse
import yaml
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(
        description="Memory-Efficient Edge Chatbot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run baseline (no cache optimization)
  python main.py --mode baseline
  
  # Run with sliding window cache
  python main.py --cache sliding_window --window-size 256
  
  # Run with quantized cache
  python main.py --cache quantized --quant-level int8
  
  # Run with paged cache
  python main.py --cache paged --page-size 64 --max-pages 8
  
  # Launch web interface
  python main.py --interface web --port 5000
  
  # Benchmark mode
  python main.py --benchmark --cache sliding_window
        """
    )
    
    # Model options
    parser.add_argument('--model', type=str, default='distilgpt2',
                        help='Model name or path (default: distilgpt2)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device: cpu, cuda (default: auto-detect)')
    
    # Cache options
    parser.add_argument('--cache', type=str, default='baseline',
                        choices=['baseline', 'sliding_window', 'quantized', 'paged', 'rotating'],
                        help='Cache strategy (default: baseline)')
    parser.add_argument('--window-size', type=int, default=256,
                        help='Sliding window size (default: 256)')
    parser.add_argument('--quant-level', type=str, default='int8',
                        choices=['int8', 'int4'],
                        help='Quantization level for cache (default: int8)')
    parser.add_argument('--page-size', type=int, default=64,
                        help='Page size for paged cache (default: 64)')
    parser.add_argument('--max-pages', type=int, default=8,
                        help='Max pages for paged cache (default: 8)')
    parser.add_argument('--sink-size', type=int, default=4,
                        help='Sink size for rotating cache (default: 4)')
    
    # Interface options
    parser.add_argument('--interface', type=str, default='cli',
                        choices=['cli', 'web'],
                        help='User interface (default: cli)')
    parser.add_argument('--host', type=str, default='0.0.0.0',
                        help='Web server host (default: 0.0.0.0)')
    parser.add_argument('--port', type=int, default=5000,
                        help='Web server port (default: 5000)')
    
    # Generation options
    parser.add_argument('--max-tokens', type=int, default=100,
                        help='Max tokens to generate (default: 100)')
    parser.add_argument('--temperature', type=float, default=0.7,
                        help='Sampling temperature (default: 0.7)')
    parser.add_argument('--no-stream', action='store_true',
                        help='Disable streaming output')
    
    # Utility options
    parser.add_argument('--benchmark', action='store_true',
                        help='Run benchmark mode')
    parser.add_argument('--config', type=str, default=None,
                        help='Path to config YAML file')
    
    return parser.parse_args()


def build_cache_config(args) -> dict:
    """Build cache configuration from arguments."""
    config = {}
    
    if args.cache == 'sliding_window':
        config['window_size'] = args.window_size
    elif args.cache == 'quantized':
        config['quant_level'] = args.quant_level
    elif args.cache == 'paged':
        config['page_size'] = args.page_size
        config['max_pages'] = args.max_pages
    elif args.cache == 'rotating':
        config['sink_size'] = args.sink_size
        config['window_size'] = args.window_size - args.sink_size
    
    return config


def run_benchmark(engine, num_prompts: int = 5):
    """Run benchmark with sample prompts."""
    from metrics import Timer
    
    prompts = [
        "What is machine learning?",
        "Explain how neural networks work.",
        "Write a short poem about robots.",
        "What are the benefits of renewable energy?",
        "How does a computer processor work?",
    ]
    
    print("\n" + "="*60)
    print("  BENCHMARK MODE")
    print("="*60)
    print(f"  Model: {engine.model_name}")
    print(f"  Cache: {engine.cache_type}")
    print(f"  Device: {engine.device}")
    print("="*60 + "\n")
    
    for i, prompt in enumerate(prompts[:num_prompts]):
        print(f"[{i+1}/{num_prompts}] Prompt: {prompt[:50]}...")
        
        with Timer() as t:
            response = engine.generate(prompt, max_new_tokens=50)
        
        print(f"    Response: {response[:100]}...")
        print(f"    Time: {t.elapsed_ms:.1f}ms")
        print()
    
    # Print summary
    engine.logger.print_summary()
    
    # Print cache stats
    cache_stats = engine.get_cache_stats()
    print("Cache Statistics:")
    for key, value in cache_stats.items():
        print(f"  {key}: {value}")


def main():
    args = parse_args()
    
    # Load config file if provided
    if args.config:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        # Override with CLI args where specified
        # (config file provides defaults, CLI overrides)
    
    # Build cache configuration
    cache_config = build_cache_config(args)
    
    # Import here to avoid slow startup for --help
    from inference_engine import InferenceEngine
    from ui import run_cli, run_web
    
    # Initialize engine
    print("\nInitializing Edge Chatbot...")
    engine = InferenceEngine(
        model_name=args.model,
        cache_type=args.cache,
        cache_config=cache_config,
        device=args.device
    )
    
    # Run appropriate mode
    if args.benchmark:
        run_benchmark(engine)
    elif args.interface == 'web':
        run_web(engine, host=args.host, port=args.port)
    else:
        run_cli(engine, stream=not args.no_stream, max_new_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
