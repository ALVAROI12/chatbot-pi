#!/usr/bin/env python3
"""
Download and prepare models for edge deployment.
"""
import argparse
from pathlib import Path

def download_model(model_name: str, output_dir: str = None):
    """Download model from Hugging Face."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print(f"Downloading {model_name}...")
    
    # Download tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Download model
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        low_cpu_mem_usage=True
    )
    
    if output_dir:
        output_path = Path(output_dir) / model_name.replace('/', '_')
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"Saving to {output_path}...")
        tokenizer.save_pretrained(output_path)
        model.save_pretrained(output_path)
        print(f"Model saved to: {output_path}")
    else:
        print("Model downloaded to cache.")
    
    # Print model info
    print("\nModel Information:")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Layers: {model.config.n_layer if hasattr(model.config, 'n_layer') else model.config.num_hidden_layers}")
    print(f"  Hidden size: {model.config.n_embd if hasattr(model.config, 'n_embd') else model.config.hidden_size}")
    

def main():
    parser = argparse.ArgumentParser(description="Download models for edge deployment")
    parser.add_argument('--model', type=str, default='distilgpt2',
                        help='Model name (default: distilgpt2)')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory (default: HF cache)')
    parser.add_argument('--list', action='store_true',
                        help='List recommended models')
    
    args = parser.parse_args()
    
    if args.list:
        print("\nRecommended models for Raspberry Pi:")
        print("-" * 50)
        print("  distilgpt2          - 82M params, fastest")
        print("  gpt2                - 124M params")
        print("  TinyLlama/TinyLlama-1.1B-Chat-v1.0 - 1.1B params")
        print("  microsoft/phi-1_5   - 1.3B params (may need quantization)")
        print("-" * 50)
        print("\nFor Raspberry Pi 4 (4GB), distilgpt2 or gpt2 recommended.")
        print("For Raspberry Pi 5 (8GB), TinyLlama is feasible.\n")
        return
    
    download_model(args.model, args.output)


if __name__ == "__main__":
    main()
