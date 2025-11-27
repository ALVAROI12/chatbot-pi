"""Command-line interface for the chatbot."""
import sys
from typing import Optional

class CLIInterface:
    """Simple command-line chatbot interface."""
    
    def __init__(self, engine):
        self.engine = engine
        self.conversation_history = []
        
    def format_prompt(self, user_input: str) -> str:
        """Format user input into model prompt."""
        # Simple chat format
        return f"User: {user_input}\nAssistant:"
    
    def run(self, stream: bool = True, max_new_tokens: int = 100):
        """Run interactive chat loop."""
        self._print_header()
        
        while True:
            try:
                # Get user input
                user_input = input("\n[You]: ").strip()
                
                if not user_input:
                    continue
                    
                # Handle commands
                if user_input.lower() in ['/quit', '/exit', '/q']:
                    self._print_goodbye()
                    break
                elif user_input.lower() == '/clear':
                    self.engine.reset_cache()
                    self.conversation_history = []
                    print("Cache and history cleared.")
                    continue
                elif user_input.lower() == '/stats':
                    self._print_stats()
                    continue
                elif user_input.lower() == '/help':
                    self._print_help()
                    continue
                
                # Generate response
                prompt = self.format_prompt(user_input)
                
                print("\n[Assistant]: ", end="", flush=True)
                
                if stream:
                    response = ""
                    for token in self.engine.generate_stream(
                        prompt, max_new_tokens=max_new_tokens
                    ):
                        print(token, end="", flush=True)
                        response += token
                    print()  # Newline after streaming
                else:
                    response = self.engine.generate(
                        prompt, max_new_tokens=max_new_tokens
                    )
                    print(response)
                
                # Store in history
                self.conversation_history.append({
                    'user': user_input,
                    'assistant': response
                })
                
            except KeyboardInterrupt:
                print("\n")
                self._print_goodbye()
                break
            except Exception as e:
                print(f"\nError: {e}")
                continue
    
    def _print_header(self):
        """Print welcome header."""
        print("\n" + "="*50)
        print("  Edge Chatbot - Memory-Efficient LLM")
        print("="*50)
        print(f"  Model: {self.engine.model_name}")
        print(f"  Cache: {self.engine.cache_type}")
        print(f"  Device: {self.engine.device}")
        print("="*50)
        print("\nCommands: /quit, /clear, /stats, /help")
        print("-"*50)
    
    def _print_help(self):
        """Print help information."""
        print("\n--- Help ---")
        print("/quit, /exit, /q - Exit the chatbot")
        print("/clear - Clear cache and conversation history")
        print("/stats - Show performance statistics")
        print("/help - Show this help message")
        print("-------------")
    
    def _print_stats(self):
        """Print current statistics."""
        print("\n--- Statistics ---")
        
        # Cache stats
        cache_stats = self.engine.get_cache_stats()
        print(f"Cache type: {cache_stats['cache_type']}")
        print(f"Cache memory: {cache_stats.get('memory_mb', 'N/A')} MB")
        if 'evictions' in cache_stats:
            print(f"Cache evictions: {cache_stats['evictions']}")
        if 'seq_length' in cache_stats:
            print(f"Sequence length: {cache_stats['seq_length']}")
        
        # Inference stats
        summary = self.engine.get_metrics_summary()
        if summary:
            print(f"\nTotal requests: {summary.get('total_requests', 0)}")
            print(f"Total tokens: {summary.get('total_tokens_generated', 0)}")
            print(f"Avg tokens/sec: {summary.get('avg_tokens_per_sec', 0):.2f}")
            print(f"Avg latency/token: {summary.get('avg_latency_per_token_ms', 0):.2f} ms")
            print(f"Peak memory: {summary.get('peak_memory_mb', 0):.2f} MB")
        print("------------------")
    
    def _print_goodbye(self):
        """Print goodbye message with final stats."""
        print("\n" + "="*50)
        print("  Goodbye! Final Statistics:")
        print("="*50)
        self._print_stats()
        print("="*50 + "\n")


def run_cli(engine, **kwargs):
    """Helper function to run CLI interface."""
    cli = CLIInterface(engine)
    cli.run(**kwargs)
