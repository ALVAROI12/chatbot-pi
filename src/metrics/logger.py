"""Performance metrics logger for inference monitoring."""
import time
import json
import psutil
import os
from datetime import datetime
from dataclasses import dataclass, asdict
from typing import List, Optional
from pathlib import Path

@dataclass
class InferenceMetrics:
    """Metrics for a single inference step."""
    timestamp: str
    prompt_tokens: int
    generated_tokens: int
    total_time_ms: float
    tokens_per_sec: float
    latency_per_token_ms: float
    memory_mb: float
    cache_memory_mb: float
    cpu_percent: float
    temperature_c: Optional[float] = None

class MetricsLogger:
    """Logger for tracking and saving inference metrics."""
    
    def __init__(self, log_dir: str = "logs", enable_temperature: bool = True):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.enable_temperature = enable_temperature
        self.metrics_history: List[InferenceMetrics] = []
        self.session_file = self.log_dir / f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        
    def _get_memory_usage(self) -> float:
        """Get current process memory usage in MB."""
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    
    def _get_cpu_percent(self) -> float:
        """Get CPU usage percentage."""
        return psutil.cpu_percent(interval=0.1)
    
    def _get_temperature(self) -> Optional[float]:
        """Get CPU temperature (Raspberry Pi specific)."""
        if not self.enable_temperature:
            return None
        try:
            # Try Raspberry Pi thermal zone
            temp_file = "/sys/class/thermal/thermal_zone0/temp"
            if os.path.exists(temp_file):
                with open(temp_file, 'r') as f:
                    return float(f.read().strip()) / 1000.0
        except:
            pass
        
        try:
            # Try psutil sensors (may work on some systems)
            temps = psutil.sensors_temperatures()
            if temps:
                for name, entries in temps.items():
                    for entry in entries:
                        if entry.current:
                            return entry.current
        except:
            pass
        
        return None
    
    def log_inference(self, prompt_tokens: int, generated_tokens: int,
                      total_time: float, cache_memory_mb: float = 0.0) -> InferenceMetrics:
        """Log metrics for an inference run."""
        tokens_per_sec = generated_tokens / total_time if total_time > 0 else 0
        latency_per_token = (total_time * 1000) / generated_tokens if generated_tokens > 0 else 0
        
        metrics = InferenceMetrics(
            timestamp=datetime.now().isoformat(),
            prompt_tokens=prompt_tokens,
            generated_tokens=generated_tokens,
            total_time_ms=total_time * 1000,
            tokens_per_sec=tokens_per_sec,
            latency_per_token_ms=latency_per_token,
            memory_mb=self._get_memory_usage(),
            cache_memory_mb=cache_memory_mb,
            cpu_percent=self._get_cpu_percent(),
            temperature_c=self._get_temperature()
        )
        
        self.metrics_history.append(metrics)
        self._save_metrics(metrics)
        
        return metrics
    
    def _save_metrics(self, metrics: InferenceMetrics):
        """Append metrics to session log file."""
        with open(self.session_file, 'a') as f:
            f.write(json.dumps(asdict(metrics)) + '\n')
    
    def get_summary(self) -> dict:
        """Get summary statistics for the session."""
        if not self.metrics_history:
            return {}
        
        total_tokens = sum(m.generated_tokens for m in self.metrics_history)
        total_time = sum(m.total_time_ms for m in self.metrics_history)
        
        return {
            'total_requests': len(self.metrics_history),
            'total_tokens_generated': total_tokens,
            'total_time_ms': total_time,
            'avg_tokens_per_sec': sum(m.tokens_per_sec for m in self.metrics_history) / len(self.metrics_history),
            'avg_latency_per_token_ms': sum(m.latency_per_token_ms for m in self.metrics_history) / len(self.metrics_history),
            'peak_memory_mb': max(m.memory_mb for m in self.metrics_history),
            'avg_memory_mb': sum(m.memory_mb for m in self.metrics_history) / len(self.metrics_history),
            'peak_cache_memory_mb': max(m.cache_memory_mb for m in self.metrics_history),
        }
    
    def print_summary(self):
        """Print formatted summary."""
        summary = self.get_summary()
        if not summary:
            print("No metrics recorded yet.")
            return
            
        print("\n" + "="*50)
        print("SESSION SUMMARY")
        print("="*50)
        print(f"Total requests:        {summary['total_requests']}")
        print(f"Total tokens:          {summary['total_tokens_generated']}")
        print(f"Avg tokens/sec:        {summary['avg_tokens_per_sec']:.2f}")
        print(f"Avg latency/token:     {summary['avg_latency_per_token_ms']:.2f} ms")
        print(f"Peak memory:           {summary['peak_memory_mb']:.2f} MB")
        print(f"Peak cache memory:     {summary['peak_cache_memory_mb']:.2f} MB")
        print("="*50 + "\n")


class Timer:
    """Simple context manager for timing code blocks."""
    
    def __init__(self):
        self.start_time = None
        self.end_time = None
        
    def __enter__(self):
        self.start_time = time.perf_counter()
        return self
        
    def __exit__(self, *args):
        self.end_time = time.perf_counter()
        
    @property
    def elapsed(self) -> float:
        """Elapsed time in seconds."""
        if self.start_time is None:
            return 0
        end = self.end_time if self.end_time else time.perf_counter()
        return end - self.start_time
    
    @property
    def elapsed_ms(self) -> float:
        """Elapsed time in milliseconds."""
        return self.elapsed * 1000
