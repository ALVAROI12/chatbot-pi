# Edge Chatbot for Raspberry Pi

Memory-efficient Transformer chatbot with KV-cache optimizations for Raspberry Pi deployment.

> **Note**: PyTorch wheels for Raspberry Pi require a 64-bit (aarch64) OS. This project assumes Raspberry Pi OS Bullseye/Bookworm 64-bit with Python 3.9 or later.

## Features
- Multiple KV-cache strategies: Sliding Window, Quantized Cache, Paged/Rotating Cache
- Quantized model support (INT8/INT4)
- CLI and Web UI interfaces
- Real-time metrics logging (latency, memory, tokens/sec)

## Quick Start

### 1. Install Dependencies
```bash
# On your computer (for development)
pip install -r requirements.txt

# On Raspberry Pi
pip install -r requirements-pi.txt
```

### 2. Download Model
- On a development machine:
    ```bash
    python scripts/download_model.py --model distilgpt2
    ```
- On the Raspberry Pi (after running `scripts/setup_pi.sh`), pass `--output models` to keep weights on disk:
    ```bash
    python scripts/download_model.py --model distilgpt2 --output models
    ```

### 3. Run Baseline Test
```bash
python src/main.py --benchmark
```

### 4. Run with Cache Optimization
```bash
python src/main.py --cache sliding_window --window-size 256
python src/main.py --cache quantized --quant-level int8
python src/main.py --cache paged --page-size 64
```

### 5. Launch Web UI
```bash
python src/main.py --interface web --port 5000
```

## Project Structure
```
pi-chatbot/
├── src/
│   ├── main.py              # Entry point
│   ├── inference_engine.py  # LLM inference with cache
│   ├── kv_cache/
│   │   ├── base.py          # Base cache interface
│   │   ├── sliding_window.py
│   │   ├── quantized.py
│   │   └── paged.py
│   ├── ui/
│   │   ├── cli.py           # Command-line interface
│   │   └── web.py           # Flask web interface
│   └── metrics/
│       └── logger.py        # Performance metrics
├── configs/
│   └── config.yaml          # Configuration
├── scripts/
│   ├── download_model.py
│   └── benchmark.py
├── tests/
└── requirements.txt
```

## Deployment to Raspberry Pi
```bash
# Copy to Pi
scp -r pi-chatbot/ pi@<PI_IP>:~/

# SSH and run
ssh pi@<PI_IP>
cd pi-chatbot
./scripts/setup_pi.sh
python src/main.py --interface cli
```
