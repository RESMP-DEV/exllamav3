# ExLlamaV3

## Project Overview
ExLlamaV3 is a high-performance inference library designed for running local Large Language Models (LLMs) on modern consumer GPUs. It features a custom quantization format (EXL3) based on QTIP, and supports advanced features like tensor/expert parallelism, continuous batching, and speculative decoding.

The project consists of a Python package (`exllamav3`) and a critical C++/CUDA extension (`exllamav3_ext`) that handles the heavy lifting for inference operations.

## Key Components

- **`exllamav3/`**: The main Python package containing model definitions, tokenizer handling, and generation logic.
- **`exllamav3/exllamav3_ext/`**: Source code for the C++/CUDA extension.
- **`convert.py`**: A utility script for converting Hugging Face models to the EXL3 quantization format.
- **`examples/`**: A collection of scripts demonstrating various use cases (chat, benchmarking, async generation).
- **`tests/`**: Unit tests for verifying functionality.

## Build and Installation

**Prerequisites:**
- Python 3.10+
- PyTorch >= 2.6.0 (must be installed separately, usually via `pip install torch --index-url https://download.pytorch.org/whl/cu124` or similar).
- CUDA Toolkit (12.4+ recommended).
- C++ build tools (gcc/g++ on Linux, Visual Studio Build Tools on Windows).

**Installation Methods:**

1.  **From Source (Development):**
    ```bash
    pip install -r requirements.txt
    pip install .
    ```
    *Note: The setup script compiles the C++ extension. This can take time.*

2.  **Runtime Compilation (JIT):**
    If you install with `EXLLAMA_NOCOMPILE=1`, the extension will be compiled by PyTorch the first time the library is imported.
    ```bash
    EXLLAMA_NOCOMPILE=1 pip install .
    ```

**Environment Variables:**
- `MAX_JOBS`: Limits the number of parallel compilation jobs (useful to prevent OOM during build). E.g., `MAX_JOBS=4`.
- `EXLLAMA_NOCOMPILE`: Skips build-time compilation of the extension.
- `EXLLAMA_VERBOSE`: Enables verbose output during setup.

## Usage

### CLI Tools

**Chat Interface:**
Run a simple chatbot with a loaded model:
```bash
python examples/chat.py -m <path_to_model_dir> -mode <prompt_format>
```
*   `-m`: Path to the model directory.
*   `-mode`: Prompt format (e.g., `llama3`, `chatml`, `raw`).

**Model Conversion:**
Convert a model to EXL3 format:
```bash
python convert.py -i <input_hf_model> -o <output_dir> -w <work_dir> -b <bits_per_weight>
```

### Python API Pattern

The core usage involves initializing a model, creating a generator, and enqueuing jobs.

```python
from exllamav3 import Generator, Job, model_init
from exllamav3.generator.sampler import ComboSampler

# 1. Initialize Model, Cache, and Tokenizer
# (Usually done via helper function processing argparse args)
model, config, cache, tokenizer = model_init.init(args)

# 2. Create Generator
generator = Generator(model=model, cache=cache, tokenizer=tokenizer)

# 3. Define Sampling
sampler = ComboSampler(temperature=0.8, top_p=0.9)

# 4. Enqueue Job
job = Job(
    input_ids=input_ids,
    max_new_tokens=100,
    sampler=sampler,
    stop_conditions=[tokenizer.eos_token_id]
)
generator.enqueue(job)

# 5. Iterate Results
for result in generator.iterate():
    print(result.get("text", ""), end="")
```

## Architecture Support

ExLlamaV3 supports a wide range of architectures defined in `exllamav3/architecture/`. Key supported families include:
- **Llama** (Llama 2, 3, 3.1)
- **Mistral / Mixtral** (including v0.3)
- **Qwen** (2, 2.5, 3, 3-Next, VL)
- **Gemma** (2, 3)
- **Phi** (3, 4)
- **Cohere / Command R**

New architectures are registered in `exllamav3/architecture/architectures.py`.

## Development Conventions

- **Hybrid Codebase:** Respect the boundary between Python logic and the C++ extension. Performance-critical kernels go in `exllamav3_ext`, while high-level logic stays in Python.
- **Type Hinting:** Use `typing` and `typing_extensions` for Python code.
- **Argparse:** The project relies heavily on `argparse` for configuration in scripts and examples.
- **Testing:** Run tests via `python -m unittest` or by executing scripts in `tests/`.
