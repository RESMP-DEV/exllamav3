# ExLlamaV3 Copilot Instructions

## Project Overview
ExLlamaV3 is a high-performance LLM inference library featuring the EXL3 quantization format (based on QTIP). It supports tensor-parallel inference, dynamic batching, and 30+ model architectures including Llama, Qwen, Gemma, Mistral, and multimodal variants.

## Architecture

### Core Components
- **`exllamav3/model/`** - Model loading, configuration, tensor-parallel (`model_tp.py`) and layer-split (`model_ls.py`) inference
- **`exllamav3/architecture/`** - Per-architecture implementations (e.g., `llama.py`, `qwen3.py`). Each defines a `Config` class and `Model` class
- **`exllamav3/modules/`** - Reusable building blocks: `Attention`, `GatedMLP`, `Linear`, `RMSNorm`, `TransformerBlock`
- **`exllamav3/generator/`** - Inference orchestration: `Generator` (main interface), `Job` (per-request state), `PageTable` (paged KV cache)
- **`exllamav3/cache/`** - KV cache with FP16 and quantized (2-8 bit) variants
- **`exllamav3/exllamav3_ext/`** - C++/CUDA extension with custom kernels (`quant/`, `cache/`, `generator/`)
- **`exllamav3/conversion/`** - EXL3 quantization pipeline via `convert_model.py`

### Key Patterns

#### Adding a New Architecture
1. Create `exllamav3/architecture/<model>.py` with:
   - `<Model>Config(Config)` class with `arch_string` matching HuggingFace's `architectures[0]`
   - `<Model>Model(Model)` class with `config_class = <Model>Config`
2. Register in `exllamav3/architecture/architectures.py` ARCHITECTURES dict
3. Model class assembles modules in `__init__`, sets `first_block_idx`, `last_kv_module_idx`, `logit_layer_idx`

```python
# Example from llama.py
class LlamaConfig(Config):
    arch_string = "LlamaForCausalLM"
    # Read HF config params in __init__

class LlamaModel(Model):
    config_class = LlamaConfig
    def __init__(self, config):
        self.modules += [Embedding(...), *[TransformerBlock(...) for idx in range(...)], RMSNorm(...), Linear(...)]
```

#### Module Structure
Modules inherit from `Module` base class. Key methods:
- `load(device)` / `unload()` - Tensor management
- `forward(x, params)` - Inference with params dict for runtime options
- `get_tensors()` / `weights_numel()` - For memory tracking

#### Quantization Integration
`Linear` module detects quantization type from safetensors and instantiates `LinearFP16` or `LinearEXL3` as `self.inner`.

## Development Workflow

### Building from Source
```bash
git clone https://github.com/turboderp-org/exllamav3 && cd exllamav3
pip install torch>=2.6.0  # Install PyTorch first (CUDA 12.4+)
pip install -r requirements.txt
pip install .  # Builds CUDA extension
```

Environment variables:
- `MAX_JOBS=4` - Limit ninja parallel jobs to avoid OOM during compilation
- `EXLLAMA_NOCOMPILE=1` - Skip compilation, JIT at runtime instead
- `EXLLAMA_NO_P2P_COPY=1` - Force host bounce for multi-GPU transfers

### Running Tests
Tests require a quantized model path (hardcoded in test files). Run with pytest:
```bash
python -m pytest tests/test_qgemm.py -v
```

### Key Scripts
- `convert.py` - Model quantization: `python convert.py -i <hf_model> -o <output> -w <work_dir> -b <bitrate>`
- `examples/chat.py` - CLI chatbot with full feature demo
- `eval/compare_q.py` - Perplexity benchmarking across formats

## Conventions

### Tensor Keys
Follow HuggingFace naming: `model.layers.{idx}.self_attn.q_proj`, `model.norm`, `lm_head`

### RoPE Configuration
Use `RopeSettings` from `exllamav3/util/rope.py`. Styles: `NEOX`, `GPT_J`, `MROPE`

### Config Reading
Use `self.read_cfg(type, key, default)` in Config classes. Supports nested keys: `"text_config->hidden_size"`

### Forward Pass Parameters
Pass runtime options via `params` dict: `{"cache": cache, "attn_params": {...}, "reconstruct": False}`

## Common Pitfalls
- Always install PyTorch with CUDA support before `pip install .`
- Cache `max_num_tokens` must be multiple of `PAGE_SIZE` (256)
- Multimodal models use `MMEmbedding` for image inputs, passed via `embeddings` param to `Job`
- TP mode requires all devices in split to have matching allocations
