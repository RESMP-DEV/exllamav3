<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/exllamav3

## What matters

- ExLlamaV3 is a local LLM inference library: EXL3 quantization, inference kernels, dynamic batching, multimodal support, and interoperability with TabbyAPI and Transformers.
- EXL3 conversion and inference paths stay aligned with the checked-in docs.
- TabbyAPI remains the recommended OpenAI-compatible server pairing.
- Optional high-performance paths such as Flash Linear Attention remain optional rather than hard requirements.
- Model-architecture support is extended consistently across docs, code, and examples.

## Blocking

- A change that makes Flash Linear Attention or `causal-conv1d` a hard requirement.
- An architecture-support change that updates code without the relevant support list, docs, and examples.
- An installation or conversion behavior change without updating `doc/` or the README.
- A change affecting model support, conversion, runtime, installation, or validation without a concise `CHANGELOG.md` entry.
- A kernel change without a matched trusted-implementation comparison at explicit tolerances, or one that introduces out-of-bounds access, overflow, invalid synchronization, or a race.

## Accepted

- TabbyAPI is the recommended server; the library does not ship its own OpenAI-compatible server.
- Flash Linear Attention and `causal-conv1d` are optional, and Triton JIT compilation can make performance shaky.
- The PyPI package contains no prebuilt extension and requires the CUDA toolkit and build prerequisites.

## Severity calibration

- **critical:** Data loss, a credential or private data leaking, a guard bypassed.
- **high:** A contract the repository depends on is broken.
- **medium:** A real gap that does not break the contract: a missing test, a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `python convert.py -i <input_dir> -o <output_dir> -w <working_dir> -b <bitrate>` passes for conversion changes.
- A focused example or test under `tests/` passes for runtime or backend changes.
- `python examples/chat.py -m <input_dir> -mode <prompt_mode>` passes for example changes.

<!-- Tool settings live in .openrabbit.yaml under reviews.tools, never in this file. -->
