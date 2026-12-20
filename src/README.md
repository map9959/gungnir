# Native Source Map

All implementations are standalone C++/HIP with zero `llama.cpp`/`ggml` dependencies.

| Directory | Responsibility |
| --- | --- |
| `common/` | Shared backend types and operation declarations |
| `runtime/` | C ABI, HIP allocation/copy, and cooperative stream helpers |
| `decode/` | Unfused operators, M3 cooperative megakernel, M4 trunk, and router |
| `mtp/` | Speculative predictor (MTP), acceptance verification, replay, and two-stage argmax |
| `prefill/` | Standalone prefill, FlashAttention, ordered/chunked GDN, and matrix kernels |
| `quantization/` | Native Q4_K/Q5_K/Q6_K/Q8_0/WMMA kernels, wave32 union, paired GU, and staged down |

Planned additions (see [`docs/PLAN.md`](../docs/PLAN.md)):
- `gguf/` — Standalone `mmap` GGUF loader, repacker, and BPE tokenizer.
- `engine/` — Pure C++ runtime, KV/GDN state manager, and HTTP/SSE server.
