#pragma once

#include "gguf.hpp"

namespace gungnir {

// Map the Loom Q8_0 conversion of RadixArk/Qwen4-35B-A3B-Dflash2.
// Checks the inference schema and payload layout, not the weight contents.
// The returned file owns all tensor_bytes() views. No device allocations.
GGUFFile load_qwen4_dflash2(const std::string & path);

}  // namespace gungnir
