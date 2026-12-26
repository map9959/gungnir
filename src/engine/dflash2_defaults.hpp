#pragma once

#include <string>

namespace gungnir {

// Resolve after parsing so explicit CLI values win in either argument order.
struct DFlash2Defaults {
    bool mode_set = false, depth_set = false, vocab_set = false;

    void apply(std::string & mode, int & depth, int & vocab) const {
        if (!mode_set) {
            mode = "m4";
        }
        if (!depth_set) {
            depth = 7;
        }
        if (!vocab_set && depth == 7) {
            vocab = 65536;
        }
    }
};

}  // namespace gungnir
