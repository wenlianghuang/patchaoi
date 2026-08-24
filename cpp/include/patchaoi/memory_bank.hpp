#pragma once

#include <string>
#include <vector>

namespace patchaoi {

struct BankMeta {
    int n_patches = 0;
    int embed_dim = 384;
    int grid_h = 24;
    int grid_w = 24;
    float threshold = 0.35f;
    std::string score_mode = "max";
};

class MemoryBank {
public:
    static MemoryBank load(const std::string& bank_dir);

    const BankMeta& meta() const { return meta_; }
    const std::vector<float>& vectors() const { return vectors_; }

private:
    BankMeta meta_;
    std::vector<float> vectors_;  // row-major (N, C)
};

}  // namespace patchaoi
