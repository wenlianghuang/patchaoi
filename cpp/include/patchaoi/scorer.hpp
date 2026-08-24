#pragma once

#include "patchaoi/memory_bank.hpp"

#include <opencv2/core.hpp>
#include <vector>

namespace patchaoi {

struct ScoreResult {
    cv::Mat anomaly_map;  // CV_32FC1 grid x grid
    float image_score = 0.f;
};

ScoreResult score_embeddings(
    const std::vector<float>& embeddings,
    int grid_h,
    int grid_w,
    int embed_dim,
    const MemoryBank& bank,
    const std::string& score_mode = "max");

}  // namespace patchaoi
