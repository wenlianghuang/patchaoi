#pragma once

#include "poc2/constants.hpp"

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace poc2 {

struct PipelineConfig {
    std::string onnx_path;
    std::string bank_dir;
    float threshold = 0.f;  // <=0 → load from bank meta.json
    int input_size = kImageSize;
    int morph_kernel = 3;
    bool use_gpu = false;  // macOS: CoreML EP (GPU/ANE)
};

struct PipelineResult {
    float image_score = 0.f;
    bool is_ng = false;
    float threshold = 0.f;
    cv::Mat anomaly_map;
    cv::Mat anomaly_map_up;
    cv::Mat pred_mask;
    double preprocess_ms = 0.;
    double infer_ms = 0.;
    double score_ms = 0.;
    double segment_ms = 0.;
    double total_ms = 0.;
    std::vector<float> embeddings;
};

}  // namespace poc2
