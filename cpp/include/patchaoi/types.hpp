#pragma once

#include "patchaoi/constants.hpp"
#include "patchaoi/shape.hpp"

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace patchaoi {

struct PipelineConfig {
    std::string onnx_path;
    std::string bank_dir;
    float threshold = 0.f;  // <=0 → load from bank meta.json
    int input_size = kImageSize;
    int morph_kernel = 3;
    bool use_gpu = false;  // macOS: CoreML EP (GPU/ANE)
    ShapeConfig shape;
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
    double shape_ms = 0.;
    double total_ms = 0.;
    std::vector<float> embeddings;
    bool shape_ng = false;
    std::string shape_reason;
    float shape_ar = 0.f;
    float shape_ar_deficit = 0.f;
    float shape_symmetry = 0.f;
};

}  // namespace patchaoi
