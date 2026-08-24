#pragma once

#include <opencv2/core.hpp>
#include <string>

namespace patchaoi {

// Ellipse / missing-corner rule. Opt-in; same numbers as patchaoi/shape.py.
struct ShapeConfig {
    bool enabled = false;
    float expected_ar = 2.12f;
    float ar_deficit_threshold = 0.05f;
    float symmetry_threshold = 0.055f;
    float min_area_frac = 0.08f;
    float max_area_frac = 0.55f;
};

struct ShapeResult {
    float ar = 0.f;
    float ar_deficit = 0.f;
    float symmetry = 0.f;
    bool is_ng = false;
    std::string reason;
    cv::Mat miss_mask;  // CV_8UC1, same HxW as the input BGR
};

// Expects a cropped tablet on gray fill (post crop_medicine). Uncropped photos
// return is_ng=false with reason "not_cropped" / "no_contour".
ShapeResult evaluate_ellipse_chip(const cv::Mat& bgr, const ShapeConfig& config);

}  // namespace patchaoi
