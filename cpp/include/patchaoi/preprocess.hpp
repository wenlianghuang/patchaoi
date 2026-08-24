#pragma once

#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace patchaoi {

// BGR/RGB image path → NCHW float32 pixel_values (1,3,H,W) flattened row-major C-first
std::vector<float> preprocess_image_file(const std::string& path, int image_size);

// RGB cv::Mat (uint8) → NCHW vector
std::vector<float> preprocess_bgr(const cv::Mat& bgr, int image_size);

}  // namespace patchaoi
