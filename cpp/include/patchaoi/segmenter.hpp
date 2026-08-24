#pragma once

#include <opencv2/core.hpp>

namespace patchaoi {

cv::Mat upsample_anomaly_map(const cv::Mat& amap, int size);
cv::Mat segment_anomaly_map(const cv::Mat& amap_up, float threshold, int morph_kernel);

}  // namespace patchaoi
