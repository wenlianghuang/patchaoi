#include "patchaoi/segmenter.hpp"

#include <opencv2/imgproc.hpp>

namespace patchaoi {

cv::Mat upsample_anomaly_map(const cv::Mat& amap, int size) {
    cv::Mat up;
    cv::resize(amap, up, cv::Size(size, size), 0, 0, cv::INTER_LINEAR);
    return up;
}

cv::Mat segment_anomaly_map(const cv::Mat& amap_up, float threshold, int morph_kernel) {
    cv::Mat mask;
    cv::compare(amap_up, threshold, mask, cv::CMP_GE);
    mask.convertTo(mask, CV_8UC1, 255.0);
    if (morph_kernel > 1) {
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(morph_kernel, morph_kernel));
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel);
    }
    return mask;
}

}  // namespace patchaoi
