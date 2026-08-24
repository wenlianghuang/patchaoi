#include "patchaoi/preprocess.hpp"

#include "patchaoi/constants.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace patchaoi {

std::vector<float> preprocess_bgr(const cv::Mat& bgr, int image_size) {
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    cv::Mat resized;
    cv::resize(rgb, resized, cv::Size(image_size, image_size), 0, 0, cv::INTER_LINEAR);
    resized.convertTo(resized, CV_32FC3, 1.0 / 255.0);

    std::vector<float> out(static_cast<size_t>(3 * image_size * image_size));
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < image_size; ++y) {
            const auto* row = resized.ptr<cv::Vec3f>(y);
            for (int x = 0; x < image_size; ++x) {
                const float v = row[x][c];
                out[static_cast<size_t>(c * image_size * image_size + y * image_size + x)] =
                    (v - kImagenetMean[c]) / kImagenetStd[c];
            }
        }
    }
    return out;
}

std::vector<float> preprocess_image_file(const std::string& path, int image_size) {
    cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        throw std::runtime_error("Failed to read image: " + path);
    }
    return preprocess_bgr(bgr, image_size);
}

}  // namespace patchaoi
