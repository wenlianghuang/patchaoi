#pragma once

#include "patchaoi/types.hpp"

#include <memory>
#include <opencv2/core.hpp>
#include <string>

namespace patchaoi {

class Pipeline {
public:
    explicit Pipeline(PipelineConfig config);
    ~Pipeline();

    PipelineResult run(const std::string& image_path);
    PipelineResult run_bgr(const cv::Mat& bgr);

private:
    PipelineConfig config_;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace patchaoi
