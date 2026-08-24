#pragma once

#include <memory>
#include <string>
#include <vector>

namespace patchaoi {

class OrtRunner {
public:
    explicit OrtRunner(const std::string& onnx_path, bool use_gpu = false);
    ~OrtRunner();

    OrtRunner(const OrtRunner&) = delete;
    OrtRunner& operator=(const OrtRunner&) = delete;

    const std::string& execution_provider() const;

    // pixel_values: (1,3,H,W) flattened NCHW
    std::vector<float> run(const std::vector<float>& pixel_values, int image_size);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace patchaoi
