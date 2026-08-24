#include "patchaoi/ort_runner.hpp"

#include <onnxruntime_c_api.h>
#include <onnxruntime_cxx_api.h>

#include <stdexcept>

namespace patchaoi {

struct OrtRunner::Impl {
    Ort::Env env;
    Ort::SessionOptions session_options;
    Ort::Session session;
    std::string input_name;
    std::string output_name;
    std::string execution_provider;

    explicit Impl(const std::string& onnx_path, bool use_gpu)
        : env(ORT_LOGGING_LEVEL_WARNING, "patchaoi"),
          session_options(),
          session(nullptr),
          execution_provider("CPUExecutionProvider") {
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

        if (use_gpu) {
            const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
            const char* keys[] = {"ModelFormat", "MLComputeUnits"};
            const char* vals[] = {"MLProgram", "ALL"};
            OrtStatus* status = api->SessionOptionsAppendExecutionProvider(
                session_options,
                "CoreMLExecutionProvider",
                keys,
                vals,
                2);
            if (status != nullptr) {
                const std::string message = api->GetErrorMessage(status);
                api->ReleaseStatus(status);
                throw std::runtime_error("CoreML EP init failed: " + message);
            }
            execution_provider = "CoreMLExecutionProvider";
        } else {
            session_options.SetIntraOpNumThreads(4);
        }

        session = Ort::Session(env, onnx_path.c_str(), session_options);

        Ort::AllocatorWithDefaultOptions allocator;
        input_name = session.GetInputNameAllocated(0, allocator).get();
        output_name = session.GetOutputNameAllocated(0, allocator).get();
    }
};

OrtRunner::OrtRunner(const std::string& onnx_path, bool use_gpu)
    : impl_(std::make_unique<Impl>(onnx_path, use_gpu)) {}

OrtRunner::~OrtRunner() = default;

const std::string& OrtRunner::execution_provider() const {
    return impl_->execution_provider;
}

std::vector<float> OrtRunner::run(const std::vector<float>& pixel_values, int image_size) {
    const int64_t input_shape[4] = {1, 3, image_size, image_size};
    const size_t input_count = pixel_values.size();

    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info,
        const_cast<float*>(pixel_values.data()),
        input_count,
        input_shape,
        4);

    const char* input_names[] = {impl_->input_name.c_str()};
    const char* output_names[] = {impl_->output_name.c_str()};

    auto outputs = impl_->session.Run(
        Ort::RunOptions{nullptr},
        input_names,
        &input_tensor,
        1,
        output_names,
        1);

    float* out_data = outputs[0].GetTensorMutableData<float>();
    auto out_info = outputs[0].GetTensorTypeAndShapeInfo();
    const size_t out_count = out_info.GetElementCount();
    return std::vector<float>(out_data, out_data + out_count);
}

}  // namespace patchaoi
