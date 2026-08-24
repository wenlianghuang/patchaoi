#include "patchaoi/pipeline.hpp"

#include <opencv2/imgcodecs.hpp>

#include <algorithm>
#include <chrono>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

std::string arg_value(int argc, char** argv, const std::string& key, const std::string& default_value = "") {
    for (int i = 1; i + 1 < argc; ++i) {
        if (key == argv[i]) {
            return argv[i + 1];
        }
    }
    return default_value;
}

bool has_flag(int argc, char** argv, const std::string& key) {
    for (int i = 1; i < argc; ++i) {
        if (key == argv[i]) {
            return true;
        }
    }
    return false;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string onnx = arg_value(argc, argv, "--onnx");
    const std::string bank = arg_value(argc, argv, "--bank");
    const std::string image = arg_value(argc, argv, "--image");
    const int warmup = std::stoi(arg_value(argc, argv, "--warmup", "10"));
    const int runs = std::stoi(arg_value(argc, argv, "--runs", "100"));
    const bool use_gpu = has_flag(argc, argv, "--gpu");

    if (onnx.empty() || bank.empty() || image.empty()) {
        std::cerr << "Usage: patchaoi_benchmark --onnx M.onnx --bank DIR --image IMG [--gpu] [--warmup N] [--runs N]\n";
        return 1;
    }

    // Load image once — disk I/O is outside the timed window (same as Python).
    cv::Mat bgr = cv::imread(image, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        std::cerr << "Failed to read image: " << image << "\n";
        return 1;
    }

    patchaoi::PipelineConfig config;
    config.onnx_path = onnx;
    config.bank_dir = bank;
    config.use_gpu = use_gpu;
    patchaoi::Pipeline pipeline(config);

    for (int i = 0; i < warmup; ++i) {
        (void)pipeline.run_bgr(bgr);
    }

    std::vector<double> totals;
    totals.reserve(static_cast<size_t>(runs));
    std::vector<double> preprocess_ms;
    std::vector<double> infer_ms;
    std::vector<double> score_ms;
    std::vector<double> segment_ms;
    preprocess_ms.reserve(static_cast<size_t>(runs));
    infer_ms.reserve(static_cast<size_t>(runs));
    score_ms.reserve(static_cast<size_t>(runs));
    segment_ms.reserve(static_cast<size_t>(runs));

    patchaoi::PipelineResult last;
    for (int i = 0; i < runs; ++i) {
        last = pipeline.run_bgr(bgr);
        totals.push_back(last.total_ms);
        preprocess_ms.push_back(last.preprocess_ms);
        infer_ms.push_back(last.infer_ms);
        score_ms.push_back(last.score_ms);
        segment_ms.push_back(last.segment_ms);
    }

    auto percentile = [](std::vector<double> values, double q) -> double {
        if (values.empty()) {
            return 0.0;
        }
        std::sort(values.begin(), values.end());
        const double idx = q * static_cast<double>(values.size() - 1);
        const size_t lo = static_cast<size_t>(idx);
        const size_t hi = std::min(lo + 1, values.size() - 1);
        const double frac = idx - static_cast<double>(lo);
        return values[lo] * (1.0 - frac) + values[hi] * frac;
    };

    const double mean = std::accumulate(totals.begin(), totals.end(), 0.0) / static_cast<double>(totals.size());
    const double p50 = percentile(totals, 0.50);
    const double p99 = percentile(totals, 0.99);
    const char* provider = use_gpu ? "CoreMLExecutionProvider" : "CPUExecutionProvider";

    std::cout << "{\n";
    std::cout << "  \"timing_window\": \"loaded_bgr_to_segment\",\n";
    std::cout << "  \"disk_io_excluded\": true,\n";
    std::cout << "  \"gpu_enabled\": " << (use_gpu ? "true" : "false") << ",\n";
    std::cout << "  \"execution_provider\": \"" << provider << "\",\n";
    std::cout << "  \"runs\": " << runs << ",\n";
    std::cout << "  \"latency_ms_mean\": " << mean << ",\n";
    std::cout << "  \"latency_ms_p50\": " << p50 << ",\n";
    std::cout << "  \"latency_ms_p99\": " << p99 << ",\n";
    std::cout << "  \"fps_mean\": " << (1000.0 / mean) << ",\n";
    std::cout << "  \"breakdown_p50\": {\n";
    std::cout << "    \"preprocess\": " << percentile(preprocess_ms, 0.50) << ",\n";
    std::cout << "    \"infer\": " << percentile(infer_ms, 0.50) << ",\n";
    std::cout << "    \"score\": " << percentile(score_ms, 0.50) << ",\n";
    std::cout << "    \"segment\": " << percentile(segment_ms, 0.50) << "\n";
    std::cout << "  },\n";
    std::cout << "  \"breakdown_last\": {\n";
    std::cout << "    \"preprocess\": " << last.preprocess_ms << ",\n";
    std::cout << "    \"infer\": " << last.infer_ms << ",\n";
    std::cout << "    \"score\": " << last.score_ms << ",\n";
    std::cout << "    \"segment\": " << last.segment_ms << "\n";
    std::cout << "  }\n";
    std::cout << "}\n";
    return 0;
}
