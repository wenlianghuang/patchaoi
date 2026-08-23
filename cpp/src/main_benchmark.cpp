#include "poc2/pipeline.hpp"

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
        std::cerr << "Usage: poc2_benchmark --onnx M.onnx --bank DIR --image IMG [--gpu] [--warmup N] [--runs N]\n";
        return 1;
    }

    poc2::PipelineConfig config;
    config.onnx_path = onnx;
    config.bank_dir = bank;
    config.use_gpu = use_gpu;
    poc2::Pipeline pipeline(config);

    for (int i = 0; i < warmup; ++i) {
        (void)pipeline.run(image);
    }

    std::vector<double> totals;
    totals.reserve(static_cast<size_t>(runs));
    poc2::PipelineResult last;
    for (int i = 0; i < runs; ++i) {
        last = pipeline.run(image);
        totals.push_back(last.total_ms);
    }

    std::sort(totals.begin(), totals.end());
    const double p50 = totals[totals.size() / 2];
    const double p99 = totals[static_cast<size_t>(static_cast<double>(totals.size()) * 0.99)];
    const double mean = std::accumulate(totals.begin(), totals.end(), 0.0) / totals.size();
    const char* provider = use_gpu ? "CoreMLExecutionProvider" : "CPUExecutionProvider";

    std::cout << "{\n";
    std::cout << "  \"gpu_enabled\": " << (use_gpu ? "true" : "false") << ",\n";
    std::cout << "  \"execution_provider\": \"" << provider << "\",\n";
    std::cout << "  \"runs\": " << runs << ",\n";
    std::cout << "  \"latency_ms_mean\": " << mean << ",\n";
    std::cout << "  \"latency_ms_p50\": " << p50 << ",\n";
    std::cout << "  \"latency_ms_p99\": " << p99 << ",\n";
    std::cout << "  \"fps_mean\": " << (1000.0 / mean) << ",\n";
    std::cout << "  \"breakdown_last\": {\n";
    std::cout << "    \"preprocess\": " << last.preprocess_ms << ",\n";
    std::cout << "    \"infer\": " << last.infer_ms << ",\n";
    std::cout << "    \"score\": " << last.score_ms << ",\n";
    std::cout << "    \"segment\": " << last.segment_ms << "\n";
    std::cout << "  }\n";
    std::cout << "}\n";
    return 0;
}
