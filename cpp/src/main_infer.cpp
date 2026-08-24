#include "patchaoi/pipeline.hpp"

#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <string>

namespace {

void print_usage() {
    std::cerr
        << "Usage: patchaoi_infer --onnx MODEL.onnx --bank BANK_DIR --image IMG [--gpu] [--shape] [--out DIR]\n"
        << "       patchaoi_infer ... --json OUT.json\n";
}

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

void write_json(
    const std::string& path,
    const patchaoi::PipelineResult& result,
    const std::string& image_path,
    bool shape_enabled) {
    std::ofstream out(path);
    out << "{\n";
    out << "  \"image\": \"" << image_path << "\",\n";
    out << "  \"score\": " << result.image_score << ",\n";
    out << "  \"threshold\": " << result.threshold << ",\n";
    out << "  \"is_ng\": " << (result.is_ng ? "true" : "false") << ",\n";
    out << "  \"shape_enabled\": " << (shape_enabled ? "true" : "false") << ",\n";
    out << "  \"shape_ng\": " << (result.shape_ng ? "true" : "false") << ",\n";
    out << "  \"shape_reason\": \"" << result.shape_reason << "\",\n";
    out << "  \"shape_ar\": " << result.shape_ar << ",\n";
    out << "  \"shape_symmetry\": " << result.shape_symmetry << ",\n";
    out << "  \"latency_ms\": {\n";
    out << "    \"preprocess\": " << result.preprocess_ms << ",\n";
    out << "    \"infer\": " << result.infer_ms << ",\n";
    out << "    \"score\": " << result.score_ms << ",\n";
    out << "    \"segment\": " << result.segment_ms << ",\n";
    out << "    \"shape\": " << result.shape_ms << ",\n";
    out << "    \"total\": " << result.total_ms << "\n";
    out << "  }\n";
    out << "}\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    const std::string onnx = arg_value(argc, argv, "--onnx");
    const std::string bank = arg_value(argc, argv, "--bank");
    const std::string image = arg_value(argc, argv, "--image");
    const std::string out_dir = arg_value(argc, argv, "--out");
    const std::string json_out = arg_value(argc, argv, "--json");
    const bool use_gpu = has_flag(argc, argv, "--gpu");
    const bool use_shape = has_flag(argc, argv, "--shape");

    if (onnx.empty() || bank.empty() || image.empty()) {
        print_usage();
        return 1;
    }

    patchaoi::PipelineConfig config;
    config.onnx_path = onnx;
    config.bank_dir = bank;
    config.use_gpu = use_gpu;
    config.shape.enabled = use_shape;

    try {
        patchaoi::Pipeline pipeline(config);
        const auto result = pipeline.run(image);

        std::cout << "score=" << result.image_score
                  << " threshold=" << result.threshold
                  << " is_ng=" << (result.is_ng ? "NG" : "OK");
        if (use_shape) {
            std::cout << " shape_ng=" << (result.shape_ng ? "NG" : "OK")
                      << " shape=" << result.shape_reason;
        }
        std::cout << " total_ms=" << result.total_ms << "\n";

        if (!json_out.empty()) {
            std::filesystem::path json_path(json_out);
            if (json_path.has_parent_path()) {
                std::filesystem::create_directories(json_path.parent_path());
            }
            write_json(json_out, result, image, use_shape);
            std::cout << "Wrote " << json_out << "\n";
        }

        if (!out_dir.empty()) {
            std::filesystem::create_directories(out_dir);
            cv::Mat heat;
            cv::normalize(result.anomaly_map_up, heat, 0, 255, cv::NORM_MINMAX, CV_8UC1);
            cv::applyColorMap(heat, heat, cv::COLORMAP_JET);
            cv::imwrite(out_dir + "/heatmap.png", heat);
            cv::imwrite(out_dir + "/mask.png", result.pred_mask);
            std::cout << "Wrote visuals → " << out_dir << "\n";
        }
    } catch (const std::exception& exc) {
        std::cerr << "patchaoi_infer failed: " << exc.what() << "\n";
        return 1;
    }

    return 0;
}
