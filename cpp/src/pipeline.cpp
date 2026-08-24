#include "patchaoi/pipeline.hpp"

#include "patchaoi/memory_bank.hpp"
#include "patchaoi/ort_runner.hpp"
#include "patchaoi/preprocess.hpp"
#include "patchaoi/scorer.hpp"
#include "patchaoi/segmenter.hpp"
#include "patchaoi/shape.hpp"

#include <chrono>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace patchaoi {

class Pipeline::Impl {
public:
    MemoryBank bank;
    OrtRunner runner;
    float threshold;

    Impl(PipelineConfig config)
        : bank(MemoryBank::load(config.bank_dir)),
          runner(config.onnx_path, config.use_gpu),
          threshold(config.threshold) {
        if (threshold <= 0.f) {
            threshold = bank.meta().threshold;
        }
    }
};

Pipeline::Pipeline(PipelineConfig config) : config_(std::move(config)), impl_(std::make_unique<Impl>(config_)) {
    if (config_.threshold <= 0.f) {
        config_.threshold = impl_->threshold;
    }
}

Pipeline::~Pipeline() = default;

PipelineResult Pipeline::run_bgr(const cv::Mat& bgr) {
    using clock = std::chrono::steady_clock;
    PipelineResult out;
    out.threshold = impl_->threshold;

    const auto t0 = clock::now();
    auto pixel_values = preprocess_bgr(bgr, config_.input_size);
    const auto t1 = clock::now();

    auto embeddings = impl_->runner.run(pixel_values, config_.input_size);
    const auto t2 = clock::now();
    out.embeddings = embeddings;

    const auto& meta = impl_->bank.meta();
    auto scored = score_embeddings(
        embeddings,
        meta.grid_h,
        meta.grid_w,
        meta.embed_dim,
        impl_->bank,
        meta.score_mode);
    const auto t3 = clock::now();

    out.anomaly_map = scored.anomaly_map;
    out.image_score = scored.image_score;
    out.is_ng = out.image_score >= out.threshold;

    out.anomaly_map_up = upsample_anomaly_map(out.anomaly_map, config_.input_size);
    out.pred_mask = segment_anomaly_map(out.anomaly_map_up, out.threshold, config_.morph_kernel);
    const auto t4 = clock::now();

    if (config_.shape.enabled) {
        ShapeResult shape = evaluate_ellipse_chip(bgr, config_.shape);
        out.shape_ng = shape.is_ng;
        out.shape_reason = shape.reason;
        out.shape_ar = shape.ar;
        out.shape_ar_deficit = shape.ar_deficit;
        out.shape_symmetry = shape.symmetry;
        if (!shape.miss_mask.empty() && cv::countNonZero(shape.miss_mask) > 0) {
            cv::Mat miss_up;
            cv::resize(
                shape.miss_mask,
                miss_up,
                cv::Size(config_.input_size, config_.input_size),
                0,
                0,
                cv::INTER_NEAREST);
            cv::max(out.pred_mask, miss_up, out.pred_mask);
        }
        out.is_ng = out.is_ng || out.shape_ng;
    }
    const auto t5 = clock::now();

    out.preprocess_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.infer_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    out.score_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    out.segment_ms = std::chrono::duration<double, std::milli>(t4 - t3).count();
    out.shape_ms = std::chrono::duration<double, std::milli>(t5 - t4).count();
    out.total_ms = std::chrono::duration<double, std::milli>(t5 - t0).count();
    return out;
}

PipelineResult Pipeline::run(const std::string& image_path) {
    cv::Mat bgr = cv::imread(image_path, cv::IMREAD_COLOR);
    if (bgr.empty()) {
        throw std::runtime_error("Failed to read image: " + image_path);
    }
    return run_bgr(bgr);
}

}  // namespace patchaoi
