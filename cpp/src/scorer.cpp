#include "patchaoi/scorer.hpp"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace patchaoi {
namespace {

void l2_normalize_rows(std::vector<float>& mat, int rows, int cols) {
    for (int r = 0; r < rows; ++r) {
        float norm = 0.f;
        for (int c = 0; c < cols; ++c) {
            const float v = mat[static_cast<size_t>(r * cols + c)];
            norm += v * v;
        }
        norm = std::sqrt(std::max(norm, 1e-16f));
        for (int c = 0; c < cols; ++c) {
            mat[static_cast<size_t>(r * cols + c)] /= norm;
        }
    }
}

}  // namespace

ScoreResult score_embeddings(
    const std::vector<float>& embeddings,
    int grid_h,
    int grid_w,
    int embed_dim,
    const MemoryBank& bank,
    const std::string& score_mode) {
    const int n_query = grid_h * grid_w;
    const int n_bank = bank.meta().n_patches;
    const int dim = bank.meta().embed_dim;

    if (static_cast<int>(embeddings.size()) != n_query * embed_dim) {
        throw std::runtime_error("Embedding size mismatch");
    }
    if (embed_dim != dim) {
        throw std::runtime_error("Embed dim mismatch with bank");
    }

    std::vector<float> query = embeddings;
    l2_normalize_rows(query, n_query, dim);

    const auto& bank_vecs = bank.vectors();
    std::vector<float> sims(static_cast<size_t>(n_query) * static_cast<size_t>(n_bank));
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasTrans,
        n_query,
        n_bank,
        dim,
        1.0f,
        query.data(),
        dim,
        bank_vecs.data(),
        dim,
        0.0f,
        sims.data(),
        n_bank);

    cv::Mat anomaly(grid_h, grid_w, CV_32FC1);
    float image_score = 0.f;

    for (int q = 0; q < n_query; ++q) {
        float max_sim = -1.f;
        const float* row = sims.data() + static_cast<size_t>(q * n_bank);
        for (int b = 0; b < n_bank; ++b) {
            max_sim = std::max(max_sim, row[b]);
        }
        const float anom = 1.f - max_sim;
        anomaly.at<float>(q / grid_w, q % grid_w) = anom;
        image_score = std::max(image_score, anom);
    }

    if (score_mode == "mean") {
        image_score = static_cast<float>(cv::mean(anomaly)[0]);
    }

    ScoreResult result;
    result.anomaly_map = anomaly;
    result.image_score = image_score;
    return result;
}

}  // namespace patchaoi
