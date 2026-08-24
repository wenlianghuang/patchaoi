#pragma once

namespace patchaoi {

constexpr int kImageSize = 384;
constexpr int kPatchSize = 16;
constexpr int kGrid = 24;
constexpr int kEmbedDim = 384;

constexpr float kImagenetMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kImagenetStd[3] = {0.229f, 0.224f, 0.225f};

}  // namespace patchaoi
