#include "patchaoi/shape.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <vector>

#include <opencv2/geometry.hpp>
#include <opencv2/imgproc.hpp>

namespace patchaoi {
namespace {

constexpr int kFillB = 128;
constexpr int kFillG = 128;
constexpr int kFillR = 128;

ShapeResult empty_result(int h, int w, const std::string& reason) {
    ShapeResult out;
    out.reason = reason;
    out.miss_mask = cv::Mat::zeros(h, w, CV_8UC1);
    return out;
}

cv::Mat pill_mask(const cv::Mat& bgr) {
    cv::Mat hsv;
    cv::Mat lab;
    cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);
    cv::cvtColor(bgr, lab, cv::COLOR_BGR2Lab);

    cv::Mat m_hsv;
    cv::inRange(hsv, cv::Scalar(0, 0, 165), cv::Scalar(180, 70, 255), m_hsv);

    cv::Mat m_lab(bgr.size(), CV_8UC1);
    for (int y = 0; y < lab.rows; ++y) {
        const auto* row = lab.ptr<cv::Vec3b>(y);
        auto* out = m_lab.ptr<uchar>(y);
        for (int x = 0; x < lab.cols; ++x) {
            const int L = row[x][0];
            const int da = static_cast<int>(row[x][1]) - 128;
            const int db = static_cast<int>(row[x][2]) - 128;
            const double chroma = std::hypot(static_cast<double>(da), static_cast<double>(db));
            out[x] = (L > 150 && chroma < 28.0) ? 255 : 0;
        }
    }

    cv::Mat mask;
    cv::bitwise_and(m_hsv, m_lab, mask);

    for (int y = 0; y < bgr.rows; ++y) {
        const auto* row = bgr.ptr<cv::Vec3b>(y);
        auto* m = mask.ptr<uchar>(y);
        for (int x = 0; x < bgr.cols; ++x) {
            const int gray = std::max({
                std::abs(static_cast<int>(row[x][0]) - kFillB),
                std::abs(static_cast<int>(row[x][1]) - kFillG),
                std::abs(static_cast<int>(row[x][2]) - kFillR),
            });
            if (gray < 18) {
                m[x] = 0;
            }
        }
    }

    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kernel);
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kernel, cv::Point(-1, -1), 2);
    return mask;
}

std::vector<double> interp_profile(const std::vector<double>& col, int n_out) {
    const int n = static_cast<int>(col.size());
    std::vector<double> out(static_cast<size_t>(n_out), 0.0);
    if (n <= 0 || n_out <= 0) {
        return out;
    }
    if (n == 1) {
        std::fill(out.begin(), out.end(), col[0]);
        return out;
    }
    for (int i = 0; i < n_out; ++i) {
        const double x =
            static_cast<double>(i) * static_cast<double>(n - 1) / static_cast<double>(n_out - 1);
        const int i0 = std::min(n - 2, static_cast<int>(std::floor(x)));
        const double t = x - static_cast<double>(i0);
        out[static_cast<size_t>(i)] = col[static_cast<size_t>(i0)] * (1.0 - t) +
                                      col[static_cast<size_t>(i0 + 1)] * t;
    }
    return out;
}

std::string format_fixed(double value, int digits) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(digits) << value;
    return oss.str();
}

}  // namespace

ShapeResult evaluate_ellipse_chip(const cv::Mat& bgr, const ShapeConfig& config) {
    if (bgr.empty()) {
        return empty_result(0, 0, "empty");
    }
    const int h = bgr.rows;
    const int w = bgr.cols;
    cv::Mat mask = pill_mask(bgr);

    std::vector<std::vector<cv::Point>> contours;
    cv::Mat mask_copy = mask.clone();
    cv::findContours(mask_copy, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
    if (contours.empty()) {
        return empty_result(h, w, "no_contour");
    }

    auto it = std::max_element(
        contours.begin(),
        contours.end(),
        [](const std::vector<cv::Point>& a, const std::vector<cv::Point>& b) {
            return cv::contourArea(a) < cv::contourArea(b);
        });
    const double area = cv::contourArea(*it);
    const double frac = area / (static_cast<double>(h) * static_cast<double>(w));
    if (frac < static_cast<double>(config.min_area_frac) ||
        frac > static_cast<double>(config.max_area_frac)) {
        return empty_result(h, w, "not_cropped");
    }

    const cv::RotatedRect box = cv::minAreaRect(*it);
    float cx = box.center.x;
    float cy = box.center.y;
    float rw = box.size.width;
    float rh = box.size.height;
    float angle = box.angle;
    if (rw < rh) {
        angle += 90.f;
        std::swap(rw, rh);
    }

    cv::Mat matrix = cv::getRotationMatrix2D(cv::Point2f(cx, cy), angle, 1.0);
    cv::Mat rot;
    cv::warpAffine(mask, rot, matrix, cv::Size(w, h), cv::INTER_NEAREST);

    std::vector<cv::Point> nz;
    cv::findNonZero(rot, nz);
    if (static_cast<int>(nz.size()) < 8) {
        return empty_result(h, w, "empty_rot");
    }
    int x0 = w;
    int x1 = 0;
    int y0 = h;
    int y1 = 0;
    for (const auto& p : nz) {
        x0 = std::min(x0, p.x);
        x1 = std::max(x1, p.x);
        y0 = std::min(y0, p.y);
        y1 = std::max(y1, p.y);
    }

    cv::Mat roi = rot(cv::Range(y0, y1 + 1), cv::Range(x0, x1 + 1));
    const int rh_px = roi.rows;
    const int rw_px = roi.cols;
    const float ar = static_cast<float>(rw_px) / static_cast<float>(std::max(rh_px, 1));
    const float expected = std::max(config.expected_ar, 1e-6f);
    const float ar_deficit = std::max(0.f, 1.f - ar / expected);

    std::vector<double> col(static_cast<size_t>(rw_px), 0.0);
    for (int x = 0; x < rw_px; ++x) {
        int count = 0;
        for (int y = 0; y < rh_px; ++y) {
            if (roi.at<uchar>(y, x) > 0) {
                ++count;
            }
        }
        col[static_cast<size_t>(x)] = static_cast<double>(count);
    }
    std::vector<double> profile = interp_profile(col, 64);
    double peak = 0.0;
    for (double v : profile) {
        peak = std::max(peak, v);
    }
    double sym_acc = 0.0;
    for (int i = 0; i < 64; ++i) {
        const double a = profile[static_cast<size_t>(i)] / (peak + 1e-6);
        const double b = profile[static_cast<size_t>(63 - i)] / (peak + 1e-6);
        sym_acc += std::abs(a - b);
    }
    const float symmetry = static_cast<float>(sym_acc / 64.0);

    const bool ng_ar = ar_deficit >= config.ar_deficit_threshold;
    const bool ng_sym = symmetry >= config.symmetry_threshold;
    const bool is_ng = ng_ar || ng_sym;

    std::string reason = "ok";
    if (is_ng) {
        std::string joined;
        if (ng_ar) {
            joined += "ar=" + format_fixed(ar, 2);
        }
        if (ng_sym) {
            if (!joined.empty()) {
                joined += ",";
            }
            joined += "sym=" + format_fixed(symmetry, 3);
        }
        reason = "chip:" + joined;
    }

    cv::Mat miss_mask = cv::Mat::zeros(h, w, CV_8UC1);
    if (is_ng) {
        const int cap = std::max(rw_px / 8, 3);
        const int cap_w = std::min(cap, rw_px);
        double left_sum = 0.0;
        double right_sum = 0.0;
        const double n_end = static_cast<double>(rh_px) * static_cast<double>(cap_w);
        for (int y = 0; y < rh_px; ++y) {
            for (int x = 0; x < cap_w; ++x) {
                if (roi.at<uchar>(y, x) > 0) {
                    left_sum += 1.0;
                }
                if (roi.at<uchar>(y, rw_px - cap_w + x) > 0) {
                    right_sum += 1.0;
                }
            }
        }
        const double left_end = left_sum / std::max(n_end, 1.0);
        const double right_end = right_sum / std::max(n_end, 1.0);
        const int exp_w = static_cast<int>(std::lround(static_cast<double>(rh_px) * config.expected_ar));
        const int pad = std::max(0, exp_w - rw_px);
        const int ell_x0 = (left_end >= right_end) ? (x0 - pad) : x0;
        const cv::Point center(ell_x0 + exp_w / 2, y0 + rh_px / 2);
        const cv::Size axes(std::max(exp_w / 2, 1), std::max(rh_px / 2, 1));
        cv::Mat rot_miss = cv::Mat::zeros(h, w, CV_8UC1);
        cv::ellipse(rot_miss, center, axes, 0.0, 0.0, 360.0, cv::Scalar(255), -1);
        rot_miss.setTo(0, rot > 0);
        cv::Mat inverse;
        cv::invertAffineTransform(matrix, inverse);
        cv::warpAffine(rot_miss, miss_mask, inverse, cv::Size(w, h), cv::INTER_NEAREST);
    }

    ShapeResult out;
    out.ar = ar;
    out.ar_deficit = ar_deficit;
    out.symmetry = symmetry;
    out.is_ng = is_ng;
    out.reason = std::move(reason);
    out.miss_mask = std::move(miss_mask);
    return out;
}

}  // namespace patchaoi
