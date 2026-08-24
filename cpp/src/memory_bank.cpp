#include "patchaoi/memory_bank.hpp"

#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>

namespace patchaoi {
namespace {

float parse_json_number(const std::string& json, const std::string& key) {
    std::regex re("\"" + key + "\"\\s*:\\s*([-0-9.eE+]+)");
    std::smatch m;
    if (std::regex_search(json, m, re) && m.size() > 1) {
        return std::stof(m[1].str());
    }
    throw std::runtime_error("Missing JSON key: " + key);
}

std::string parse_json_string(const std::string& json, const std::string& key) {
    std::regex re("\"" + key + "\"\\s*:\\s*\"([^\"]+)\"");
    std::smatch m;
    if (std::regex_search(json, m, re) && m.size() > 1) {
        return m[1].str();
    }
    return "";
}

}  // namespace

MemoryBank MemoryBank::load(const std::string& bank_dir) {
    const std::string meta_path = bank_dir + "/meta.json";
    const std::string bin_path = bank_dir + "/vectors.bin";

    std::ifstream meta_file(meta_path);
    if (!meta_file) {
        throw std::runtime_error("Cannot open meta.json: " + meta_path);
    }
    std::stringstream buffer;
    buffer << meta_file.rdbuf();
    const std::string json = buffer.str();

    BankMeta meta;
    meta.n_patches = static_cast<int>(parse_json_number(json, "n_patches"));
    meta.embed_dim = static_cast<int>(parse_json_number(json, "embed_dim"));
    meta.grid_h = static_cast<int>(parse_json_number(json, "grid_h"));
    meta.grid_w = static_cast<int>(parse_json_number(json, "grid_w"));
    meta.threshold = parse_json_number(json, "threshold");
    meta.score_mode = parse_json_string(json, "score_mode");
    if (meta.score_mode.empty()) {
        meta.score_mode = "max";
    }

    std::ifstream bin_file(bin_path, std::ios::binary);
    if (!bin_file) {
        throw std::runtime_error("Cannot open vectors.bin: " + bin_path);
    }
    const size_t expected = static_cast<size_t>(meta.n_patches) * static_cast<size_t>(meta.embed_dim);
    std::vector<float> vectors(expected);
    bin_file.read(reinterpret_cast<char*>(vectors.data()), static_cast<std::streamsize>(expected * sizeof(float)));
    if (!bin_file) {
        throw std::runtime_error("vectors.bin size mismatch");
    }

    MemoryBank bank;
    bank.meta_ = meta;
    bank.vectors_ = std::move(vectors);
    return bank;
}

}  // namespace patchaoi
