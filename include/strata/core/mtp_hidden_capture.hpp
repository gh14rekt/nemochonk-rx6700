#pragma once

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <sstream>
#include <string>

namespace strata::core {

// Host-only writer for a bounded, explicitly requested diagnostic. A sample's
// JSON is its completion marker, written only after both immutable raw files.
// The caller must have completed the stream that filled the pinned buffers.
class MtpHiddenCapture {
public:
    static constexpr int kRows = 8, kHC = 4, kN = 2048, kMaxSamples = 64;
    static constexpr size_t kValues = (size_t) kRows * kHC * kN;
    static constexpr size_t kBytes = kValues * sizeof(float);
    static constexpr uint64_t kWeightBytes = (uint64_t) kN * (kN / 32) * 34;

    struct Sample {
        uint64_t profile_seq = 0;
        int64_t cell0 = 0, callback_rows = 0, prompt_rows = 0, window = 0;
        int64_t first_needed = 0, sample_cell = -1, written_rows = 0, skipped_rows = 0;
        bool per_group_sync = false;
    };

    bool enabled() const { return enabled_; }
    bool room() const { return enabled_ && count_ < kMaxSamples; }
    int count() const { return count_; }

    static const char* policy(int mode) { return mode == 1 ? "first" : mode == 3 ? "last" : "middle"; }

    bool init(const std::string& directory, int sample_mode, int device, bool hnorm_stream,
              uint64_t weight_offset, std::string& err) {
        static_assert(sizeof(float) == 4);
        const uint16_t one = 1;
        if (enabled_ || directory.empty() || directory.size() > 1024 ||
            sample_mode < 1 || sample_mode > 3 || device < 0 ||
            *reinterpret_cast<const uint8_t*>(&one) != 1) {
            err = "mtp hidden capture: invalid initialization";
            return false;
        }
        const std::filesystem::path dir(directory);
        if (!dir.is_absolute() || !dir.has_filename()) {
            err = "mtp hidden capture: a fresh absolute directory is required";
            return false;
        }
        for (unsigned char c : directory) if (c < 32 || c == 127) {
            err = "mtp hidden capture: control character in directory";
            return false;
        }
        for (const auto& part : dir) if (part == ".." || part == ".") {
            err = "mtp hidden capture: noncanonical directory component";
            return false;
        }
        std::error_code ec;
        if (!std::filesystem::create_directory(dir, ec) || ec) {
            err = "mtp hidden capture: directory exists or cannot be created";
            return false;
        }
        std::filesystem::permissions(dir, std::filesystem::perms::owner_all,
                                     std::filesystem::perm_options::replace, ec);
        if (ec) { err = "mtp hidden capture: cannot make the fresh directory private"; return false; }
        directory_ = dir;
        std::ostringstream m;
        m << "{\"schema\":\"qwen4_mtp_hidden_capture_v1\",\"dtype\":\"float32_le\","
          << "\"rows\":8,\"hc\":4,\"n\":2048,\"columns\":32,\"decode_max_t\":4,"
          << "\"bytes_per_tensor\":" << kBytes << ",\"max_samples\":" << kMaxSamples
          << ",\"sample_policy\":\"" << policy(sample_mode) << "\",\"device\":" << device
          << ",\"hnorm\":\"" << (hnorm_stream ? "stream" : "all_streams") << "\","
          << "\"weight\":{\"name\":\"fc_hidden.weight\",\"kind\":\"q8_0\",\"rows\":2048,"
          << "\"cols\":2048,\"offset\":" << weight_offset << ",\"bytes\":" << kWeightBytes << "},"
          << "\"hn_seam\":\"after_hidden_norm_before_quant\","
          << "\"h2_seam\":\"after_four_nc8_before_broadcast_add\","
          << "\"scope\":\"diagnostic_only_not_performance_evidence\"}\n";
        const std::string header = m.str();
        if (!write_new("manifest.json", header.data(), header.size(), err)) return false;
        enabled_ = true;
        return true;
    }

    bool write(const float* hn, const float* h2, const Sample& s, std::string& err) {
        if (!room() || !hn || !h2 || s.profile_seq == 0 || s.cell0 < 0 ||
            s.callback_rows < kRows || s.prompt_rows <= 0 || s.sample_cell < s.cell0 ||
            s.sample_cell - s.cell0 > s.callback_rows - kRows || s.written_rows < kRows ||
            s.skipped_rows < 0 || s.written_rows != s.callback_rows - s.skipped_rows) {
            err = "mtp hidden capture: invalid or exhausted sample";
            return false;
        }
        char stem[32];
        std::snprintf(stem, sizeof stem, "sample-%04d", count_);
        const std::string base(stem), hn_name = base + ".hn.f32", h2_name = base + ".h2.f32";
        if (!write_new(hn_name, hn, kBytes, err) || !write_new(h2_name, h2, kBytes, err)) return false;
        const auto hash = [](const void* data) {
            uint64_t h = 14695981039346656037ull;
            const auto* p = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < kBytes; ++i) { h ^= p[i]; h *= 1099511628211ull; }
            return h;
        };
        char hn_hash[17], h2_hash[17];
        std::snprintf(hn_hash, sizeof hn_hash, "%016llx", (unsigned long long) hash(hn));
        std::snprintf(h2_hash, sizeof h2_hash, "%016llx", (unsigned long long) hash(h2));
        std::ostringstream m;
        m << "{\"sample\":" << count_ << ",\"profile_seq\":" << s.profile_seq
          << ",\"cell0\":" << s.cell0 << ",\"callback_rows\":" << s.callback_rows
          << ",\"prompt_rows\":" << s.prompt_rows << ",\"window\":" << s.window
          << ",\"first_needed\":" << s.first_needed << ",\"sample_cell\":" << s.sample_cell
          << ",\"sample_rows\":8,\"written_rows\":" << s.written_rows
          << ",\"skipped_rows\":" << s.skipped_rows << ",\"per_group_sync\":" << (int) s.per_group_sync
          << ",\"hn\":{\"file\":\"" << hn_name << "\",\"bytes\":" << kBytes << ",\"fnv1a64\":\"" << hn_hash
          << "\"},\"h2\":{\"file\":\"" << h2_name << "\",\"bytes\":" << kBytes << ",\"fnv1a64\":\"" << h2_hash
          << "\"},\"completed_after_existing_sync\":true}\n";
        const std::string record = m.str();
        if (!write_new(base + ".json", record.data(), record.size(), err)) return false;
        ++count_;
        return true;
    }

private:
    bool write_new(const std::string& basename, const void* data, size_t bytes, std::string& err) {
        // Fixed basenames inside the newly created owner-only directory. x is
        // exclusive creation: never overwrite even after a partial failure.
        std::FILE* f = std::fopen((directory_ / basename).string().c_str(), "wbx");
        if (!f) { err = "mtp hidden capture: exclusive file creation failed for " + basename; return false; }
        const bool written = std::fwrite(data, 1, bytes, f) == bytes;
        const bool closed = std::fclose(f) == 0;
        if (!written || !closed) { err = "mtp hidden capture: file write failed for " + basename; return false; }
        return true;
    }
    std::filesystem::path directory_;
    bool enabled_ = false;
    int count_ = 0;
};

}  // namespace strata::core
