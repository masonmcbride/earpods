#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>

namespace ep {
struct Eq { double frequency_hz{1000}, q{1}, gain_db{0}; };
struct DynamicEq { double frequency_hz{6500}, q{1.2}, threshold_db{-28}, max_reduction_db{3}; };
struct DspConfig {
    static constexpr std::size_t eq_band_count=4;
    bool enabled{true}, agc_enabled{false};
    double input_gain_db{0}, highpass_hz{75};
    double expander_threshold_db{-52}, expander_ratio{1.3}, expander_range_db{10};
    double compressor_threshold_db{-20}, compressor_ratio{2.5}, compressor_knee_db{8};
    double attack_ms{15}, release_ms{180}, makeup_db{2};
    double agc_target_db{-24}, agc_max_gain_db{6}, limiter_ceiling_db{-2};
    std::array<Eq, eq_band_count> eq{{{180, .7, 0}, {900, 1, 0}, {3200, .8, 0}, {3500, .8, 0}}};
    DynamicEq deesser{}, dynamic_eq{250, .8, -24, 0};
};
struct Config {
    std::uint32_t sample_rate{48000}, block_frames{128}, buffer_ms{5};
    std::string source{"Headset (EarPods)"}, sink{"Voicemeeter AUX Input"};
    DspConfig dsp{};
    bool same_transport(const Config& b) const;
};
Config load_config(const std::filesystem::path& path);
void validate(const Config& c);
}
