#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace ep {
// Reused by capture; only audio() contains valid mono float32 samples.
// A consumer must finish before the next fill, or copy to its own bounded storage.
// StreamFm and GpuModel handle windowing and GPU transfers after capture.
struct AudioBlock {
    static constexpr std::uint32_t capacity=2048;
    alignas(64) std::array<float,capacity> samples{};
    std::uint32_t frames{},sample_rate{};
    std::uint64_t device_frame{},captured_100ns{};
    bool timestamp_valid{},discontinuity{};

    std::span<float> audio() noexcept { return {samples.data(),frames}; }
    std::uint32_t fill(const float* input,std::uint32_t count,std::uint32_t channels,bool silent) {
        if(count>capacity || !channels || (!input && !silent))
            throw std::runtime_error("invalid capture block");
        frames=count;
        std::uint32_t invalid=0;
        for(std::uint32_t i=0;i<count;++i) {
            double sum=0;
            if(!silent) for(std::uint32_t ch=0;ch<channels;++ch) {
                const auto x=input[static_cast<std::size_t>(i)*channels+ch];
                if(std::isfinite(x)) sum+=x; else ++invalid;
            }
            samples[i]=static_cast<float>(sum/channels);
        }
        return invalid;
    }
};
}
