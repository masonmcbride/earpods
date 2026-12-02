#pragma once
#include <array>
#include <atomic>
#include <algorithm>
#include <complex>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace ep {
// One producer and one consumer only. Overflow is explicit; latency cannot
// grow through an unbounded queue. No allocations or locks in either endpoint.
class AudioRing {
    static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
    static constexpr std::size_t capacity_=4096;
    std::array<float,capacity_> samples_{};
    alignas(64) std::atomic<std::uint64_t> written_{};
    alignas(64) std::atomic<std::uint64_t> read_{};
public:
    bool push(std::span<const float> samples) noexcept {
        const auto head=written_.load(std::memory_order_relaxed);
        const auto tail=read_.load(std::memory_order_acquire);
        if(samples.size()>capacity_-(head-tail)) return false;
        for(std::size_t i=0;i<samples.size();++i) samples_[(head+i)%capacity_]=samples[i];
        written_.store(head+samples.size(),std::memory_order_release); return true;
    }
    std::size_t pop(std::span<float> samples) noexcept {
        const auto tail=read_.load(std::memory_order_relaxed);
        const auto head=written_.load(std::memory_order_acquire);
        const auto count=std::min<std::size_t>(samples.size(),head-tail);
        for(std::size_t i=0;i<count;++i) samples[i]=samples_[(tail+i)%capacity_];
        read_.store(tail+count,std::memory_order_release); return count;
    }
    std::size_t size() const noexcept { // Consumer-side snapshot.
        const auto tail=read_.load(std::memory_order_relaxed);
        return written_.load(std::memory_order_acquire)-tail;
    }
};

// Rational, stateful sinc resampling. Lookahead is explicit; samples are never
// padded at arbitrary capture packet boundaries. Setup allocates, push does not.
class SincResampler {
    int orig_, next_, width_, taps_;
    std::vector<float> kernel_;
    std::array<float,2048> ring_{};
    std::int64_t received_{}, group_{};
public:
    SincResampler(int source_rate,int target_rate);
    void reset() noexcept;
    double lookahead_seconds(int source_rate) const noexcept;
    void push(float sample,const std::function<void(float)>& output);
};

// Stream.FM's fixed feature contract. TensorRT sees real tensors only; windowing,
// resampling and overlap-add belong to the audio adapter, outside the GPU model.
class StreamFm {
public:
    using Frame=std::array<float,512>; // 256 real followed by 256 imaginary bins
    using Infer=std::function<void(const Frame&,Frame&)>;
    using Output=std::function<void(float)>;
    StreamFm(Infer inference,Output output);
    StreamFm(const StreamFm&)=delete;
    StreamFm& operator=(const StreamFm&)=delete;
    void push(std::span<const float> audio);
    void reset();
    std::uint64_t model_frames() const noexcept { return frames_; }
private:
    SincResampler down_{48000,16000},up_{16000,48000};
    Infer infer_;
    Output output_;
    std::function<void(float)> low_,high_;
    std::array<float,512> window_{},history_{},overlap_{};
    std::array<float,256> hop_{};
    Frame features_{},restored_{};
    std::array<std::complex<float>,512> fft_{};
    std::size_t used_{};
    std::uint64_t frames_{};
    void low_sample(float sample);
};
void fft512(std::array<std::complex<float>,512>& data,bool inverse);
}
