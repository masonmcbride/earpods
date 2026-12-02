#include "streaming.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <numbers>
#include <stdexcept>

namespace ep {
SincResampler::SincResampler(int source,int target) {
    if(source<=0 || target<=0) throw std::runtime_error("invalid resampling rate");
    const auto gcd=std::gcd(source,target);
    orig_=source/gcd; next_=target/gcd;
    const double base=std::min(orig_,next_)*.99;
    width_=static_cast<int>(std::ceil(64.*orig_/base));
    taps_=2*width_+orig_;
    if(taps_>=static_cast<int>(ring_.size()) || next_>16)
        throw std::runtime_error("resampling ratio exceeds fixed streaming capacity");
    kernel_.resize(next_*taps_);
    for(int phase=0;phase<next_;++phase) for(int i=0;i<taps_;++i) {
        const double t=std::clamp((-double(phase)/next_+double(i-width_)/orig_)*base,-64.,64.);
        const double angle=std::numbers::pi*t;
        const double win=std::cos(angle/128.);
        kernel_[phase*taps_+i]=static_cast<float>((t==0?1.:std::sin(angle)/angle)*win*win*base/orig_);
    }
}
void SincResampler::reset() noexcept { ring_.fill(0); received_=group_=0; }
double SincResampler::lookahead_seconds(int source_rate) const noexcept { return double(width_+orig_-1)/source_rate; }
void SincResampler::push(float sample,const std::function<void(float)>& output) {
    ring_[received_%ring_.size()]=sample; ++received_;
    while(received_>group_*orig_+width_+orig_-1) {
        const auto start=group_*orig_-width_;
        for(int phase=0;phase<next_;++phase) {
            double sum=0;
            for(int i=0;i<taps_;++i) {
                const auto index=start+i;
                if(index>=0) sum+=double(ring_[index%ring_.size()])*kernel_[phase*taps_+i];
            }
            output(static_cast<float>(sum));
        }
        ++group_;
    }
}
void fft512(std::array<std::complex<float>,512>& a,bool inverse) {
    for(unsigned i=1,j=0;i<a.size();++i) {
        unsigned bit=256;
        for(;j&bit;bit>>=1) j^=bit;
        j^=bit;
        if(i<j) std::swap(a[i],a[j]);
    }
    for(unsigned len=2;len<=a.size();len<<=1) {
        const auto angle=static_cast<float>((inverse?2.:-2.)*std::numbers::pi/len);
        const std::complex<float> root(std::cos(angle),std::sin(angle));
        for(unsigned start=0;start<a.size();start+=len) {
            std::complex<float> w(1,0);
            for(unsigned j=0;j<len/2;++j) {
                const auto u=a[start+j],v=a[start+j+len/2]*w;
                a[start+j]=u+v; a[start+j+len/2]=u-v; w*=root;
            }
        }
    }
    if(inverse) for(auto& x:a) x/=512.f;
}
StreamFm::StreamFm(Infer inference,Output output):infer_(std::move(inference)),output_(std::move(output)) {
    for(unsigned i=0;i<window_.size();++i)
        window_[i]=static_cast<float>(std::sqrt(.5-.5*std::cos(2*std::numbers::pi*i/512.)));
    low_=[this](float sample){low_sample(sample);};
    high_=[this](float sample){output_(sample);};
}
void StreamFm::reset() {
    down_.reset(); up_.reset(); history_.fill(0); overlap_.fill(0); hop_.fill(0);
    used_=frames_=0;
}
void StreamFm::push(std::span<const float> audio) { for(const auto x:audio) down_.push(x,low_); }
void StreamFm::low_sample(float sample) {
    hop_[used_++]=sample;
    if(used_!=hop_.size()) return;
    used_=0;
    std::copy(history_.begin()+256,history_.end(),history_.begin());
    std::copy(hop_.begin(),hop_.end(),history_.begin()+256);
    const float scale=std::sqrt(512.f);
    for(unsigned i=0;i<512;++i) fft_[i]={history_[i]*window_[i]/scale,0};
    fft512(fft_,false);
    for(unsigned i=0;i<256;++i) {
        const auto magnitude=std::abs(fft_[i]);
        const auto value=magnitude>0?fft_[i]/std::sqrt(magnitude):std::complex<float>{};
        features_[i]=value.real(); features_[256+i]=value.imag();
    }
    infer_(features_,restored_);
    for(unsigned i=0;i<256;++i) {
        const std::complex<float> compressed(restored_[i],restored_[256+i]);
        fft_[i]=compressed*std::abs(compressed);
        if(i) fft_[512-i]=std::conj(fft_[i]);
    }
    fft_[0]={fft_[0].real(),0}; fft_[256]={0,0};
    fft512(fft_,true);
    // Frame zero covers negative time. Its second half starts the real stream;
    // never emit the initial negative-time half into the virtual microphone.
    for(unsigned i=0;i<256;++i) {
        const auto value=overlap_[i]+fft_[i].real()*scale*window_[i];
        if(frames_) up_.push(value,high_);
        overlap_[i]=fft_[i+256].real()*scale*window_[i+256];
    }
    ++frames_;
}
}
