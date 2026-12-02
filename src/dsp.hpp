#pragma once
#include "config.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>

namespace ep {
inline double db_gain(double db) { return std::pow(10.,db/20.); }
inline double gain_db(double v) { return 20.*std::log10(std::max(v,1e-12)); }
struct Coeff { double b0{1}, b1{}, b2{}, a1{}, a2{}; };
Coeff highpass(double sr, double hz);
Coeff peaking(double sr, const Eq& e);
Coeff bandpass(double sr, double hz, double q);
struct Prepared {
    static constexpr std::size_t bandpass_offset=1+DspConfig::eq_band_count;
    static constexpr std::size_t filter_count=bandpass_offset+2;
    DspConfig config{};
    std::array<Coeff,filter_count> filters{};
    double attack{}, release{}, smooth{}, slow{};
};
Prepared prepare(const Config& c);
double compressor_curve(double input_db, double threshold, double ratio, double knee) noexcept;

template<class T> struct Biquad {
    T z1{},z2{};
    T tick(T x, const Coeff& c) noexcept {
        const auto y=static_cast<T>(c.b0)*x+z1;
        z1=static_cast<T>(c.b1)*x-static_cast<T>(c.a1)*y+z2;
        z2=static_cast<T>(c.b2)*x-static_cast<T>(c.a2)*y;
        return y;
    }
};

// T=double is the clean scalar numerical reference. T=float is the native kernel.
// No allocation, file access, logging, or synchronization in process().
template<class T> class ChannelStrip {
    Prepared current_,target_;
    std::array<Biquad<T>,Prepared::filter_count> filters_{};
    double env_{}, agc_power_{}, agc_gain_{1}, comp_gain_{1}, expand_gain_{1};
    std::array<double,2> band_env_{},band_cut_{};
    double wet_{1}, limit_gain_{1};
    std::array<T,256> delay_{};
    std::array<double,256> peak_{};
    std::array<std::uint64_t,256> peak_index_{};
    std::uint64_t clock_{},head_{},tail_{};
    std::size_t lookahead_{};
    std::uint64_t invalid_{};
    static void blend(double& v,double dest,double a) noexcept { v=dest+a*(v-dest); }
    void interpolate() noexcept {
        const double a=target_.smooth;
        for (std::size_t i=0;i<current_.filters.size();++i) {
            auto& c=current_.filters[i]; const auto& t=target_.filters[i];
            blend(c.b0,t.b0,a); blend(c.b1,t.b1,a); blend(c.b2,t.b2,a); blend(c.a1,t.a1,a); blend(c.a2,t.a2,a);
        }
        auto& c=current_.config; const auto& t=target_.config;
        blend(c.input_gain_db,t.input_gain_db,a); blend(c.makeup_db,t.makeup_db,a);
        blend(c.expander_threshold_db,t.expander_threshold_db,a); blend(c.expander_ratio,t.expander_ratio,a); blend(c.expander_range_db,t.expander_range_db,a);
        blend(c.compressor_threshold_db,t.compressor_threshold_db,a); blend(c.compressor_ratio,t.compressor_ratio,a); blend(c.compressor_knee_db,t.compressor_knee_db,a);
        blend(c.agc_target_db,t.agc_target_db,a); blend(c.agc_max_gain_db,t.agc_max_gain_db,a);
        blend(c.limiter_ceiling_db,t.limiter_ceiling_db,a);
        blend(current_.attack,target_.attack,a); blend(current_.release,target_.release,a);
        blend(c.deesser.threshold_db,t.deesser.threshold_db,a); blend(c.deesser.max_reduction_db,t.deesser.max_reduction_db,a);
        blend(c.dynamic_eq.threshold_db,t.dynamic_eq.threshold_db,a); blend(c.dynamic_eq.max_reduction_db,t.dynamic_eq.max_reduction_db,a);
        blend(wet_,t.enabled?1.:0.,a);
    }
public:
    explicit ChannelStrip(const Config& c):current_(prepare(c)),target_(current_),wet_(c.dsp.enabled?1.:0.),lookahead_(c.sample_rate/1000) {}
    void set_target(const Prepared& p) noexcept { target_=p; }
    std::size_t latency_samples() const noexcept { return lookahead_; }
    std::uint64_t invalid_samples() const noexcept { return invalid_; }
    void process(std::span<T> samples) noexcept {
        for (auto& sample:samples) {
            interpolate(); const auto& c=current_.config;
            T dry=sample;
            if (!std::isfinite(dry)) { dry=0; ++invalid_; }
            T x=filters_[0].tick(static_cast<T>(dry*db_gain(c.input_gain_db)),current_.filters[0]);
            for (std::size_t k=1;k<Prepared::bandpass_offset;++k) x=filters_[k].tick(x,current_.filters[k]);
            const double absx=std::abs(static_cast<double>(x));
            const double a=absx>env_?current_.attack:current_.release;
            blend(env_,absx,a);
            const double level=gain_db(env_);
            const double expand_db=std::clamp((level-c.expander_threshold_db)*(c.expander_ratio-1.),-c.expander_range_db,0.);
            const double expansion=db_gain(expand_db);
            blend(expand_gain_,expansion,expansion<expand_gain_?current_.release:current_.attack);
            x=static_cast<T>(x*expand_gain_);
            for (std::size_t k=0;k<2;++k) {
                const auto index=Prepared::bandpass_offset+k;
                const T band=filters_[index].tick(x,current_.filters[index]);
                const double v=std::abs(static_cast<double>(band));
                blend(band_env_[k],v,v>band_env_[k]?current_.attack:current_.release);
                const auto& b=k==0?c.deesser:c.dynamic_eq;
                const double cut=std::clamp((gain_db(band_env_[k])-b.threshold_db)*.5,0.,b.max_reduction_db);
                blend(band_cut_[k],1.-db_gain(-cut),current_.attack);
                x=static_cast<T>(x-band*band_cut_[k]);
            }
            const double gain=db_gain(compressor_curve(level,c.compressor_threshold_db,c.compressor_ratio,c.compressor_knee_db));
            blend(comp_gain_,gain,gain<comp_gain_?current_.attack:current_.release);
            x=static_cast<T>(x*comp_gain_*db_gain(c.makeup_db));
            blend(agc_power_,static_cast<double>(x)*x,current_.slow);
            double agc_target=1.;
            if (target_.config.agc_enabled && gain_db(std::sqrt(agc_power_))>-50.)
                agc_target=db_gain(std::clamp(c.agc_target_db-gain_db(std::sqrt(agc_power_)),-c.agc_max_gain_db,c.agc_max_gain_db));
            blend(agc_gain_,agc_target,current_.slow);
            x=static_cast<T>(dry*(1.-wet_)+x*agc_gain_*wet_);
            if (!std::isfinite(x)) { x=0; ++invalid_; }
            // Monotonic deque: max of current sample and lookahead window.
            const double p=std::abs(static_cast<double>(x));
            while (tail_>head_ && peak_[(tail_-1)%256]<=p) --tail_;
            peak_[tail_%256]=p; peak_index_[tail_%256]=clock_; ++tail_;
            while (tail_>head_ && peak_index_[head_%256]+lookahead_<clock_) ++head_;
            const double required=std::min(1.,db_gain(c.limiter_ceiling_db)/std::max(peak_[head_%256],1e-12));
            limit_gain_=std::min(required,current_.release*limit_gain_+(1.-current_.release)*required);
            const auto slot=clock_%delay_.size();
            const T out=clock_>=lookahead_?delay_[(clock_-lookahead_)%delay_.size()]:T{};
            delay_[slot]=x; ++clock_;
            sample=static_cast<T>(out*limit_gain_);
        }
    }
};
using Dsp=ChannelStrip<float>;
using ReferenceDsp=ChannelStrip<double>;
}
