#include "dsp.hpp"
#include <numbers>

namespace ep {
Coeff highpass(double sr,double hz) {
    const double w=2*std::numbers::pi*hz/sr, cs=std::cos(w), a=std::sin(w)/(2*std::sqrt(.5)), a0=1+a;
    return {(1+cs)/(2*a0),-(1+cs)/a0,(1+cs)/(2*a0),-2*cs/a0,(1-a)/a0};
}
Coeff peaking(double sr,const Eq& e) {
    const double w=2*std::numbers::pi*e.frequency_hz/sr, a=std::sin(w)/(2*e.q), A=std::pow(10.,e.gain_db/40.), a0=1+a/A;
    return {(1+a*A)/a0,-2*std::cos(w)/a0,(1-a*A)/a0,-2*std::cos(w)/a0,(1-a/A)/a0};
}
Coeff bandpass(double sr,double hz,double q) {
    const double w=2*std::numbers::pi*hz/sr,a=std::sin(w)/(2*q),a0=1+a;
    return {a/a0,0,-a/a0,-2*std::cos(w)/a0,(1-a)/a0};
}
Prepared prepare(const Config& c) {
    validate(c);
    Prepared p; p.config=c.dsp;
    p.filters[0]=highpass(c.sample_rate,c.dsp.highpass_hz);
    for (std::size_t i=0;i<c.dsp.eq.size();++i) p.filters[i+1]=peaking(c.sample_rate,c.dsp.eq[i]);
    p.filters[Prepared::bandpass_offset]=bandpass(c.sample_rate,c.dsp.deesser.frequency_hz,c.dsp.deesser.q);
    p.filters[Prepared::bandpass_offset+1]=bandpass(c.sample_rate,c.dsp.dynamic_eq.frequency_hz,c.dsp.dynamic_eq.q);
    p.attack=std::exp(-1./(c.sample_rate*c.dsp.attack_ms*.001));
    p.release=std::exp(-1./(c.sample_rate*c.dsp.release_ms*.001));
    p.smooth=std::exp(-1./(c.sample_rate*.02)); p.slow=std::exp(-1./(c.sample_rate*3.));
    return p;
}
double compressor_curve(double x,double threshold,double ratio,double knee) noexcept {
    const double over=x-threshold,slope=1./ratio-1.;
    if (knee==0) return slope*std::max(over,0.);
    if (over<=-knee/2) return 0;
    if (over>=knee/2) return slope*over;
    const double z=over+knee/2;
    return slope*z*z/(2*knee);
}
}
