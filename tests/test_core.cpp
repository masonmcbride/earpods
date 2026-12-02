#include "config.hpp"
#include "dsp.hpp"
#include "audio_block.hpp"
#include "streaming.hpp"
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <new>
#include <numbers>
#include <random>
#include <stdexcept>
#include <unistd.h>
#include <thread>

thread_local bool forbid_allocation=false;
void* operator new(std::size_t n) {
    if (forbid_allocation) std::abort();
    if (auto* p=std::malloc(n?n:1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p,std::size_t) noexcept { std::free(p); }
void operator delete[](void* p,std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n,std::align_val_t alignment) {
    if (forbid_allocation) std::abort();
    void* p{};
    if (posix_memalign(&p,static_cast<std::size_t>(alignment),n?n:1)==0) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n,std::align_val_t alignment) { return ::operator new(n,alignment); }
void operator delete(void* p,std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p,std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p,std::size_t,std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p,std::size_t,std::align_val_t) noexcept { std::free(p); }

namespace {
void check(bool v,const char* why) { if (!v) throw std::runtime_error(why); }
void streaming_tests() {
    ep::AudioRing ring;
    std::jthread producer([&] {
        std::array<float,17> packet{};
        for(unsigned offset=0;offset<100000;) {
            const auto count=std::min<unsigned>(packet.size(),100000-offset);
            for(unsigned i=0;i<count;++i) packet[i]=static_cast<float>(offset+i);
            if(ring.push(std::span(packet.data(),count))) offset+=count;
            else std::this_thread::yield();
        }
    });
    std::array<float,31> packet{};
    for(unsigned received=0;received<100000;) {
        const auto count=ring.pop(packet);
        for(unsigned i=0;i<count;++i) check(packet[i]==received+i,"SPSC preserves audio across concurrent wraps");
        received+=count;
        if(!count) std::this_thread::yield();
    }
    producer.join();
    check(ring.size()==0,"SPSC consumed exactly the supplied samples");
    std::array<float,4097> too_large{};
    check(!ring.push(too_large),"SPSC rejects overflow without growing");
    std::vector<float> input(48000+4000),whole,chunked;
    for(unsigned i=0;i<48000;++i) input[i]=.1f*std::sin(2*std::numbers::pi*1000*i/48000.);
    whole.reserve(input.size()); chunked.reserve(input.size());
    const auto identity=[](const ep::StreamFm::Frame& x,ep::StreamFm::Frame& y){y=x;};
    ep::StreamFm a(identity,[&](float s){whole.push_back(s);});
    ep::StreamFm b(identity,[&](float s){chunked.push_back(s);});
    forbid_allocation=true;
    a.push(input);
    for(unsigned i=0;i<input.size();i+=137)
        b.push(std::span(input.data()+i,std::min<std::size_t>(137,input.size()-i)));
    forbid_allocation=false;
    check(whole==chunked,"streaming transforms preserve state across capture packets");
    check(whole.size()>=48000,"streaming flush retains full input duration");
    double error=0,power=0;
    for(unsigned i=2000;i<46000;++i) {
        error+=std::pow(whole[i]-input[i],2); power+=std::pow(input[i],2);
    }
    check(std::sqrt(error/power)<1e-4,"sinc/STFT/overlap-add round trip preserves phase and gain");
    a.reset(); whole.clear(); a.push(input);
    check(whole==chunked,"reset removes transform history");
    std::cout<<"streaming transform relative RMS error="<<std::sqrt(error/power)<<"; allocation guard passed\n";
}
template<class F> void rejects(F f) { bool did=false; try { f(); } catch (const std::exception&) { did=true; } check(did,"expected rejection"); }
void capture_blocks() {
    ep::AudioBlock block;
    const std::array<float,6> stereo{.2f,.4f,-.8f,.2f,.5f,.5f};
    forbid_allocation=true;
    check(block.fill(stereo.data(),3,2,false)==0,"valid input");
    forbid_allocation=false;
    check(block.audio().size()==3 && std::abs(block.samples[0]-.3f)<1e-6 &&
        std::abs(block.samples[1]+.3f)<1e-6,"stereo to contiguous mono");
    check(reinterpret_cast<std::uintptr_t>(block.audio().data())%64==0,"aligned capture storage");
    block.fill(nullptr,3,2,true);
    for(const auto x:block.audio()) check(x==0,"silent packet clears reused samples");
    const std::array<float,2> bad{std::numeric_limits<float>::quiet_NaN(),.5f};
    check(block.fill(bad.data(),2,1,false)==1 && block.samples[0]==0 && block.samples[1]==.5f,"invalid input accounted and sanitized");
    rejects([&] { block.fill(stereo.data(),ep::AudioBlock::capacity+1,2,false); });
    rejects([&] { block.fill(stereo.data(),1,0,false); });
    rejects([&] { block.fill(nullptr,1,1,false); });
    ep::Config c; c.dsp.enabled=false;
    ep::Dsp dsp(c);
    block.fill(stereo.data(),3,2,false);
    forbid_allocation=true; dsp.process(block.audio()); forbid_allocation=false;
}
void configs(const std::filesystem::path& temp,const std::filesystem::path& sample) {
    const auto c=ep::load_config(sample); check(c.sample_rate==48000,"default sample rate");
    auto path=temp/"config.toml";
    for (const auto* text:{"[dsp]\nunknown = 1\n","[dsp]\ninput_gain_db = nan\n","[dsp]\ninput_gain_db = 100\n","[audio]\nsource='RDPSink.monitor'\n","[audio]\nsample_rate = 16000\n","[dsp]\nenabled=true\nenabled=false\n","[dsp]\nenabled=true\n[dsp]\nenabled=false\n","[audio]\nsource=\"unterminated\n","[eq1]\nq=0\n","[audio]\nblock_frames=3.2\n"}) {
        std::ofstream(path)<<text; rejects([&] { ep::load_config(path); });
    }
    std::ofstream(path)<<"[audio]\nsource = 'RDP#Source' # comment\n[dsp]\nenabled = false\ninput_gain_db = -3.0\n";
    const auto v=ep::load_config(path); check(v.source=="RDP#Source" && !v.dsp.enabled && v.dsp.input_gain_db==-3,"quotes/comments");
    std::ofstream(path)<<"[eq4]\nfrequency_hz=3500\nq=0.8\ngain_db=-3\n";
    const auto fourth=ep::load_config(path);
    check(fourth.dsp.eq[3].frequency_hz==3500 && fourth.dsp.eq[3].q==.8 && fourth.dsp.eq[3].gain_db==-3,"fourth EQ config");
    std::ofstream(path)<<"[eq4]\nq=0\n";
    rejects([&] { ep::load_config(path); });
}
void fourth_eq_tests() {
    ep::Config c;
    c.dsp.expander_ratio=1; c.dsp.compressor_ratio=1; c.dsp.makeup_db=0;
    c.dsp.deesser.max_reduction_db=0;
    ep::Dsp neutral(c);
    c.dsp.eq[3]={3500,.8,-3};
    ep::Dsp filtered(c);
    auto tone_rms=[](ep::Dsp& strip) {
        std::array<float,48000> tone{};
        for (std::size_t i=0;i<tone.size();++i)
            tone[i]=static_cast<float>(.01*std::sin(2*std::numbers::pi*3500*i/48000));
        forbid_allocation=true; strip.process(tone); forbid_allocation=false;
        double power=0;
        for (std::size_t i=tone.size()/2;i<tone.size();++i) power+=double(tone[i])*tone[i];
        return std::sqrt(power/(tone.size()/2));
    };
    const auto baseline=tone_rms(neutral);
    check(std::abs(ep::gain_db(tone_rms(filtered)/baseline)+3)<.01,"fourth EQ applies requested cut");
    c.dsp.eq[3].gain_db=4;
    filtered.set_target(ep::prepare(c));
    check(std::abs(ep::gain_db(tone_rms(filtered)/baseline)-4)<.01,"fourth EQ reload updates audio");
}
void dsp_tests() {
    ep::Config c; ep::Dsp f(c); ep::ReferenceDsp d(c);
    std::array<float,441> a{}; std::array<double,441> b{};
    std::mt19937 rng(1); std::uniform_real_distribution<float> dist(-.6f,.6f);
    double error=0;
    for (int frame=0;frame<500;++frame) {
        if (frame==200) {
            c.dsp.input_gain_db=10; c.dsp.highpass_hz=200; c.dsp.eq[1].gain_db=-9;
            c.dsp.compressor_ratio=5; c.dsp.dynamic_eq.max_reduction_db=5;
            const auto p=ep::prepare(c); f.set_target(p); d.set_target(p);
        }
        for (std::size_t i=0;i<a.size();++i) { a[i]=dist(rng); b[i]=a[i]; }
        forbid_allocation=true; f.process(a); d.process(b); forbid_allocation=false;
        for (std::size_t i=0;i<a.size();++i) {
            check(std::isfinite(a[i]) && std::isfinite(b[i]),"finite DSP");
            error=std::max(error,std::abs(a[i]-b[i]));
            check(std::abs(a[i])<=ep::db_gain(c.dsp.limiter_ceiling_db)+1e-6,"sample peak ceiling");
        }
    }
    check(error<2e-4,"float/double differential");
    check(ep::compressor_curve(-30,-20,4,8)==0,"below compressor knee");
    check(std::abs(ep::compressor_curve(-10,-20,4,8)+7.5)<1e-10,"compressor ratio");
    check(std::abs(ep::compressor_curve(-20,-20,4,8)+.75)<1e-10,"soft knee");
    ep::Biquad<double> hp; const auto h=ep::highpass(48000,75); double out=0;
    for (int i=0;i<48000;++i) out=hp.tick(.1,h);
    check(std::abs(out)<1e-10,"DC rejection");
    ep::Config bypass; bypass.dsp.enabled=false; ep::Dsp unity(bypass);
    std::array<float,1024> impulse{}; impulse[0]=.1f; unity.process(impulse);
    check(std::abs(impulse[unity.latency_samples()]-.1f)<1e-7,"lookahead alignment");
    ep::Dsp whole(bypass),chunked(bypass); std::array<float,3000> stream1{},stream2{};
    for (auto& x:stream1) x=dist(rng);
    stream2=stream1;
    whole.process(stream1);
    for (std::size_t i=0;i<stream2.size();i+=137) chunked.process(std::span(stream2.data()+i,std::min<std::size_t>(137,stream2.size()-i)));
    check(stream1==stream2,"chunk boundaries preserve DSP state");
    std::array<float,2> bad{std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity()}; unity.process(bad);
    check(unity.invalid_samples()==2,"invalid sample accounting");
    std::cout<<"float/double max error="<<error<<"; DSP allocation guard passed\n";
}

}
int main(int argc,char** argv) {
    const auto temp=std::filesystem::temp_directory_path()/("earpods-tests-"+std::to_string(getpid()));
    try {
        check(argc==2,"test needs sample config"); std::filesystem::create_directories(temp);
        configs(temp,argv[1]); capture_blocks(); dsp_tests(); fourth_eq_tests(); streaming_tests();
        std::filesystem::remove_all(temp); std::cout<<"all core checks passed\n"; return 0;
    } catch (const std::exception& e) { forbid_allocation=false; std::cerr<<e.what()<<" (fixtures: "<<temp<<")\n"; return 1; }
}
