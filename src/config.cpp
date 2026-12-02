#include "config.hpp"
#include <charconv>
#include <cmath>
#include <fstream>
#include <map>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace ep {
namespace {
std::string trim(std::string s) {
    const auto a = s.find_first_not_of(" \t\r\n");
    return a == std::string::npos ? "" : s.substr(a, s.find_last_not_of(" \t\r\n") - a + 1);
}
double number(const std::string& s) {
    double v{};
    // MinGW GCC 10 lacks floating-point from_chars. Keep parsing locale-independent.
    std::istringstream input(s);
    input.imbue(std::locale::classic());
    input >> std::noskipws >> v;
    if (!input || !input.eof() || !std::isfinite(v))
        throw std::runtime_error("expected finite decimal number");
    return v;
}
bool boolean(const std::string& s) {
    if (s == "true") return true;
    if (s == "false") return false;
    throw std::runtime_error("expected true or false");
}
std::string string_value(const std::string& s) {
    if (s.size()<2 || (s.front()!='"' && s.front()!='\'') || s.back()!=s.front())
        throw std::runtime_error("expected quoted string");
    std::string out;
    for (std::size_t i=1; i+1<s.size(); ++i) {
        char ch=s[i];
        if (ch==s.front()) throw std::runtime_error("unescaped quote");
        if (ch=='\\' && s.front()=='"') {
            if (++i>=s.size()-1 || (s[i]!='\\' && s[i]!='"'))
                throw std::runtime_error("only quote and backslash escapes supported");
            ch=s[i];
        }
        if (static_cast<unsigned char>(ch)<32 || ch==127) throw std::runtime_error("control character");
        out+=ch;
    }
    return out;
}
}
bool Config::same_transport(const Config& b) const {
    return sample_rate==b.sample_rate && block_frames==b.block_frames && buffer_ms==b.buffer_ms &&
        source==b.source && sink==b.sink;
}
Config load_config(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open config: "+path.string());
    Config c;
    std::map<std::string,double*> nums;
    auto& d=c.dsp;
    nums = {{"dsp.input_gain_db",&d.input_gain_db},{"dsp.highpass_hz",&d.highpass_hz},
        {"dsp.expander_threshold_db",&d.expander_threshold_db},{"dsp.expander_ratio",&d.expander_ratio},
        {"dsp.expander_range_db",&d.expander_range_db},{"dsp.compressor_threshold_db",&d.compressor_threshold_db},
        {"dsp.compressor_ratio",&d.compressor_ratio},{"dsp.compressor_knee_db",&d.compressor_knee_db},
        {"dsp.attack_ms",&d.attack_ms},{"dsp.release_ms",&d.release_ms},{"dsp.makeup_db",&d.makeup_db},
        {"dsp.agc_target_db",&d.agc_target_db},{"dsp.agc_max_gain_db",&d.agc_max_gain_db},
        {"dsp.limiter_ceiling_db",&d.limiter_ceiling_db}};
    for (std::size_t i=0;i<d.eq.size();++i) {
        const auto p="eq"+std::to_string(i+1)+".";
        nums[p+"frequency_hz"]=&d.eq[i].frequency_hz;
        nums[p+"q"]=&d.eq[i].q; nums[p+"gain_db"]=&d.eq[i].gain_db;
    }
    for (auto [name, v] : {std::pair{"deesser", &d.deesser}, {"dynamic_eq", &d.dynamic_eq}}) {
        const std::string p=std::string(name)+".";
        nums[p+"frequency_hz"]=&v->frequency_hz; nums[p+"q"]=&v->q;
        nums[p+"threshold_db"]=&v->threshold_db; nums[p+"max_reduction_db"]=&v->max_reduction_db;
    }
    const std::set<std::string> sections={"audio","dsp","eq1","eq2","eq3","eq4","deesser","dynamic_eq"};
    std::set<std::string> seen, tables;
    std::string line, section;
    std::size_t lineno=0;
    while (std::getline(f,line)) {
        ++lineno;
        try {
            char quote=0; bool escape=false;
            for (std::size_t i=0;i<line.size();++i) {
                const char ch=line[i];
                if (escape) { escape=false; continue; }
                if (quote=='"' && ch=='\\') { escape=true; continue; }
                if (quote && ch==quote) quote=0;
                else if (!quote && (ch=='"' || ch=='\'')) quote=ch;
                else if (!quote && ch=='#') { line.resize(i); break; }
            }
            if (quote) throw std::runtime_error("unterminated string");
            line=trim(line); if (line.empty()) continue;
            if (line.front()=='[' && line.back()==']') {
                section=trim(line.substr(1,line.size()-2));
                if (!sections.contains(section) || !tables.insert(section).second)
                    throw std::runtime_error("unknown or repeated table: "+section);
                continue;
            }
            const auto pos=line.find('=');
            if (pos==std::string::npos) throw std::runtime_error("expected key = value");
            const auto key=section+"."+trim(line.substr(0,pos)); const auto v=trim(line.substr(pos+1));
            if (!seen.insert(key).second) throw std::runtime_error("duplicate key: "+key);
            if (nums.contains(key)) *nums.at(key)=number(v);
            else if (key=="dsp.enabled") d.enabled=boolean(v);
            else if (key=="dsp.agc_enabled") d.agc_enabled=boolean(v);
            else if (key=="audio.source") c.source=string_value(v);
            else if (key=="audio.sink") c.sink=string_value(v);
            else if (key=="audio.sample_rate" || key=="audio.block_frames" || key=="audio.buffer_ms") {
                std::uint32_t n{};
                auto result=std::from_chars(v.data(),v.data()+v.size(),n);
                if (result.ec!=std::errc{} || result.ptr!=v.data()+v.size()) throw std::runtime_error("expected unsigned integer");
                if (key=="audio.sample_rate") c.sample_rate=n;
                else if (key=="audio.block_frames") c.block_frames=n; else c.buffer_ms=n;
            } else throw std::runtime_error("unknown key: "+key);
        } catch (const std::exception& e) {
            throw std::runtime_error(path.string()+":"+std::to_string(lineno)+": "+e.what());
        }
    }
    if (!f.eof()) throw std::runtime_error("config read failed");
    validate(c); return c;
}
void validate(const Config& c) {
    auto range=[](double x,double lo,double hi,const char* name) {
        if (!std::isfinite(x) || x<lo || x>hi) throw std::runtime_error(std::string(name)+" out of range");
    };
    if (c.sample_rate!=44100 && c.sample_rate!=48000) throw std::runtime_error("sample_rate must be 44100 or 48000");
    range(c.block_frames,64,2048,"block_frames"); range(c.buffer_ms,5,100,"buffer_ms");
    if (c.source.empty() || c.sink.empty() || c.source.size()>255 || c.sink.size()>255)
        throw std::runtime_error("explicit source and sink required");
    if (c.source.ends_with(".monitor") || c.source==c.sink) throw std::runtime_error("capture from an output/monitor is forbidden");
    const auto& d=c.dsp;
    range(d.input_gain_db,-24,30,"input_gain_db"); range(d.highpass_hz,20,300,"highpass_hz");
    range(d.expander_threshold_db,-90,-15,"expander_threshold_db"); range(d.expander_ratio,1,3,"expander_ratio");
    range(d.expander_range_db,0,24,"expander_range_db"); range(d.compressor_threshold_db,-60,0,"compressor_threshold_db");
    range(d.compressor_ratio,1,10,"compressor_ratio"); range(d.compressor_knee_db,0,24,"compressor_knee_db");
    range(d.attack_ms,1,100,"attack_ms"); range(d.release_ms,30,2000,"release_ms");
    range(d.makeup_db,-12,18,"makeup_db"); range(d.agc_target_db,-36,-12,"agc_target_db");
    range(d.agc_max_gain_db,0,12,"agc_max_gain_db"); range(d.limiter_ceiling_db,-12,-.3,"limiter_ceiling_db");
    for (const auto& e:d.eq) { range(e.frequency_hz,30,c.sample_rate*.45,"EQ frequency"); range(e.q,.3,8,"EQ Q"); range(e.gain_db,-12,12,"EQ gain"); }
    for (const auto& e:{d.deesser,d.dynamic_eq}) { range(e.frequency_hz,30,c.sample_rate*.45,"dynamic frequency"); range(e.q,.3,5,"dynamic Q"); range(e.threshold_db,-70,0,"dynamic threshold"); range(e.max_reduction_db,0,9,"dynamic reduction"); }
}
}
