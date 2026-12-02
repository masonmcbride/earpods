// Native Windows capture. Audio stays in this process; no WSL audio transport.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#define _WIN32_WINNT 0x0A00
#include <windows.h>
#include <initguid.h>
#include <audioclient.h>
#include <mmdeviceapi.h>
#include <functiondiscoverykeys_devpkey.h>
#include <avrt.h>
#include <ksmedia.h>
#include "audio_block.hpp"
#include "config.hpp"
#include "dsp.hpp"
#include "gpu.hpp"
#include "streaming.hpp"
#include <thread>
#include <random>
#include <exception>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef EARPODS_CONFIG_PATH
#define EARPODS_CONFIG_PATH L"earpods.toml"
#endif

// ABI declarations absent from Ubuntu 22.04's MinGW 8 headers; provided by Windows 10.
#ifndef __IAudioClient3_INTERFACE_DEFINED__
struct IAudioClient3 : IAudioClient2 {
    virtual HRESULT STDMETHODCALLTYPE GetSharedModeEnginePeriod(const WAVEFORMATEX*,UINT32*,UINT32*,UINT32*,UINT32*)=0;
    virtual HRESULT STDMETHODCALLTYPE GetCurrentSharedModeEnginePeriod(WAVEFORMATEX**,UINT32*)=0;
    virtual HRESULT STDMETHODCALLTYPE InitializeSharedAudioStream(DWORD,UINT32,const WAVEFORMATEX*,LPCGUID)=0;
};
__CRT_UUID_DECL(IAudioClient3,0x7ed4ee07,0x8e67,0x4cd4,0x8c,0x1a,0x2b,0x7a,0x59,0x87,0xad,0x42)
#endif
#ifndef AUDCLNT_E_ENGINE_PERIODICITY_LOCKED
#define AUDCLNT_E_ENGINE_PERIODICITY_LOCKED AUDCLNT_ERR(0x028)
#define AUDCLNT_E_ENGINE_FORMAT_LOCKED AUDCLNT_ERR(0x029)
#endif

namespace {
void check(HRESULT hr,const char* what) {
    if(FAILED(hr)) { char text[256]; std::snprintf(text,sizeof(text),"%s: HRESULT 0x%08lx",what,static_cast<unsigned long>(hr)); throw std::runtime_error(text); }
}
template<class T> struct Com {
    T* p{};
    ~Com() { if(p) p->Release(); }
    T* operator->() const { return p; }
    Com()=default; Com(const Com&)=delete; Com& operator=(const Com&)=delete;
};
struct Handle {
    HANDLE h{};
    ~Handle() { if(h && h!=INVALID_HANDLE_VALUE) CloseHandle(h); }
};
std::wstring wide(const char* s) {
    const auto count=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s,-1,nullptr,0);
    if(count<=0) throw std::runtime_error("invalid UTF-8 device name");
    std::wstring result(count,L'\0'); MultiByteToWideChar(CP_UTF8,0,s,-1,result.data(),count); result.pop_back(); return result;
}
std::string utf8(const wchar_t* s) {
    const auto count=WideCharToMultiByte(CP_UTF8,0,s,-1,nullptr,0,nullptr,nullptr);
    std::string result(count,'\0'); WideCharToMultiByte(CP_UTF8,0,s,-1,result.data(),count,nullptr,nullptr); result.pop_back(); return result;
}
std::wstring name(IMMDevice* device) {
    Com<IPropertyStore> store; check(device->OpenPropertyStore(STGM_READ,&store.p),"device properties");
    PROPVARIANT value{}; check(store->GetValue(PKEY_Device_FriendlyName,&value),"device name");
    const std::wstring result=value.pwszVal; PropVariantClear(&value); return result;
}
void select(IMMDeviceEnumerator* enumerator,EDataFlow flow,const std::wstring& match,Com<IMMDevice>& selected) {
    Com<IMMDeviceCollection> devices;
    check(enumerator->EnumAudioEndpoints(flow,DEVICE_STATE_ACTIVE,&devices.p),"enumerate endpoints");
    UINT count{}; check(devices->GetCount(&count),"endpoint count");
    for(UINT i=0;i<count;++i) {
        Com<IMMDevice> d; check(devices->Item(i,&d.p),"endpoint"); const auto n=name(d.p);
        if(n.find(match)==std::wstring::npos) continue;
        if(selected.p) throw std::runtime_error("ambiguous device name; use the full name shown by devices");
        d->AddRef(); selected.p=d.p;
    }
    if(!selected.p) throw std::runtime_error("active endpoint not found: "+utf8(match.c_str()));
    std::fprintf(stderr,"%s: %s\n",flow==eCapture?"capture":"render",utf8(name(selected.p).c_str()).c_str());
}
struct Endpoint {
    Com<IMMDevice> device; Com<IAudioClient3> client;
    WAVEFORMATEX* format{}; Handle event{CreateEventW(nullptr,FALSE,FALSE,nullptr)};
    UINT32 capacity{},period{}; bool started{};
    ~Endpoint() { if(started) client->Stop(); if(format) CoTaskMemFree(format); }
    void init(IMMDeviceEnumerator* enumerator,EDataFlow flow,const std::wstring& match,std::uint32_t rate) {
        select(enumerator,flow,match,device);
        check(device->Activate(__uuidof(IAudioClient3),CLSCTX_ALL,nullptr,reinterpret_cast<void**>(&client.p)),"IAudioClient3");
        check(client->GetMixFormat(&format),"GetMixFormat");
        constexpr GUID ieee_float{3,0,0x10,{0x80,0,0,0xaa,0,0x38,0x9b,0x71}};
        const bool floating=format->wFormatTag==WAVE_FORMAT_IEEE_FLOAT ||
            (format->wFormatTag==WAVE_FORMAT_EXTENSIBLE && format->cbSize>=22 &&
             IsEqualGUID(reinterpret_cast<WAVEFORMATEXTENSIBLE*>(format)->SubFormat,ieee_float));
        std::fprintf(stderr,"mix: rate=%lu channels=%u bits=%u\n",static_cast<unsigned long>(format->nSamplesPerSec),format->nChannels,format->wBitsPerSample);
        if(!floating || format->wBitsPerSample!=32 || !format->nChannels || format->nSamplesPerSec!=rate)
            throw std::runtime_error("endpoint must use float32 at audio.sample_rate; choose a matching Windows shared format (no hidden resampling)");
        UINT32 normal{},fundamental{},minimum{},maximum{};
        check(client->GetSharedModeEnginePeriod(format,&normal,&fundamental,&minimum,&maximum),"engine period");
        period=minimum;
        auto hr=client->InitializeSharedAudioStream(AUDCLNT_STREAMFLAGS_EVENTCALLBACK,period,format,nullptr);
        if(hr==AUDCLNT_E_ENGINE_PERIODICITY_LOCKED || hr==AUDCLNT_E_ENGINE_FORMAT_LOCKED) {
            // Another shared client can lock the engine period. Use its current period explicitly.
            WAVEFORMATEX* current{}; UINT32 active{};
            check(client->GetCurrentSharedModeEnginePeriod(&current,&active),"active period");
            const bool same=current->nSamplesPerSec==format->nSamplesPerSec && current->nBlockAlign==format->nBlockAlign;
            CoTaskMemFree(current);
            if(!same) throw std::runtime_error("shared engine format locked by another application");
            period=active; hr=client->InitializeSharedAudioStream(AUDCLNT_STREAMFLAGS_EVENTCALLBACK,period,format,nullptr);
        }
        check(hr,"InitializeSharedAudioStream"); check(client->SetEventHandle(event.h),"audio event");
        check(client->GetBufferSize(&capacity),"endpoint buffer");
        REFERENCE_TIME latency{}; check(client->GetStreamLatency(&latency),"endpoint latency");
        std::fprintf(stderr,"engine: min=%u default=%u selected=%u frames (%.3f ms) buffer=%u stream_latency_ms=%.3f\n",
            minimum,normal,period,1000.*period/rate,capacity,latency/10000.);
    }
    void start() { check(client->Start(),"start endpoint"); started=true; }
};

constexpr wchar_t stop_name[]=L"Local\\EarPodsCapture.Stop";
std::atomic<HANDLE> console_stop{};
BOOL WINAPI console_handler(DWORD signal) {
    if(signal!=CTRL_C_EVENT && signal!=CTRL_BREAK_EVENT && signal!=CTRL_CLOSE_EVENT) return FALSE;
    if(const auto event=console_stop.load()) SetEvent(event);
    return TRUE;
}
struct StopSignal {
    Handle event;
    StopSignal() {
        event.h=CreateEventW(nullptr,TRUE,FALSE,stop_name);
        if(!event.h) throw std::runtime_error("cannot create stop event");
        if(GetLastError()==ERROR_ALREADY_EXISTS) throw std::runtime_error("capture already running");
        console_stop=event.h;
        if(!SetConsoleCtrlHandler(console_handler,TRUE)) {
            console_stop=nullptr;
            throw std::runtime_error("cannot register Ctrl+C handler");
        }
    }
    ~StopSignal() { SetConsoleCtrlHandler(console_handler,FALSE); console_stop=nullptr; }
};
struct AudioPriority {
    DWORD task_index{};
    HANDLE task=AvSetMmThreadCharacteristicsW(L"Pro Audio",&task_index);
    ~AudioPriority() { if(task) AvRevertMmThreadCharacteristics(task); }
};
std::uint64_t now_100ns() {
    LARGE_INTEGER counter,frequency;
    QueryPerformanceCounter(&counter); QueryPerformanceFrequency(&frequency);
    return static_cast<std::uint64_t>(double(counter.QuadPart)*1e7/double(frequency.QuadPart));
}

// Capture's synchronous consumer. Future DSP receives block.audio() here.
// No queuing, fixed-window accumulation, file writes, or logging in this callback.
struct CaptureStats {
    std::uint64_t frames{},blocks{},invalid{},clipped{};
    double power{},peak{};
    void consume(ep::AudioBlock& block) noexcept {
        for(const auto x:block.audio()) {
            const auto magnitude=std::abs(double(x));
            power+=double(x)*x; peak=std::max(peak,magnitude);
            if(magnitude>=1.) ++clipped;
        }
        frames+=block.frames; ++blocks;
    }
};

int capture(IMMDeviceEnumerator* enumerator,const ep::Config& config,double seconds,bool testing,
            std::vector<float>* recording=nullptr) {
    StopSignal stop;
    Endpoint capture;
    capture.init(enumerator,eCapture,wide(config.source.c_str()),config.sample_rate);
    Com<IAudioCaptureClient> input;
    check(capture.client->GetService(__uuidof(IAudioCaptureClient),reinterpret_cast<void**>(&input.p)),"capture service");
    ep::AudioBlock block;
    block.sample_rate=config.sample_rate;
    CaptureStats stats;
    std::uint64_t packets=0,discontinuities=0,startup_flags=0,timestamp_errors=0,position_gaps=0;
    std::uint64_t expected_position=0,timed_packets=0;
    bool expected_valid=false;
    double age_sum=0,age_max=0,copy_max_us=0;
    std::uint32_t packet_min=UINT32_MAX,packet_max=0;
    const auto target=seconds>0?static_cast<std::uint64_t>(std::llround(seconds*config.sample_rate)):0;
    const HANDLE events[]={stop.event.h,capture.event.h};
    std::fprintf(stderr,"capture: mono float32; max block=%u frames; reusable buffer=%zu bytes\n"
        "No application audio queue. Ctrl+C or 'earpods stop' ends capture.\n",config.block_frames,sizeof(block));
    if(recording) {
        if(recording->size()!=target) throw std::runtime_error("recording storage must be allocated before capture");
        std::fprintf(stderr,"Recording starts in 3 seconds. Speak for %.1f seconds.\n",seconds);
        std::fflush(stderr);
        if(WaitForSingleObject(stop.event.h,3000)==WAIT_OBJECT_0) return 1;
    }
    const auto started=GetTickCount64();
    AudioPriority priority;
    capture.start();
    bool done=false;
    while(!done) {
        const auto event=WaitForMultipleObjects(2,events,FALSE,2000);
        if(event==WAIT_OBJECT_0) break;
        if(event==WAIT_TIMEOUT) throw std::runtime_error("no microphone samples for two seconds");
        if(event!=WAIT_OBJECT_0+1) throw std::runtime_error("capture event wait failed");
        UINT32 available{};
        check(input->GetNextPacketSize(&available),"capture packet size");
        while(available && !done && WaitForSingleObject(stop.event.h,0)==WAIT_TIMEOUT) {
            BYTE* bytes{}; UINT32 frames{}; DWORD flags{}; UINT64 position{},timestamp{};
            check(input->GetBuffer(&bytes,&frames,&flags,&position,&timestamp),"capture buffer");
            if(!frames) break;
            const auto received=now_100ns();
            const bool valid_time=!(flags&AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR);
            if(flags&AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY) {
                if(packets) ++discontinuities; else ++startup_flags;
            }
            if(!valid_time) ++timestamp_errors;
            if(valid_time && expected_valid && position!=expected_position) ++position_gaps;
            expected_valid=valid_time;
            expected_position=position+frames;
            if(valid_time && received>=timestamp) {
                const double age_ms=double(received-timestamp)/10000.;
                age_sum+=age_ms; age_max=std::max(age_max,age_ms); ++timed_packets;
            }
            packet_min=std::min(packet_min,frames); packet_max=std::max(packet_max,frames); ++packets;
            // A device packet can be larger than a processing block. Split immediately;
            // never wait for a full block and never hold an endpoint buffer asynchronously.
            for(UINT32 offset=0;offset<frames && !done;offset+=block.frames) {
                auto count=std::min(config.block_frames,frames-offset);
                if(target) count=static_cast<UINT32>(std::min<std::uint64_t>(count,target-stats.frames));
                block.device_frame=position+offset;
                block.timestamp_valid=valid_time;
                block.captured_100ns=valid_time?timestamp+10000000ULL*offset/config.sample_rate:0;
                block.discontinuity=offset==0 && (flags&AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY);
                const bool silent=flags&AUDCLNT_BUFFERFLAGS_SILENT;
                const auto* samples=silent?nullptr:reinterpret_cast<const float*>(bytes)+static_cast<std::size_t>(offset)*capture.format->nChannels;
                const auto begin=now_100ns();
                stats.invalid+=block.fill(samples,count,capture.format->nChannels,silent);
                if(recording) std::copy(block.audio().begin(),block.audio().end(),recording->data()+stats.frames);
                stats.consume(block);
                copy_max_us=std::max(copy_max_us,double(now_100ns()-begin)/10.);
                if(target && stats.frames>=target) done=true;
            }
            check(input->ReleaseBuffer(frames),"release capture");
            check(input->GetNextPacketSize(&available),"next capture packet");
        }
        if(seconds>0 && GetTickCount64()-started>(seconds+3)*1000)
            throw std::runtime_error("capture did not deliver the requested frame count in time");
    }
    check(capture.client->Stop(),"stop capture"); capture.started=false;
    if(recording) recording->resize(static_cast<std::size_t>(stats.frames));
    const double rms=stats.frames?std::sqrt(stats.power/stats.frames):0;
    std::printf("frames=%llu blocks=%llu packets=%llu captured_seconds=%.3f packet_frames=%u..%u\n"
        "rms_dbfs=%.2f peak_dbfs=%.2f clipped_samples=%llu invalid_samples=%llu signal_detected=%s\n"
        "discontinuities=%llu position_gaps=%llu timestamp_errors=%llu startup_discontinuity_flags=%llu\n"
        "capture_first_sample_age_ms mean=%.3f max=%.3f measured_packets=%llu\n"
        "conversion_and_meter_max_us=%.3f application_queue_frames=0\n",
        static_cast<unsigned long long>(stats.frames),static_cast<unsigned long long>(stats.blocks),
        static_cast<unsigned long long>(packets),double(stats.frames)/config.sample_rate,packets?packet_min:0,packet_max,
        20*std::log10(std::max(rms,1e-12)),20*std::log10(std::max(stats.peak,1e-12)),
        static_cast<unsigned long long>(stats.clipped),static_cast<unsigned long long>(stats.invalid),rms>1e-6?"yes":"no",
        static_cast<unsigned long long>(discontinuities),static_cast<unsigned long long>(position_gaps),
        static_cast<unsigned long long>(timestamp_errors),static_cast<unsigned long long>(startup_flags),
        timed_packets?age_sum/timed_packets:0.,age_max,static_cast<unsigned long long>(timed_packets),copy_max_us);
    std::fflush(stdout);
    if(!stats.frames) return 1;
    return testing && (discontinuities || position_gaps || timestamp_errors || stats.invalid || (target && stats.frames!=target))?1:0;
}

// Voicemeeter's driver endpoints exist even when its mixer is stopped. Own the
// AUX -> B2 route for this session, then restore it. A pre-existing mixer stays
// running; a mixer started here is shut down after our audio endpoints close.
struct Voicemeeter {
    HMODULE dll{}; bool logged{},owned{};
    bool debug=GetEnvironmentVariableW(L"EARPODS_DEBUG_VM",nullptr,0)>0;
    std::filesystem::path folder;
    using Get=long(__stdcall*)(char*,float*);
    using Set=long(__stdcall*)(char*,float);
    using Text=long(__stdcall*)(char*,wchar_t*);
    using Action=long(__stdcall*)();
    Get get{}; Set set{}; Text text{}; Action dirty{},logout{};
    struct Change { std::string key; float before{}; };
    std::vector<Change> changes;
    template<class T> T function(const char* name) {
        const auto p=GetProcAddress(dll,name);
        if(!p) throw std::runtime_error(std::string("missing Voicemeeter API: ")+name);
        return reinterpret_cast<T>(p);
    }
    void assign(std::string key,float value) {
        float old{};
        if(get(key.data(),&old)!=0) throw std::runtime_error("cannot read Voicemeeter parameter: "+key);
        if(debug) std::fprintf(stderr,"VM snapshot %s=%.3f -> %.3f\n",key.c_str(),old,value);
        changes.push_back({key,old});
        if(set(key.data(),value)!=0) throw std::runtime_error("cannot set Voicemeeter parameter: "+key);
    }
    std::wstring clock_name() {
        wchar_t value[512]{}; char key[]="Bus[0].device.name";
        if(text(key,value)!=0) throw std::runtime_error("cannot read Voicemeeter clock device");
        return value;
    }
    explicit Voicemeeter(const ep::Config& config,HANDLE stop) {
        if(config.sink.find("Voicemeeter AUX Input")==std::string::npos) return;
        try {
            wchar_t program_files[32768]{};
            if(!GetEnvironmentVariableW(L"ProgramFiles(x86)",program_files,32768))
                throw std::runtime_error("cannot locate installed Voicemeeter");
            folder=std::filesystem::path(program_files)/L"VB/Voicemeeter";
            dll=LoadLibraryExW((folder/L"VoicemeeterRemote64.dll").c_str(),nullptr,LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR|LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            if(!dll) throw std::runtime_error("Voicemeeter Remote DLL is required for the configured AUX sink");
            const auto login=function<Action>("VBVMR_Login");
            logout=function<Action>("VBVMR_Logout"); dirty=function<Action>("VBVMR_IsParametersDirty");
            get=function<Get>("VBVMR_GetParameterFloat"); set=function<Set>("VBVMR_SetParameterFloat");
            text=function<Text>("VBVMR_GetParameterStringW");
            const auto state=login();
            if(state<0) throw std::runtime_error("cannot connect to Voicemeeter");
            logged=true;
            if(state==1) {
                STARTUPINFOW startup{}; startup.cb=sizeof(startup);
                startup.dwFlags=STARTF_USESHOWWINDOW; startup.wShowWindow=SW_SHOWMINNOACTIVE;
                PROCESS_INFORMATION process{};
                const auto executable=folder/L"voicemeeterpro_x64.exe";
                if(!CreateProcessW(executable.c_str(),nullptr,nullptr,nullptr,FALSE,0,nullptr,folder.c_str(),&startup,&process))
                    throw std::runtime_error("cannot start installed Voicemeeter Banana minimized");
                CloseHandle(process.hThread); CloseHandle(process.hProcess); owned=true;
                std::fprintf(stderr,"Started Voicemeeter Banana minimized.\n");
            }
            const auto deadline=GetTickCount64()+10000;
            while(dirty()<0) {
                if(GetTickCount64()>=deadline) throw std::runtime_error("Voicemeeter startup timed out");
                if(WaitForSingleObject(stop,50)==WAIT_OBJECT_0) throw std::runtime_error("live startup stopped");
            }
            for(int i=0;i<5;++i) {
                dirty();
                if(WaitForSingleObject(stop,50)==WAIT_OBJECT_0) throw std::runtime_error("live startup stopped");
            }
            if(owned && !clock_name().empty()) {
                // A dedicated mixer needs only its internal clock. A remembered
                // WDM output would otherwise lock headphones against other apps.
                using SetText=long(__stdcall*)(char*,wchar_t*);
                const auto set_text=function<SetText>("VBVMR_SetParameterStringW");
                char key[]="Bus[0].Device.wdm"; wchar_t none[]=L"";
                if(set_text(key,none)!=0) throw std::runtime_error("cannot select Voicemeeter's internal clock");
                const auto ready=GetTickCount64()+5000;
                while(!clock_name().empty()) {
                    dirty();
                    if(GetTickCount64()>=ready) throw std::runtime_error("Voicemeeter did not release its physical output");
                    if(WaitForSingleObject(stop,50)==WAIT_OBJECT_0) throw std::runtime_error("live startup stopped");
                }
            }
            long type{}; const auto get_type=function<long(__stdcall*)(long*)>("VBVMR_GetVoicemeeterType");
            if(get_type(&type)!=0 || (type!=2 && type!=3))
                throw std::runtime_error("AUX -> B2 requires Voicemeeter Banana or Potato");
            const int strip=type==2?4:6;
            const auto prefix="Strip["+std::to_string(strip)+"].";
            const int physical=type==2?3:5;
            for(int bus=1;bus<=physical;++bus) assign(prefix+"A"+std::to_string(bus),0);
            assign(prefix+"B1",0);
            if(type==3) assign(prefix+"B3",0);
            assign(prefix+"B2",1); assign(prefix+"Mute",0); assign(prefix+"Gain",0);
            const auto bus="Bus["+std::to_string(type==2?4:6)+"].";
            assign(bus+"Mute",0); assign(bus+"Gain",0);
            if(clock_name().empty())
                std::fprintf(stderr,"Voicemeeter uses its internal clock; EarPods playback stays available to Windows.\n");
            // Remote writes are asynchronous. Let routing and any clock restart
            // settle before opening the low-period audio endpoints.
            if(WaitForSingleObject(stop,500)==WAIT_OBJECT_0) throw std::runtime_error("live startup stopped");
            dirty();
            std::fprintf(stderr,"Voicemeeter AUX -> B2; select 'Voicemeeter Out B2' as your microphone. Routing is restored on exit.\n");
        } catch(...) { close(); throw; }
    }
    void close() noexcept {
        if(logged) {
            if(dirty) dirty();
            for(auto i=changes.rbegin();i!=changes.rend();++i) {
                // These AUX/B2 controls are owned for the session. Restore the
                // captured values through the typed API, including bool fields;
                // do not mix device strings into a numeric script transaction.
                if(set) {
                    const auto result=set(i->key.data(),i->before);
                    if(debug) std::fprintf(stderr,"VM restore %s=%.3f result=%ld\n",i->key.c_str(),i->before,result);
                }
                // IsParametersDirty pumps the remote client's pending writes;
                // setter success alone does not mean the mixer applied them.
                if(dirty) dirty();
                Sleep(50);
            }
            for(int attempt=0;attempt<20 && !changes.empty();++attempt) {
                if(dirty) dirty();
                Sleep(50);
                bool restored=true;
                for(auto& change:changes) {
                    float current{};
                    restored=restored && get && get(change.key.data(),&current)==0 && current==change.before;
                }
                if(restored) break;
                if(attempt==19) std::fprintf(stderr,"Voicemeeter did not acknowledge all restored routing values.\n");
            }
            if(owned && set) {
                char key[]="Command.Shutdown"; set(key,1);
                for(int i=0;i<20;++i) { Sleep(100); if(dirty && dirty()<0) break; }
            }
            if(logout) logout(); logged=false;
        }
        if(dll) { FreeLibrary(dll); dll=nullptr; }
    }
    ~Voicemeeter() { close(); }
};

// One consumer in the Windows I/O loop and one producer in the GPU worker.
// Shared-mode render lets normal Windows audio play on the same headphones.
struct LiveOutput {
    Endpoint endpoint;
    Com<IAudioRenderClient> client;
    ep::AudioRing queue;
    UINT32 target{};
    std::uint64_t rendered{},underruns{};
    std::size_t maximum_queue{};
    double phase{},ratio{1};
    float a{},b{};
    void init(IMMDeviceEnumerator* enumerator,const std::wstring& device,UINT32 margin_ms) {
        target=768U+48U*margin_ms;
        try { endpoint.init(enumerator,eRender,device,48000); }
        catch(const std::exception& error) {
            throw std::runtime_error(std::string(error.what())+"; if this output is held by Voicemeeter A1, select no A1 device/internal clock for shared headphone playback");
        }
        check(endpoint.client->GetService(__uuidof(IAudioRenderClient),reinterpret_cast<void**>(&client.p)),"render service");
        if(endpoint.capacity+target+768>=4096) throw std::runtime_error("render buffer/margin exceeds harness capacity; reduce audio.buffer_ms");
    }
    float next() {
        float value{};
        if(!queue.pop(std::span(&value,1))) ++underruns;
        return value;
    }
    void fill(UINT32 frames) {
        BYTE* bytes{}; check(client->GetBuffer(frames,&bytes),"render buffer");
        auto* audio=reinterpret_cast<float*>(bytes);
        // Correct independent device-clock drift without accumulating latency.
        ratio=.995*ratio+.005*std::clamp(1.+(double(queue.size())-target)*.000002,.999,1.001);
        for(UINT32 i=0;i<frames;++i) {
            // Advance only when the next output sample actually needs input;
            // prefetching after the last sample can create a false underrun.
            while(phase>=1) { a=b; b=next(); phase-=1; }
            const auto value=static_cast<float>(a+(b-a)*phase);
            for(unsigned channel=0;channel<endpoint.format->nChannels;++channel) audio[i*endpoint.format->nChannels+channel]=value;
            phase+=ratio;
        }
        check(client->ReleaseBuffer(frames,0),"release render buffer"); rendered+=frames;
    }
    void pump() {
        maximum_queue=std::max(maximum_queue,queue.size());
        if(!endpoint.started && queue.size()>=endpoint.capacity+target) {
            a=next(); b=next(); fill(endpoint.capacity); endpoint.start();
        } else if(endpoint.started) {
            UINT32 padding{}; check(endpoint.client->GetCurrentPadding(&padding),"render padding");
            if(endpoint.capacity>padding) fill(endpoint.capacity-padding);
        }
    }
};

// Event-driven Windows audio owns the endpoints. A bounded SPSC pair separates
// device deadlines from GPU work; the worker never holds a WASAPI buffer.
int live(IMMDeviceEnumerator* enumerator,const ep::Config& config,const std::filesystem::path& project,double seconds,bool monitoring) {
    if(config.sample_rate!=48000) throw std::runtime_error("Stream.FM live requires 48000 Hz capture/render");
    ep::require_validated_engine(project);
    StopSignal stop;
    Voicemeeter route(config,stop.event.h);
    ep::GpuModel model(project); // Load, allocate, warm up and capture graphs before audio starts.
    Endpoint capture;
    capture.init(enumerator,eCapture,wide(config.source.c_str()),48000);
    LiveOutput output,monitor;
    output.init(enumerator,wide(config.sink.c_str()),config.buffer_ms);
    // Capture arrives in hardware packets, so consecutive model outputs can be
    // separated by one extra capture period even with on-time GPU execution.
    if(monitoring) monitor.init(enumerator,wide(config.source.c_str()),config.buffer_ms+(capture.period+47)/48);
    Com<IAudioCaptureClient> input;
    check(capture.client->GetService(__uuidof(IAudioCaptureClient),reinterpret_cast<void**>(&input.p)),"capture service");
    ep::AudioRing incoming;
    Handle work_event{CreateEventW(nullptr,FALSE,FALSE,nullptr)};
    std::exception_ptr worker_error;
    std::atomic<std::uint64_t> model_frames{};
    std::array<std::uint64_t,1000> histogram{};
    double inference_sum=0,inference_max=0; std::uint64_t missed_deadlines=0;
    ep::Dsp dsp(config);
    std::array<float,128> processed{}; std::size_t processed_used=0;
    std::mt19937 rng(0); std::normal_distribution<float> normal(0,std::sqrt(.5f));
    ep::StreamFm::Frame noise{};
    ep::StreamFm pipeline([&](const auto& features,auto& restored) {
        for(auto& value:noise) value=normal(rng);
        const auto begin=now_100ns(); model.run(features,noise,restored);
        const double ms=(now_100ns()-begin)/10000.;
        inference_sum+=ms; inference_max=std::max(inference_max,ms);
        if(ms>=16) ++missed_deadlines;
        ++histogram[std::min<std::size_t>(histogram.size()-1,static_cast<std::size_t>(ms*10))];
        ++model_frames;
    },[&](float sample) {
        processed[processed_used++]=sample;
        if(processed_used==processed.size()) {
            dsp.process(processed);
            if(dsp.invalid_samples()) throw std::runtime_error("invalid DSP output; live stream stopped");
            if(!output.queue.push(processed)) throw std::runtime_error("render queue overflow; live stream stopped instead of adding latency");
            if(monitoring && !monitor.queue.push(processed)) throw std::runtime_error("monitor queue overflow; live stream stopped instead of adding latency");
            processed_used=0;
        }
    });
    std::jthread worker([&](std::stop_token token) {
        try {
            model.attach_thread(); AudioPriority priority;
            std::array<float,128> samples{};
            const HANDLE events[]={stop.event.h,work_event.h};
            while(!token.stop_requested() && WaitForSingleObject(stop.event.h,0)==WAIT_TIMEOUT) {
                if(const auto count=incoming.pop(samples)) pipeline.push(std::span(samples.data(),count));
                else if(WaitForMultipleObjects(2,events,FALSE,100)==WAIT_FAILED) throw std::runtime_error("GPU worker event wait failed");
            }
        } catch(...) { worker_error=std::current_exception(); SetEvent(stop.event.h); }
    });
    std::uint64_t captured=0,discontinuities=0;
    ep::AudioBlock block;
    const auto started=GetTickCount64();
    std::fprintf(stderr,"live: EarPods -> 48/16 kHz -> predgen (5 steps) -> 16/48 kHz -> saved DSP -> %s\n"
        "Audio stays in Windows. Ctrl+C or 'earpods stop' ends the stream.\n",config.sink.c_str());
    if(monitoring) std::fprintf(stderr,"Headphone monitor: shared EarPods output; uses Windows playback volume.\n");
    try {
        AudioPriority priority; capture.start();
        const HANDLE events[]={stop.event.h,capture.event.h,output.endpoint.event.h,monitor.endpoint.event.h};
        while(WaitForSingleObject(stop.event.h,0)==WAIT_TIMEOUT) {
            const auto event=WaitForMultipleObjects(monitoring?4:3,events,FALSE,1000);
            if(event==WAIT_OBJECT_0) break;
            if(event==WAIT_FAILED || event==WAIT_TIMEOUT) throw std::runtime_error("live audio event timeout/failure");
            UINT32 available{}; check(input->GetNextPacketSize(&available),"capture packet size");
            while(available) {
                BYTE* bytes{}; UINT32 frames{}; DWORD flags{}; UINT64 position{},timestamp{};
                check(input->GetBuffer(&bytes,&frames,&flags,&position,&timestamp),"capture buffer");
                if(!frames) break;
                if((flags&AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY) && captured) ++discontinuities;
                bool queued=true;
                for(UINT32 offset=0;offset<frames;) {
                    const auto count=std::min(config.block_frames,frames-offset);
                    const bool silent=flags&AUDCLNT_BUFFERFLAGS_SILENT;
                    const auto* samples=silent?nullptr:reinterpret_cast<const float*>(bytes)+offset*capture.format->nChannels;
                    const auto invalid=block.fill(samples,count,capture.format->nChannels,silent);
                    if(invalid) queued=false;
                    queued=queued && incoming.push(block.audio()); offset+=count;
                }
                captured+=frames; check(input->ReleaseBuffer(frames),"release capture buffer");
                if(!queued) throw std::runtime_error("capture queue overflow: model cannot keep up; no unbounded buffering");
                SetEvent(work_event.h);
                check(input->GetNextPacketSize(&available),"next capture packet");
            }
            output.pump();
            if(monitoring) monitor.pump();
            if(seconds>0 && GetTickCount64()-started>=static_cast<ULONGLONG>(seconds*1000)) break;
        }
        SetEvent(stop.event.h); worker.request_stop(); SetEvent(work_event.h); worker.join();
        if(worker_error) std::rethrow_exception(worker_error);
    } catch(...) { SetEvent(stop.event.h); worker.request_stop(); SetEvent(work_event.h); if(worker.joinable()) worker.join(); throw; }
    const auto frames=model_frames.load();
    auto percentile=[&](double fraction) {
        std::uint64_t count=0; for(std::size_t i=0;i<histogram.size();++i) { count+=histogram[i]; if(count>=frames*fraction) return (i+1)*.1; }
        return inference_max;
    };
    std::printf("live captured_frames=%llu rendered_frames=%llu model_frames=%llu\n"
        "inference_ms mean=%.3f p95<=%.3f p99<=%.3f max=%.3f over_16ms=%llu\n"
        "render_underrun_samples=%llu capture_discontinuities=%llu max_render_queue_frames=%zu clock_ratio=%.7f\n"
        "GPU time excludes resampling, windowing, DSP and device buffers; this is not total microphone latency.\n",
        static_cast<unsigned long long>(captured),static_cast<unsigned long long>(output.rendered),static_cast<unsigned long long>(frames),
        frames?inference_sum/frames:0.,percentile(.95),percentile(.99),inference_max,static_cast<unsigned long long>(missed_deadlines),
        static_cast<unsigned long long>(output.underruns),static_cast<unsigned long long>(discontinuities),output.maximum_queue,output.ratio);
    if(monitoring) std::printf("headphone_monitor shared=true rendered_frames=%llu underrun_samples=%llu max_queue_frames=%zu clock_ratio=%.7f\n",
        static_cast<unsigned long long>(monitor.rendered),static_cast<unsigned long long>(monitor.underruns),monitor.maximum_queue,monitor.ratio);
    return !output.endpoint.started || output.underruns || discontinuities || (monitoring && (!monitor.endpoint.started || monitor.underruns))?1:0;
}

// Small PCM16 WAV export, used only after microphone capture has stopped.
void write_wav(const std::filesystem::path& path,std::span<const float> samples,std::uint32_t rate) {
    Handle file{CreateFileW(path.c_str(),GENERIC_WRITE,FILE_SHARE_READ,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr)};
    if(file.h==INVALID_HANDLE_VALUE) throw std::runtime_error("cannot create WAV (existing files are preserved)");
    auto write=[&](const void* data,DWORD size) {
        DWORD written{};
        if(!WriteFile(file.h,data,size,&written,nullptr) || written!=size) throw std::runtime_error("WAV write failed");
    };
    const std::uint32_t bytes=static_cast<std::uint32_t>(samples.size()*2);
    const struct {
        char riff[4]; std::uint32_t size; char wave[4],fmt[4]; std::uint32_t fmt_size;
        std::uint16_t format,channels; std::uint32_t rate,byte_rate;
        std::uint16_t alignment,bits; char data[4]; std::uint32_t bytes;
    } header{{'R','I','F','F'},36+bytes,{'W','A','V','E'},{'f','m','t',' '},16,1,1,rate,rate*2,2,16,{'d','a','t','a'},bytes};
    static_assert(sizeof(header)==44);
    write(&header,sizeof(header));
    std::array<std::int16_t,4096> pcm{};
    for(std::size_t offset=0;offset<samples.size();offset+=pcm.size()) {
        const auto count=std::min(pcm.size(),samples.size()-offset);
        for(std::size_t i=0;i<count;++i)
            pcm[i]=static_cast<std::int16_t>(std::clamp(std::lround(double(samples[offset+i])*32768.),-32768L,32767L));
        write(pcm.data(),static_cast<DWORD>(count*sizeof(pcm[0])));
    }
}

void export_recording(const ep::Config& config,const std::filesystem::path& directory,const std::vector<float>& original) {
    ep::Dsp dsp(config);
    const auto delay=dsp.latency_samples();
    std::vector<float> processed(original.size()+delay,0.f);
    std::copy(original.begin(),original.end(),processed.begin());
    for(std::size_t offset=0;offset<processed.size();offset+=config.block_frames)
        dsp.process(std::span(processed.data()+offset,std::min<std::size_t>(config.block_frames,processed.size()-offset)));
    if(dsp.invalid_samples()) throw std::runtime_error("invalid DSP samples; recording export aborted");
    // Remove the limiter's 1 ms delay and flush the final samples for aligned A/B.
    write_wav(directory/L"original.wav",original,config.sample_rate);
    write_wav(directory/L"dsp.wav",std::span(processed.data()+delay,original.size()),config.sample_rate);
    std::printf("Saved %s\nSaved %s\n",utf8((directory/L"original.wav").c_str()).c_str(),
        utf8((directory/L"dsp.wav").c_str()).c_str());
}

int control(bool stopping) {
    Handle event{OpenEventW(stopping?EVENT_MODIFY_STATE:SYNCHRONIZE,FALSE,stop_name)};
    if(!event.h) {
        if(GetLastError()!=ERROR_FILE_NOT_FOUND) throw std::runtime_error("cannot open capture control event");
        std::puts("stopped"); return 0;
    }
    if(stopping) {
        if(!SetEvent(event.h)) throw std::runtime_error("cannot signal capture stop");
        std::puts("stopping");
    } else std::puts(WaitForSingleObject(event.h,0)==WAIT_OBJECT_0?"stopping":"running");
    return 0;
}
int devices(IMMDeviceEnumerator* enumerator) {
    for(const auto flow:{eCapture,eRender}) {
        Com<IMMDeviceCollection> all; check(enumerator->EnumAudioEndpoints(flow,DEVICE_STATE_ACTIVE,&all.p),"endpoints");
        UINT n{}; check(all->GetCount(&n),"count");
        for(UINT i=0;i<n;++i) {
            Com<IMMDevice> d; check(all->Item(i,&d.p),"device");
            Com<IAudioClient> client; check(d->Activate(__uuidof(IAudioClient),CLSCTX_ALL,nullptr,reinterpret_cast<void**>(&client.p)),"audio client");
            WAVEFORMATEX* f{}; check(client->GetMixFormat(&f),"mix format");
            std::printf("%s | %s | %lu Hz %u channels %u bits\n",flow==eCapture?"capture":"render",utf8(name(d.p).c_str()).c_str(),static_cast<unsigned long>(f->nSamplesPerSec),f->nChannels,f->wBitsPerSample);
            CoTaskMemFree(f);
        }
    }
    return 0;
}

}
int wmain(int argc,wchar_t** argv) {
    bool com_initialized=false;
    int result=1;
    try {
        const std::wstring command=argc>1?argv[1]:L"help";
        if(command==L"help" || command==L"--help" || command==L"-h") {
            std::puts("earpods devices                     list Windows audio devices\n"
                "earpods test [--seconds N]           capture test; default 5 seconds\n"
                "earpods start [--seconds N]          capture until Ctrl+C or stop\n"
                "earpods live [--seconds N]           live GPU cleanup + DSP to configured sink\n"
                "earpods live --monitor               also hear processed voice in EarPods\n"
                "earpods engine build [mixed|fp32]    build the Windows TensorRT engine\n"
                "earpods engine verify               parity check + GPU frame timings\n"
                "earpods record [--seconds N]         original + DSP WAVs; default 5 seconds\n"
                "earpods stop | status               Windows-side process control\n"
                "earpods config --check              validate the project TOML\n"
                "Use --config WINDOWS_PATH to override the project TOML.\n"
                "record saves original.wav and dsp.wav in the project's recordings directory.\n"
                "start/test capture only; live connects TensorRT + DSP + virtual microphone.");
            return 0;
        }
        if(command==L"stop" || command==L"status") {
            if(argc!=2) throw std::runtime_error("stop/status take no arguments");
            return control(command==L"stop");
        }
        if(command==L"engine") {
            const std::filesystem::path project=std::filesystem::path(EARPODS_CONFIG_PATH).parent_path();
            if(argc==3 && std::wstring(argv[2])==L"verify") return ep::verify_engine(project);
            if((argc==3 || argc==4) && std::wstring(argv[2])==L"build") {
                const auto precision=argc==4?utf8(argv[3]):"mixed";
                if(precision!="mixed" && precision!="fp32" && precision!="fp16") throw std::runtime_error("precision must be mixed, fp32 or fp16");
                ep::build_engine(project,precision.c_str()); return 0;
            }
            throw std::runtime_error("use engine build [mixed|fp32|fp16] or engine verify");
        }
        if(command!=L"start" && command!=L"test" && command!=L"record" && command!=L"devices" &&
            command!=L"--devices" && command!=L"config" && command!=L"live") throw std::runtime_error("unknown command; use --help");
        std::filesystem::path config_path(EARPODS_CONFIG_PATH);
        double seconds=(command==L"test" || command==L"record")?5.:0.;
        bool have_seconds=false,have_config=false,have_check=false,monitoring=false;
        for(int i=2;i<argc;++i) {
            const std::wstring option=argv[i];
            if(option==L"--config" && !have_config && i+1<argc) {
                config_path=argv[++i]; have_config=true;
            } else if(option==L"--seconds" && !have_seconds && i+1<argc && (command==L"test" || command==L"start" || command==L"record" || command==L"live")) {
                const std::wstring value=argv[++i]; std::size_t consumed=0;
                seconds=std::stod(value,&consumed);
                if(consumed!=value.size() || !std::isfinite(seconds) || seconds<.01 || seconds>3600)
                    throw std::runtime_error("seconds must be in [0.01,3600]");
                have_seconds=true;
            } else if(option==L"--monitor" && command==L"live" && !monitoring) monitoring=true;
            else if(option==L"--check" && command==L"config" && !have_check) have_check=true;
            else throw std::runtime_error("unknown or incomplete option; use --help");
        }
        if(command==L"config") {
            if(!have_check) throw std::runtime_error("use config --check");
            ep::load_config(config_path);
            std::printf("valid: %s\n",utf8(config_path.c_str()).c_str()); return 0;
        }
        check(CoInitializeEx(nullptr,COINIT_MULTITHREADED),"initialize Windows COM");
        com_initialized=true;
        Com<IMMDeviceEnumerator> enumerator;
        check(CoCreateInstance(__uuidof(MMDeviceEnumerator),nullptr,CLSCTX_ALL,__uuidof(IMMDeviceEnumerator),reinterpret_cast<void**>(&enumerator.p)),"Windows audio enumerator");
        if(command==L"devices" || command==L"--devices") result=devices(enumerator.p);
        else if(command==L"record") {
            if(seconds>30) throw std::runtime_error("record is limited to 30 seconds to keep memory bounded");
            const auto config=ep::load_config(config_path);
            if(!config.dsp.enabled) throw std::runtime_error("record comparison requires dsp.enabled=true");
            // Keep UNC paths intact: MinGW 10's filesystem::absolute can duplicate
            // the WSL server/share. The config path already identifies its parent.
            const auto directory=config_path.parent_path()/L"recordings";
            if(std::filesystem::exists(directory/L"original.wav") || std::filesystem::exists(directory/L"dsp.wav"))
                throw std::runtime_error("recordings/original.wav or dsp.wav already exists; move them before recording again");
            if(!CreateDirectoryW(directory.c_str(),nullptr) && GetLastError()!=ERROR_ALREADY_EXISTS)
                throw std::runtime_error("cannot create the recordings directory beside the TOML");
            const auto attributes=GetFileAttributesW(directory.c_str());
            if(attributes==INVALID_FILE_ATTRIBUTES || !(attributes&FILE_ATTRIBUTE_DIRECTORY))
                throw std::runtime_error("recordings destination is not a directory");
            std::fprintf(stderr,"Saving in %s\n",utf8(directory.c_str()).c_str());
            std::vector<float> original(static_cast<std::size_t>(std::llround(seconds*config.sample_rate)));
            result=capture(enumerator.p,config,seconds,true,&original);
            if(result==0) export_recording(config,directory,original);
        }
        else if(command==L"live") result=live(enumerator.p,ep::load_config(config_path),config_path.parent_path(),seconds,monitoring);
        else result=capture(enumerator.p,ep::load_config(config_path),seconds,command==L"test");
    } catch(const std::exception& e) { std::fprintf(stderr,"earpods Windows I/O: %s\n",e.what()); result=1; }
    if(com_initialized) CoUninitialize();
    return result;
}
