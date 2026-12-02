// Built with Microsoft's C++ ABI: NVIDIA's Windows SDK is not MinGW ABI compatible.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wincrypt.h>
#include <cuda.h>
#include <NvInfer.h>
#include <NvOnnxParser.h>
#include "gpu.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <regex>

namespace ep {
namespace {
using namespace nvinfer1;
void require(bool good,const char* why) { if(!good) throw std::runtime_error(why); }
struct Logger:ILogger {
    void log(Severity severity,const char* text) noexcept override {
        if(severity<=Severity::kWARNING) std::fprintf(stderr,"TensorRT: %s\n",text);
    }
};
Logger logger;
std::vector<char> read(const std::filesystem::path& path) {
    std::ifstream file(path,std::ios::binary|std::ios::ate);
    require(bool(file),"cannot read model artifact"); const auto size=file.tellg();
    require(size>0 && size<2LL*1024*1024*1024,"invalid model artifact size");
    std::vector<char> bytes(static_cast<std::size_t>(size)); file.seekg(0); file.read(bytes.data(),size);
    require(bool(file),"truncated model artifact"); return bytes;
}
void write(const std::filesystem::path& path,const void* bytes,std::size_t size) {
    const auto temp=std::filesystem::path(path.wstring()+L".tmp");
    { std::ofstream file(temp,std::ios::binary); file.write(static_cast<const char*>(bytes),size);
      require(bool(file),"cannot write model artifact"); }
    require(MoveFileExW(temp.c_str(),path.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH),"cannot replace model artifact");
}
std::array<BYTE,32> digest(const std::filesystem::path& path) {
    HCRYPTPROV provider{}; HCRYPTHASH hash{};
    require(CryptAcquireContextW(&provider,nullptr,nullptr,PROV_RSA_AES,CRYPT_VERIFYCONTEXT),"SHA256 provider");
    if(!CryptCreateHash(provider,CALG_SHA_256,0,0,&hash)) { CryptReleaseContext(provider,0); throw std::runtime_error("SHA256 hash"); }
    std::ifstream file(path,std::ios::binary); std::array<char,65536> buffer{}; bool good=bool(file);
    while(file) { file.read(buffer.data(),buffer.size()); good=good && CryptHashData(hash,reinterpret_cast<BYTE*>(buffer.data()),static_cast<DWORD>(file.gcount()),0); }
    std::array<BYTE,32> result{}; DWORD size=32;
    good=good && file.eof() && CryptGetHashParam(hash,HP_HASHVAL,result.data(),&size,0);
    CryptDestroyHash(hash); CryptReleaseContext(provider,0); require(good,"cannot hash engine"); return result;
}
struct Libraries {
    DLL_DIRECTORY_COOKIE directory{};
    std::vector<HMODULE> modules;
    explicit Libraries(const std::filesystem::path& root) {
        require(SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS),"cannot configure GPU DLL search");
        const auto lib=root/L".vendor/tensorrt-windows/lib";
        directory=AddDllDirectory(lib.c_str()); require(directory,"cannot add TensorRT DLL directory");
    }
    ~Libraries() { for(auto i=modules.rbegin();i!=modules.rend();++i) FreeLibrary(*i); if(directory) RemoveDllDirectory(directory); }
    HMODULE load(const wchar_t* name) {
        const auto module=LoadLibraryExW(name,nullptr,LOAD_LIBRARY_SEARCH_DEFAULT_DIRS|LOAD_LIBRARY_SEARCH_USER_DIRS);
        if(!module) { char text[180]; std::snprintf(text,sizeof(text),"cannot load Windows GPU DLL (Win32 error %lu)",GetLastError()); throw std::runtime_error(text); }
        modules.push_back(module); return module;
    }
    template<class T> static T symbol(HMODULE module,const char* name) {
        const auto p=GetProcAddress(module,name);
        if(!p) throw std::runtime_error(std::string("missing GPU symbol: ")+name);
        return reinterpret_cast<T>(p);
    }
};
struct Cuda {
    HMODULE dll{}; CUcontext context{}; CUdevice device{};
#define FN(name) decltype(&name) name##_{nullptr}
    FN(cuInit); FN(cuDeviceGet); FN(cuDevicePrimaryCtxRetain); FN(cuDevicePrimaryCtxRelease);
    FN(cuCtxSetCurrent); FN(cuMemAlloc); FN(cuMemFree); FN(cuMemsetD8Async);
    FN(cuMemHostAlloc); FN(cuMemFreeHost); FN(cuMemcpyHtoDAsync); FN(cuMemcpyDtoHAsync);
    FN(cuStreamCreate); FN(cuStreamDestroy); FN(cuStreamSynchronize); FN(cuGetErrorString);
    FN(cuStreamBeginCapture); FN(cuStreamEndCapture); FN(cuGraphInstantiateWithFlags);
    FN(cuGraphDestroy); FN(cuGraphExecDestroy); FN(cuGraphLaunch); FN(cuDeviceGetName);
#undef FN
    explicit Cuda(Libraries& libs) {
        dll=libs.load(L"nvcuda.dll");
#define LOAD(name,exported) name##_=Libraries::symbol<decltype(name##_)>(dll,exported)
        LOAD(cuInit,"cuInit"); LOAD(cuDeviceGet,"cuDeviceGet"); LOAD(cuDevicePrimaryCtxRetain,"cuDevicePrimaryCtxRetain");
        LOAD(cuDevicePrimaryCtxRelease,"cuDevicePrimaryCtxRelease_v2"); LOAD(cuCtxSetCurrent,"cuCtxSetCurrent");
        LOAD(cuMemAlloc,"cuMemAlloc_v2"); LOAD(cuMemFree,"cuMemFree_v2"); LOAD(cuMemsetD8Async,"cuMemsetD8Async");
        LOAD(cuMemHostAlloc,"cuMemHostAlloc"); LOAD(cuMemFreeHost,"cuMemFreeHost");
        LOAD(cuMemcpyHtoDAsync,"cuMemcpyHtoDAsync_v2"); LOAD(cuMemcpyDtoHAsync,"cuMemcpyDtoHAsync_v2");
        LOAD(cuStreamCreate,"cuStreamCreate"); LOAD(cuStreamDestroy,"cuStreamDestroy_v2"); LOAD(cuStreamSynchronize,"cuStreamSynchronize");
        LOAD(cuGetErrorString,"cuGetErrorString"); LOAD(cuStreamBeginCapture,"cuStreamBeginCapture_v2");
        LOAD(cuStreamEndCapture,"cuStreamEndCapture"); LOAD(cuGraphInstantiateWithFlags,"cuGraphInstantiateWithFlags");
        LOAD(cuGraphDestroy,"cuGraphDestroy"); LOAD(cuGraphExecDestroy,"cuGraphExecDestroy"); LOAD(cuGraphLaunch,"cuGraphLaunch");
        LOAD(cuDeviceGetName,"cuDeviceGetName");
#undef LOAD
        check(cuInit_(0)); check(cuDeviceGet_(&device,0)); check(cuDevicePrimaryCtxRetain_(&context,device));
        check(cuCtxSetCurrent_(context));
        char name[256]{}; check(cuDeviceGetName_(name,256,device)); std::fprintf(stderr,"GPU: %s\n",name);
    }
    ~Cuda() { if(context) cuDevicePrimaryCtxRelease_(device); }
    void check(CUresult result) {
        if(result!=CUDA_SUCCESS) { const char* text="unknown CUDA error"; cuGetErrorString_(result,&text); throw std::runtime_error(text); }
    }
};
std::filesystem::path plan(const std::filesystem::path& root) { return root/L".cache/engines/predgen/model-windows.plan"; }
using Factory=void* (*)(void*,int32_t);
}

struct GpuModel::Impl {
    Libraries libs;
    Cuda cuda;
    std::unique_ptr<IRuntime> runtime;
    std::unique_ptr<ICudaEngine> engine;
    std::array<std::unique_ptr<IExecutionContext>,2> contexts;
    CUstream stream{};
    CUdeviceptr memory{};
    float* host{};
    std::array<CUgraphExec,2> graphs{};
    struct Tensor { std::string name; std::size_t bytes{},offset{}; };
    std::vector<Tensor> tensors;
    std::map<std::string,std::size_t> offsets;
    std::size_t total{},state_bytes{},bank_base{};
    unsigned bank{};
    explicit Impl(const std::filesystem::path& root):libs(root),cuda(libs) {
        const auto dll=libs.load(L"nvinfer_10.dll");
        runtime.reset(static_cast<IRuntime*>(Libraries::symbol<Factory>(dll,"createInferRuntime_INTERNAL")(&logger,NV_TENSORRT_VERSION)));
        require(bool(runtime),"cannot create TensorRT runtime");
        const auto bytes=read(plan(root));
        engine.reset(runtime->deserializeCudaEngine(bytes.data(),bytes.size()));
        require(bool(engine),"cannot load engine; build it on this Windows GPU");
        // Allocate one aligned block for model I/O, followed by two history banks.
        for(int i=0;i<engine->getNbIOTensors();++i) {
            const std::string name=engine->getIOTensorName(i);
            require(engine->getTensorDataType(name.c_str())==DataType::kFLOAT,"runner requires float32 external tensors");
            const auto shape=engine->getTensorShape(name.c_str()); std::size_t count=1;
            for(int d=0;d<shape.nbDims;++d) { require(shape.d[d]>0,"runner requires fixed positive shapes"); count*=shape.d[d]; }
            require(engine->getTensorLocation(name.c_str())==TensorLocation::kDEVICE,"runner requires GPU tensor locations");
            const auto size=(count*4+255)&~std::size_t(255);
            if(name.starts_with("next_")) continue;
            if(name.starts_with("state_")) { tensors.push_back({name,count*4,state_bytes}); state_bytes+=size; }
            else { require(name=="features" || name=="noise" || name=="restored","unrecognized tensor; adapt the input/output contract");
                   require(count==512,"Stream.FM expects 512 feature elements"); offsets[name]=total; total+=size; }
        }
        require(offsets.size()==3,"missing features/noise/restored tensors");
        bank_base=total; total+=state_bytes*2;
        cuda.check(cuda.cuMemAlloc_(&memory,total)); cuda.check(cuda.cuStreamCreate_(&stream,CU_STREAM_NON_BLOCKING));
        cuda.check(cuda.cuMemHostAlloc_(reinterpret_cast<void**>(&host),3*512*4,0));
        for(unsigned b=0;b<2;++b) {
            contexts[b].reset(engine->createExecutionContext()); require(bool(contexts[b]),"cannot allocate TensorRT context");
            for(const auto& [name,offset]:offsets)
                require(contexts[b]->setTensorAddress(name.c_str(),reinterpret_cast<void*>(memory+offset)),"cannot bind model I/O");
            for(const auto& t:tensors) {
                const auto next="next_"+t.name.substr(6);
                const auto shape=engine->getTensorShape(next.c_str()); std::size_t count=shape.nbDims>=0?1:0;
                for(int d=0;d<shape.nbDims;++d) count*=shape.d[d];
                require(count*4==t.bytes,"state input/output shapes disagree");
                require(contexts[b]->setTensorAddress(t.name.c_str(),reinterpret_cast<void*>(memory+bank_base+b*state_bytes+t.offset)),"cannot bind history");
                require(contexts[b]->setTensorAddress(next.c_str(),reinterpret_cast<void*>(memory+bank_base+(1-b)*state_bytes+t.offset)),"cannot bind next history");
            }
        }
        cuda.check(cuda.cuMemsetD8Async_(memory,0,total,stream));
        for(auto& c:contexts) require(c->enqueueV3(stream),"warmup enqueue failed");
        cuda.check(cuda.cuStreamSynchronize_(stream));
        for(unsigned b=0;b<2;++b) {
            cuda.check(cuda.cuStreamBeginCapture_(stream,CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
            const bool queued=contexts[b]->enqueueV3(stream);
            CUgraph graph{}; const auto ended=cuda.cuStreamEndCapture_(stream,&graph);
            require(queued,"CUDA graph enqueue failed"); cuda.check(ended);
            const auto instantiated=cuda.cuGraphInstantiateWithFlags_(&graphs[b],graph,0);
            cuda.cuGraphDestroy_(graph); cuda.check(instantiated);
        }
        reset();
        std::fprintf(stderr,"resident I/O/history: %.1f MiB; %zu state tensors; two CUDA graphs\n",total/1048576.,tensors.size());
    }
    ~Impl() {
        cuda.cuCtxSetCurrent_(cuda.context);
        if(stream) cuda.cuStreamSynchronize_(stream);
        for(auto graph:graphs) if(graph) cuda.cuGraphExecDestroy_(graph);
        for(auto& c:contexts) c.reset();
        if(host) cuda.cuMemFreeHost_(host);
        if(memory) cuda.cuMemFree_(memory);
        if(stream) cuda.cuStreamDestroy_(stream);
    }
    void reset() { cuda.check(cuda.cuMemsetD8Async_(memory,0,total,stream)); cuda.check(cuda.cuStreamSynchronize_(stream)); bank=0; }
};
GpuModel::GpuModel(const std::filesystem::path& root):impl_(std::make_unique<Impl>(root)) {}
GpuModel::~GpuModel()=default;
void GpuModel::attach_thread() { impl_->cuda.check(impl_->cuda.cuCtxSetCurrent_(impl_->cuda.context)); }
void GpuModel::reset() { impl_->reset(); }
void GpuModel::run(std::span<const float> x,std::span<const float> noise,std::span<float> output) {
    require(x.size()==512 && noise.size()==512 && output.size()==512,"model feature size mismatch"); auto& p=*impl_;
    std::copy(x.begin(),x.end(),p.host); std::copy(noise.begin(),noise.end(),p.host+512);
    p.cuda.check(p.cuda.cuMemcpyHtoDAsync_(p.memory+p.offsets.at("features"),p.host,2048,p.stream));
    p.cuda.check(p.cuda.cuMemcpyHtoDAsync_(p.memory+p.offsets.at("noise"),p.host+512,2048,p.stream));
    p.cuda.check(p.cuda.cuGraphLaunch_(p.graphs[p.bank],p.stream));
    p.cuda.check(p.cuda.cuMemcpyDtoHAsync_(p.host+1024,p.memory+p.offsets.at("restored"),2048,p.stream));
    p.cuda.check(p.cuda.cuStreamSynchronize_(p.stream)); p.bank=1-p.bank;
    std::copy(p.host+1024,p.host+1536,output.begin());
    for(const auto value:output) require(std::isfinite(value),"non-finite GPU audio; stream stopped");
}

void build_engine(const std::filesystem::path& root,const char* precision) {
    Libraries libs(root); Cuda cuda(libs); const auto dll=libs.load(L"nvinfer_10.dll");
    std::unique_ptr<IBuilder> builder(static_cast<IBuilder*>(Libraries::symbol<Factory>(dll,"createInferBuilder_INTERNAL")(&logger,NV_TENSORRT_VERSION)));
    require(bool(builder),"cannot create TensorRT builder");
    std::unique_ptr<INetworkDefinition> network(builder->createNetworkV2(0));
    const auto parser_dll=libs.load(L"nvonnxparser_10.dll");
    using ParserFactory=void* (*)(void*,void*,int);
    std::unique_ptr<nvonnxparser::IParser> parser(static_cast<nvonnxparser::IParser*>(Libraries::symbol<ParserFactory>(parser_dll,"createNvOnnxParser_INTERNAL")(network.get(),&logger,NV_ONNX_PARSER_VERSION)));
    require(bool(parser),"cannot create ONNX parser");
    const auto onnx=read(root/L".cache/engines/predgen/model.onnx");
    require(parser->parse(onnx.data(),onnx.size()),"cannot parse exported ONNX");
    std::unique_ptr<IBuilderConfig> config(builder->createBuilderConfig());
    config->setMemoryPoolLimit(MemoryPoolType::kWORKSPACE,1024ULL*1024*1024); config->setBuilderOptimizationLevel(3);
    if(std::strcmp(precision,"fp32")) {
        config->setFlag(BuilderFlag::kFP16);
        if(!std::strcmp(precision,"mixed")) {
            config->setFlag(BuilderFlag::kOBEY_PRECISION_CONSTRAINTS);
            const auto manifest_bytes=read(root/L".cache/engines/predgen/manifest.json");
            const std::string manifest(manifest_bytes.begin(),manifest_bytes.end());
            std::smatch match; std::vector<std::string> patterns{"CGroupNorm","/norm"};
            if(std::regex_search(manifest,match,std::regex("\"fp32_layer_patterns\"\\s*:\\s*\\[([^\\]]*)\\]"))) {
                patterns.clear(); const std::string list=match[1]; const std::regex item("\"([^\"\\\\]+)\"");
                for(std::sregex_iterator i(list.begin(),list.end(),item),end;i!=end;++i) patterns.push_back((*i)[1]);
                require(!patterns.empty(),"mixed precision requires normalization layer patterns");
            }
            for(int i=0;i<network->getNbLayers();++i) {
                auto* layer=network->getLayer(i); const auto type=layer->getType();
                const std::string name=layer->getName();
                const bool normalization=std::any_of(patterns.begin(),patterns.end(),[&](const auto& pattern){return name.find(pattern)!=std::string::npos;});
                if(type==LayerType::kREDUCE || type==LayerType::kNORMALIZATION || type==LayerType::kSOFTMAX ||
                   type==LayerType::kUNARY || (type==LayerType::kELEMENTWISE && normalization)) {
                    layer->setPrecision(DataType::kFLOAT);
                    for(int j=0;j<layer->getNbOutputs();++j) layer->setOutputType(j,DataType::kFLOAT);
                }
            }
        }
    } else config->clearFlag(BuilderFlag::kTF32);
    const auto cache_path=root/L".cache/engines/predgen/timing-windows.cache";
    std::vector<char> cached;
    if(std::filesystem::exists(cache_path)) cached=read(cache_path);
    std::unique_ptr<ITimingCache> cache(config->createTimingCache(cached.data(),cached.size()));
    require(bool(cache) && config->setTimingCache(*cache,false),"cannot attach Windows tactic timing cache");
    std::fprintf(stderr,"Building Windows %s engine; this can take several minutes.\n",precision);
    std::unique_ptr<IHostMemory> bytes(builder->buildSerializedNetwork(*network,*config));
    require(bool(bytes),"TensorRT engine build failed"); write(plan(root),bytes->data(),bytes->size());
    std::unique_ptr<IHostMemory> timing(config->getTimingCache()->serialize());
    if(timing) write(cache_path,timing->data(),timing->size());
    DeleteFileW((root/L".cache/engines/predgen/validated-windows.sha256").c_str());
    std::fprintf(stderr,"Saved Windows engine: %.1f MB; run engine verify before live.\n",bytes->size()/1e6);
}
void require_validated_engine(const std::filesystem::path& root) {
    const auto expected=read(root/L".cache/engines/predgen/validated-windows.sha256");
    const auto actual=digest(plan(root));
    require(expected.size()==actual.size() && !std::memcmp(expected.data(),actual.data(),actual.size()),"engine has not passed validation; run earpods engine verify");
}
int verify_engine(const std::filesystem::path& root) {
    const auto vectors=read(root/L".cache/engines/predgen/reference.bin");
    require(vectors.size()>=16 && !std::memcmp(vectors.data(),"EPV1",4),"invalid validation vectors; run tools/trt.py verify first");
    std::uint32_t frames{},elements{}; float tolerance{};
    std::memcpy(&frames,vectors.data()+4,4); std::memcpy(&elements,vectors.data()+8,4); std::memcpy(&tolerance,vectors.data()+12,4);
    require(frames>0 && elements==512 && tolerance>0 && tolerance<=.02 && vectors.size()==16+std::size_t(frames)*elements*12,"invalid validation vector size");
    GpuModel engine(root); std::array<float,512> x{},noise{},output{},expected{}; double error=0,power=0;
    std::vector<double> timings; timings.reserve(frames);
    for(unsigned i=0;i<frames;++i) {
        const auto* ptr=vectors.data()+16+i*512*12;
        std::memcpy(x.data(),ptr,2048); std::memcpy(noise.data(),ptr+2048,2048); std::memcpy(expected.data(),ptr+4096,2048);
        const auto start=std::chrono::steady_clock::now(); engine.run(x,noise,output);
        const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if(i>=10) timings.push_back(ms);
        for(unsigned j=0;j<512;++j) { error+=std::pow(double(output[j])-expected[j],2); power+=std::pow(double(expected[j]),2); }
    }
    const double relative=std::sqrt(error/std::max(power,1e-30));
    std::fprintf(stderr,"Windows feature relative RMS error=%.8g over %u frames\n",relative,frames);
    require(relative<=tolerance,"Windows engine accuracy failed; live mode remains disabled");
    std::sort(timings.begin(),timings.end()); require(!timings.empty(),"not enough timing samples");
    const auto percentile=[&](double p){return timings[std::min(timings.size()-1,std::size_t(p*(timings.size()-1)))];};
    engine.reset(); engine.run(x,noise,output); const auto first=output;
    engine.run(x,noise,output); engine.reset(); engine.run(x,noise,output);
    require(first==output,"engine state reset is not reproducible");
    const auto hash=digest(plan(root)); write(root/L".cache/engines/predgen/validated-windows.sha256",hash.data(),hash.size());
    char report[768]; const auto count=std::snprintf(report,sizeof(report),
        "{\n  \"platform\": \"Windows\",\n  \"frames\": %u,\n  \"feature_relative_rms_error\": %.9g,\n  \"reset_reproducible\": true,\n  \"median_ms\": %.5f,\n  \"p95_ms\": %.5f,\n  \"p99_ms\": %.5f,\n  \"max_ms\": %.5f,\n  \"over_16ms\": %zu,\n  \"scope\": \"pinned host transfers + CUDA graph, excludes audio transforms and devices\"\n}\n",
        frames,relative,percentile(.5),percentile(.95),percentile(.99),timings.back(),std::count_if(timings.begin(),timings.end(),[](double ms){return ms>=16;}));
    write(root/L".cache/engines/predgen/validation-windows.json",report,count); std::puts(report); return 0;
}
}
