#pragma once
#include <filesystem>
#include <memory>
#include <span>

namespace ep {
// Fixed-shape TensorRT contract: features/noise -> restored, with state_NNN ->
// next_NNN histories. Another architecture can export the same naming contract.
// Weights, workspaces, host buffers and both state banks stay resident until exit.
class GpuModel {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    explicit GpuModel(const std::filesystem::path& project);
    ~GpuModel();
    void attach_thread();
    void reset();
    void run(std::span<const float> features,std::span<const float> noise,std::span<float> output);
};
void build_engine(const std::filesystem::path& project,const char* precision);
int verify_engine(const std::filesystem::path& project);
void require_validated_engine(const std::filesystem::path& project);
}
