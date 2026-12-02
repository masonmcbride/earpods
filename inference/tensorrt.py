"""Architecture-independent TensorRT build/runtime with persistent ping-pong state.

The manifest names the states. Engines and execution contexts own persistent GPU
allocations; two CUDA graphs alternate input/output histories without copying them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
import tensorrt as trt


def sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(directory, precision="mixed", workspace_mb=1024):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    onnx = directory / "model.onnx"
    if sha256(onnx) != manifest["onnx_sha256"]:
        raise ValueError("ONNX file does not match its manifest")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx)):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * 1024**2)
    if precision in ("fp16", "mixed"):
        config.set_flag(trt.BuilderFlag.FP16)
        if precision == "mixed":
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            sensitive = {trt.LayerType.REDUCE, trt.LayerType.NORMALIZATION,
                         trt.LayerType.SOFTMAX, trt.LayerType.UNARY}
            patterns = manifest.get("fp32_layer_patterns", ["CGroupNorm", "/norm"])
            for layer in network:
                if layer.type in sensitive or (layer.type == trt.LayerType.ELEMENTWISE and
                                               any(pattern in layer.name for pattern in patterns)):
                    layer.precision = trt.float32
                    for i in range(layer.num_outputs):
                        layer.set_output_type(i, trt.float32)
    else:
        config.clear_flag(trt.BuilderFlag.TF32)
    config.builder_optimization_level = 3
    cache_path = directory / f"timing-{platform.system().lower()}.cache"
    cache = config.create_timing_cache(cache_path.read_bytes() if cache_path.exists() else b"")
    config.set_timing_cache(cache, ignore_mismatch=False)
    started = time.perf_counter()
    print(f"Building {precision} TensorRT engine on {torch.cuda.get_device_name()} ...", flush=True)
    blob = builder.build_serialized_network(network, config)
    if blob is None:
        raise RuntimeError("TensorRT engine build failed")
    path = directory / f"model-{platform.system().lower()}.plan"
    temporary = path.with_suffix(".plan.tmp")
    temporary.write_bytes(bytes(blob))
    temporary.replace(path)
    cache_path.write_bytes(bytes(config.get_timing_cache().serialize()))
    metadata = {"platform": platform.system(), "machine": platform.machine(), "tensorrt": trt.__version__,
                "gpu": torch.cuda.get_device_name(), "compute_capability": list(torch.cuda.get_device_capability()),
                "precision": precision, "workspace_mb": workspace_mb, "build_seconds": time.perf_counter() - started,
                "fp32_layer_patterns": manifest.get("fp32_layer_patterns", ["CGroupNorm", "/norm"]),
                "onnx_sha256": sha256(onnx), "engine_sha256": sha256(path)}
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB), {metadata['build_seconds']:.1f}s", flush=True)
    return path


class Engine:
    def __init__(self, directory, graphs=True):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        path = self.directory / f"model-{platform.system().lower()}.plan"
        metadata = json.loads(path.with_suffix(".json").read_text())
        if metadata["platform"] != platform.system() or metadata["tensorrt"] != trt.__version__:
            raise ValueError("Rebuild the engine for this OS and TensorRT version")
        if metadata["engine_sha256"] != sha256(path) or metadata["onnx_sha256"] != self.manifest["onnx_sha256"]:
            raise ValueError("Engine/model hashes do not match")
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError("Could not deserialize TensorRT engine")
        self.stream = torch.cuda.Stream()
        self.inputs, self.outputs = {}, {}
        self.banks = [{}, {}]
        self.state_pairs = self.manifest["state_pairs"]
        state_inputs, state_outputs = set(self.state_pairs), set(self.state_pairs.values())
        dtype_map = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32, trt.int64: torch.int64}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            if any(s <= 0 for s in shape):
                raise ValueError(f"Dynamic or empty tensor is not supported by the fixed-buffer runner: {name} {shape}")
            dtype = dtype_map[self.engine.get_tensor_dtype(name)]
            if name in state_inputs:
                for bank in self.banks:
                    bank[name] = torch.zeros(shape, dtype=dtype, device="cuda")
            elif name not in state_outputs:
                target = self.inputs if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT else self.outputs
                target[name] = torch.zeros(shape, dtype=dtype, device="cuda")
        self.contexts = [self.engine.create_execution_context() for _ in range(2)]
        for i, context in enumerate(self.contexts):
            for name, tensor in {**self.inputs, **self.outputs}.items():
                if not context.set_tensor_address(name, tensor.data_ptr()):
                    raise RuntimeError(f"Cannot bind {name}")
            for name, next_name in self.state_pairs.items():
                source, destination = self.banks[i][name], self.banks[1 - i][name]
                if tuple(self.engine.get_tensor_shape(next_name)) != tuple(source.shape):
                    raise ValueError(f"State shapes disagree: {name}/{next_name}")
                context.set_tensor_address(name, source.data_ptr())
                context.set_tensor_address(next_name, destination.data_ptr())
        self.stream.wait_stream(torch.cuda.current_stream())
        self.graphs = []
        if graphs:
            with torch.cuda.stream(self.stream):
                for context in self.contexts:
                    if not context.execute_async_v3(self.stream.cuda_stream):
                        raise RuntimeError("Warmup enqueue failed")
                self.stream.synchronize()
                for context in self.contexts:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=self.stream):
                        if not context.execute_async_v3(self.stream.cuda_stream):
                            raise RuntimeError("CUDA graph enqueue failed")
                    self.graphs.append(graph)
        self.reset()

    def reset(self):
        with torch.cuda.stream(self.stream):
            for bank in self.banks:
                for tensor in bank.values():
                    tensor.zero_()
        self.stream.synchronize()
        self.bank = 0

    def run(self, inputs):
        if set(inputs) != set(self.inputs):
            raise ValueError(f"Expected inputs {list(self.inputs)}, got {list(inputs)}")
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for name, value in inputs.items():
                tensor = self.inputs[name]
                if value.shape != tensor.shape or value.dtype != tensor.dtype:
                    raise ValueError(f"Input shape/type mismatch for {name}")
                tensor.copy_(value, non_blocking=True)
            if self.graphs:
                self.graphs[self.bank].replay()
            elif not self.contexts[self.bank].execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT enqueue failed")
        self.stream.synchronize()
        self.bank = 1 - self.bank
        # Outputs are borrowed and overwritten by the next run. Clone to retain.
        return self.outputs

    def benchmark(self, inputs, frames=200):
        for _ in range(10):
            self.run(inputs)
        timings = []
        for _ in range(frames):
            start = time.perf_counter()
            self.run(inputs)
            timings.append((time.perf_counter() - start) * 1000)
        return {"frames": frames, "cuda_graphs": bool(self.graphs),
                "scope": "synchronized input copy + predictor + solver + state update; no audio transforms or devices",
                "median_ms": float(np.median(timings)), "p95_ms": float(np.percentile(timings, 95)),
                "p99_ms": float(np.percentile(timings, 99)), "max_ms": max(timings),
                "over_16ms": sum(t >= 16 for t in timings)}
