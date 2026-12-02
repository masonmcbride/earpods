"""Build the single native Windows executable with Microsoft's C++ ABI.

Uses a portable MSVC/Windows SDK tree (no Visual Studio GUI installation).
Set EARPODS_MSVC to its root. Compilation artifacts live under /tmp.
"""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import re
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]


def win(path):
    return subprocess.check_output(["wslpath", "-w", str(Path(path).resolve())], text=True).strip()


def main():
    sdk = Path(os.environ.get("EARPODS_MSVC", ROOT / ".vendor/msvc"))
    compilers = sorted((sdk / "VC/Tools/MSVC").glob("*/bin/Hostx64/x64/cl.exe"))
    if not compilers:
        raise SystemExit("Portable MSVC/Windows SDK missing. Run tools/fetch_windows_trt.py --compiler, or set EARPODS_MSVC.")
    compiler = compilers[-1]
    vc = compiler.parents[3]
    kits = sdk / "Windows Kits/10"
    version = sorted((kits / "Include").iterdir())[-1].name
    # SDK archives preserve mixed-case names; the WSL UNC server is case
    # sensitive. Windows SDK includes commonly spell those names in lowercase.
    for base in (vc / "include", kits / "Include" / version):
        for path in list(base.rglob("*")):
            if path.is_symlink():
                target = path.resolve()
                path.unlink()
                path.hardlink_to(target)
            lower = path.with_name(path.name.lower())
            if path.is_file() and not lower.exists():
                lower.hardlink_to(path)
    headers = defaultdict(list)
    for base in (vc / "include", kits / "Include" / version):
        for path in base.rglob("*"):
            if path.is_file():
                headers[path.name.lower()].append(path)
    seen = set()
    for paths in list(headers.values()):
        for path in paths:
            inode = path.stat().st_ino
            if inode in seen:
                continue
            seen.add(inode)
            for name in re.findall(r'#\s*include\s*[<"]([^>"/\\]+)[>"]', path.read_text(errors="ignore")):
                for original in headers.get(name.lower(), []):
                    alias = original.with_name(name)
                    if not alias.exists():
                        alias.hardlink_to(original)
    cuda_include = Path(os.environ.get("CUDA_INCLUDE_DIR", "/usr/local/cuda/include"))
    if not (cuda_include / "cuda.h").is_file():
        raise SystemExit("Set CUDA_INCLUDE_DIR to your CUDA toolkit headers directory")
    includes = [ROOT / "src", ROOT / ".vendor/tensorrt-windows/include", cuda_include,
                vc / "include", *(kits / "Include" / version / name for name in ("ucrt", "shared", "um", "winrt"))]
    libs = [vc / "lib/x64", *(kits / "Lib" / version / name / "x64" for name in ("ucrt", "um"))]
    for base in libs:
        for path in list(base.glob("*.lib")) + list(base.glob("*.Lib")):
            for name in (path.name.lower(), path.stem.upper() + ".lib", path.name.upper()):
                alias = path.with_name(name)
                if not alias.exists():
                    alias.hardlink_to(path)
    output = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/earpods-native/earpods.exe")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="earpods-msvc-") as temp:
        command = [str(compiler), "/nologo", "/std:c++20", "/O2", "/MT", "/EHsc", "/utf-8", "/W3",
                   f'/DEARPODS_CONFIG_PATH=LR"ep({win(ROOT / "earpods.toml")})ep"',
                   *[f"/I{win(p)}" for p in includes], f"/Fo{win(temp)}\\", f"/Fe{win(output)}",
                   *[win(ROOT / "src" / name) for name in ("windows.cpp", "config.cpp", "dsp.cpp", "streaming.cpp", "gpu.cpp")],
                   "/link", *[f"/LIBPATH:{win(p)}" for p in libs], "ole32.lib", "uuid.lib", "avrt.lib", "propsys.lib", "advapi32.lib"]
        subprocess.run(command, check=True)
    output.chmod(output.stat().st_mode | 0o100)
    print(output)


if __name__ == "__main__":
    main()
