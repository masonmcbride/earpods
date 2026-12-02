"""Fetch NVIDIA's Windows runtime and public headers into .vendor (no installer).

uv run --no-sync python tools/fetch_windows_trt.py
"""
from pathlib import Path
import hashlib
import json
import re
import tempfile
import urllib.parse
import urllib.request
import zipfile
import argparse
import os
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1] / ".vendor/tensorrt-windows"
VERSION = "10.13.3.9.post1"
HEADERS_REF = "v10.13.3"


def read(url):
    request = urllib.request.Request(url, headers={"User-Agent": "earpods-model-porting"})
    return urllib.request.urlopen(request, timeout=60).read()


def compact_compiler(project):
    """Keep the headers, libraries and x64 compiler actually used by the build."""
    root = project / ".vendor/msvc"
    compiler = sorted((root / "VC/Tools/MSVC").glob("*/bin/Hostx64/x64/cl.exe"))[-1]
    vc = compiler.parents[3]
    kits = root / "Windows Kits/10"
    version = sorted((kits / "Include").iterdir())[-1].name
    keep = [vc / "bin/Hostx64/x64", vc / "include", vc / "lib/x64",
            *(kits / "Include" / version / name for name in ("ucrt", "shared", "um", "winrt")),
            *(kits / "Lib" / version / name / "x64" for name in ("ucrt", "um"))]

    def prune(directory):
        if directory in keep:
            return
        for path in list(directory.iterdir()):
            if any(path == target or path in target.parents for target in keep):
                prune(path)
            elif path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink()
    prune(root)


def compiler():
    """Optional build-time tools, entirely private to this project; no installer."""
    project = ROOT.parent.parent
    if list((project / ".vendor/msvc/VC/Tools/MSVC").glob("*/bin/Hostx64/x64/cl.exe")):
        compact_compiler(project)
        print("Portable x64 compiler already present")
        return
    commit = "5dd115047b7ddcbb53cbc8b5b14163a20f4334fe"
    expected = "7b64ac2557a51df6ef8c7670d9cc92abe97509c8d689f3e0e8bb535fcc10e300"
    script = read(f"https://raw.githubusercontent.com/mstorsjo/msvc-wine/{commit}/vsdownload.py")
    if hashlib.sha256(script).hexdigest() != expected:
        raise RuntimeError("Compiler bootstrap checksum mismatch")
    with tempfile.TemporaryDirectory(prefix="earpods-compiler-") as temp:
        temp = Path(temp)
        env = os.environ.copy()
        if not shutil.which("msiextract"):
            # Download/extract the tiny Ubuntu helpers locally; never apt install.
            subprocess.run(["apt-get", "download", "msitools", "libmsi0", "libgcab-1.0-0",
                            "libgsf-1-114", "libgsf-1-common"], cwd=temp, check=True)
            for package in temp.glob("*.deb"):
                subprocess.run(["dpkg-deb", "-x", str(package), str(temp / "extract")], check=True)
            env["PATH"] = str(temp / "extract/usr/bin") + os.pathsep + env["PATH"]
            env["LD_LIBRARY_PATH"] = str(temp / "extract/usr/lib/x86_64-linux-gnu") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        if not shutil.which("cabextract"):
            raise RuntimeError("cabextract is needed to unpack the private Windows SDK")
        path = temp / "vsdownload.py"
        path.write_bytes(script)
        subprocess.run([sys.executable, str(path), "--major", "17", "--architecture", "x64", "--host-arch", "x64",
                        "--msvc-version", "14.44", "--sdk-version", "10.0.26100", "--with-default", "no",
                        "--with-msvc", "yes", "--with-sdk", "yes", "--with-workload", "no", "--skip-recommended",
                        "--with-asan", "no", "--with-atl", "no",
                        "--accept-license", "--dest", str(project / ".vendor/msvc")], env=env, check=True)
    for path in (project / ".vendor/msvc/VC/Tools/MSVC").glob("*/bin/Hostx64/x64/*.exe"):
        path.chmod(path.stat().st_mode | 0o100)
    compact_compiler(project)
    print("Compact x64 compiler and SDK are build-time only.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", action="store_true", help="also fetch private Microsoft build tools (x64 build tools; removes unused SDK targets)")
    args = parser.parse_args()
    if args.compiler:
        compiler()
    ROOT.mkdir(parents=True, exist_ok=True)
    index = "https://pypi.nvidia.com/tensorrt-cu12-libs/"
    listing = read(index).decode()
    filename = f"tensorrt_cu12_libs-{VERSION}-py2.py3-none-win_amd64.whl"
    match = next((href for href in re.findall(r'href=[\"\']([^\"\']+)', listing) if filename in href), None)
    if match is None:
        raise RuntimeError("NVIDIA's index did not list the requested Windows runtime")
    url = urllib.parse.urljoin(index, match)
    expected = urllib.parse.parse_qs(urllib.parse.urlparse(url).fragment)["sha256"][0]
    marker = ROOT / "download.json"
    if not marker.exists():
        digest = hashlib.sha256()
        with tempfile.TemporaryFile() as file:
            request = urllib.request.Request(url.split("#")[0], headers={"User-Agent": "earpods-model-porting"})
            with urllib.request.urlopen(request, timeout=60) as response:
                total, progress = 0, 64 * 1024**2
                while chunk := response.read(1024**2):
                    digest.update(chunk)
                    file.write(chunk)
                    total += len(chunk)
                    if total >= progress:
                        print(f"Windows TensorRT: {total / 1e6:.0f} MB downloaded", flush=True)
                        progress += 64 * 1024**2
            if digest.hexdigest() != expected:
                raise RuntimeError("Windows runtime checksum mismatch")
            file.seek(0)
            with zipfile.ZipFile(file) as archive:
                for name in archive.namelist():
                    if name.lower().endswith((".dll", ".lib")):
                        destination = ROOT / "lib" / Path(name).name
                    elif "license" in name.lower() and not name.endswith("/"):
                        destination = ROOT / "licenses" / Path(name).name
                    else:
                        continue
                    destination.parent.mkdir(exist_ok=True)
                    with archive.open(name) as source, destination.open("wb") as target:
                        import shutil
                        shutil.copyfileobj(source, target)
        marker.write_text(json.dumps({"version": VERSION, "url": url, "sha256": expected}, indent=2) + "\n")
    include = ROOT / "include"
    include.mkdir(exist_ok=True)
    metadata = json.loads(marker.read_text())
    refresh = metadata.get("headers_ref") != HEADERS_REF
    files = json.loads(read(f"https://api.github.com/repos/NVIDIA/TensorRT/contents/include?ref={HEADERS_REF}"))
    for item in files:
        if item["name"].endswith(".h"):
            destination = include / item["name"]
            if refresh or not destination.exists():
                destination.write_bytes(read(item["download_url"]))
    parser = include / "NvOnnxParser.h"
    if refresh or not parser.exists():
        submodule = json.loads(read(f"https://api.github.com/repos/NVIDIA/TensorRT/contents/parsers/onnx?ref={HEADERS_REF}"))
        parser.write_bytes(read(f"https://raw.githubusercontent.com/onnx/onnx-tensorrt/{submodule['sha']}/NvOnnxParser.h"))
    metadata["headers_ref"] = HEADERS_REF
    marker.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Verified Windows TensorRT {VERSION}: {ROOT}", flush=True)


if __name__ == "__main__":
    main()
