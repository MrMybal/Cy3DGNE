#!/usr/bin/env python3
"""Build and test Cy3DGNE the way Cyngine compiles it: the engine's pinned Clang 23.1.7, CMake, Ninja
and slangc, its toolchain file, its compiler options (CY3DGNE_CYNGINE_STRICT, which also applies to
the CyNNL that Cy3DGNE builds) and its four build tiers (Debug, Development, Test, Shipping).
See docs/BuildManifest.md. Same scheme as CyNNL's scripts/validate_cyngine.py.

    python scripts/validate_cyngine.py                          # the four tiers on this host
    python scripts/validate_cyngine.py --wsl                    # (Windows) also on Linux, in WSL
    python scripts/validate_cyngine.py --tiers Test Shipping
    python scripts/validate_cyngine.py --no-embed-spirv         # SPIR-V as files only (host loads them)
    python scripts/validate_cyngine.py --cpu-only               # no Vulkan device: cy3dgne_core only

The Vulkan suite runs on the first Vulkan device of the machine (CYNNL_VK_DEVICE picks another,
CYNNL_VK_DISABLE=coopvec,coopmat forces the path without cooperative vectors).

The engine must have been prepared on this machine (its Scripts/Setup.ps1): the script
uses its toolchain files and never downloads anything. CyNNL 0.4 is taken from ../CyNNL (CYNNL_DIR
or --cynnl to change it) and is not modified. Exit code 0 only if every tier passed.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TIERS = ["Debug", "Development", "Test", "Shipping"]
CMAKE_VERSION = "4.5.1"
SLANG_VERSION = "2026.23.1"


def log(message: str) -> None:
    print(f"[cy3dgne-cyngine] {message}", flush=True)


def run(cmd: list[str], cwd: Path = ROOT) -> None:
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def default_engine() -> Path:
    """$CYNGINE_ROOT, else ../Cyngine/Engine (layout of 2026-12-06), else ../CyngineCore (older)."""
    env = os.environ.get("CYNGINE_ROOT")
    if env:
        return Path(env)
    current = ROOT.parent / "Cyngine" / "Engine"
    return current if current.exists() else ROOT.parent / "CyngineCore"


def windows_toolchains(engine: Path) -> Path:
    """<engine>/Toolchains (CyngineCore) or <engine>/../Build/Toolchains (Cyngine/Engine)."""
    for path in (engine / "Toolchains", engine.parent / "Build" / "Toolchains"):
        if path.exists():
            return path
    return engine / "Toolchains"


def default_cynnl() -> Path:
    env = os.environ.get("CYNNL_DIR")
    return Path(env) if env else ROOT.parent / "CyNNL"


def host_tools(engine: Path) -> tuple[Path, Path, Path, str]:
    """cmake, ctest, toolchain file, platform name."""
    if platform.system() == "Windows":
        bin_dir = windows_toolchains(engine) / "cmake" / CMAKE_VERSION / "Win64" / "bin"
        cmake, ctest = bin_dir / "cmake.exe", bin_dir / "ctest.exe"
        name = "Win64"
    elif platform.system() == "Linux":
        bin_dir = Path.home() / ".cyngine" / "toolchains" / "cmake" / CMAKE_VERSION / "Linux64" / "bin"
        cmake, ctest = bin_dir / "cmake", bin_dir / "ctest"
        name = "Linux64"
    else:
        raise SystemExit(f"error: Cyngine builds on Windows and Linux only (this is {platform.system()})")
    chain = engine / "Intermediate" / "Build" / "CyngineServer" / name / "Development" / "Generated" / \
        f"toolchain-{name}.cmake"
    for path in (cmake, ctest, chain):
        if not path.exists():
            raise SystemExit(f"error: {path} is missing: prepare the engine first (Scripts/Setup.ps1)")
    return cmake, ctest, chain, name


def slangc_path(engine: Path, name: str) -> Path | None:
    """The engine's pinned slangc, when it is installed."""
    if name == "Win64":
        path = windows_toolchains(engine) / "slang" / SLANG_VERSION / "Win64" / "bin" / "slangc.exe"
    else:
        path = Path.home() / ".cyngine" / "toolchains" / "slang" / SLANG_VERSION / "Linux64" / "bin" / "slangc"
    return path if path.exists() else None


def run_tier(tier: str, args: argparse.Namespace) -> None:
    cmake, ctest, chain, name = host_tools(args.engine)
    suffix = "-noembed" if args.no_embed_spirv else ""
    build_dir = ROOT / "build" / "cyngine" / f"{name.lower()}-{tier.lower()}{suffix}"
    cmd = [str(cmake), "-S", str(ROOT), "-B", str(build_dir), "-G", "Ninja",
           f"-DCMAKE_TOOLCHAIN_FILE={chain}",
           # The tier decides optimisation and NDEBUG; the build type only names the configuration.
           f"-DCMAKE_BUILD_TYPE={'Debug' if tier == 'Debug' else 'RelWithDebInfo'}",
           "-DCMAKE_CXX_STANDARD=20", "-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL",
           "-DFETCHCONTENT_FULLY_DISCONNECTED=ON",
           f"-DCYNNL_DIR={args.cynnl.resolve().as_posix()}",
           "-DCY3DGNE_BUILD_TESTS=ON", "-DCY3DGNE_BUILD_BENCHMARKS=ON",
           f"-DCY3DGNE_ENABLE_VULKAN={'OFF' if args.cpu_only else 'ON'}",
           f"-DCY3DGNE_EMBED_SPIRV={'OFF' if args.no_embed_spirv else 'ON'}",
           f"-DCY3DGNE_CYNGINE_TIER={tier}"]
    slangc = slangc_path(args.engine, name)
    if not args.cpu_only and slangc is not None:
        cmd.append(f"-DCYNNL_SLANGC_PATH={slangc.as_posix()}")
    run(cmd)
    run([str(cmake), "--build", str(build_dir), "--parallel"])
    run([str(ctest), "--test-dir", str(build_dir), "--output-on-failure"])


def run_wsl(args: argparse.Namespace) -> None:
    wsl = shutil.which("wsl") or shutil.which("wsl.exe")
    if wsl is None:
        raise SystemExit("error: WSL is not available")

    def to_linux(path: Path) -> str:
        return subprocess.run([wsl, "wslpath", "-a", path.resolve().as_posix()], capture_output=True, text=True,
                              check=True).stdout.strip()

    cmd = [wsl, "--cd", to_linux(ROOT), "--", "python3", "scripts/validate_cyngine.py",
           "--engine", to_linux(args.engine), "--cynnl", to_linux(args.cynnl), "--tiers", *args.tiers]
    if args.cpu_only:
        cmd.append("--cpu-only")
    if args.no_embed_spirv:
        cmd.append("--no-embed-spirv")
    run(cmd)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build and test Cy3DGNE under Cyngine's conditions")
    parser.add_argument("--engine", type=Path, default=default_engine(),
                        help="engine folder (default: $CYNGINE_ROOT, ../Cyngine/Engine or ../CyngineCore)")
    parser.add_argument("--cynnl", type=Path, default=default_cynnl(),
                        help="CyNNL 0.4 source directory (default: $CYNNL_DIR or ../CyNNL)")
    parser.add_argument("--tiers", nargs="+", default=TIERS, choices=TIERS)
    parser.add_argument("--cpu-only", action="store_true", help="build without Vulkan (cy3dgne_core only)")
    parser.add_argument("--no-embed-spirv", action="store_true",
                        help="CY3DGNE_EMBED_SPIRV=OFF: the tests load the SPIR-V files of the build")
    parser.add_argument("--wsl", action="store_true", help="Windows: also run the tiers on Linux in WSL")
    args = parser.parse_args()

    rows: list[tuple[str, bool, float]] = []

    def step(label: str, fn) -> None:
        log(f"=== {label}")
        start = time.monotonic()
        try:
            fn()
            ok = True
        except (subprocess.CalledProcessError, SystemExit) as exc:
            log(f"FAILED: {exc}")
            ok = False
        rows.append((label, ok, time.monotonic() - start))

    for tier in args.tiers:
        step(f"{platform.system()} {tier}", lambda t=tier: run_tier(t, args))
    if args.wsl and platform.system() == "Windows":
        step("Linux (WSL), every requested tier", lambda: run_wsl(args))

    print("\n" + "=" * 70)
    for label, ok, seconds in rows:
        print(f"  {'PASS' if ok else 'FAIL'}  {label:<48} {seconds:7.1f}s")
    print("=" * 70)
    all_ok = all(ok for _, ok, _ in rows)
    print("CYNGINE VALIDATION " + ("PASSED" if all_ok else "FAILED"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
