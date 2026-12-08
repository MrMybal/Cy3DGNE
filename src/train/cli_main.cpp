// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/train/distiller.hpp"

#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

void printUsage() {
    std::printf(
        "Usage: cy3dgne-train [options]\n"
        "  --backend <auto|gpu|cpu>             Execution backend (default: auto)\n"
        "  --preset <tiny|balanced|ultra>       MLP preset: tiny(2x16), balanced(2x32), ultra(3x64)\n"
        "  --look <photoreal|cinematic|noir>    Target teacher look style (default: photoreal)\n"
        "  --width <N>                          Scene width (default: 128)\n"
        "  --height <N>                         Scene height (default: 96)\n"
        "  --spp <N>                            Teacher path-tracing SPP (default: 128)\n"
        "  --views <N>                          Training camera views (default: 3)\n"
        "  --steps <N>                          Distillation optimizer steps (default: 250)\n"
        "  --lr <F>                             Adam learning rate (default: 0.004)\n"
        "  --device <idx>                       Vulkan GPU index (default: -1 auto)\n"
        "  --spirv-dir <dir>                    GPU: Cy3DGNE SPIR-V folder (default: embedded SPIR-V)\n"
        "  --out <path.cy3dgne>                 Output model file (default: model.cy3dgne)\n"
        "  --quiet                              Suppress per-step logs\n");
}

// Strict integer parsing: the whole string must be a base-10 number within [lo, hi].
bool parseInt(const char* flag, const char* text, long long lo, long long hi, long long& out) {
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(text, &end, 10);
    if (end == text || *end != '\0' || errno == ERANGE || v < lo || v > hi) {
        std::fprintf(stderr, "Invalid value for %s: '%s' (expected an integer in [%lld, %lld])\n",
                     flag, text, lo, hi);
        return false;
    }
    out = v;
    return true;
}

bool parseFloat(const char* flag, const char* text, float lo, float hi, float& out) {
    errno = 0;
    char* end = nullptr;
    const float v = std::strtof(text, &end);
    if (end == text || *end != '\0' || errno == ERANGE || !std::isfinite(v) || v <= lo || v > hi) {
        std::fprintf(stderr, "Invalid value for %s: '%s' (expected a number in ]%g, %g])\n",
                     flag, text, static_cast<double>(lo), static_cast<double>(hi));
        return false;
    }
    out = v;
    return true;
}

} // namespace

int main(int argc, char** argv) {
    cy3dgne::DistillConfig cfg{};
    cfg.verbose = true;
    std::string outPath = "model.cy3dgne";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            printUsage();
            return 0;
        } else if (arg == "--backend") {
            const std::string v = needVal("--backend");
            if (v == "auto") cfg.backend = cy3dgne::DistillBackend::Auto;
            else if (v == "gpu") cfg.backend = cy3dgne::DistillBackend::Gpu;
            else if (v == "cpu") cfg.backend = cy3dgne::DistillBackend::Cpu;
            else { std::fprintf(stderr, "Unknown backend: %s\n", v.c_str()); return 2; }
        } else if (arg == "--preset") {
            const std::string v = needVal("--preset");
            if (v == "tiny") cfg.preset = cy3dgne::ModelPreset::Tiny;
            else if (v == "balanced") cfg.preset = cy3dgne::ModelPreset::Balanced;
            else if (v == "ultra") cfg.preset = cy3dgne::ModelPreset::Ultra;
            else { std::fprintf(stderr, "Unknown preset: %s\n", v.c_str()); return 2; }
        } else if (arg == "--look") {
            const std::string v = needVal("--look");
            if (v == "photoreal") cfg.lookStyle = cy3dgne::LookStyle::PhotorealPT;
            else if (v == "cinematic") cfg.lookStyle = cy3dgne::LookStyle::CinematicWarm;
            else if (v == "noir") cfg.lookStyle = cy3dgne::LookStyle::MoodyNoir;
            else { std::fprintf(stderr, "Unknown look: %s\n", v.c_str()); return 2; }
        } else if (arg == "--width" || arg == "--height" || arg == "--spp" || arg == "--views" ||
                   arg == "--steps") {
            // Upper bounds keep the teacher render and the training buffers within reason.
            const long long hi = (arg == "--width" || arg == "--height") ? 16384
                               : (arg == "--spp") ? 65536 : (arg == "--views") ? 64 : 10000000;
            long long v = 0;
            if (!parseInt(arg.c_str(), needVal(arg.c_str()), 1, hi, v)) return 2;
            const uint32_t u = static_cast<uint32_t>(v);
            if (arg == "--width") cfg.width = u;
            else if (arg == "--height") cfg.height = u;
            else if (arg == "--spp") cfg.teacherSpp = u;
            else if (arg == "--views") cfg.viewCount = u;
            else cfg.trainSteps = u;
        } else if (arg == "--lr") {
            if (!parseFloat("--lr", needVal("--lr"), 0.0f, 1.0f, cfg.learningRate)) return 2;
        } else if (arg == "--device") {
            long long v = 0;
            if (!parseInt("--device", needVal("--device"), -1, 255, v)) return 2;
            cfg.gpuDeviceIndex = static_cast<int32_t>(v);
        } else if (arg == "--spirv-dir") {
            cfg.spirvDirectory = needVal("--spirv-dir");
            if (cfg.spirvDirectory.empty()) {
                std::fprintf(stderr, "Invalid value for --spirv-dir: empty path\n");
                return 2;
            }
        } else if (arg == "--out") {
            outPath = needVal("--out");
            if (outPath.empty()) {
                std::fprintf(stderr, "Invalid value for --out: empty path\n");
                return 2;
            }
        } else if (arg == "--quiet") {
            cfg.verbose = false;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            printUsage();
            return 2;
        }
    }

    auto res = cy3dgne::distillModel(cfg);
    if (!res.ok()) {
        std::fprintf(stderr, "Distillation failed: %s\n", res.status().message.c_str());
        return 1;
    }

    const auto& rep = res.value();
    if (auto st = rep.model.save(outPath); !st.ok()) {
        std::fprintf(stderr, "Failed to save model to %s: %s\n", outPath.c_str(), st.message.c_str());
        return 1;
    }

    std::printf(
        "\n=== Cy3DGNE Distillation Summary ===\n"
        "Backend        : %s\n"
        "Preset / Look  : %s / %s\n"
        "Loss           : %.5f -> %.5f (%.2f s)\n"
        "Fast Raster    : PSNR=%.2f dB | SSIM=%.4f | SSS=%.2f dB | Contact=%.2f dB | Checker=%.3f\n"
        "Analytical     : PSNR=%.2f dB | SSIM=%.4f | SSS=%.2f dB | Contact=%.2f dB | Checker=%.3f\n"
        "Cy3DGNE Neural : PSNR=%.2f dB | SSIM=%.4f | SSS=%.2f dB | Contact=%.2f dB | Checker=%.3f\n"
        "Saved          : %s\n",
        rep.activeBackendName.c_str(),
        cy3dgne::presetName(cfg.preset),
        cy3dgne::lookName(cfg.lookStyle),
        rep.initialLoss, rep.finalLoss, rep.elapsedSec,
        rep.baselineRaster.psnrGlobalDb, rep.baselineRaster.ssimGlobal,
        rep.baselineRaster.psnrSssDb, rep.baselineRaster.psnrContactDb, rep.baselineRaster.checkerSharpnessRatio,
        rep.analyticalBaseline.psnrGlobalDb, rep.analyticalBaseline.ssimGlobal,
        rep.analyticalBaseline.psnrSssDb, rep.analyticalBaseline.psnrContactDb, rep.analyticalBaseline.checkerSharpnessRatio,
        rep.neuralEnhanced.psnrGlobalDb, rep.neuralEnhanced.ssimGlobal,
        rep.neuralEnhanced.psnrSssDb, rep.neuralEnhanced.psnrContactDb, rep.neuralEnhanced.checkerSharpnessRatio,
        outPath.c_str());

    return 0;
}
