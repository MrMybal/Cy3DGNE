// Copyright (c) 2026 Cy3DGNE Contributors
// SPDX-License-Identifier: MIT

#include "cy3dgne/core/scene.hpp"
#include "cy3dgne/core/residual.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>

namespace cy3dgne {

namespace {

constexpr float kPi = 3.14159265358979323846f;

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
};

[[nodiscard]] inline Vec3 operator+(Vec3 a, Vec3 b) noexcept { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
[[nodiscard]] inline Vec3 operator-(Vec3 a, Vec3 b) noexcept { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
[[nodiscard]] inline Vec3 operator*(Vec3 a, float s) noexcept { return {a.x * s, a.y * s, a.z * s}; }
[[nodiscard]] inline Vec3 operator*(float s, Vec3 a) noexcept { return {a.x * s, a.y * s, a.z * s}; }
[[nodiscard]] inline Vec3 operator*(Vec3 a, Vec3 b) noexcept { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
[[nodiscard]] inline Vec3 operator/(Vec3 a, float s) noexcept { return a * (1.0f / s); }
[[nodiscard]] inline float dot(Vec3 a, Vec3 b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
[[nodiscard]] inline Vec3 cross(Vec3 a, Vec3 b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
[[nodiscard]] inline float length(Vec3 a) noexcept { return std::sqrt(dot(a, a)); }
[[nodiscard]] inline Vec3 normalize(Vec3 a) noexcept {
    const float len = length(a);
    return (len > 1e-8f) ? (a / len) : Vec3{0.0f, 1.0f, 0.0f};
}
[[nodiscard]] inline Vec3 reflect(Vec3 v, Vec3 n) noexcept { return v - 2.0f * dot(v, n) * n; }
[[nodiscard]] inline Vec3 clamp01(Vec3 v) noexcept {
    return {std::clamp(v.x, 0.0f, 1.0f), std::clamp(v.y, 0.0f, 1.0f), std::clamp(v.z, 0.0f, 1.0f)};
}

struct CameraBasis {
    Vec3 origin;
    Vec3 forward;
    Vec3 right;
    Vec3 up;
    float tanHalfFovY = 0.42f;
    float aspect = 1.3333f;
};

[[nodiscard]] CameraBasis buildCameraBasis(const SceneCamera& cam, uint32_t w, uint32_t h) noexcept {
    CameraBasis b{};
    b.origin = {cam.position.x, cam.position.y, cam.position.z};
    const Vec3 tgt{cam.target.x, cam.target.y, cam.target.z};
    const Vec3 worldUp{cam.up.x, cam.up.y, cam.up.z};
    b.forward = normalize(tgt - b.origin);
    b.right = normalize(cross(b.forward, worldUp));
    b.up = cross(b.right, b.forward);
    b.tanHalfFovY = std::tan(0.5f * cam.fovYDeg * (kPi / 180.0f));
    b.aspect = static_cast<float>(w) / static_cast<float>(std::max(h, 1u));
    return b;
}

[[nodiscard]] inline Vec3 primaryRayDir(const CameraBasis& cam, float u, float v) noexcept {
    const float ndcX = 2.0f * u - 1.0f;
    const float ndcY = 1.0f - 2.0f * v;
    return normalize(cam.forward + cam.right * (ndcX * cam.aspect * cam.tanHalfFovY)
                                 + cam.up    * (ndcY * cam.tanHalfFovY));
}

[[nodiscard]] inline Float2 projectWorldToUv(const CameraBasis& cam, Vec3 p) noexcept {
    const Vec3 d = p - cam.origin;
    const float z = dot(d, cam.forward);
    if (z <= 1e-4f) {
        return {-2.0f, -2.0f};
    }
    const float ndcX = dot(d, cam.right) / (z * cam.aspect * cam.tanHalfFovY);
    const float ndcY = dot(d, cam.up)    / (z * cam.tanHalfFovY);
    return {0.5f * (ndcX + 1.0f), 0.5f * (1.0f - ndcY)};
}

struct HitInfo {
    float t = 1e30f;
    Vec3 pos{};
    Vec3 normal{};
    Vec3 albedo{0.7f, 0.7f, 0.7f};
    Vec3 emission{0.0f, 0.0f, 0.0f};
    float roughness = 0.8f;
    float metallic = 0.0f;
    MaterialClass matClass = MaterialClass::Dielectric;
    uint32_t objId = 0u;
    bool hit = false;
    bool isCheckerWall = false;
};

struct BoxDef {
    Vec3 bmin;
    Vec3 bmax;
    Vec3 albedo;
    float roughness;
    float metallic;
    MaterialClass mat;
    uint32_t id;
};

struct SphereDef {
    Vec3 center;
    float radius;
    Vec3 albedo;
    float roughness;
    float metallic;
    MaterialClass mat;
    uint32_t id;
};

// Static analytical Cornell-inspired Showcase Scene geometry
constexpr std::array<BoxDef, 3> kBoxes = {{
    // Box 1: Left-front matte contact box resting flush on floor y=0
    {{-1.42f, 0.0f, -1.15f}, {-0.62f, 0.86f, -0.35f}, {0.82f, 0.80f, 0.76f}, 0.82f, 0.0f, MaterialClass::Dielectric, 10u},
    // Box 2: Fabric velvet block resting flush on top of Box 1
    {{-1.32f, 0.86f, -1.05f}, {-0.72f, 1.32f, -0.45f}, {0.26f, 0.18f, 0.52f}, 0.88f, 0.0f, MaterialClass::Fabric, 11u},
    // Box 3: Right-back corner contact box resting flush on floor & near right/back walls
    {{0.74f, 0.0f, -1.65f}, {1.58f, 0.72f, -0.78f}, {0.80f, 0.79f, 0.75f}, 0.80f, 0.0f, MaterialClass::Dielectric, 12u}
}};

constexpr std::array<SphereDef, 3> kSpheres = {{
    // Hero translucent organic Skin/Wax sphere resting on floor y=0
    {{-0.12f, 0.52f, 0.08f}, 0.52f, {0.88f, 0.56f, 0.44f}, 0.45f, 0.0f, MaterialClass::Skin, 20u},
    // Hero metallic champagne/gold sphere resting on floor y=0
    {{0.96f, 0.42f, 0.34f}, 0.42f, {0.92f, 0.76f, 0.44f}, 0.16f, 0.94f, MaterialClass::Metal, 21u},
    // Translucent Foliage orb near right-center resting on floor y=0
    {{0.42f, 0.28f, -0.62f}, 0.28f, {0.28f, 0.66f, 0.20f}, 0.62f, 0.0f, MaterialClass::Foliage, 22u}
}};

// Overhead area light bounds (y = 2.98)
constexpr float kLightY = 2.98f;
constexpr float kLightHalfX = 0.78f;
constexpr float kLightHalfZ = 0.78f;
constexpr Vec3 kLightRadiance{7.8f, 7.3f, 6.5f};

bool intersectAabb(Vec3 ro, Vec3 rd, Vec3 bmin, Vec3 bmax, float tMax, float& outT, Vec3& outN) noexcept {
    float tmin = 1e-4f;
    float tmax = tMax;
    int hitAxis = -1;
    float hitSign = 1.0f;

    auto slab = [&](float o, float d, float lo, float hi, int axis) -> bool {
        if (std::fabs(d) < 1e-8f) {
            return (o >= lo && o <= hi);
        }
        const float invD = 1.0f / d;
        float t0 = (lo - o) * invD;
        float t1 = (hi - o) * invD;
        float sgn = -1.0f;
        if (t0 > t1) {
            std::swap(t0, t1);
            sgn = 1.0f;
        }
        if (t0 > tmin) {
            tmin = t0;
            hitAxis = axis;
            hitSign = sgn;
        }
        tmax = std::min(tmax, t1);
        return tmin <= tmax;
    };

    if (!slab(ro.x, rd.x, bmin.x, bmax.x, 0)) return false;
    if (!slab(ro.y, rd.y, bmin.y, bmax.y, 1)) return false;
    if (!slab(ro.z, rd.z, bmin.z, bmax.z, 2)) return false;
    if (hitAxis < 0) return false;

    outT = tmin;
    outN = {
        (hitAxis == 0) ? hitSign : 0.0f,
        (hitAxis == 1) ? hitSign : 0.0f,
        (hitAxis == 2) ? hitSign : 0.0f
    };
    return true;
}

bool intersectSphere(Vec3 ro, Vec3 rd, Vec3 c, float r, float tMax, float& outT, Vec3& outN) noexcept {
    const Vec3 oc = ro - c;
    const float b = dot(oc, rd);
    const float cVal = dot(oc, oc) - r * r;
    const float disc = b * b - cVal;
    if (disc < 0.0f) return false;
    const float sq = std::sqrt(disc);
    float t = -b - sq;
    if (t < 1e-4f) t = -b + sq;
    if (t < 1e-4f || t >= tMax) return false;
    outT = t;
    outN = (ro + rd * t - c) / r;
    return true;
}

HitInfo traceScene(Vec3 ro, Vec3 rd) noexcept {
    HitInfo h{};

    // Room bounds: x in [-2, 2], y in [0, 3], z in [-2.4, 3.6]
    // Floor y = 0
    if (rd.y < -1e-6f) {
        const float t = (0.0f - ro.y) / rd.y;
        if (t > 1e-4f && t < h.t) {
            const Vec3 p = ro + rd * t;
            if (p.x >= -2.01f && p.x <= 2.01f && p.z >= -2.41f && p.z <= 3.61f) {
                h.t = t; h.pos = p; h.normal = {0.0f, 1.0f, 0.0f};
                h.albedo = {0.76f, 0.74f, 0.70f}; h.emission = {0.0f, 0.0f, 0.0f};
                h.roughness = 0.85f; h.metallic = 0.0f; h.matClass = MaterialClass::Dielectric;
                h.objId = 1u; h.hit = true; h.isCheckerWall = false;
            }
        }
    }
    // Ceiling y = 3
    if (rd.y > 1e-6f) {
        const float t = (3.0f - ro.y) / rd.y;
        if (t > 1e-4f && t < h.t) {
            const Vec3 p = ro + rd * t;
            if (p.x >= -2.01f && p.x <= 2.01f && p.z >= -2.41f && p.z <= 3.61f) {
                h.t = t; h.pos = p; h.normal = {0.0f, -1.0f, 0.0f};
                h.albedo = {0.78f, 0.77f, 0.74f};
                const bool onLight = (std::fabs(p.x) <= kLightHalfX && std::fabs(p.z) <= kLightHalfZ);
                h.emission = onLight ? kLightRadiance : Vec3{0.0f, 0.0f, 0.0f};
                h.roughness = 0.9f; h.metallic = 0.0f; h.matClass = MaterialClass::Dielectric;
                h.objId = onLight ? 99u : 2u; h.hit = true; h.isCheckerWall = false;
            }
        }
    }
    // Left red wall x = -2
    if (rd.x < -1e-6f) {
        const float t = (-2.0f - ro.x) / rd.x;
        if (t > 1e-4f && t < h.t) {
            const Vec3 p = ro + rd * t;
            if (p.y >= -0.01f && p.y <= 3.01f && p.z >= -2.41f && p.z <= 3.61f) {
                h.t = t; h.pos = p; h.normal = {1.0f, 0.0f, 0.0f};
                h.albedo = {0.84f, 0.14f, 0.10f}; h.emission = {0.0f, 0.0f, 0.0f};
                h.roughness = 0.88f; h.metallic = 0.0f; h.matClass = MaterialClass::Dielectric;
                h.objId = 3u; h.hit = true; h.isCheckerWall = false;
            }
        }
    }
    // Right green wall x = +2
    if (rd.x > 1e-6f) {
        const float t = (2.0f - ro.x) / rd.x;
        if (t > 1e-4f && t < h.t) {
            const Vec3 p = ro + rd * t;
            if (p.y >= -0.01f && p.y <= 3.01f && p.z >= -2.41f && p.z <= 3.61f) {
                h.t = t; h.pos = p; h.normal = {-1.0f, 0.0f, 0.0f};
                h.albedo = {0.12f, 0.76f, 0.22f}; h.emission = {0.0f, 0.0f, 0.0f};
                h.roughness = 0.88f; h.metallic = 0.0f; h.matClass = MaterialClass::Dielectric;
                h.objId = 4u; h.hit = true; h.isCheckerWall = false;
            }
        }
    }
    // Back high-frequency checkerboard wall z = -2.4
    if (rd.z < -1e-6f) {
        const float t = (-2.4f - ro.z) / rd.z;
        if (t > 1e-4f && t < h.t) {
            const Vec3 p = ro + rd * t;
            if (p.x >= -2.01f && p.x <= 2.01f && p.y >= -0.01f && p.y <= 3.01f) {
                h.t = t; h.pos = p; h.normal = {0.0f, 0.0f, 1.0f};
                const int cx = static_cast<int>(std::floor((p.x + 2.0f) * 5.0f));
                const int cy = static_cast<int>(std::floor(p.y * 5.0f));
                const bool bright = (((cx + cy) & 1) == 0);
                const float c = bright ? 0.84f : 0.16f;
                h.albedo = {c, c, c}; h.emission = {0.0f, 0.0f, 0.0f};
                h.roughness = 0.85f; h.metallic = 0.0f; h.matClass = MaterialClass::Dielectric;
                h.objId = 5u; h.hit = true; h.isCheckerWall = true;
            }
        }
    }
    // Front wall behind camera z = +3.6 (for bounces)
    if (rd.z > 1e-6f) {
        const float t = (3.6f - ro.z) / rd.z;
        if (t > 1e-4f && t < h.t) {
            const Vec3 p = ro + rd * t;
            if (p.x >= -2.01f && p.x <= 2.01f && p.y >= -0.01f && p.y <= 3.01f) {
                h.t = t; h.pos = p; h.normal = {0.0f, 0.0f, -1.0f};
                h.albedo = {0.55f, 0.55f, 0.58f}; h.emission = {0.0f, 0.0f, 0.0f};
                h.roughness = 0.9f; h.metallic = 0.0f; h.matClass = MaterialClass::Dielectric;
                h.objId = 6u; h.hit = true; h.isCheckerWall = false;
            }
        }
    }

    // Boxes
    for (const auto& b : kBoxes) {
        float tHit = 0.0f;
        Vec3 nHit{};
        if (intersectAabb(ro, rd, b.bmin, b.bmax, h.t, tHit, nHit)) {
            h.t = tHit; h.pos = ro + rd * tHit; h.normal = nHit;
            h.albedo = b.albedo; h.emission = {0.0f, 0.0f, 0.0f};
            h.roughness = b.roughness; h.metallic = b.metallic; h.matClass = b.mat;
            h.objId = b.id; h.hit = true; h.isCheckerWall = false;
        }
    }

    // Spheres
    for (const auto& s : kSpheres) {
        float tHit = 0.0f;
        Vec3 nHit{};
        if (intersectSphere(ro, rd, s.center, s.radius, h.t, tHit, nHit)) {
            h.t = tHit; h.pos = ro + rd * tHit; h.normal = nHit;
            h.albedo = s.albedo; h.emission = {0.0f, 0.0f, 0.0f};
            h.roughness = s.roughness; h.metallic = s.metallic; h.matClass = s.mat;
            h.objId = s.id; h.hit = true; h.isCheckerWall = false;
        }
    }

    return h;
}

bool isOccluded(Vec3 ro, Vec3 target) noexcept {
    const Vec3 delta = target - ro;
    const float dist = length(delta);
    if (dist <= 1e-4f) return false;
    const Vec3 rd = delta / dist;
    const HitInfo h = traceScene(ro, rd);
    return h.hit && h.t < dist - 2e-3f && h.objId != 99u;
}

void buildOrthonormalBasis(Vec3 n, Vec3& t, Vec3& b) noexcept {
    const Vec3 up = (std::fabs(n.y) < 0.99f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
    t = normalize(cross(up, n));
    b = cross(n, t);
}

Vec3 sampleCosineHemisphere(Vec3 n, cynnl::Rng& rng) noexcept {
    const float u1 = rng.nextUniform01();
    const float u2 = rng.nextUniform01();
    const float r = std::sqrt(u1);
    const float phi = 2.0f * kPi * u2;
    Vec3 t, b;
    buildOrthonormalBasis(n, t, b);
    const float x = r * std::cos(phi);
    const float y = r * std::sin(phi);
    const float z = std::sqrt(std::max(0.0f, 1.0f - u1));
    return normalize(t * x + b * y + n * z);
}

// Fast Raster Student shading: simple direct point light + flat ambient
// (intentionally NO soft area shadows, NO contact AO, NO GI color bleeding, NO SSS, NO fabric sheen)
Vec3 shadeFastRasterStudent(const HitInfo& h, Vec3 viewDir) noexcept {
    if (h.emission.x > 0.0f || h.emission.y > 0.0f || h.emission.z > 0.0f) {
        return h.emission;
    }

    const Vec3 lightPos{0.0f, kLightY - 0.05f, 0.0f};
    const Vec3 toL = lightPos - h.pos;
    const float dist2 = std::max(dot(toL, toL), 0.25f);
    const Vec3 lDir = toL / std::sqrt(dist2);
    const float ndl = std::max(dot(h.normal, lDir), 0.0f);

    // Light flux approximation without shadow ray or contact occlusion (classic cheap raster)
    const float lightArea = (2.0f * kLightHalfX) * (2.0f * kLightHalfZ);
    const float cosLight = std::max(lDir.y, 0.15f);
    const Vec3 directIrrad = kLightRadiance * (lightArea * cosLight / (kPi * dist2));

    // Flat constant ambient (no bounce color bleeding, no corner AO)
    const Vec3 flatAmbient{0.18f, 0.18f, 0.18f};
    Vec3 col = h.albedo * (directIrrad * ndl * (1.0f - 0.5f * h.metallic) + flatAmbient);

    // Simple Blinn-Phong highlight for metals/glossy surfaces
    const Vec3 halfV = normalize(lDir + viewDir);
    const float ndh = std::max(dot(h.normal, halfV), 0.0f);
    const float shininess = std::max(4.0f, 128.0f * (1.0f - h.roughness) * (1.0f - h.roughness));
    const float spec = std::pow(ndh, shininess) * (0.04f + 0.85f * h.metallic);
    const Vec3 specTint = h.albedo * h.metallic + Vec3{1.0f, 1.0f, 1.0f} * (1.0f - h.metallic);
    col = col + directIrrad * specTint * (spec * ndl * 0.45f);
    return col;
}

// Offline Path Tracing + True SSS + Contact Shadows + Multi-Bounce GI + Fabric Sheen Teacher
Vec3 tracePathTeacher(const HitInfo& primaryHit, Vec3 primaryRd, uint32_t maxBounces, cynnl::Rng& rng) noexcept {
    Vec3 radiance{0.0f, 0.0f, 0.0f};
    Vec3 throughput{1.0f, 1.0f, 1.0f};
    HitInfo h = primaryHit;
    Vec3 rd = primaryRd;

    const float lightArea = (2.0f * kLightHalfX) * (2.0f * kLightHalfZ);

    for (uint32_t bounce = 0u; bounce < maxBounces; ++bounce) {
        if (!h.hit) {
            break;
        }
        if (h.emission.x > 0.0f || h.emission.y > 0.0f || h.emission.z > 0.0f) {
            if (bounce == 0u) {
                radiance = radiance + throughput * h.emission;
            }
            break;
        }

        const Vec3 wo = rd * -1.0f;
        const float ndv = std::max(dot(h.normal, wo), 0.0f);

        // -------------------------------------------------------------------
        // True Subsurface Scattering (SSS) transport on Skin & Foliage spheres
        // Simulates multi-scatter volumetric transmission & warm wrap diffusion
        // -------------------------------------------------------------------
        if (h.matClass == MaterialClass::Skin || h.matClass == MaterialClass::Foliage) {
            const SphereDef* sph = (h.objId == 20u) ? &kSpheres[0] : &kSpheres[2];
            const Vec3 sigmaT = (h.matClass == MaterialClass::Skin)
                ? Vec3{1.55f, 4.10f, 7.60f}   // Warm red-dominant skin/wax extinction
                : Vec3{3.60f, 1.45f, 5.80f};  // Green-dominant translucent foliage extinction

            // Sample an entry/exit subsurface point on the same sphere (dipole/random-walk proxy)
            const Vec3 randDir = sampleCosineHemisphere(h.normal, rng);
            const float stepDist = 0.06f + 0.42f * rng.nextUniform01();
            // Move into volume and project back to nearest surface point on sphere
            const Vec3 probe = h.pos - h.normal * (0.35f * stepDist) + randDir * stepDist;
            const Vec3 exitN = normalize(probe - sph->center);
            const Vec3 exitP = sph->center + exitN * sph->radius;
            const float chord = length(exitP - h.pos);
            const Vec3 atten{
                std::exp(-sigmaT.x * chord),
                std::exp(-sigmaT.y * chord),
                std::exp(-sigmaT.z * chord)
            };

            // Direct area-light NEE evaluated at the subsurface exit point (gives warm wrapped terminator!)
            const Vec3 lp{
                (rng.nextUniform01() * 2.0f - 1.0f) * kLightHalfX,
                kLightY - 1e-3f,
                (rng.nextUniform01() * 2.0f - 1.0f) * kLightHalfZ
            };
            const Vec3 toL = lp - exitP;
            const float d2 = std::max(dot(toL, toL), 0.04f);
            const Vec3 lDir = toL / std::sqrt(d2);
            const float ndlExit = std::max(dot(exitN, lDir), 0.0f);
            const float cosL = std::max(lDir.y, 0.0f);
            if (ndlExit > 0.0f && cosL > 0.0f && !isOccluded(exitP + exitN * 2e-3f, lp)) {
                const float geom = (ndlExit * cosL * lightArea) / (kPi * d2);
                const Vec3 sssTint = (h.matClass == MaterialClass::Skin)
                    ? Vec3{1.15f, 0.72f, 0.52f}
                    : Vec3{0.62f, 1.12f, 0.36f};
                radiance = radiance + throughput * h.albedo * sssTint * atten * kLightRadiance * (geom * 0.72f);
            }
        }

        // -------------------------------------------------------------------
        // Next Event Estimation (NEE) to overhead area light -> crisp contact shadows!
        // -------------------------------------------------------------------
        {
            const Vec3 lp{
                (rng.nextUniform01() * 2.0f - 1.0f) * kLightHalfX,
                kLightY - 1e-3f,
                (rng.nextUniform01() * 2.0f - 1.0f) * kLightHalfZ
            };
            const Vec3 toL = lp - h.pos;
            const float dist2 = std::max(dot(toL, toL), 0.04f);
            const Vec3 lDir = toL / std::sqrt(dist2);
            const float ndl = std::max(dot(h.normal, lDir), 0.0f);
            const float cosL = std::max(lDir.y, 0.0f);
            if (ndl > 0.0f && cosL > 0.0f && !isOccluded(h.pos + h.normal * 2e-3f, lp)) {
                const float geom = (ndl * cosL * lightArea) / (kPi * dist2);
                Vec3 brdf = h.albedo * (1.0f - h.metallic);

                // Velvet / Fabric grazing sheen (Charlie-inspired retro-sheen)
                if (h.matClass == MaterialClass::Fabric) {
                    const float rim = std::pow(1.0f - ndv, 3.0f);
                    brdf = brdf + (h.albedo * 0.45f + Vec3{0.35f, 0.32f, 0.48f}) * (rim * 1.1f);
                }
                // Metal microfacet specular lobe
                if (h.metallic > 0.1f) {
                    const Vec3 hv = normalize(lDir + wo);
                    const float ndh = std::max(dot(h.normal, hv), 0.0f);
                    const float a = std::max(h.roughness * h.roughness, 0.02f);
                    const float a2 = a * a;
                    const float denom = ndh * ndh * (a2 - 1.0f) + 1.0f;
                    const float D = a2 / std::max(kPi * denom * denom, 1e-5f);
                    brdf = brdf + h.albedo * (h.metallic * std::min(D * 0.25f, 6.0f));
                }

                // Slightly attenuate surface direct on SSS materials since subsurface carries part of energy
                const float surfShare = isSssMaterial(static_cast<uint32_t>(h.matClass)) ? 0.58f : 1.0f;
                radiance = radiance + throughput * brdf * kLightRadiance * (geom * surfShare);
            }
        }

        // -------------------------------------------------------------------
        // Indirect Bounce (multi-bounce GI color bleeding + metallic reflections)
        // -------------------------------------------------------------------
        Vec3 nextDir{};
        if (h.metallic > 0.5f) {
            const Vec3 refl = reflect(rd, h.normal);
            const Vec3 jitter = sampleCosineHemisphere(h.normal, rng);
            nextDir = normalize(refl * (1.0f - h.roughness) + jitter * h.roughness);
            if (dot(nextDir, h.normal) <= 0.0f) {
                nextDir = sampleCosineHemisphere(h.normal, rng);
            }
            throughput = throughput * h.albedo;
        } else {
            nextDir = sampleCosineHemisphere(h.normal, rng);
            Vec3 bounceTint = h.albedo;
            if (h.matClass == MaterialClass::Fabric) {
                const float rim = std::pow(1.0f - ndv, 3.0f);
                bounceTint = bounceTint + Vec3{0.18f, 0.15f, 0.25f} * rim;
            }
            throughput = throughput * bounceTint;
        }

        // Russian roulette on deeper bounces
        if (bounce >= 2u) {
            const float p = std::clamp(std::max({throughput.x, throughput.y, throughput.z}), 0.1f, 0.95f);
            if (rng.nextUniform01() > p) {
                break;
            }
            throughput = throughput / p;
        }

        rd = nextDir;
        h = traceScene(h.pos + h.normal * 2e-3f, rd);
    }

    return radiance;
}

[[nodiscard]] bool isNearContactRegion(const HitInfo& h) noexcept {
    // Floor contact shadows near boxes and spheres, plus floor-wall creases
    if (h.objId == 1u) { // Floor
        // Near Box 1 or Box 3 base
        for (const auto& b : kBoxes) {
            if (b.bmin.y > 0.05f) continue;
            const float dx = std::max({b.bmin.x - h.pos.x, 0.0f, h.pos.x - b.bmax.x});
            const float dz = std::max({b.bmin.z - h.pos.z, 0.0f, h.pos.z - b.bmax.z});
            if (dx * dx + dz * dz < 0.28f * 0.28f) return true;
        }
        // Under spheres
        for (const auto& s : kSpheres) {
            const float dx = h.pos.x - s.center.x;
            const float dz = h.pos.z - s.center.z;
            if (dx * dx + dz * dz < (s.radius * 1.15f) * (s.radius * 1.15f)) return true;
        }
        // Floor-wall corner edges
        if (std::fabs(h.pos.x) > 1.72f || h.pos.z < -2.12f) return true;
    }
    return false;
}

[[nodiscard]] uint8_t toneMapByte(float v, float exposure) noexcept {
    const float x = std::max(v * exposure, 0.0f);
    // ACES filmic approximation (Narkowicz)
    const float mapped = std::clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), 0.0f, 1.0f);
    const float srgb = (mapped <= 0.0031308f)
        ? (12.92f * mapped)
        : (1.055f * std::pow(mapped, 1.0f / 2.4f) - 0.055f);
    return static_cast<uint8_t>(std::clamp(std::lround(srgb * 255.0f), 0l, 255l));
}

} // namespace

SceneCamera makeAnimatedCamera(float timeSec) noexcept {
    SceneCamera cam{};
    const float angle = 0.22f * std::sin(timeSec * 1.15f);
    const float bobY = 0.08f * std::sin(timeSec * 0.75f);
    cam.position = {
        std::sin(angle) * 3.10f,
        1.32f + bobY,
        std::cos(angle) * 3.10f
    };
    cam.target = {0.0f, 0.68f, -0.40f};
    cam.up = {0.0f, 1.0f, 0.0f};
    cam.fovYDeg = 46.0f;
    return cam;
}

void applyLookStyleToTeacher(
    std::span<Float4> teacherHDR,
    const GbufferView& gbuf,
    LookStyle style) noexcept {
    if (style == LookStyle::PhotorealPT) {
        return;
    }
    const size_t n = std::min(teacherHDR.size(), gbuf.pixelCount());
    for (size_t i = 0; i < n; ++i) {
        if (gbuf.baseColorHDR[i].w <= 0.0f) continue;
        Float4& c = teacherHDR[i];
        const float lum = rgbLuma(c.x, c.y, c.z);
        if (style == LookStyle::CinematicWarm) {
            // Golden warm highlights + subtle teal-warm shadow harmony + richer contrast
            const float contrast = 1.0f + 0.14f * std::tanh((lum - 0.35f) * 2.0f);
            c.x = std::max(c.x * 1.14f * contrast + 0.012f, 0.0f);
            c.y = std::max(c.y * 1.03f * contrast + 0.004f, 0.0f);
            c.z = std::max(c.z * 0.86f * contrast, 0.0f);
        } else if (style == LookStyle::MoodyNoir) {
            // Deep cool shadows + crisp high-contrast rim emphasis
            const float crush = 0.85f + 0.24f * std::tanh((lum - 0.42f) * 2.5f);
            c.x = std::max(c.x * 0.90f * crush, 0.0f);
            c.y = std::max(c.y * 0.96f * crush, 0.0f);
            c.z = std::max(c.z * 1.12f * crush, 0.0f);
        }
    }
}

SceneFrame renderShowcaseScene(const SceneRenderConfig& cfg) {
    SceneFrame frame{};
    frame.width = cfg.width;
    frame.height = cfg.height;
    frame.gbuffer.resize(cfg.width, cfg.height);
    const size_t n = static_cast<size_t>(cfg.width) * cfg.height;
    frame.teacherHDR.assign(n, Float4{0.0f, 0.0f, 0.0f, 1.0f});
    frame.contactMask.assign(n, 0u);
    frame.checkerMask.assign(n, 0u);
    frame.sssMask.assign(n, 0u);

    const CameraBasis currCam = buildCameraBasis(makeAnimatedCamera(cfg.timeSec), cfg.width, cfg.height);
    const CameraBasis prevCam = buildCameraBasis(makeAnimatedCamera(cfg.prevTimeSec), cfg.width, cfg.height);

    cynnl::parallelFor(cfg.height, [&](uint32_t yBegin, uint32_t yEnd, uint32_t) {
        for (uint32_t y = yBegin; y < yEnd; ++y) {
            for (uint32_t x = 0u; x < cfg.width; ++x) {
                const size_t idx = static_cast<size_t>(y) * cfg.width + x;
                const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(cfg.width);
                const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(cfg.height);

                const Vec3 rd = primaryRayDir(currCam, u, v);
                const HitInfo h = traceScene(currCam.origin, rd);

                if (!h.hit) {
                    frame.gbuffer.baseColorHDR[idx] = {0.02f, 0.02f, 0.03f, 0.0f};
                    frame.gbuffer.albedoRoughness[idx] = {0.0f, 0.0f, 0.0f, 1.0f};
                    frame.gbuffer.normalMetallic[idx] = {0.0f, 0.0f, 1.0f, 0.0f};
                    frame.gbuffer.depth[idx] = 100.0f;
                    frame.gbuffer.motionVectors[idx] = {0.0f, 0.0f};
                    frame.gbuffer.materialClassId[idx] = 0u;
                    frame.teacherHDR[idx] = frame.gbuffer.baseColorHDR[idx];
                    continue;
                }

                // Linear view-space depth along camera forward axis
                const float viewDepth = std::max(dot(h.pos - currCam.origin, currCam.forward), 0.05f);
                const Float2 prevUv = projectWorldToUv(prevCam, h.pos);
                const Float2 mv{prevUv.x - u, prevUv.y - v};

                const Vec3 fastCol = shadeFastRasterStudent(h, rd * -1.0f);
                const bool isLight = (h.objId == 99u);
                const float validMask = isLight ? 0.0f : 1.0f;

                frame.gbuffer.baseColorHDR[idx] = {fastCol.x, fastCol.y, fastCol.z, validMask};
                frame.gbuffer.albedoRoughness[idx] = {h.albedo.x, h.albedo.y, h.albedo.z, h.roughness};
                frame.gbuffer.normalMetallic[idx] = {h.normal.x, h.normal.y, h.normal.z, h.metallic};
                frame.gbuffer.depth[idx] = viewDepth;
                frame.gbuffer.motionVectors[idx] = mv;
                frame.gbuffer.materialClassId[idx] = static_cast<uint32_t>(h.matClass);

                frame.contactMask[idx] = isNearContactRegion(h) ? 1u : 0u;
                frame.checkerMask[idx] = h.isCheckerWall ? 1u : 0u;
                frame.sssMask[idx] = isSssMaterial(static_cast<uint32_t>(h.matClass)) ? 1u : 0u;

                if (cfg.renderTeacher) {
                    if (isLight) {
                        frame.teacherHDR[idx] = {fastCol.x, fastCol.y, fastCol.z, 0.0f};
                    } else {
                        cynnl::Rng rng(cfg.seed ^ (static_cast<uint64_t>(idx) * 0x9e3779b97f4a7c15ull) ^
                                       static_cast<uint64_t>(std::lround(cfg.timeSec * 1000.0f)) * 0x517cc1b727220a95ull);
                        Vec3 acc{0.0f, 0.0f, 0.0f};
                        const uint32_t spp = std::max(cfg.teacherSpp, 1u);
                        for (uint32_t s = 0u; s < spp; ++s) {
                            Vec3 sampleCol = tracePathTeacher(h, rd, cfg.maxBounces, rng);
                            // Soft firefly clamp for clean noise-free teacher targets
                            sampleCol.x = std::min(sampleCol.x, 12.0f);
                            sampleCol.y = std::min(sampleCol.y, 12.0f);
                            sampleCol.z = std::min(sampleCol.z, 12.0f);
                            acc = acc + sampleCol;
                        }
                        acc = acc / static_cast<float>(spp);
                        frame.teacherHDR[idx] = {acc.x, acc.y, acc.z, 1.0f};
                    }
                }
            }
        }
    }, 8u);

    if (cfg.renderTeacher && cfg.lookStyle != LookStyle::PhotorealPT) {
        applyLookStyleToTeacher(frame.teacherHDR, frame.gbuffer.view(), cfg.lookStyle);
    }

    return frame;
}

QualityMetrics evaluateQualityMetrics(
    std::span<const Float4> predHDR,
    std::span<const Float4> teacherHDR,
    uint32_t width,
    uint32_t height,
    std::span<const uint8_t> sssMask,
    std::span<const uint8_t> contactMask,
    std::span<const uint8_t> checkerMask) {
    const size_t n = static_cast<size_t>(width) * height;
    if (n == 0u || predHDR.size() != n || teacherHDR.size() != n) {
        return {};
    }

    auto tm = [](float x) noexcept -> double {
        const double v = std::max(static_cast<double>(x), 0.0);
        return v / (1.0 + v); // Smooth Reinhard [0, 1] for perceptual PSNR/SSIM
    };

    double sumSq = 0.0, sumRelSq = 0.0, sumTmSq = 0.0;
    double sumSssTmSq = 0.0, sumContactTmSq = 0.0;
    size_t cntAll = 0, cntSss = 0, cntContact = 0;

    // Global luma SSIM statistics (tone-mapped luminance)
    double muX = 0.0, muY = 0.0;
    std::vector<double> lumP(n, 0.0), lumT(n, 0.0);

    for (size_t i = 0; i < n; ++i) {
        if (teacherHDR[i].w <= 0.0f) continue;
        const double pr = predHDR[i].x, pg = predHDR[i].y, pb = predHDR[i].z;
        const double tr = teacherHDR[i].x, tg = teacherHDR[i].y, tb = teacherHDR[i].z;

        const double dr = pr - tr, dg = pg - tg, db = pb - tb;
        const double msePix = (dr * dr + dg * dg + db * db) / 3.0;
        const double denom = std::max(double(rgbLuma(float(tr), float(tg), float(tb))), 0.0) + 0.05;
        sumSq += msePix;
        sumRelSq += msePix / (denom * denom);

        const double tdr = tm(float(pr)) - tm(float(tr));
        const double tdg = tm(float(pg)) - tm(float(tg));
        const double tdb = tm(float(pb)) - tm(float(tb));
        const double tmMsePix = (tdr * tdr + tdg * tdg + tdb * tdb) / 3.0;
        sumTmSq += tmMsePix;
        ++cntAll;

        if (!sssMask.empty() && sssMask[i]) {
            sumSssTmSq += tmMsePix;
            ++cntSss;
        }
        if (!contactMask.empty() && contactMask[i]) {
            sumContactTmSq += tmMsePix;
            ++cntContact;
        }

        const double lp = tm(rgbLuma(float(pr), float(pg), float(pb)));
        const double lt = tm(rgbLuma(float(tr), float(tg), float(tb)));
        lumP[i] = lp;
        lumT[i] = lt;
        muX += lp;
        muY += lt;
    }

    QualityMetrics m{};
    if (cntAll == 0) return m;

    auto mseToPsnr = [](double mse) noexcept -> double {
        return -10.0 * std::log10(std::max(mse, 1e-12));
    };

    m.mseGlobal = sumSq / static_cast<double>(cntAll);
    m.relMseGlobal = sumRelSq / static_cast<double>(cntAll);
    m.psnrGlobalDb = mseToPsnr(sumTmSq / static_cast<double>(cntAll));
    if (cntSss > 0) m.psnrSssDb = mseToPsnr(sumSssTmSq / static_cast<double>(cntSss));
    if (cntContact > 0) m.psnrContactDb = mseToPsnr(sumContactTmSq / static_cast<double>(cntContact));

    // Patch-averaged SSIM over 4x4 non-overlapping tiles
    double ssimSum = 0.0;
    size_t tileCount = 0;
    constexpr double c1 = 0.01 * 0.01;
    constexpr double c2 = 0.03 * 0.03;
    for (uint32_t ty = 0u; ty + 4u <= height; ty += 4u) {
        for (uint32_t tx = 0u; tx + 4u <= width; tx += 4u) {
            double mx = 0.0, my = 0.0;
            int validCnt = 0;
            for (uint32_t dy = 0u; dy < 4u; ++dy) {
                for (uint32_t dx = 0u; dx < 4u; ++dx) {
                    const size_t idx = static_cast<size_t>(ty + dy) * width + (tx + dx);
                    if (teacherHDR[idx].w <= 0.0f) continue;
                    mx += lumP[idx];
                    my += lumT[idx];
                    ++validCnt;
                }
            }
            if (validCnt < 4) continue;
            mx /= validCnt;
            my /= validCnt;
            double vx = 0.0, vy = 0.0, cov = 0.0;
            for (uint32_t dy = 0u; dy < 4u; ++dy) {
                for (uint32_t dx = 0u; dx < 4u; ++dx) {
                    const size_t idx = static_cast<size_t>(ty + dy) * width + (tx + dx);
                    if (teacherHDR[idx].w <= 0.0f) continue;
                    const double ex = lumP[idx] - mx;
                    const double ey = lumT[idx] - my;
                    vx += ex * ex;
                    vy += ey * ey;
                    cov += ex * ey;
                }
            }
            vx /= validCnt;
            vy /= validCnt;
            cov /= validCnt;
            const double num = (2.0 * mx * my + c1) * (2.0 * cov + c2);
            const double den = (mx * mx + my * my + c1) * (vx + vy + c2);
            ssimSum += num / std::max(den, 1e-12);
            ++tileCount;
        }
    }
    m.ssimGlobal = (tileCount > 0) ? (ssimSum / static_cast<double>(tileCount)) : 1.0;

    // Checkerboard sharpness (high-frequency spatial gradient magnitude ratio on checkerMask)
    if (!checkerMask.empty() && checkerMask.size() == n) {
        double gradP = 0.0, gradT = 0.0;
        size_t chkCnt = 0;
        for (uint32_t y = 0u; y + 1u < height; ++y) {
            for (uint32_t x = 0u; x + 1u < width; ++x) {
                const size_t i = static_cast<size_t>(y) * width + x;
                if (!checkerMask[i] || !checkerMask[i + 1u] || !checkerMask[i + width]) continue;
                gradP += std::fabs(lumP[i + 1u] - lumP[i]) + std::fabs(lumP[i + width] - lumP[i]);
                gradT += std::fabs(lumT[i + 1u] - lumT[i]) + std::fabs(lumT[i + width] - lumT[i]);
                ++chkCnt;
            }
        }
        if (chkCnt > 0) {
            m.checkerSharpnessPred = gradP / static_cast<double>(chkCnt);
            m.checkerSharpnessTeacher = gradT / static_cast<double>(chkCnt);
            m.checkerSharpnessRatio = m.checkerSharpnessPred / std::max(m.checkerSharpnessTeacher, 1e-6);
        }
    }

    return m;
}

Status writeHdrPpm(
    const std::filesystem::path& path,
    std::span<const Float4> hdrImage,
    uint32_t width,
    uint32_t height,
    float exposure) {
    const size_t n = static_cast<size_t>(width) * height;
    if (n == 0u || hdrImage.size() != n) {
        return Status::error(StatusCode::InvalidArgument, "Invalid HDR image dimensions for PPM export");
    }
    if (path.has_parent_path()) {
        std::error_code ec;
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        return Status::error(StatusCode::IoError, "Cannot open PPM file: " + path.string());
    }
    ofs << "P6\n" << width << " " << height << "\n255\n";
    std::vector<uint8_t> rgb(n * 3u);
    for (size_t i = 0; i < n; ++i) {
        rgb[i * 3u + 0u] = toneMapByte(hdrImage[i].x, exposure);
        rgb[i * 3u + 1u] = toneMapByte(hdrImage[i].y, exposure);
        rgb[i * 3u + 2u] = toneMapByte(hdrImage[i].z, exposure);
    }
    ofs.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    return ofs ? Status::success() : Status::error(StatusCode::IoError, "Failed writing PPM file");
}

Status writeResidualVizPpm(
    const std::filesystem::path& path,
    std::span<const ResidualPacket> residuals,
    uint32_t width,
    uint32_t height) {
    const size_t n = static_cast<size_t>(width) * height;
    if (n == 0u || residuals.size() != n) {
        return Status::error(StatusCode::InvalidArgument, "Invalid residual dimensions for PPM export");
    }
    std::vector<Float4> viz(n);
    for (size_t i = 0; i < n; ++i) {
        const auto& p = residuals[i];
        // R: Contact AO darkening magnitude |1 - c_ao| * 2.5
        const float r = std::fabs(1.0f - p.r0.x) * 2.5f;
        // G: Indirect bounce + SSS positive energy
        const float g = (std::fabs(p.r1.x) + std::fabs(p.r1.y) + std::fabs(p.r1.z) +
                         std::fabs(p.r2.x) + std::fabs(p.r2.y) + std::fabs(p.r2.z)) * 0.8f;
        // B: Structure sheen/micro-contrast + tonal shift
        const float b = (std::fabs(p.r0.y) + std::fabs(p.r0.z) + std::fabs(p.r0.w)) * 2.5f +
                        (std::fabs(p.r1.w - 1.0f) + std::fabs(p.r2.w - 1.0f) + std::fabs(p.r3.x - 1.0f)) * 2.0f;
        viz[i] = {r, g, b, 1.0f};
    }
    return writeHdrPpm(path, viz, width, height, 1.4f);
}

} // namespace cy3dgne
