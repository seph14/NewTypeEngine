#pragma once

// Ray-cone texture LOD — port of the RTXPT v1.9.0 core (Rtxpt/Shaders/
// PathTracer/Utils/TexLODHelpers.hlsli, PathTracerHelpers.hlsli), adapted
// to the LuisaCompute DSL and NTE's resolve chain (no ray payload: cone
// state lives in kernel locals + the G-buffer cone image).
//
// References:
// - "Strategies for Texture Level-of-Detail for Real-Time Ray Tracing",
//   Akenine-Moller et al., Ray Tracing Gems, ch. 20
// - "Improved Shader and Texture Level-of-Detail using Ray Cones",
//   Akenine-Moller et al., JCGT 10(1), 2021 — growth-factor justification
//
// Spread angle convention (matches RTXPT): the WHOLE cone angle, not the
// half angle. Cone width is the full footprint diameter at the current
// ray origin.

#include <luisa/luisa-compute.h>
#include <luisa/dsl/sugar.h>
#include "newtype/core/Config.h"

namespace newtype::render {

using namespace luisa;
using namespace luisa::compute;

// Object-space direction to world (M·v, columns gathered). Defined in
// Shading.h beside the cofactor frame; forward-declared here because
// Shading.h includes this header first and cone_triangle_lod_constant
// needs the direction rule (BUG-08: edges are directions, not normals).
[[nodiscard]] inline Float3 transform_vector(const Float4x4& xform, Float3 v) noexcept;

/// Texture-independent lambda that always clamps to mip 0 — the floor of
/// cone_safe_log2, matching what a zero-width cone produces. Default for
/// LOD parameters of resolve-chain functions whose caller has no cone
/// state yet: keeps every un-wired call site on today's mip-0 behavior.
/// (Outside the feature gate: perturb_normal's default arg references it.)
constexpr float kConeLodDisabled = -126.0f;

#if NT_ENABLE_RAYCONES

//==============================================================================
// Texture slot metadata packing
//==============================================================================
// MaterialData texture index fields pack the bindless slot together with
// the texture's mip metadata so shaders never need GetDimensions (the DX
// lowering of tex2d.size(level) discards the mip-count output). The -1
// "no texture" sentinel is untouched, and every packed value stays
// non-negative so the existing `texIdx >= 0` validity idiom keeps working.
//
//   bits  0..15 : bindless slot        (kMaxTextures = 4096, ample headroom)
//   bits 16..20 : mip level count      (5 bits, max 31 — full 1x1 chain of
//                                        a 16K texture needs 15)
//   bits 21..28 : baseLOD, 4.4 fixed   (log2(sqrt(w*h)) * 16; removes the
//                                        power-of-two assumption of RTXPT's
//                                        integer log2(w*h))
//   bit  29..31 : zero (keeps the packed int positive)
//
// Host-side packer: TextureConverter::pack_texture_slot (TextureConverter.h).
// Mirrors RTXPT PathTracerSurfaceBridgeDonut.hlsli:62-70.

struct TexSlotInfo {
    UInt  slot;        // bindless array index
    Float mip_levels;  // chain length (>= 1)
    Float base_lod;    // log2(sqrt(w*h)) — ideal LOD at 1:1 texel:pixel
};

/// Unpack a MaterialData texture-index field. Accepts the -1 sentinel
/// (yields slot 0, mip 0 — the caller's `>= 0` branch skips the fetch, and
/// the safe slot keeps speculative evaluation from faulting).
[[nodiscard]] inline TexSlotInfo unpack_tex_slot(Expr<int> packed_tex) noexcept {
    UInt packed = cast<UInt>(ite(packed_tex >= 0, packed_tex, 0));
    TexSlotInfo t;
    t.slot       = packed & 0xFFFFu;
    t.mip_levels = cast<Float>((packed >> 16u) & 0x1Fu);
    t.base_lod   = cast<Float>(packed >> 21u) * (1.0f / 16.0f);
    return t;
}

//==============================================================================
// Cone math core
//==============================================================================

/// log2 clamped to a valid domain — returns [-126, 127] (RTXPT SafeLog2).
[[nodiscard]] inline Float cone_safe_log2(Float x) noexcept {
    return log2(clamp(x, 1.17549435e-38f/*FLT_MIN*/, 3.40282347e38f/*FLT_MAX*/));
}

/// Per-pixel spread angle at the camera (RTXPT PathTracerShared.h:138).
/// fov is the vertical field of view in radians; viewport_h the render
/// height in pixels. The result is the whole cone angle.
[[nodiscard]] inline Float camera_cone_spread_angle(Float fov_y, UInt viewport_h) noexcept {
    return atan(2.0f * tan(fov_y * 0.5f) / cast<Float>(viewport_h));
}

[[nodiscard]] inline Float cone_propagate(Float width, Float spread_angle, Float t) noexcept {
    return width + spread_angle * t;
}

/// Uniform-spherical-cap angle of a BSDF sample pdf (RTXPT
/// ComputeRayConeSpreadAngleExpansionByScatterPDF core): omega = 1/pdf,
/// alpha = 2*acos(1 - omega/(2*pi)). The cone growth heuristic applies it
/// with factor 0.3 (see below); the firefly-K decay applies it with 1.0.
[[nodiscard]] inline Float cone_scatter_cap_angle(Float bsdf_pdf,
                                                  Float growth_factor) noexcept {
    Float omega = 1.0f / bsdf_pdf;
    Float cos_a = clamp(1.0f - omega * (1.0f / (2.0f * 3.14159265358979f)), -1.0f, 1.0f);
    return growth_factor * 2.0f * acos(cos_a);
}

/// Per-scatter angle growth from the BSDF sample pdf (RTXPT
/// ComputeRayConeSpreadAngleExpansionByScatterPDF). Treats the lobe as a
/// uniform spherical cap: omega = 1/pdf, alpha = 2*acos(1 - omega/2pi).
/// Growth factor 0.3 is a deliberate underestimate — MC + temporal AA
/// punish overblur more than undersampling (JCGT 10(1), ch. 3).
[[nodiscard]] inline Float cone_growth_by_scatter_pdf(Float bsdf_pdf) noexcept {
    return cone_scatter_cap_angle(bsdf_pdf, 0.3f);
}

/// Angle growth from roughness where no pdf is available (RTXPT
/// ComputeRayConeSpreadAngleExpansionByRoughness): 0.6 * sigma with sigma
/// from the GGX variance of the roughness-squared lobe.
[[nodiscard]] inline Float cone_growth_by_roughness(Float roughness) noexcept {
    Float r = clamp(roughness, 0.0f, 1.0f);
    Float ggx_alpha = r * r;                 // RoughnessToVariance(sqrt(r)): alpha = r
    Float s = ggx_alpha * ggx_alpha;
    s = min(s, 0.99f);
    Float sigma2 = (s / (1.0f - s)) * 0.5f;
    return 0.6f * sqrt(sigma2);
}

/// Per-scatter firefly-threshold decay (RTXPT ComputeNewScatterFireflyFilterK,
/// PathTracerHelpers.hlsli:185-193): shrink the clamp threshold the deeper
/// the path bounces, in proportion to how tight the scatter lobe was —
///   K_new = K * (32 / (32 + a^2)) * sqrt(lobeP),  a = cap angle (factor 1.0)
/// k = 32 and the sqrt(lobeP) term are RTXPT-empirical. lobeP is folded
/// into the pdf for mixture-pdf samplers (NTE samples the full BSDF pdf),
/// so this port passes lobeP = 1. Delta events (pdf 0) keep K unchanged,
/// mirroring "delta does not grow the cone". Floor 1e-5 per RTXPT.
[[nodiscard]] inline Float cone_firefly_filter_k(Float current_k, Float bounce_pdf) noexcept {
    Float angle = ite(bounce_pdf > 0.0f,
                      cone_scatter_cap_angle(bounce_pdf, 1.0f), 0.0f);
    Float p = 32.0f / (32.0f + angle * angle);
    return max(1e-5f, current_k * p);
}

/// Per-triangle texture LOD constant (RTXPT computeRayConeTriangleLODValue):
///   delta_t = 0.5 * log2(Ta / Pa)
///   Ta = |uv10.x * uv20.y - uv20.x * uv10.y|        (2x UV area)
///   Pa = |cross(e01 * M, e02 * M)|                  (2x world area)
/// Vertices are OBJECT space; `instance_transform` is the object-to-world
/// matrix (only its 3x3 part matters — LC float4x4 is COLUMN-major, so the
/// direction transform gathers columns: transform_vector, the same rule the
/// position path uses). Edges are directions, not normals — the plain
/// columns are exact for rotations and uniform scale, and only mis-size the
/// LOD under non-uniform scale or shear, where the cone is approximate.
[[nodiscard]] inline Float cone_triangle_lod_constant(
    Float3 v0, Float3 v1, Float3 v2,
    Float2 uv0, Float2 uv1, Float2 uv2,
    const Float4x4& instance_transform) noexcept {

    Float2 uv10 = uv1 - uv0;
    Float2 uv20 = uv2 - uv0;
    Float Ta = abs(uv10.x * uv20.y - uv20.x * uv10.y);

    // World-space edges: M·e (direction transform, no translation)
    Float3 e01o = v1 - v0;
    Float3 e02o = v2 - v0;
    Float3 e01 = transform_vector(instance_transform, e01o);
    Float3 e02 = transform_vector(instance_transform, e02o);

    Float3 world_normal = cross(e01, e02);   // length = 2x world triangle area
    Float Pa = length(world_normal);
    return 0.5f * cone_safe_log2(Ta / Pa);
}

/// Texture-independent per-fetch lambda (RTXPT RayCone::computeLOD with
/// moreDetailOnSlopes = true, as RTXPT's bridge always requests):
///   lambda = delta_t + log2(width / sqrt(|dot(dir, normal)|))
/// `dir` may be the ray direction or -wo (abs makes them equivalent).
/// Callers add the per-texture base_lod (= RTXPT's 0.5*log2(w*h)) and the clamp (below).
/// cone_width = 0 (the "no cone state" default) drives log2 to -126, so
/// the clamped LOD lands at mip 0 — exactly the pre-cone behavior.
[[nodiscard]] inline Float cone_compute_lod(
    Float cone_width, Float delta_t,
    Float3 dir, Float3 normal) noexcept {
    Float normal_term = abs(dot(dir, normal));
    normal_term = sqrt(normal_term);
    return delta_t + cone_safe_log2(cone_width / normal_term);
}

//==============================================================================
// Per-fetch LOD assembly
//==============================================================================

/// Final SampleLevel argument for a texture fetch:
///   lambda = lambda_tex_independent + base_lod   (= RTXPT's 0.5*log2(w*h))
///   lambda = clamp(lambda, 0, min(mip_levels - 1, max(mip_levels - 5, base_lod - 4)))
/// The 16x16 floor ("mipLevels - 5") matches RTXPT TextureSampler.hlsli —
/// quality + sampling coherence. RTXPT's form assumes a 1x1-terminated
/// chain, where mip_levels - 5 >= base_lod - 4 always holds and the second
/// min term is inert; this engine also ships truncated (BCn-compressed)
/// chains whose last level is coarser than 1x1 (BUG-20(b): the count is
/// packed by TextureConverter and stops below 64px width), so the extra
/// min keeps a truncated chain from clamping BELOW its last existing
/// level — the fetch stays in-range instead of aliasing against the top.
/// On full chains the value is bit-identical to the old form.
[[nodiscard]] inline Float cone_sample_lod(Float lambda_tex_independent,
                                           const TexSlotInfo& t) noexcept {
    // t.base_lod is already log2(sqrt(w*h)) == RTXPT's 0.5*log2(w*h) —
    // added once, NOT halved again (the ideal LOD at 1:1 texel:pixel).
    Float lambda = lambda_tex_independent + t.base_lod;
    return clamp(lambda, 0.0f,
                 min(t.mip_levels - 1.0f,
                     max(t.mip_levels - 5.0f, t.base_lod - 4.0f)));
}

/// Per-fetch LOD bias (RTXPT texLODBias, PathTracerBridgeDonut.hlsli:82 +
/// TextureSampler.hlsli:126-134): RTXPT adds the bias to the texture-
/// independent lambda BEFORE the per-texture base_lod and the mips-5
/// clamp. Scaling the cone width by 2^bias is the exact log2 identity of
/// that (log2(w * 2^b) = log2(w) + b), so the bias rides the existing
/// cone_width plumbing of every resolve call instead of a new argument:
/// propagation state (locals + the G-buffer image) stays in physical
/// units; only the fetch footprint shifts. A zero (disabled) cone width
/// stays zero — the mip-0 invariant holds at any bias.
[[nodiscard]] inline Float cone_apply_lod_bias(Float cone_width,
                                               Expr<float> tex_lod_bias) noexcept {
    return cone_width * exp2(tex_lod_bias);
}

//==============================================================================
// Debug visualization
//==============================================================================

/// Jet-style heat gradient for LOD debug views (RTXPT GradientHeatMap,
/// PathTracer/Utils/Utils.hlsli:105; shadertoy.com/view/llKGWG by
/// joshliebe). `t` saturates to [0,1]; RTXPT feeds it
/// `1 - lambda / (mipLevels - 1)` so red = sharpest (mip 0), blue = deepest.
[[nodiscard]] inline Float3 cone_gradient_heatmap(Float t) noexcept {
    t = saturate(t);
    Float r = smoothstep(0.5f, 0.8f, t);
    r = ite(t >= 0.90f, r * (1.1f - t) * 5.0f, r);
    Float g = ite(t > 0.7f, smoothstep(1.0f, 0.7f, t), smoothstep(0.0f, 0.7f, t));
    Float b = smoothstep(1.0f, 0.0f, t);
    b = ite(t <= 0.3f, b * (t * (1.0f / 0.3f)), b);
    return make_float3(r, g, b);
}

#endif

}
