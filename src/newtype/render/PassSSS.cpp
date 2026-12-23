#include "newtype/render/PassSSS.h"
#include "newtype/render/BSSRDF.h"
#include "newtype/render/Shading.h"
#include "newtype/render/ProceduralTrace.h"
#include "newtype/core/FrameContext.h"
#include "newtype/core/Renderer.h"
#include "newtype/core/GpuGraveyard.h"
#include "newtype/util/Rng.h"
#include "newtype/util/Profiler.h"
#include "cinder/CinderImGui.h"

#include <luisa/luisa-compute.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/rtx/mesh.h>

#include <algorithm>
#include "newtype/render/EngineBindlessSlots.h"

namespace newtype {
namespace core {

using namespace luisa;
using namespace luisa::compute;
using namespace newtype::scene;
using namespace newtype::render;

//==============================================================================
// Release
//==============================================================================
void PassSSS::release() {
    _geom = nullptr;
    (void)_sssRadiance.release();
    (void)_sssParamsBuf.release();
}

//==============================================================================
// createImages — HALF4 simultaneous-access image + params buffer
//==============================================================================
void PassSSS::createImages(luisa::compute::Device& device, uint width, uint height) {
    GpuGraveyard::instance().retire(std::move(_sssRadiance));
    GpuGraveyard::instance().retire(std::move(_sssParamsBuf));

    // HALF4: 3 channels of demodulated radiance (per-channel strobing) + alpha.
    // simultaneous_access=true matches _accumBuffer/_specularBuffer so it's
    // safe to read in the shade shader on Renderer::stream().
    _sssRadiance = device.create_image<float>(PixelStorage::HALF4, width, height, 1u, true);
    _sssRadiance.set_name("sss_radiance");

    _sssParamsBuf = device.create_buffer<SSSParams>(1u);

    // radiusQuantile=0.5 (median): the 99.9th percentile
    // Burley radius is ~14x larger than the median, which exceeds typical scene
    // object sizes (1-unit sphere etc.) and causes the probe ray to miss the
    // actual surface. Lower quantile = smaller probe disk = more hits, at the
    // cost of truncating the long tail (~50% of energy at q=0.5). The probe
    // estimator divides accepted contributions by q (rejection-sampling
    // normalization), so the estimate is unbiased FOR THE TRUNCATED profile —
    // the tail beyond R(q) is still lost energy, only the dimming bias is gone.
    _sssParamsCpu.radiusQuantile       = 0.5f;
    _sssParamsCpu.scatterDistanceScale = 1.0f;
    _sssParamsCpu.nLocalFloor          = 1e-3f;
}

//==============================================================================
// _populateParams — copy CPU staging struct to GPU buffer
//==============================================================================
void PassSSS::_populateParams(luisa::compute::CommandList& cmdlist) noexcept {
    // _sssParamsCpu is a class member because cmdlist << copy_from(&local)
    // is deferred; a stack-local struct would be freed before the GPU reads it.
    // Clamp radiusQuantile to the quantile function's valid domain
    // [0.2, 1 - 1e-3]: u = 1 - xi reaches 0 at xi = 1 and the closed-form
    // inversion yields an infinite radius; below ~0.2 the truncated tail
    // makes the 1/q boost explode. Covers JSON-loaded configs that bypass
    // the UI drag range.
    _sssParamsCpu.radiusQuantile = std::clamp(_sssParamsCpu.radiusQuantile, 0.2f, 1.0f - 1e-3f);
    cmdlist << _sssParamsBuf.copy_from(&_sssParamsCpu);
}

//==============================================================================
// compile / recompileCallables
//==============================================================================
void PassSSS::compile(luisa::compute::Device& device,
                      scene::Geometry& geom,
                      const SurfaceResolverPoly& resolver) {
    _geom = &geom;
    compileImpl(device, resolver);
}

// Callable-DLL hot-reload arm: behavior-neutral today (the type-6 gate makes
// the baked resolver dead code for custom materials) but keeps the reload
// invariant simple — see the PassSSS.h recompileCallables comment.
void PassSSS::recompileCallables(luisa::compute::Device& device,
                                 const SurfaceResolverPoly& resolver) {
    compileImpl(device, resolver);
}

void PassSSS::compileImpl(luisa::compute::Device& device,
                          const SurfaceResolverPoly& resolver) {

    using Vertex   = MeshShape::GpuVertex;
    using Triangle = luisa::compute::Triangle;

    _probeShader = device.compile<2>([&](
        BufferVar<SSSParams> sss_params,
        ImageFloat            sss_radiance,
        ImageFloat            gbuf_depth,
        ImageUInt             gbuf_vis,
        ImageFloat            gbuf_bary_motion,
        UInt                  frame_count,
        AccelVar              accel,
        Var<util::CameraData> camera,
        BindlessVar engine_bindless,   // engine invariant slots
        BufferVar<LightSampler::TriangleLight> triangle_lights,
        BufferVar<luisa::uint4> instance_buffer,
        BufferVar<luisa::float4x4> instance_transform_buffer,
        BufferVar<MaterialData> material_buffer,
        Var<SceneGeometryParams> scene_params,
        ImageFloat gbuf_ray_cone,
        BindlessVar           vertex_bindless,
        BindlessVar           tex_bindless,
        Var<LightSamplingParams> light_params,
        UInt cbField
#if NT_ENABLE_PROCEDURAL
        , BindlessVar proc_bindless
#endif
    ) noexcept {
        set_name("SSS_Probe");
            // Light-domain buffers via engine slots (uniform-index path).
            auto triangle_vertices    = newtype::render::engine_buffer<newtype::render::LightSampler::TriangleVertexData>(engine_bindless, newtype::render::kSlot_TriangleVertices);
            auto alias_table          = newtype::render::engine_buffer<newtype::render::AliasEntry>(engine_bindless, newtype::render::kSlot_AliasTable);
            UInt emissive_count       = light_params.emissive_count;
            Float total_power_inv     = light_params.total_power_inv;
            Float emissive_count_inv  = light_params.emissive_count_inv;
            // Instance/transform/material arrive as direct Buffer args; slots
            // 0/1/3 of the engine bindless array stay populated — LC array
            // semantics are slot-population-sensitive (no holes allowed).
            Float tex_lod_bias                  = scene_params.tex_lod_bias;
        set_block_size(16u, 16u, 1u);

        UInt2 coord = dispatch_id().xy();
        UInt2 resolution = dispatch_size().xy();
        $if(any(coord >= resolution)) { $return(); };

        // P29b: checkerboard halving — the compacted index maps to this
        // thread's active pixel (the DI candidate kernel's mapping); every
        // gbuf read and the radiance write use the full-res coordinate, so
        // shade's read is unchanged. Odd width: the mapped x can reach
        // resolution.x — those threads carry no active pixel and return
        // without writing.
        $if(cbField != 0u) {
            coord = make_uint2(coord.x << 1u, coord.y);
            coord.x = coord.x + ((coord.y + cbField) & 1u);
            resolution = make_uint2(min(resolution.x * 2u, gbuf_vis.size().x), resolution.y);
            $if(coord.x >= resolution.x) { $return(); };
        };

        auto p = sss_params.read(0u);

        UInt4 vis   = gbuf_vis.read(coord);
        UInt  inst_id = vis.x;

        // P29c: the zero-write rides each early-out instead of running
        // unconditionally at the top — contributing pixels write exactly
        // once (today: the pre-write plus the accepted write = two HALF4
        // stores per SSS pixel), and sky/glass/point/procedural/material
        // pixels keep today's zero the shade kernel reads. The depth read
        // moves behind the geometry gates for the same reason.
        $if(inst_id == ~0u) { sss_radiance.write(coord, make_float4(0.0f)); $return(); };

        UInt  prim_id       = vis.y & 0x3FFFFFFFu;
        Bool  is_glass      = (vis.y >> 31u) > 0u;
        Bool  is_point      = ((vis.y >> 30u) & 1u) > 0u;
        Bool  is_procedural = ((vis.y >> 29u) & 1u) > 0u;

        $if(is_glass | is_point | is_procedural) {
            sss_radiance.write(coord, make_float4(0.0f)); $return();
        };

        Float depth = gbuf_depth.read(coord).x;
        UInt4 inst_data = instance_buffer.read(inst_id);
        Var<MaterialData> material = material_buffer.read(Expr{ inst_data.y & 0xFFu });

        // Only run on Subsurface materials with flatness > 0 (HK gate) that
        // are NOT thin-wall (diffuse_trans > 0 keeps the HK/transmission
        // BSDF lobes as the sole model — a volumetric probe here would
        // double-count with the thin transmission lobe).
        $if(material.type != 6u) { sss_radiance.write(coord, make_float4(0.0f)); $return(); };
        $if(material.flatness <= 0.0f) { sss_radiance.write(coord, make_float4(0.0f)); $return(); };
        $if(material.diffuse_trans > 0.0f) { sss_radiance.write(coord, make_float4(0.0f)); $return(); };

        // P29d: without lights the probe ray and both surface resolves are
        // dead work — the NEE block below is their only consumer. (The host
        // still dispatches: skipping it would leave stale radiance after a
        // light removal.)
        $if(emissive_count == 0u) { sss_radiance.write(coord, make_float4(0.0f)); $return(); };

        Float4 barymotion = gbuf_bary_motion.read(coord);
        Float2 bary = barymotion.xy();

        Float2 ndc = (make_float2(coord) + 0.5f) / make_float2(resolution) * 2.0f - 1.0f;
        auto ray = camera->generate_ray(ndc);
        Float3 wo = -normalize(ray->direction());
        Float3 world_pos = ray->origin() + ray->direction() * depth;

        // Resolve surface at x0 (camera pixel) — needed for albedo, geo_ns.
        auto instance_xform = instance_transform_buffer.read(inst_id);
        SurfaceData surface = resolve_surface_from_instance(
            resolver, vertex_bindless, tex_bindless,
            inst_data, prim_id, bary,
            material_buffer, wo,
            instance_xform,
            cast<Float>(frame_count),
            (make_float2(coord) + 0.5f) / make_float2(resolution),
                        resolution.x, resolution.y, inst_id
                        #if NT_ENABLE_RAYCONES
                        , cone_apply_lod_bias(gbuf_ray_cone.read(coord).x, tex_lod_bias)
                        #endif
                        );

        Float3 geo_ns   = surface.geo_ns;
        Float3 facing_ns = ite(dot(wo, geo_ns) < 0.0f, -geo_ns, geo_ns);

        // === Burley setup ===
        // Use tinted albedo (albedo * attenuation) — matches HK's effective BRDF
        // albedo so the SSS profile picks up the absorption tint. Without this,
        // a white albedo + red attenuation would produce untinted SSS (red tint
        // appears only in HK reflection, not in the probe contribution).
        Float3 tinted_albedo = surface.albedo * surface.attenuation;
        Float3 s_rgb = bssrdf_scatter_distance(tinted_albedo)
                     * material.attenuation_distance
                     * p.scatterDistanceScale;

        // Per-frame random channel strobing — 1 of 3 per frame, x3 scale.
        // Frame-coherent so accum fills in over 3+ frames.
        UInt seed = util::xxhash32(make_uint3(
            coord.x * 1973u + coord.y * 9277u,
            frame_count,
            0x9E3779B9u));
        UInt channel = seed % 3u;
        Float s_ch = ite(channel == 0u, s_rgb.x,
                      ite(channel == 1u, s_rgb.y, s_rgb.z));

        Float radius_max = bssrdf_sample_radius(p.radiusQuantile, s_ch);

        seed = util::lcg_ui(seed);
        Float u_radius = util::uniform_uint_to_float(seed);
        seed = util::lcg_ui(seed);
        Float u_phi    = util::uniform_uint_to_float(seed);
        seed = util::lcg_ui(seed);
        Float u_axis   = util::uniform_uint_to_float(seed);

        // P29a: sample the TRUNCATED profile directly — u_radius * q maps
        // the unit draw onto [0, R(q)] through the same complementary-CDF
        // inverse, so the rejection half of today's pixels disappears along
        // with the 1/q boost below (same expectation, lower variance).
        // radius_max stays for the probe disk geometry.
        Float q = clamp(p.radiusQuantile, 1e-3f, 1.0f);
        Float radius = bssrdf_sample_radius(u_radius * q, s_ch);

        Float phi = u_phi * 2.0f * pi;

        // Build orthonormal basis (columns: t, b, n) — make_orthonormal_basis
        // returns a 3x3 whose columns are (b1, b2, normal).
        Float3x3 tnb = make_orthonormal_basis_upstream(facing_ns);
        // NaN guard: initialize to defaults before branching.
        Float3 axis_n = facing_ns;
        Float3 axis_t = tnb[0];
        Float3 axis_b = tnb[1];
        Float  axis_weight = 0.5f;
        $if(u_axis < 0.5f) {
            axis_n = facing_ns; axis_t = tnb[0]; axis_b = tnb[1]; axis_weight = 0.5f;
        } $elif(u_axis < 0.75f) {
            axis_n = tnb[0];    axis_t = facing_ns; axis_b = tnb[1]; axis_weight = 0.25f;
        } $else {
            axis_n = tnb[1];    axis_t = facing_ns; axis_b = tnb[0]; axis_weight = 0.25f;
        };

        // === Probe ray (polar disk per ReSTIR-SSS reference) ===
        // Origin sits on a virtual disk of radius `radius_max` perpendicular
        // to `axis_n` and offset by `radius_max` along `axis_n`. The probe
        // ray travels along -axis_n. Each point on the source disk maps to
        // a unique exit point on the surface at chord distance up to 2*radius_max.
        Float3 origin = world_pos
                      + radius_max * axis_n
                      + (cos(phi) * radius) * axis_t
                      + (sin(phi) * radius) * axis_b;
        Float3 dir = -axis_n;
        Float sphere_frac = sqrt(radius_max * radius_max - radius * radius);
        Float tMin = max(radius_max - sphere_frac, 1e-4f);
        // Zero scatter distance (radius == radius_max == 0) would give
        // tMax = 0 < tMin - keep the ray valid.
        Float tMax = max(radius_max + sphere_frac, tMin);
        auto probe_ray = make_ray(origin, dir, tMin, tMax);
        auto probe_hit = render::trace_closest(accel, probe_ray
#if NT_ENABLE_PROCEDURAL
            , proc_bindless
#endif
        );

        $if(probe_hit->miss()) { sss_radiance.write(coord, make_float4(0.0f)); $return(); };

        $if(probe_hit.inst != inst_id) { sss_radiance.write(coord, make_float4(0.0f)); $return(); };

        // === Resolve geometry at exit point x2 ===
        // probe_hit.inst == inst_id verified above — reuse x0's inst_data +
        // instance_xform (saves 2 buffer reads per SSS pixel).
        UInt   x2_prim  = probe_hit.prim;
        Float2 x2_bary  = probe_hit.bary;
        auto   x2_tri   = vertex_bindless.buffer<Triangle>(inst_data.w).read(x2_prim);
        auto   x2_v0    = vertex_bindless.buffer<Vertex>(inst_data.z).read(x2_tri.i0);
        auto   x2_v1    = vertex_bindless.buffer<Vertex>(inst_data.z).read(x2_tri.i1);
        auto   x2_v2    = vertex_bindless.buffer<Vertex>(inst_data.z).read(x2_tri.i2);
        Float  x2_b2    = 1.0f - x2_bary.x - x2_bary.y;
        Float3 x2_obj_p = x2_v0->position() * x2_b2
                        + x2_v1->position() * x2_bary.x
                        + x2_v2->position() * x2_bary.y;
        Float3 x2_obj_n = normalize(
                            x2_v0->normal() * x2_b2
                          + x2_v1->normal() * x2_bary.x
                          + x2_v2->normal() * x2_bary.y);
        Float3 x2_pos = make_float3(instance_xform * make_float4(x2_obj_p, 1.0f));
        Float3 x2_ns  = transform_normal(instance_xform, x2_obj_n);

        // Surface-to-disk Jacobian: tilted exit surface needs |dot(axis_n, x2_ns)|.
        Float n_local = abs(dot(axis_n, x2_ns));
        $if(n_local < p.nLocalFloor) { sss_radiance.write(coord, make_float4(0.0f)); $return(); };

        // === Sample one light (single-technique NEE, no MIS) ===
        Bool contributed = def(false);
        {
            UInt lseed = util::xxhash32(make_uint4(
                coord.x * 1973u + coord.y * 9277u,
                frame_count,
                x2_prim,
                0x85EBCA6Bu));
            lseed = util::lcg_ui(lseed);
            Float u_select = util::uniform_uint_to_float(lseed);
            lseed = util::lcg_ui(lseed);
            Float u_tri_x  = util::uniform_uint_to_float(lseed);
            lseed = util::lcg_ui(lseed);
            Float u_tri_y  = util::uniform_uint_to_float(lseed);

            Float u_scaled = u_select * cast<Float>(emissive_count);
            UInt  aidx = cast<uint>(u_scaled);
            aidx = min(aidx, emissive_count - 1u);
            Var<AliasEntry> entry = alias_table.read(aidx);
            UInt light_idx = ite(u_scaled - cast<Float>(aidx) < entry.pdf,
                                 entry.triangle_index, entry.alias_index);
            light_idx = min(light_idx, emissive_count - 1u);

            auto tri_light = triangle_lights.read(light_idx);
            auto verts     = triangle_vertices.read(light_idx);

            // Uniform area-weighted triangle sample (matches the GI/shade pattern).
            Float su = sqrt(u_tri_x);
            Float2 bary_light = make_float2(1.0f - su, u_tri_y * su);
            Float3 light_point = bary_light.x * verts.v0
                               + bary_light.y * verts.v1
                               + (1.0f - bary_light.x - bary_light.y) * verts.v2;

            Float3 light_n_unaligned = normalize(
                cross(verts.v1 - verts.v0, verts.v2 - verts.v0));
            Float3 to_light_x2 = light_point - x2_pos;
            Float3 light_n = ite(dot(light_n_unaligned, to_light_x2) >= 0.0f,
                                 light_n_unaligned, -light_n_unaligned);

            Float3 to_light  = light_point - x2_pos;
            Float  dist_sq   = max(dot(to_light, to_light), 1e-6f);
            Float3 light_dir = to_light * rsqrt(dist_sq);
            Float  cos_x2    = max(0.0f, dot(x2_ns, light_dir));

            $if(cos_x2 > 0.0f) {
                Float offset = max(0.001f * sqrt(dist_sq), 1e-4f);
                Float3 origin2 = x2_pos + x2_ns * offset;
                auto s_ray = make_ray(origin2, light_dir, 0.0f, sqrt(dist_sq) - offset);
                Bool occluded = render::trace_occluded(accel, s_ray
#if NT_ENABLE_PROCEDURAL
                    , proc_bindless
#endif
                );

                $if(!occluded & tri_light.pdf > 0.0f & tri_light.area > 0.0f) {
                    // Hidden lights carry pdf == 0: the divide below would
                    // inflate the estimate by 1e10 without this gate.
                    Float cos_light = max(0.0f, dot(light_n, -light_dir));

                    Float3 Le_rgb = tri_light->emission();
                    Float Le = ite(channel == 0u, Le_rgb.x,
                                ite(channel == 1u, Le_rgb.y, Le_rgb.z));

                    Float ior_ratio = (material.ior - 1.0f) / (material.ior + 1.0f);
                    Float R0 = sqr(ior_ratio);
                    Float F_x0 = 1.0f - fresnel_schlick(R0, abs(dot(facing_ns, wo)));
                    Float F_x2 = 1.0f - fresnel_schlick(R0, cos_x2);

                    // Geometry term (light → x2). The probe ray already accounts
                    // for the x0→x2 transport via the BSSRDF disk sample.
                    Float geom_visible = Le * cos_x2 * cos_light / dist_sq;

                    // Source pdf in solid angle ≈ pdf_select * area_to_solid_angle.
                    // For an area-sampled light: p_area = tri_light.pdf / tri_light.area
                    // (kUniformLightSampling path uses emissive_count_inv / area).
                    Float source_pdf = tri_light.pdf / tri_light.area;
                    source_pdf = max(source_pdf, 1e-10f);

                    // === Corrected single-sample estimator ===
                    // R(r_p) cancels between S and p_x2; remaining denom = n_local.
                    // The x3 scale compensates for the 1/3 channel strobe.
                    // P29a: the radius draw IS the truncated inverse CDF
                    // (u_radius * q) — no rejection normalization, no 1/q
                    // factor; every pixel traces and contributes.
                    Float sss_c = (3.0f / axis_weight)
                                * F_x0 * F_x2 * (1.0f / pi)
                                * geom_visible
                                / (n_local * source_pdf);

                    // Write only to the chosen channel slot; others get 0 this
                    // frame. ReLAX temporal accum fills them in.
                    Float3 out_rgb = make_float3(
                        ite(channel == 0u, sss_c, 0.0f),
                        ite(channel == 1u, sss_c, 0.0f),
                        ite(channel == 2u, sss_c, 0.0f));

                    sss_radiance.write(coord, make_float4(out_rgb, 1.0f));
                    contributed = true;
                };
            };
        };
        // P29c: every path that reaches here without contributing keeps
        // today's zero — one write instead of the unconditional head write.
        $if(!contributed) { sss_radiance.write(coord, make_float4(0.0f)); };
    });
}

//==============================================================================
// renderProbe
//==============================================================================
void PassSSS::renderProbe(luisa::compute::CommandList& cmdlist, const FrameContext& ctx) {
    if (_paramDirty) {
        _populateParams(cmdlist);
        _paramDirty = false;
    }

    auto& ls = ctx.lightSampler;
    LightSamplingParams light_params{ ls.emissive_triangle_count(), ls.total_power_inv(), ls.emissive_count_inv() };

    SceneGeometryParams scene_params{ ctx.texLodBias };

    cmdlist << _probeShader(
        _sssParamsBuf,
        _sssRadiance,
        ctx.gbufDepth,
        ctx.gbufVis,
        ctx.gbufBaryMotion,
        ctx.frameCount,
        _geom->tlas(),
        ctx.camera,
        *ctx.engineBindless,
        ls.triangle_buffer(),
        ctx.geometry.instance_buffer(), ctx.geometry.instance_transform_buffer(), ctx.materialPool.buffer(),
        scene_params, ctx.gbufRayCone,
        _geom->vertex_bindless(),
        ctx.materialPool.textures(),
        light_params,
        ctx.cbField
#if NT_ENABLE_PROCEDURAL
        , *ctx.procBindless
#endif
    ).dispatch(ctx.cbField != 0u ? (ctx.width + 1u) / 2u : ctx.width, ctx.height);
}

void PassSSS::drawUi() {
    if (ImGui::CollapsingHeader("SubSurfaceScattering")) {
        _paramDirty |= ImGui::DragFloat("Distance Scale", &_sssParamsCpu.scatterDistanceScale, .005f, .5f, 2.5f);
        _paramDirty |= ImGui::DragFloat("Radius Quantile", &_sssParamsCpu.radiusQuantile, .005f, .2f, 1.0f - 1e-3f);
    }
}

}
}
