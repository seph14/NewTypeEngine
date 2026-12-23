#include "newtype/render/PassSharc.h"
#include "newtype/render/Shading.h"
#include "newtype/render/ProceduralTrace.h"
#include "newtype/core/FrameContext.h"
#include "newtype/core/GpuGraveyard.h"
#include "newtype/core/Renderer.h"
#include "newtype/util/Rng.h"
#include "newtype/util/Profiler.h"
#include "cinder/CinderImGui.h"
#include "cinder/Log.h"

#include <algorithm>

#include <luisa/luisa-compute.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/rtx/mesh.h>
#include "newtype/render/EngineBindlessSlots.h"

namespace newtype {
namespace core {

using namespace luisa;
using namespace luisa::compute;
using namespace newtype::scene;
using namespace newtype::render;

//==============================================================================
// Kernel-side cache bundle helper — selects the Config-driven insert route
// (Sharc.h: SharcEngineCache). BufferVar members are move-only, so the bundle
// aggregates from the kernel arguments directly (harness pattern).
//==============================================================================
namespace {

// Template: if constexpr only discards the dead route inside a template —
// in a plain function both branches would need to compile.
template<bool UseLock = SharcEngineCache::uses_lock_buffer>
[[nodiscard]] inline auto make_sharc_cache(
    BufferVar<SharcKeyHost> &&entries, BufferVar<uint> &&locks,
    BufferVar<uint4> &&accum, BufferVar<SharcPackedData> &&resolved,
    UInt capacity, Float radiance_scale) noexcept {
    if constexpr (UseLock) {
        return SharcLockCache<SharcEngineLayout>{std::move(entries), std::move(locks),
                                                  std::move(accum), std::move(resolved),
                                                  capacity, radiance_scale};
    } else {
        return SharcCache<SharcEngineLayout>{std::move(entries), std::move(accum),
                                             std::move(resolved), capacity, radiance_scale};
    }
}

}// anonymous namespace

//==============================================================================
// compile / recompileCallables
//==============================================================================
void PassSharc::compile(luisa::compute::Device& device,
                        scene::Geometry& geom,
                        const SurfaceResolverPoly& resolver) {
    _geom = &geom;
    compileImpl(device, resolver, /*resolverOnly=*/false);
}

// Callable-DLL hot-reload arm: Sharc_Update resolves every path hit with no
// material-type gate, so a reload that swaps resolver bodies must rebuild it
// or the cache keeps training the pre-edit look (the reload's full accum
// reset clears the cache, then the stale kernel re-trains it wrong).
void PassSharc::recompileCallables(luisa::compute::Device& device,
                                   const SurfaceResolverPoly& resolver) {
    compileImpl(device, resolver, /*resolverOnly=*/true);
}

void PassSharc::compileImpl(luisa::compute::Device& device,
                            const SurfaceResolverPoly& resolver, bool resolverOnly) {

    //==========================================================================
    // Update kernel: sparse (1 pixel per downscaleFactor^2 tile) multi-bounce
    // camera paths with NEE feed SharcUpdateHit/UpdateMiss/SetThroughput.
    //==========================================================================
    _updateShader = device.compile<2>([&](
        BufferVar<SharcParams> params,
        BufferVar<SharcKeyHost> entries,
        BufferVar<uint>         locks,
        BufferVar<uint4>        accum,
        BufferVar<SharcPackedData> resolved,
        ImageUInt               seed_image,
        UInt                    frame_count,
        AccelVar                accel,
        Var<util::CameraData>   camera,
        BindlessVar engine_bindless,
        BufferVar<LightSampler::TriangleLight> triangle_lights,
        BufferVar<luisa::uint4> instance_buffer,
        BufferVar<luisa::float4x4> instance_transform_buffer,
        BufferVar<MaterialData> material_buffer,
        Var<SceneGeometryParams> scene_params,
        BindlessVar             vertex_bindless,
        BindlessVar             tex_bindless,
        Var<LightSamplingParams> light_params,
        Var<EnvLightParams> env_params,
        ImageFloat envmap,
        Float                   env_exposure_val,
        BufferVar<render::PresampledEnvCandidate> presample_env_tiles,
        UInt                    presample_env_total_entries,
        UInt                    hasTransparentShadowCasters,
        UInt                    res_x,
        UInt                    res_y
#if NT_ENABLE_PROCEDURAL
        ,
        BindlessVar             proc_bindless
#endif
    ) noexcept {
        set_name("Sharc_Update");
Float   env_integral         = env_params.env_integral;
        Float   env_integral_excl    = env_params.env_integral_excl;
        UInt    sun_stream_on        = env_params.sun_stream_on;
        Float3  sun_dir_local        = env_params.sun_dir_local;
        Float   sun_cos_radius       = env_params.sun_cos_radius;
        Float   sun_inv_omega        = env_params.sun_inv_omega;
        UInt    env_width            = env_params.env_width;
        UInt    env_height           = env_params.env_height;
        Float3x3 env_rotation        = env_params.env_rotation;
            auto triangle_vertices    = newtype::render::engine_buffer<newtype::render::LightSampler::TriangleVertexData>(engine_bindless, newtype::render::kSlot_TriangleVertices);
            auto alias_table          = newtype::render::engine_buffer<newtype::render::AliasEntry>(engine_bindless, newtype::render::kSlot_AliasTable);
            UInt emissive_count       = light_params.emissive_count;
            Float total_power_inv     = light_params.total_power_inv;
            Float emissive_count_inv  = light_params.emissive_count_inv;
            // M28: instance/transform/material are direct Buffer args again (slots
            // 0/1/3 signature-retired; the array KEEPS them populated - no holes:
            // the LC array semantics are slot-population-sensitive, M28 P1 record);
            // the dead prev hoist is deleted (temporal kernels only).
            Float tex_lod_bias                  = scene_params.tex_lod_bias;
        set_block_size(16u, 16u, 1u);
        set_warp_size(32u); // SM6.6 for the native 64-bit CAS insert route

        auto p = params.read(0u);
        SharcGridParams grid{camera->position, kSharcGridLogarithmBase,
                             p.sceneScale, p.levelBias};
        SharcEngineCache cache = make_sharc_cache(std::move(entries), std::move(locks), std::move(accum), std::move(resolved), p.capacity, p.radianceScale);

        UInt d = max(p.downscaleFactor, 1u);
        UInt2 tile = dispatch_id().xy();
        UInt sel = util::xxhash32(make_uint3(tile.x, tile.y, frame_count));
        UInt2 offs = make_uint2(sel % d, (sel / d) % d);
        UInt2 coord = tile * d + offs;
        UInt2 resolution = make_uint2(res_x, res_y);
        $if(any(coord >= resolution)) { $return(); };

        UInt base_seed = seed_image.read(coord).x;

        // Jittered camera ray within the pixel (AA + coverage over time).
        UInt sj = util::xxhash32(make_uint3(coord.x, coord.y, frame_count ^ 0x51ed270bu));
        Float jx = util::uniform_uint_to_float(sj);
        Float jy = util::uniform_uint_to_float(util::xxhash32(make_uint2(sj, 0x9e3779b9u)));
        Float2 ndc = ((make_float2(coord) + make_float2(jx, jy)) /
                      make_float2(resolution)) * 2.0f - 1.0f;
        auto ray = camera->generate_ray(ndc);

        Float3 origin = ray->origin();
        Float3 dir = ray->direction();
        Float3 wo = -dir;

        SharcState state;
        sharc_init(state);
#if NT_ENABLE_RAYCONES
        // Cone state for the update walk (camera re-init; the per-pixel
        // jitter is a sampling offset, not the footprint).
        Float cone_ang = camera_cone_spread_angle(radians(camera->fov), resolution.y);
        Float cone_w = def(0.0f);
#endif

        $for(b, 0u, p.updateBounces) {
            auto hit = render::trace_closest(accel, make_ray(origin, dir, 0.001f, 1e10f)
#if NT_ENABLE_PROCEDURAL
                , proc_bindless
#endif
            );
            $if(hit->miss()) {
                // The callee drops bounce-0 misses (no voxel yet to
                // back-propagate into) — skip the environment evaluation
                // that would only feed it.
                $if(state.path_length > 0u) {
                    sharc_update_miss(cache, state,
                        eval_envmap_radiance(dir, envmap, env_width, env_height,
                                             env_rotation, env_exposure_val));
                };
                $break;
            };

#if NT_ENABLE_PROCEDURAL
            $if(hit.is_procedural) { $break; };
#endif

            UInt hit_inst = hit.inst;
            UInt hit_prim = hit.prim;
            Float hit_t = hit.committed_ray_t;
#if NT_ENABLE_RAYCONES
            cone_w = cone_propagate(cone_w, cone_ang, hit_t);
#endif

            UInt4 inst_data = instance_buffer.read(hit_inst);
            Var<MaterialData> mat = material_buffer.read(Expr{ inst_data.y & 0xFFu });

            SurfaceData surface = resolve_surface_from_instance(
                resolver, vertex_bindless, tex_bindless,
                inst_data, hit_prim, hit.bary,
                material_buffer, wo,
                instance_transform_buffer.read(hit_inst),
                                0.0f, make_float2(0.0f), 0u, 0u, hit_inst
#if NT_ENABLE_RAYCONES
            , cone_apply_lod_bias(cone_w, tex_lod_bias)
#endif
            );

            // SHARC gate: roughness floored at update-path hits so the cache
            // only ever sees non-delta lobes (delta transport is not cacheable).
            Float roughness = max(surface.roughness, p.roughnessMin);

            Float3 direct = def(make_float3(0.0f));
            // One composed BSDF per bounce (M11d): the resolved surface's
            // view with the roughnessMin floor preserved — the cache's
            // non-delta gate — shared by the NEE arms below and the
            // scatter tail.
            MaterialBSDF bsdf = make_bsdf_roughened(surface.make_bsdf(), p.roughnessMin);
            $if(Expr{ mat.type == 12u } & Expr{ mat.meta < 0.5f }) {
                // Unlit/emissive: radiance is the emissive albedo.
                direct = surface.albedo;
            } $elif(surface.bsdf_type != 3u) {

                Float3 sel_dir = def(make_float3(0.0f, 1.0f, 0.0f));
                Float sel_dist = def(0.0f); // 0 = env (infinite)
                Float3 sel_mc = def(make_float3(0.0f));
                Bool have = def(false);

                UInt seed = util::xxhash32(
                    make_uint3(base_seed, hit_prim, frame_count ^ cast<UInt>(b)));
                seed = util::lcg_ui(seed);
                Float u_select = util::uniform_uint_to_float(seed);
                seed = util::lcg_ui(seed);
                Float u_tri_x = util::uniform_uint_to_float(seed);
                seed = util::lcg_ui(seed);
                Float u_tri_y = util::uniform_uint_to_float(seed);

                $if(emissive_count > 0u) {
                    Float u_scaled = u_select * cast<Float>(emissive_count);
                    UInt idx = cast<uint>(u_scaled);
                    idx = min(idx, emissive_count - 1u);
                    Var<AliasEntry> entry = alias_table.read(idx);
                    UInt light_idx = ite(u_scaled - cast<Float>(idx) < entry.pdf,
                                         entry.triangle_index, entry.alias_index);
                    light_idx = min(light_idx, emissive_count - 1u);
                    auto verts = triangle_vertices.read(light_idx);
                    Float su = sqrt(u_tri_x);
                    Float2 bary_light = make_float2(1.0f - su, u_tri_y * su);
                    Float3 light_point = bary_light.x * verts.v0
                                       + bary_light.y * verts.v1
                                       + (1.0f - bary_light.x - bary_light.y) * verts.v2;
                    Float3 to_light = light_point - surface.position;
                    Float light_dist = length(to_light);
                    Float3 light_dir = to_light * (1.0f / max(light_dist, 1e-6f));
                    Float cos_hit = max(0.0f, dot(surface.ns, light_dir));
	                    $if(cos_hit > 0.0f & Expr{ light_dist > 0.05f }) {
	                        auto tri_light = triangle_lights.read(light_idx);
	                        // Hidden lights carry pdf == 0: gate before the divide or
	                        // the 1e-10 floor makes sel_mc = illum * 1e10.
	                        $if(tri_light.pdf > 0.0f & tri_light.area > 0.0f) {
	                            Float source_pdf = tri_light.pdf / tri_light.area;
	                            source_pdf = max(source_pdf, 1e-10f);
	                            Float3 light_normal = tri_light->normal();
	                            Float cos_light = max(0.0f, dot(light_normal, -light_dir));
	                            Float dist_sq = light_dist * light_dist;
	                            Float3 illum = evaluate_direct_illuminance_with_geometry(
	                                bsdf, tri_light->emission(), light_dir, dist_sq,
	                                cos_hit, cos_light, surface.ns, wo);
	                            sel_mc = illum / source_pdf;
	                            sel_dir = light_dir;
	                            sel_dist = light_dist;
	                            have = true;
	                        };
	                    };
                };

                $if(!have & Expr{ env_integral > 0.0f } &
                    Expr{ presample_env_total_entries > 0u }) {
                    UInt eseed = util::xxhash32(make_uint3(seed, 0xabcdefu, 0x1234u));
                    UInt entry_idx = eseed % presample_env_total_entries;
                    auto pc = presample_env_tiles.read(entry_idx);
                    // P20b: direction and raw texel ride the pool entry.
                    Float3 env_dir = pc.dir;
                    Float3 env_rad = pc.radiance * env_exposure_val;
                    Float cos_hit = max(0.0f, dot(surface.ns, env_dir));
                    $if(cos_hit > 0.0f) {
                        Float3 contrib = evaluate_env_contribution(
                            bsdf, env_rad, env_dir, surface.ns, wo);
                        sel_mc = contrib * pc.inv_source_pdf;
                        sel_dir = env_dir;
                        sel_dist = 0.0f;
                        have = true;
                    };
                };

                $if(have) {
                    Float s_offset = max(0.001f * hit_t, 1e-4f);
                    Float shadow_tmax = ite(sel_dist > 0.0f, sel_dist - s_offset, 1e10f);
                    auto shadow_ray = make_ray(
                        surface.position + surface.ns * s_offset + sel_dir * (0.25f * s_offset),
                        sel_dir, s_offset, shadow_tmax);
                    Bool visible = def(true);
                    $if(hasTransparentShadowCasters == 0u) {
                        visible = !render::trace_occluded(accel, shadow_ray
#if NT_ENABLE_PROCEDURAL
                            , proc_bindless
#endif
                        );
                    } $else {
                        auto shadow_hit = render::trace_closest(accel, shadow_ray
#if NT_ENABLE_PROCEDURAL
                            , proc_bindless
#endif
                        );
                        visible = shadow_hit->miss();
                        $if(!visible) {
#if NT_ENABLE_PROCEDURAL
                            // Procedural blocker: inst is the shared proc TLAS slot
                            // (out of range for instance_buffer) — classify via the
                            // AABB's own material layers. Emissive passes; no
                            // alpha-cutout on procedural geometry today.
                            $if(shadow_hit.is_procedural) {
                                Var<scene::ProcInstanceData> s_proc = proc_bindless
                                    .buffer<scene::ProcInstanceData>(render::kSlot_ProcInstances)
                                    .read(shadow_hit.prim);
                                Var<MaterialData> s_mat =
                                    material_buffer.read(Expr{ s_proc.material_layers & 0xFFu });
                                visible = (s_mat.type == 5u);
                            } $else {
#endif
                                UInt4 s_inst_data = instance_buffer.read(shadow_hit.inst);
                                Var<MaterialData> s_mat =
                                    material_buffer.read(Expr{ s_inst_data.y & 0xFFu });
                                visible = (s_mat.type == 5u) |
                                    is_alpha_cutout(s_mat, vertex_bindless, tex_bindless,
                                                    s_inst_data, shadow_hit.prim, shadow_hit.bary);
#if NT_ENABLE_PROCEDURAL
                            };
#endif
                        };
                    };
                    $if(visible) { direct = sel_mc; };
                };
            };

            // Firefly clamp — quantized uint accumulation has no headroom for
            // spikes (fp16 storage clamps at 65504 on the resolve side anyway).
            Float dl = luminance(direct);
            direct = ite(dl > p.maxRadiance, direct * (p.maxRadiance / max(dl, 1e-8f)), direct);

            UInt resample_seed = util::xxhash32(
                make_uint3(base_seed ^ cast<UInt>(b), hit_prim, frame_count));
            Float u_resample = util::uniform_uint_to_float(resample_seed);

            Bool cont = sharc_update_hit(cache, grid, state, surface.position,
                                         surface.ns, direct, u_resample);
            // Break also on the last bounce: the scatter tail below only
            // feeds the next iteration, and state has no readers after
            // the loop.
            $if(!cont | (b + 1u == p.updateBounces)) { $break; };

            // ---- Sample the next segment (roughness floored => non-delta; the
            // hoisted per-bounce construction) ----
            UInt bseed = util::xxhash32(make_uint3(base_seed, cast<UInt>(b) + 7919u, hit_prim));
            auto pcg = util::pcg2d(make_uint2(bseed, bseed ^ 0x68bc21ebu));
            Float2 u_brdf = make_float2(util::uniform_uint_to_float(pcg.x),
                                        util::uniform_uint_to_float(pcg.y));
            Float brdf_pdf = def(0.0f);
            Float3 wi = bsdf.sample(wo, surface.ns, u_brdf, brdf_pdf);
            Float cos_wi = dot(wi, surface.ns);
            $if(brdf_pdf <= 1e-6f | Expr{ cos_wi } <= 1e-4f) { $break; };

            Float3 seg_throughput = bsdf.evaluate(wo, wi, surface.ns) *
                                    max(cos_wi, 0.0f) / brdf_pdf;
#if NT_ENABLE_RAYCONES
            cone_ang = min(cone_ang + cone_growth_by_scatter_pdf(brdf_pdf),
                6.28318530718f);
#endif
            sharc_set_throughput(state, seg_throughput);

            Float offset = max(0.001f * hit_t, 1e-4f);
            origin = surface.position + surface.ns * offset;
            dir = wi;
            wo = -wi;
        };

        // Advance the per-pixel RNG stream (GI's seed-rotation pattern).
        seed_image.write(coord, make_uint4(
            util::xxhash32(make_uint2(coord.x * 1973u + coord.y * 9277u, base_seed))));
    });

    if (!resolverOnly) {
        //==========================================================================
        // Resolve kernel: 1 thread/entry — EWMA + eviction + probe-window recovery
        // + adjacent-level blending (ported sharc_resolve_entry).
        //==========================================================================
        _resolveShader = device.compile<1>([&](
            BufferVar<SharcParams> params,
            BufferVar<SharcKeyHost> entries,
            BufferVar<uint>         locks,
            BufferVar<uint4>        accum,
            BufferVar<SharcPackedData> resolved,
            Var<util::CameraData>   camera
        ) noexcept {
            set_name("Sharc_Resolve");
            set_block_size(256u, 1u, 1u);
            set_warp_size(32u);

            auto p = params.read(0u);
            SharcGridParams grid{camera->position, kSharcGridLogarithmBase,
                                 p.sceneScale, p.levelBias};
            SharcResolveParams resolve{camera->prev_position,
                                       p.accumulationFrameNum, p.staleFrameNumMax};
            SharcEngineCache cache = make_sharc_cache(std::move(entries), std::move(locks), std::move(accum), std::move(resolved), p.capacity, p.radianceScale);

            sharc_resolve_entry(cache, grid, resolve, dispatch_id().x);
        });

        //==========================================================================
        // Clear kernel: reset all buffers to the empty-entry state (scene edits,
        // toggles, first frame).
        //==========================================================================
        _clearShader = device.compile<1>([&](
            BufferVar<SharcKeyHost> entries,
            BufferVar<uint>         locks,
            BufferVar<uint4>        accum,
            BufferVar<SharcPackedData> resolved,
            UInt                    capacity
        ) noexcept {
            set_name("Sharc_Clear");
            set_block_size(256u, 1u, 1u);
            set_warp_size(32u);

            UInt i = dispatch_id().x;
            $if(i < capacity) {
                entries.write(i, def<SharcKeyHost>(static_cast<SharcKeyHost>(0)));
                locks.write(i, 0u);
                accum.write(i, make_uint4(0u));
                resolved.write(i, sharc_zero_packed_data());
            };
        });

        //==========================================================================
        // Occupancy counter kernel: atomic count of valid entries.
        //==========================================================================
        _countShader = device.compile<1>([&](
            BufferVar<SharcKeyHost> entries,
            BufferVar<uint>         stats,
            UInt                    capacity
        ) noexcept {
            set_name("Sharc_Count");
            set_block_size(256u, 1u, 1u);
            set_warp_size(32u);

            UInt i = dispatch_id().x;
            $if(i < capacity) {
                auto key = entries.read(i);
                $if(key != def<SharcKeyHost>(static_cast<SharcKeyHost>(0))) {
                    stats.atomic(0u).fetch_add(1u);
                };
            };
        });
    } // end resolverOnly gate (Sharc_Resolve/Clear/Count - resolver-free)

    //==========================================================================
    // Debug view: colored hash of the primary surface's cache entry, or the
    // bucket occupancy heat at that surface.
    //==========================================================================
#if NT_DEBUG_VIZ
    _debugShader = device.compile<2>([&](
        BufferVar<SharcParams> params,
        BufferVar<SharcKeyHost> entries,
        ImageFloat              target,
        ImageFloat              gbuf_depth,
        ImageUInt               gbuf_vis,
        ImageFloat              gbuf_bary_motion,
        Var<util::CameraData>   camera,
        BufferVar<luisa::uint4> instance_buffer,
        BufferVar<luisa::float4x4> instance_transform_buffer,
        BufferVar<MaterialData> material_buffer,
        Var<SceneGeometryParams> scene_params,
        ImageFloat gbuf_ray_cone,
        BindlessVar             vertex_bindless,
        BindlessVar             tex_bindless,
        UInt                    mode
    ) noexcept {
        set_name("Sharc_Debug");
            // M28: instance/transform/material are direct Buffer args again (slots
            // 0/1/3 signature-retired; the array KEEPS them populated - no holes:
            // the LC array semantics are slot-population-sensitive, M28 P1 record);
            // the dead prev hoist is deleted (temporal kernels only). M29: the dead
            // simkey hoist and the engine-array ARG are pruned too (DXIL audit:
            // declared-but-unread; population/ensures unchanged).
            Float tex_lod_bias                  = scene_params.tex_lod_bias;
        set_block_size(16u, 16u, 1u);

        UInt2 coord = dispatch_id().xy();
        UInt2 resolution = dispatch_size().xy();
        $if(any(coord >= resolution)) { $return(); };

        auto p = params.read(0u);
        SharcGridParams grid{camera->position, kSharcGridLogarithmBase,
                             p.sceneScale, p.levelBias};

        Float depth = gbuf_depth.read(coord).x;
        UInt4 vis = gbuf_vis.read(coord);
        UInt inst_id = vis.x;
        Float3 color = def(make_float3(0.0f));

        $if(inst_id != ~0u) {
            UInt prim_id = vis.y & 0x3FFFFFFFu;
            Float2 bary = gbuf_bary_motion.read(coord).xy();

            Float2 ndc = (make_float2(coord) + 0.5f) / make_float2(resolution) * 2.0f - 1.0f;
            auto ray = camera->generate_ray(ndc);
            Float3 wo = -normalize(ray->direction());

            UInt4 inst_data = instance_buffer.read(inst_id);
            SurfaceData surface = resolve_surface_from_instance(
                resolver, vertex_bindless, tex_bindless,
                inst_data, prim_id, bary,
                material_buffer, wo,
                instance_transform_buffer.read(inst_id),
                0.0f, (make_float2(coord) + 0.5f) / make_float2(resolution),
                                resolution.x, resolution.y, inst_id
                                #if NT_ENABLE_RAYCONES
                                , cone_apply_lod_bias(gbuf_ray_cone.read(coord).x, tex_lod_bias)
                                #endif
                                );

            $if(mode == 1u) {
                color = sharc_debug_colored_hash<SharcEngineLayout>(
                    surface.position, surface.ns, grid);
            } $elif(mode == 2u) {
                // Bucket occupancy: fraction of the 16-slot probe bucket that
                // holds any entry (heat: blue 0 -> red 1).
                Float voxel_size;
                auto key = sharc_compute_spatial_hash<SharcEngineLayout>(
                    surface.position, surface.ns, grid, voxel_size);
                UInt base_slot = sharc_get_base_slot<SharcEngineLayout>(key, p.capacity);
                UInt used = 0u;
                $for(offset, 0u, kSharcBucketSize) {
                    auto stored = entries.read(base_slot + offset);
                    used = used + ite(stored != def<SharcKeyHost>(
                        static_cast<SharcKeyHost>(0)), 1u, 0u);
                };
                Float frac = cast<Float>(used) * (1.0f / static_cast<float>(kSharcBucketSize));
                color = make_float3(frac, frac * frac, 1.0f - frac) * frac;
            };
        };

        target.write(coord, make_float4(color, 1.0f));
    });
#endif
}

//==============================================================================
// createResources
//==============================================================================
void PassSharc::createResources(luisa::compute::Device& device, uint entriesNum) {
    _entriesNum = render::sharc_validate_capacity(entriesNum);
    if (_entriesNum == 0u) {
        CI_LOG_E("PassSharc: entriesNum must be a power of two >= "
                 << kSharcBucketSize << " (got " << entriesNum
                 << "); falling back to the default "
                 << kSharcDefaultEntriesNum << " entries.");
        _entriesNum = kSharcDefaultEntriesNum;
    }

    // Retire the previous generation (no-ops on first allocation): the
    // previous frame's SHARC passes may still be reading these.
    GpuGraveyard::instance().retire(std::move(_entriesBuf));
    GpuGraveyard::instance().retire(std::move(_locksBuf));
    GpuGraveyard::instance().retire(std::move(_accumBuf));
    GpuGraveyard::instance().retire(std::move(_resolvedBuf));
    GpuGraveyard::instance().retire(std::move(_statsBuf));
    GpuGraveyard::instance().retire(std::move(_queryStatsBuf));
    GpuGraveyard::instance().retire(std::move(_paramsBuf));

    _entriesBuf  = device.create_buffer<SharcKeyHost>(_entriesNum);
    _locksBuf    = device.create_buffer<uint>(_entriesNum);
    _accumBuf    = device.create_buffer<uint4>(_entriesNum);
    _resolvedBuf = device.create_buffer<SharcPackedData>(_entriesNum);
    _statsBuf    = device.create_buffer<uint>(1u);
    // Slots 0-4: GI hit/miss, gather hit/miss, gather refl fallbacks. (The
    // M11c census extension to 12 slots died with its instrument at M31 —
    // docs/m31-config-flag-sunset-plan.md.)
    _queryStatsBuf = device.create_buffer<uint>(5u);
    _paramsBuf   = device.create_buffer<SharcParams>(1u);

    _entriesBuf.set_name("sharc_entries");
    _locksBuf.set_name("sharc_locks");
    _accumBuf.set_name("sharc_accumulation");
    _resolvedBuf.set_name("sharc_resolved");
    _statsBuf.set_name("sharc_stats");
    _queryStatsBuf.set_name("sharc_query_stats");
    _paramsBuf.set_name("sharc_params");

    // Poll completion event (submitPolls -> readPolls; see those headers).
    // PRESERVED across recreations: destroying/recreating a timeline event on
    // every resize wore on LuisaCompute's event/fence plumbing (stale
    // CommandQueue::Wait values around each scale change — see resize-TDR
    // debugging 2026-09-16) and served no purpose: the event has no size
    // dependence. Create only on the first call.
    if (!_pollEvent) {
        _pollEvent = device.create_timeline_event();
        _pollFence = 0u;
        _pollQueued = false;
    }

    // Zero the query counters once up front: unlike the occupancy counter
    // (zeroed in the same poll that dispatches it), these accumulate during
    // normal GI/gather frames, so the first poll must start from a known value.
    // Same stream as all SHARC traffic — FIFO ordering covers the racing
    // dispatches without a sync.
    {
        static const uint kQueryZero[5] = {0u, 0u, 0u, 0u, 0u};
        Renderer::stream() << _queryStatsBuf.copy_from(kQueryZero);
    }

    _paramsCpu.sceneScale           = 10.0f;
    _paramsCpu.levelBias            = 0.0f;
    _paramsCpu.radianceScale        = 1e3f;
    _paramsCpu.accumulationFrameNum = 32u;
    _paramsCpu.staleFrameNumMax     = 64u;
    _paramsCpu.roughnessMin         = 0.4f;
    _paramsCpu.maxRadiance          = 1e4f;
    _paramsCpu.updateBounces        = 3u;
    _paramsCpu.downscaleFactor      = 5u;
    _paramsCpu.capacity             = _entriesNum;
    _paramDirty = true;
    _needsReset = true;
    _entryCountHost = 0u;
}

//==============================================================================
// release
//==============================================================================
void PassSharc::release() {
    _geom = nullptr;
    _entriesNum = 0u;
    (void)_entriesBuf.release();
    (void)_locksBuf.release();
    (void)_accumBuf.release();
    (void)_resolvedBuf.release();
    (void)_statsBuf.release();
    (void)_queryStatsBuf.release();
    (void)_paramsBuf.release();
    _pollEvent = {};
    _presampleEnvTilesPtr = nullptr;
    _presampleEnvTotalEntries = 0u;
    _queryHitsHost = 0u;
    _queryMissesHost = 0u;
    _gatherHitsHost = 0u;
    _gatherMissesHost = 0u;
    _gatherFallbackHost = 0u;
}

//==============================================================================
// _populateParams — copy CPU staging struct to GPU buffer (deferred: member)
//==============================================================================
void PassSharc::_populateParams(luisa::compute::CommandList& cmdlist) noexcept {
    cmdlist << _paramsBuf.copy_from(&_paramsCpu);
}

//==============================================================================
// renderUpdate
//==============================================================================
void PassSharc::renderUpdate(luisa::compute::CommandList& cmdlist, const FrameContext& ctx) {
    if (_entriesNum == 0u || _geom == nullptr) return;

    // Cache reset: scene edits / tiered resets invalidate every entry; the
    // query miss fallback (Phase 2) covers the refill window by design.
    if (hasTier(ctx.accumResetMask, AccumReset::Sharc) || _needsReset) {
        cmdlist << _clearShader(_entriesBuf, _locksBuf, _accumBuf, _resolvedBuf,
                                _entriesNum).dispatch(_entriesNum);
        _needsReset = false;
    }
    if (_paramDirty) {
        _populateParams(cmdlist);
        _paramDirty = false;
    }

    auto& ls = ctx.lightSampler;
    auto& geom = ctx.geometry;

    SceneGeometryParams scene_params{ ctx.texLodBias };
    LightSamplingParams light_params{ ls.emissive_triangle_count(), ls.total_power_inv(), ls.emissive_count_inv() };
    EnvLightParams env_params{ ls.env_integral(), ls.env_integral_excl(),
        ls.env_sun_stream_valid() ? 1u : 0u,
        ls.env_sun_dir_local(), ls.env_sun_cos_radius(), ls.env_sun_inv_omega(),
        ls.env_width(), ls.env_height(), ls.env_rotation_matrix() };
    const auto& envmap = ls.envmap_image();

    // Tile-sparse grid: ceil(W/d) × ceil(H/d) threads, one per NxN tile (the
    // kernel re-derives the active pixel from the tile hash). _paramsCpu is
    // the same source the GPU params buffer was uploaded from.
    const uint d = std::max(_paramsCpu.downscaleFactor, 1u);
    cmdlist << _updateShader(
        _paramsBuf,
        _entriesBuf,
        _locksBuf,
        _accumBuf,
        _resolvedBuf,
        ctx.seedImage,
        ctx.frameCount,
        geom.tlas(),
        ctx.camera,
        *ctx.engineBindless,
        ls.triangle_buffer(),
        ctx.geometry.instance_buffer(), ctx.geometry.instance_transform_buffer(), ctx.materialPool.buffer(),
        scene_params,
        geom.vertex_bindless(),
        ctx.materialPool.textures(),
        light_params,
        env_params, envmap,
        ls.env_exposure(),
        *_presampleEnvTilesPtr,
        _presampleEnvTotalEntries,
        geom.has_transparent_shadow_casters() ? 1u : 0u,
        ctx.width,
        ctx.height
#if NT_ENABLE_PROCEDURAL
        , *ctx.procBindless
#endif
    ).dispatch((ctx.width + d - 1u) / d,
               (ctx.height + d - 1u) / d);
}

//==============================================================================
// renderResolve
//==============================================================================
void PassSharc::renderResolve(luisa::compute::CommandList& cmdlist, const FrameContext& ctx) {
    if (_entriesNum == 0u) return;
    // Full-capacity dispatch is deliberate: LuisaCompute DOES expose
    // ExecuteIndirect, but an indirect-dispatch resolve variant was A/B
    // tested and showed no measurable gain (2026-10) — empty/untouched
    // threads early out cheaply. Don't re-examine without new evidence;
    // see docs/Architectural Performance Review §2.
    cmdlist << _resolveShader(
        _paramsBuf,
        _entriesBuf,
        _locksBuf,
        _accumBuf,
        _resolvedBuf,
        ctx.camera
    ).dispatch(_entriesNum);
}

//==============================================================================
// renderDebug
//==============================================================================
#if NT_DEBUG_VIZ
void PassSharc::renderDebug(luisa::compute::CommandList& cmdlist, const FrameContext& ctx,
                            luisa::compute::Image<float>& target) {
    if (_entriesNum == 0u || _geom == nullptr) return;
    if (_paramDirty) {
        _populateParams(cmdlist);
        _paramDirty = false;
    }

    auto& geom = ctx.geometry;
    SceneGeometryParams scene_params{ ctx.texLodBias };

    cmdlist << _debugShader(
        _paramsBuf,
        _entriesBuf,
        target,
        ctx.gbufDepth,
        ctx.gbufVis,
        ctx.gbufBaryMotion,
        ctx.camera,
        ctx.geometry.instance_buffer(), ctx.geometry.instance_transform_buffer(), ctx.materialPool.buffer(),
        scene_params, ctx.gbufRayCone,
        geom.vertex_bindless(),
        ctx.materialPool.textures(),
        static_cast<uint>(_debugView)
    ).dispatch(ctx.width, ctx.height);
}
#endif

//==============================================================================
// submitPolls — enqueue the occupancy count + query-stat readbacks at the END
// of the frame (after the tail work), then signal a timeline event. No stream
// synchronize: results are consumed by readPolls() at the next cadence tick
// (>= 1 frame later), whose host-side event wait is already satisfied in
// practice. The zeroing of the query counters opens a fresh stats window.
//==============================================================================
void PassSharc::submitPolls(luisa::compute::Stream& stream) {
    if (_entriesNum == 0u) return;
    static const uint kZero = 0u;
    static const uint kQueryZero[5] = {0u, 0u, 0u, 0u, 0u};
    // Slots 0-4 (subview — the whole buffer since the M31 census-slot
    // deletion; the view spelling kept as the poll contract).
    // P19a row naming: StatsExt consumes one set_pass name per commit, and
    // the old per-op `stream <<` chain left every commit unnamed ("Unknown"
    // rows in the profiler CSV). The command ops fold into one CommandList
    // commit (same commands, same in-order execution); the event signal is a
    // stream-level op that cannot ride a CommandList, so it stays its own
    // commit under the same name.
    luisa::compute::CommandList cl;
    cl << _statsBuf.copy_from(&kZero)
       << _countShader(_entriesBuf, _statsBuf, _entriesNum).dispatch(_entriesNum)
       << _statsBuf.copy_to(&_entryCountHost)
       << _queryStatsBuf.view(0u, 5u).copy_to(_queryStatsHost)
       << _queryStatsBuf.view(0u, 5u).copy_from(kQueryZero);
    util::Profiler::instance().set_pass("SHARC/Poll");
    stream << cl.commit();
    ++_pollFence;
    util::Profiler::instance().set_pass("SHARC/Poll");
    stream << _pollEvent.signal(_pollFence);
    _pollQueued = true;
}

//==============================================================================
// readPolls — consume the results of the last submitPolls. Host-side event
// wait; the poll was submitted at the previous cadence tick, so this does not
// block in practice.
//==============================================================================
void PassSharc::readPolls() {
    if (!_pollQueued || !_pollEvent) return;
    _pollEvent.synchronize(_pollFence);
    _pollQueued = false;
    _queryHitsHost = _queryStatsHost[0];
    _queryMissesHost = _queryStatsHost[1];
    _gatherHitsHost = _queryStatsHost[2];
    _gatherMissesHost = _queryStatsHost[3];
    _gatherFallbackHost = _queryStatsHost[4];
}


//==============================================================================
// drawUi
//==============================================================================
void PassSharc::drawUi() {
    if (ImGui::CollapsingHeader("SHARC Radiance Cache")) {
        ImGui::Checkbox("Enabled (Update+Resolve)", &_enabled);
        ImGui::SameLine();
        if (ImGui::Button("Reset Cache")) requestReset();

        if (ImGui::TreeNode("Gather Tuning")) {
            int transTaps = static_cast<int>(_gatherTransTaps);
            if (ImGui::SliderInt("Transmission Taps K", &transTaps, 1, 8))
                setGatherTransTaps(static_cast<uint>(transTaps));
            int reflTaps = static_cast<int>(_gatherReflTaps);
            if (ImGui::SliderInt("Reflection Taps K'", &reflTaps, 0, 8))
                setGatherReflTaps(static_cast<uint>(reflTaps));
            ImGui::SliderFloat("Temporal Alpha Min", &_gatherTemporalAlpha, 0.02f, 1.0f);
            ImGui::TreePop();
        }

        const char* debugNames[] = { "Off", "Colored Hash", "Bucket Occupancy" };
        int debugIdx = static_cast<int>(_debugView);
        if (ImGui::Combo("Debug View", &debugIdx, debugNames, IM_ARRAYSIZE(debugNames)))
            _debugView = static_cast<DebugView>(debugIdx);

        _paramDirty |= ImGui::DragFloat("Scene Scale", &_paramsCpu.sceneScale, 0.1f, 0.5f, 200.0f);
        _paramDirty |= ImGui::DragFloat("Level Bias", &_paramsCpu.levelBias, 0.01f, -2.0f, 2.0f);
        _paramDirty |= ImGui::DragFloat("Radiance Scale", &_paramsCpu.radianceScale, 1.0f, 1.0f, 1e5f);
        _paramDirty |= ImGui::DragInt("Accum Frames", reinterpret_cast<int*>(&_paramsCpu.accumulationFrameNum), 1.0f, 1, 1024);
        _paramDirty |= ImGui::DragInt("Stale Frames Max", reinterpret_cast<int*>(&_paramsCpu.staleFrameNumMax), 1.0f, 8, 1024);
        _paramDirty |= ImGui::DragFloat("Roughness Min", &_paramsCpu.roughnessMin, 0.005f, 0.05f, 1.0f);
        _paramDirty |= ImGui::DragFloat("Max Radiance", &_paramsCpu.maxRadiance, 1.0f, 10.0f, 1e6f);
        _paramDirty |= ImGui::DragInt("Update Bounces", reinterpret_cast<int*>(&_paramsCpu.updateBounces), 1.0f, 1, 4);
        _paramDirty |= ImGui::DragInt("Downscale Factor", reinterpret_cast<int*>(&_paramsCpu.downscaleFactor), 1.0f, 2, 9);
        _paramsCpu.downscaleFactor = std::clamp(_paramsCpu.downscaleFactor, 2u, 9u);

        ImGui::Text("Occupancy: %.2f%% (%u / %u entries)",
                    static_cast<double>(occupancy() * 100.0f),
                    _entryCountHost, _entriesNum);
        ImGui::Text("GI Query: %.1f%% hit (%u hit / %u miss, last window)",
                    static_cast<double>(queryHitRate() * 100.0f),
                    _queryHitsHost, _queryMissesHost);
        ImGui::Text("Gather Query: %.1f%% hit (%u hit / %u miss, last window)",
                    static_cast<double>(gatherHitRate() * 100.0f),
                    _gatherHitsHost, _gatherMissesHost);
        // Speckle-fix diagnostic: reflection taps resolving to the fallback
        // without attempting a lookup never reached the hit/miss counters —
        // a high hit rate could hide a fallback-dominated pixel. Post-fix the
        // fallback value is stable, so watch the speckle, not the %.
        ImGui::Text("Gather Taps: %u (fallback %.1f%%)",
                    gatherAttempts() + gatherFallbackTaps(),
                    static_cast<double>(gatherFallbackShare() * 100.0f));
        ImGui::Text("Memory: %.1f MiB",
                    static_cast<double>(render::sharc_total_bytes(
                        _entriesNum, NT_SHARC_COMPACT != 0,
                        SharcEngineCache::uses_lock_buffer) / (1024.0 * 1024.0)));
    }
}

}
}
