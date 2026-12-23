#include "newtype/render/PassGI.h"
#include "newtype/core/FrameContext.h"
#include "newtype/core/Renderer.h"
#include "newtype/core/GpuGraveyard.h"
#include "newtype/util/Rng.h"
#include "newtype/render/Shading.h"
#include "newtype/render/ProceduralTrace.h"
#include "newtype/render/MaterialSimilarity.h"
#include "newtype/util/AccumulationTime.h"
#include "cinder/CinderImGui.h"
#include "cinder/app/App.h"
#include "cinder/Log.h"

#include <luisa/luisa-compute.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/rtx/mesh.h>
#include "newtype/render/EngineBindlessSlots.h"

namespace newtype::core {
	using namespace luisa;
	using namespace luisa::compute;
	using namespace newtype::scene;
	using namespace newtype::render;

	void PassGI::compile(luisa::compute::Device& device, const SurfaceResolverPoly& resolver,
	                     bool checkerboard, bool transparentShadowCasters) {
		_checkerboard = checkerboard;
		_transparentShadowCasters = transparentShadowCasters;
		compileImpl(device, resolver, false);
	}

	void PassGI::recompileCallables(luisa::compute::Device& device, const SurfaceResolverPoly& resolver,
	                                bool transparentShadowCasters) {
		_transparentShadowCasters = transparentShadowCasters;
		compileImpl(device, resolver, true);
	}

	void PassGI::compileImpl(luisa::compute::Device& device, const SurfaceResolverPoly& resolver, bool resolverOnly) {
		using Vertex = MeshShape::GpuVertex;
		using Triangle = luisa::compute::Triangle;

		// Bake the compile-time specialization snapshot: these constants are the
		// exact oneBounce/giScale/hasTransparentShadowCasters/sharcQueryOn values
		// for this frame, so the specialized shaders are bit-identical to the
		// runtime-arg form. Flips are detected by specializationChanged() at the
		// render-thread safe point and recompile through recompileCallables.
		_bakedOneBounce = _giOneBounce ? 1u : 0u;
		_bakedGiScale = _giHalfRes ? 2u : 1u;
		_bakedTransparentShadowCasters = _transparentShadowCasters ? 1u : 0u;
		_bakedGiTier3 = _giTier3BiasCorrectionEnabled ? 1u : 0u;
		_bakedSharcQueryOn = desiredSharcQueryOn();

	        //==========================================================================
	        // GIReservoir zero-fill kernel (see ZeroGIReservoirShaderType note in
	        // PassGI.h): one thread per entry, all fields zero — M()==0==invalid.
	        //==========================================================================
	        _zeroGIReservoirShader = device.compile<1>([&](
	            BufferVar<GIReservoir> buf,
	            UInt                   count
	        ) noexcept {
	            set_name("GI_ZeroReservoirs");
	            set_block_size(256u, 1u, 1u);
	            UInt i = dispatch_id().x;
	            $if(i < count) {
	                Var<GIReservoir> z;
	                z.px              = 0.0f;
	                z.py              = 0.0f;
	                z.pz              = 0.0f;
	                z.packed_normal   = 0u;
	                z.packed_radiance = 0u;
	                z.weight_sum      = 0.0f;
	                z.target_pdf      = 0.0f;
	                z.packed_meta     = 0u;
	                buf.write(i, z);
	            };
	        });

	        //==========================================================================
	        // GI Initial Sampling kernel (BRDF ray -> secondary hit -> evaluate direct at x2)
	        //==========================================================================
	        _giInitialShader = device.compile<2>([&](
	            BufferVar<GIParams> params,
	            BufferVar<GIReservoir> gi_reservoir_buffer,
	            ImageFloat gbuf_depth,
	            ImageUInt  gbuf_vis,
	            ImageFloat gbuf_bary_motion,
	            ImageUInt  seed_image,
	            // Resolvers evaluate at the current frame time (same contract as shade).
	            UInt       frame_count,
	            AccelVar   accel,
	            Var<util::CameraData> camera,
	            BindlessVar engine_bindless,   // engine invariant slots
	            BufferVar<LightSampler::TriangleLight> triangle_lights,
            BufferVar<luisa::uint4> instance_buffer,
            BufferVar<luisa::float4x4> instance_transform_buffer,
            BufferVar<newtype::render::MaterialData> material_buffer,
	            Var<SceneGeometryParams> scene_params,
	            ImageFloat gbuf_ray_cone,
	            BindlessVar vertex_bindless,
	            BindlessVar tex_bindless,
	            Var<LightSamplingParams> light_params,
	            Var<EnvLightParams> env_params,
#if GI_INITIAL_ENV_CANDIDATES
	            ImageFloat envmap,
	            Float      env_exposure_val,
	            BufferVar<render::PresampledEnvCandidate> presample_env_tiles,
	            UInt       presample_env_total_entries,
#endif
	            UInt       cbField,
	            ImageFloat glass_throughput,
	            UInt       giSuppressAwayFromLight,
	            Float      giSuppressAwayFromLightThresh
#if NT_ENABLE_PROCEDURAL
	                ,
	                BindlessVar proc_bindless
		    #endif
#if NT_ENABLE_SHARC
                ,
                BufferVar<SharcParams> sharc_params,
                BufferVar<SharcKeyHost> sharc_entries,
                BufferVar<render::SharcPackedData> sharc_resolved,
                BufferVar<luisa::uint> sharc_query_stats
	    #endif
            ) noexcept {
	            set_name("GI_Initial");
#if GI_INITIAL_ENV_CANDIDATES
                Float   env_integral         = env_params.env_integral;
#endif
	                Float   env_integral_excl    = env_params.env_integral_excl;
	                UInt    sun_stream_on        = env_params.sun_stream_on;
	                Float3  sun_dir_local        = env_params.sun_dir_local;
	                Float   sun_cos_radius       = env_params.sun_cos_radius;
	                Float   sun_inv_omega        = env_params.sun_inv_omega;
#if GI_INITIAL_ENV_CANDIDATES
	                UInt    env_width            = env_params.env_width;
	                UInt    env_height           = env_params.env_height;
	                Float3x3 env_rotation        = env_params.env_rotation;
#endif
	                auto triangle_vertices    = newtype::render::engine_buffer<newtype::render::LightSampler::TriangleVertexData>(engine_bindless, newtype::render::kSlot_TriangleVertices);
	                auto alias_table          = newtype::render::engine_buffer<newtype::render::AliasEntry>(engine_bindless, newtype::render::kSlot_AliasTable);
	                UInt emissive_count       = light_params.emissive_count;
	                Float total_power_inv     = light_params.total_power_inv;
	                Float emissive_count_inv  = light_params.emissive_count_inv;
                // LC array semantics are slot-population-sensitive: the engine-slot
                // array keeps every slot populated (no holes).
	                Float tex_lod_bias                  = scene_params.tex_lod_bias;
	            set_block_size(8u, 8u, 1u);  // P32b: swept winner
	            auto p = params.read(0u);

	            // Compile-time-specialized flags, baked by compileImpl — see the
	            // snapshot block there. C++ consts so the DSL embeds literals and DXC
	            // folds the dead branch away; sharcQueryOn stays a DSL const because
	            // it is forwarded as a callable argument.
	            const uint oneBounce = _bakedOneBounce;
	            const uint giScale = _bakedGiScale;
	            const uint hasTransparentShadowCasters = _bakedTransparentShadowCasters;
#if NT_ENABLE_SHARC
	            const UInt sharcQueryOn = _bakedSharcQueryOn;
#endif

#if NT_ENABLE_SHARC
	            // SHARC query bindings. Grid params come from the same staging
	            // buffer as Update/Resolve — mismatched params would compute keys
	            // that never hit. Read-only view: the query never touches
	            // accumulation or locks. Captured by gi_bounce alongside the other
	            // scene resources.
	            auto sharc_p = sharc_params.read(0u);
	            SharcGridParams sharc_grid{camera->position, kSharcGridLogarithmBase,
	                                       sharc_p.sceneScale, sharc_p.levelBias};
	            // X2-lobe floor for the query gate: mirrors the update path's
	            // roughnessMin — records below it were written with a floored
	            // lobe, and without SH encoding they are only direction-valid
	            // for near-diffuse x2 anyway.
	            Float sharc_query_x2_roughness_min = sharc_p.roughnessMin;
	            SharcQueryCache<SharcEngineLayout> sharc_cache{
	                std::move(sharc_entries), std::move(sharc_resolved), sharc_p.capacity};
#endif

	            // Resolve + SHARC query + NEE run at kernel-body scope (gi_shade_hit
	            // below): SurfaceData cannot cross the Callable boundary, and one
	            // resolve serves both the NEE and the caller's x2->x3 scatter. The
	            // payload's rad_*/cache_status stay at their 0 inits for gi_shade_hit
	            // to fill; seed returns unadvanced (gi_shade_hit's NEE arm advances
	            // it).
	            Callable gi_bounce = [&](Float3 origin, Float3 dir, UInt seed,
	                                     Bool receiver_is_proc, UInt receiver_id
	                                     ) noexcept {
	                Var<GIBounceResult> result;
	                result.rad_x = 0.0f; result.rad_y = 0.0f; result.rad_z = 0.0f;
	                result.hit_inst = 0u; result.hit_inst_data_y = 0u; result.hit_prim = 0u;
	                result.hit_bary_u = 0.0f; result.hit_bary_v = 0.0f;
	                result.hit_t = 0.0f;
	                result.seed = seed;
	                result.cache_status = 0u;
	                result.valid = 0u;

	                auto ray = make_ray(origin, dir, 0.001f, 1e10f);
	                auto hit = render::trace_closest(accel, ray
#if NT_ENABLE_PROCEDURAL
	                    , proc_bindless
#endif
	                );

                    // Reject self-object hits (BRDF ray hitting an adjacent
                    // face of the same object). Without this, a closed mesh
// picks up illumination from its own bright side via grazing-angle BRDF
// rays that self-hit at short distance, producing the "GI leak" pattern
// that matches the mesh's own illuminated regions.
// Index spaces (see trace_closest): every procedural AABB shares ONE TLAS
// instance, so procedural identity is the AABB index (hit.prim) while mesh
// identity is the TLAS instance index (hit.inst). The receiver id lives in
// its own space (G-buffer inst_id = AABB index for procedural receivers,
// TLAS index for mesh receivers) — compare only within the matching space.
// A cross-space comparison makes procedural self-hits always pass (bounce-1)
// and rejects hits on EVERY procedural object (bounce-2 from procedural x2).
#if NT_ENABLE_PROCEDURAL
Bool self_hit = ite(hit.is_procedural,
    receiver_is_proc & Expr{ hit.prim == receiver_id },
    !receiver_is_proc & Expr{ hit.inst == receiver_id });
$if(!hit->miss() & !self_hit) {
#else
// Mesh-only build: single index space — receiver_id is the TLAS instance.
$if(!hit->miss() & Expr{ hit.inst != receiver_id }) {
#endif
		                    UInt hit_inst = hit.inst;
		                    UInt hit_prim = hit.prim;        // mesh: triangle idx; proc: AABB idx (= resolver inst_id)
		                    Float hit_t = hit.committed_ray_t;

		                    // P14d: pos/ns leave the payload. pos is the committed ray
		                    // point (reconstructed from origin/dir/hit_t by
		                    // gi_shade_hit); ns is re-resolved from the same vertices
		                    // by gi_shade_hit's surface resolve. The triangle + three
		                    // vertex reads and the world transform go with them —
		                    // hit identity (inst/layers/prim/bary/t) is all the
		                    // resolver needs.
		                    Float2 hit_bary;
		                    UInt   hit_material_layers;
#if NT_ENABLE_PROCEDURAL
		                    UInt hit_local_tri = def(0u);
		                    Bool hit_is_proc   = hit.is_procedural;

		                    // Procedural convention (matches glass PSR - PipelineInit.cpp:1861-1867):
		                    // hit_inst is the TLAS slot shared across every proc AABB (out of range for
		                    // instance_buffer); hit_prim is the AABB index = inst_id for the proc resolver.
		                    $if(hit_is_proc) {
		                        hit_bary         = hit.local_bary;
		                        hit_local_tri    = hit.local_tri;
		                        Var<scene::ProcInstanceData> proc =
		                            proc_bindless.buffer<scene::ProcInstanceData>(render::kSlot_ProcInstances).read(hit_prim);
		                        hit_material_layers = proc.material_layers;
		                    } $else {
#endif
		                        UInt4 hit_inst_data = instance_buffer.read(hit_inst);
		                        hit_bary           = hit.bary;
		                        hit_material_layers = hit_inst_data.y;
#if NT_ENABLE_PROCEDURAL
		                    };
#endif

		                // Resolve + SHARC query + NEE run at kernel-body scope (gi_shade_hit
		                // below): the payload's rad_*/cache_status stay at their 0 inits for
		                // the caller's gi_shade_hit call to fill; seed is returned unadvanced
		                // and advanced by gi_shade_hit's NEE arm.
		                    result.hit_inst = hit_inst;
		                    result.hit_inst_data_y = hit_material_layers;
		                    result.hit_prim = hit_prim;
		                    result.hit_bary_u = hit_bary.x;
		                    result.hit_bary_v = hit_bary.y;
		                    result.hit_t = hit_t;
		                    result.seed = seed;
#if NT_ENABLE_PROCEDURAL
	                    // Bit-pack: bit 0 = valid, bit 1 = is_procedural, bits 2-31 = local_tri.
	                    result.valid = 1u | (ite(hit_is_proc, 1u, 0u) << 1u) | (hit_local_tri << 2u);
#else
	                    result.valid = 1u;
#endif
	                };

	                return result;
	            };
	            // Resolve + SHARC query + NEE for one gi_bounce hit, hoisted to
	            // kernel-body scope: SurfaceData cannot cross the Callable boundary,
	            // and one resolve here serves both the NEE and the caller's x2->x3
	            // scatter. Values, RNG order and latch semantics are bit-identical to
	            // a per-call resolve; the bounce payload's rad_*/cache_status/seed
	            // are written back at the tail exactly where the Callable filled
	            // them.
	            auto gi_shade_hit = [&](
	                    Var<GIBounceResult> &bounce,
	                    SurfaceData &x2_surface,
	                    Var<MaterialData> &mat,
	                    UInt seed,
	                    Float3 wo,
	                    Float3 ray_origin,
	                    Float3 ray_dir,
	                    Float query_launch_roughness,
	                    UInt query_allowed
	            #if NT_ENABLE_RAYCONES
	                    , Float in_cone_width, Float cone_angle
	            #endif
	            ) noexcept {
	                // P14d: the payload carries hit identity only — pos is the
	                // committed ray point (origin + dir * t), not a vertex
	                // interpolation, and the normal comes from the resolve below.
	                UInt   hit_prim     = bounce.hit_prim;
	                Float2 hit_bary     = make_float2(bounce.hit_bary_u, bounce.hit_bary_v);
	                Float  hit_t        = bounce.hit_t;
	                Float3 pos          = ray_origin + ray_dir * hit_t;
	                UInt   hit_inst     = bounce.hit_inst;
	                Bool   hit_is_proc  = bounce->is_procedural();
	                UInt   hit_local_tri = bounce->local_tri();
	                    // Resolve x2 surface (textures + polymorphic dispatch) — NEE
	                    // consumers below route through x2_* locals so dynamic albedo
	                    // textures and custom callables appear in GI bounces. NOTE: mesh-only
	                    // path; procedural x2 hits are unhandled (NT_ENABLE_PROCEDURAL=0
	                    // currently).
#if NT_ENABLE_PROCEDURAL
	                    $if(hit_is_proc) {
	                        UInt packed_prim = (1u << 29u) | hit_local_tri;
	                        x2_surface = resolve_procedural_surface_textured(
	                            resolver, proc_bindless, tex_bindless,
	                            hit_prim, packed_prim,
	                            pos, wo,
	                            material_buffer,
	                            hit_bary,
	                            cast<Float>(frame_count), make_float2(0.0f), 0u, 0u
#if NT_ENABLE_RAYCONES
	                            , cone_apply_lod_bias(cone_propagate(in_cone_width, cone_angle, hit_t), tex_lod_bias)
#endif
	                            );
	                    } $else {
#endif
	                        UInt4 hit_inst_data = instance_buffer.read(hit_inst);
	                        x2_surface = resolve_surface_from_instance(
	                            resolver, vertex_bindless, tex_bindless,
	                            hit_inst_data, hit_prim, hit_bary,
	                            material_buffer, wo,
	                            instance_transform_buffer.read(hit_inst),
	                            cast<Float>(frame_count), make_float2(0.0f), 0u, 0u, hit_inst
#if NT_ENABLE_RAYCONES
	                            , cone_apply_lod_bias(cone_propagate(in_cone_width, cone_angle, hit_t), tex_lod_bias)
#endif
	                            );
#if NT_ENABLE_PROCEDURAL
	                    };
#endif
	                    Float3 x2_albedo    = x2_surface.albedo;
	                    Float  x2_roughness = x2_surface.roughness;
	                    Float  x2_metallic  = x2_surface.metallic;
	                    Float  x2_ior       = x2_surface.ior;
	                    UInt   x2_mat_type  = x2_surface.bsdf_type;
	                    Float3 x2_conductor_eta = x2_surface.attenuation;
	                    Float3 x2_conductor_k   = x2_surface.conductor_k;

	                    // Emissive-x2 exclusion (DI/GI double-count guard): this pipeline
	                    // sums DI and GI with no RTXDI FinalShading MIS between them, so a GI
	                    // reservoir sampling the emitter counts the direct path twice. With
	                    // the SHARC query the cached emission (~emission magnitude) also
	                    // dominates p_hat and hijacks reservoir accumulation. DI owns emitter
	                    // visibility — an emissive x2 is never selected; the receiver falls
	                    // through to bounce samples / history fill.
	                    Bool   x2_emissive   = x2_mat_type == 5u;

	                    // NEE: multi-candidate RIS at x2.
	                    // Stream kGiInitialCandidateCount triangle candidates +
	                    // kGiInitialEnvCandidateCount env candidates. Each evaluates an
	                    // unshadowed MC estimate; RIS picks a winner. Only the winner traces
	                    // one shadow ray (same RT budget as the prior single-light NEE). The
	                    // returned radiance is the RIS-unbiased estimator of L_direct(x2):
	                    //   radiance = (w_sum / M) * (MC_sel / p_hat_sel) * visibility
	                    // which lowers variance ~1/M on low-roughness metal GI without
	                    // adding bias.
	                    Float3 radiance = def(make_float3(0.0f));
#if NT_ENABLE_SHARC
	                    // Query latches: visible at the result fill below.
	                    // sharc_queried distinguishes "attempted and missed" (2) from
	                    // "never attempted" (0) for the hit-rate counters.
	                    Bool sharc_hit = def(false);
	                    Bool sharc_queried = def(false);
#endif
	                    $if(Expr{ mat.type == 12u } &mat.meta < 0.5f) {
	                        radiance = x2_albedo;
	                    } $else {
#if NT_ENABLE_SHARC
	                        // ======== SHARC query ========
	                        // An eligible x2 terminates on the cache instead of running NEE (+
	                        // the caller skips the x2->x3 trace — the cached value already
	                        // carries the converged multi-bounce tail). Gates: segment length
	                        // and x1 lobe footprint vs the x2 voxel (sharc_query_eligible), x2
	                        // not delta (glass x2 zeroes NEE today and the cache stores no delta
	                        // transport), x2 not emissive (the cached emission would re-enter GI
	                        // as a double-counted direct path and dominate p_hat), x2 not unlit
	                        // (exact emission beats the cached estimate — handled by the outer
	                        // unlit branch), x2 lobe diffuse-enough (roughness at/above the
	                        // update-path floor and not a conductor — without SH encoding a
	                        // record is a direction-averaged value, so a glossy/metal x2 would
	                        // receive highlight-bleeding radiance), not procedural (the update
	                        // path inserts no proc entries). Query miss => existing NEE path
	                        // runs untouched.
	                        $if(query_allowed != 0u) {
                            Bool sharc_proc_ok = def(true);
#if NT_ENABLE_PROCEDURAL
                            sharc_proc_ok = !hit_is_proc;
#endif
                            UInt x2_level = sharc_get_level<SharcEngineLayout>(
                                x2_surface.position, sharc_grid);
#if NT_ENABLE_RAYCONES
                            // RTXPT parity (PathTracerSHaRC.hlsli:280-281):
                            // gate on the LIVE cone footprint at x2 instead of
                            // the roughness heuristic — the propagated width is
                            // the actual low-pass the query will image through.
                            Bool sharc_eligible = sharc_query_cone_eligible(
                                hit_t, cone_propagate(in_cone_width, cone_angle, hit_t),
                                x2_level, sharc_grid)
                                & (x2_mat_type != 3u) & (!x2_emissive) & sharc_proc_ok
                                & (x2_roughness >= sharc_query_x2_roughness_min)
                                & (x2_metallic < 0.5f);
#else
                            Bool sharc_eligible = sharc_query_eligible(
                                hit_t, query_launch_roughness, x2_level, sharc_grid)
                                & (x2_mat_type != 3u) & (!x2_emissive) & sharc_proc_ok
                                & (x2_roughness >= sharc_query_x2_roughness_min)
                                & (x2_metallic < 0.5f);
#endif
                            $if(sharc_eligible) {
                                Float3 sharc_cached = def(make_float3(0.0f));
                                sharc_queried = def(true);
                                sharc_hit = sharc_get_cached_radiance(
                                    sharc_cache, sharc_grid, x2_surface.position,
                                    x2_surface.ns, sharc_cached);
                                $if(sharc_hit) { radiance = sharc_cached; };
                            };
                        };
                        $if(!sharc_hit) {
#endif
	                        Float ris_w_sum   = def(0.0f);
	                        UInt  ris_M       = def(0u);
	                        Float3 sel_MC     = def(make_float3(0.0f));
	                        Float  sel_p_hat  = def(0.0f);
                        Float3 sel_dir    = def(make_float3(0.0f, 1.0f, 0.0f));
                        Float  sel_dist   = def(0.0f);

                        // x2-NEE evaluates the RESOLVED surface's BSDF — composed coat/fuzz,
                        // every Disney-style parameter, the real tangent frame, MS-GGX
                        // invariants, bsdf_type propagated. Contract: every entry-point
                        // normal below (cos_x2, evaluate ns args, shadow-ray origin) binds
                        // x2_surface.ns — the resolver flipped it against THIS wo, so entry
                        // normal == construction normal (BSDF.h).
                        Float3 x2_nee_ns = x2_surface.ns;


	                        // Emissive-x2 exclusion: closed stream — radiance stays 0 => p_hat 0
	                        // => the sample is never selected at x1 (no shadow ray either).
	                        $if(emissive_count > 0u & !x2_emissive) {
	                            $for(c, kGiInitialCandidateCount) {
	                                UInt cseed = util::xxhash32(make_uint2(seed, c * 2654435761u + 1u));
	                                Float u_select = util::uniform_uint_to_float(cseed);
	                                cseed = util::lcg_ui(cseed);
	                                Float u_tri_x = util::uniform_uint_to_float(cseed);
	                                cseed = util::lcg_ui(cseed);
	                                Float u_tri_y = util::uniform_uint_to_float(cseed);
	                                Float u_scaled = u_select * cast<float>(emissive_count);
	                                UInt idx = cast<uint>(u_scaled);
	                                idx = min(idx, emissive_count - 1u);
	                                Var<AliasEntry> entry = alias_table.read(idx);
	                                UInt light_idx = ite(u_scaled - cast<float>(idx) < entry.pdf,
	                                    entry.triangle_index, entry.alias_index);
	                                light_idx = min(light_idx, emissive_count - 1u);
	                                auto verts = triangle_vertices.read(light_idx);
	                                Float su = sqrt(u_tri_x);
	                                Float2 bary_light = make_float2(1.0f - su, u_tri_y * su);
	                                Float3 light_point = bary_light.x * verts.v0
	                                    + bary_light.y * verts.v1
	                                    + (1.0f - bary_light.x - bary_light.y) * verts.v2;
	                                Float3 to_light = light_point - pos;
	                                Float light_dist = luisa::compute::length(to_light);
	                                Float3 light_dir = to_light * (1.0f / light_dist);
	                                Float cos_x2 = luisa::compute::max(0.0f, luisa::compute::dot(x2_nee_ns, light_dir));
	                                // Reject back-facing and too-close lights before RIS (0.05f
	                                // min-distance guard against firefly-grade radiance)
	                                $if(cos_x2 > 0.0f & Expr{ light_dist > 0.05f }) {
                                    auto tri_light = triangle_lights.read(light_idx);
                                    Float source_pdf;
	                                    if constexpr (kUniformLightSampling) {
	                                        source_pdf = emissive_count_inv / tri_light.area;
	                                    } else {
	                                        source_pdf = tri_light.pdf / tri_light.area;
	                                    }
	                                    source_pdf = luisa::compute::max(source_pdf, 1e-10f);
	                                    // Hidden lights carry pdf == 0: the 1e-10 floor alone
	                                    // made MC = direct/1e-10 capture the RIS round.
	                                    $if(source_pdf > 0.0f & tri_light.pdf > 0.0f & tri_light.area > 0.0f) {
	                                    Float3 light_normal = tri_light->normal();
	                                    Float cos_light = max(0.0f, dot(light_normal, -light_dir));
	                                    Float dist_sq = light_dist * light_dist;
                                    Float3 direct = def(make_float3(0.0f));
                                    $if(x2_mat_type != 3u) {
                                        // Construction at the point of use: the BSDF's only consumers are
                                        // the evaluate calls behind this exact gate, so gate-closed hits
                                        // (glass/emissive/back-facing/too-close x2) never pay the composed
                                        // construction. Side-effect-free materialization;
                                        // kGiInitialCandidateCount==1 keeps this at most one construction
                                        // per x2 hit.
                                        MaterialBSDF x2_nee_bsdf = x2_surface.make_bsdf();
                                        direct = evaluate_direct_illuminance_with_geometry(
                                            x2_nee_bsdf,
                                            tri_light->emission(), light_dir, dist_sq, cos_x2, cos_light,
                                            x2_nee_ns, wo);
                                    };
	                                    Float3 MC = direct / source_pdf;
	                                    Float p_hat_c = luminance(MC);
	                                    $if(p_hat_c > 1e-8f) {
	                                        ris_w_sum = ris_w_sum + p_hat_c;
	                                        ris_M = ris_M + 1u;
	                                        UInt accept_seed = util::xxhash32(make_uint3(seed, c + 7919u, 0x9E3779B9u));
	                                        Float u_acc = util::uniform_uint_to_float(accept_seed);
	                                        $if(u_acc * ris_w_sum < p_hat_c) {
	                                            sel_MC = MC;
	                                            sel_p_hat = p_hat_c;
	                                            sel_dir = light_dir;
	                                            sel_dist = light_dist;
	                                        };
	                                    };
	                                    };  // pdf > 0 gate
	                                };
	                            };
	                        };
	                    
#if GI_INITIAL_ENV_CANDIDATES
	                        // ======== Env candidates (from PassDI presampled env tiles) ========
	                        $if(Expr{ env_integral > 0.0f } & Expr{ presample_env_total_entries > 0u }
	                            & !x2_emissive) {
	                            $for(ec, kGiInitialEnvCandidateCount) {
	                                UInt eseed = util::xxhash32(make_uint3(seed, ec + 0xabcdefu, 0x1234u));
	                                UInt entry_idx = eseed % presample_env_total_entries;
                                auto pc = presample_env_tiles.read(entry_idx);
                                // P20b: direction and raw texel ride the pool entry.
                                Float3 env_dir = pc.dir;
                                Float3 env_rad = pc.radiance * env_exposure_val;
	                                Float cos_x2 = luisa::compute::max(0.0f, luisa::compute::dot(x2_nee_ns, env_dir));
	                                $if(cos_x2 > 0.0f) {
                                    Float3 contrib = def(make_float3(0.0f));
                                    $if(x2_mat_type != 3u) {
                                        MaterialBSDF x2_nee_bsdf = x2_surface.make_bsdf();
                                        contrib = evaluate_env_contribution(
                                            x2_nee_bsdf, env_rad, env_dir, x2_nee_ns, wo);
                                    };
	                                    // MC estimate: contrib / env_pdf_solid_angle = contrib * inv_source_pdf
	                                    Float3 MC = contrib * pc.inv_source_pdf;
	                                    Float p_hat_c = luminance(MC);
	                                    $if(p_hat_c > 1e-8f) {
	                                        ris_w_sum = ris_w_sum + p_hat_c;
	                                        ris_M = ris_M + 1u;
	                                        UInt accept_seed = util::xxhash32(make_uint3(seed, ec + 0xfedcbau, 0x9E3779B9u));
	                                        Float u_acc = util::uniform_uint_to_float(accept_seed);
	                                        $if(u_acc * ris_w_sum < p_hat_c) {
	                                            sel_MC = MC;
	                                            sel_p_hat = p_hat_c;
	                                            sel_dir = env_dir;
	                                            sel_dist = 0.0f;
	                                        };
	                                    };
	                                };
	                            };
	                        };

#endif //GI_INITIAL_ENV_CANDIDATES	                    
	                        // ======== Resolve RIS winner: trace one shadow ray ========
                                $if(ris_M > 0u & Expr{ sel_p_hat > 1e-8f }) {
                                    Float s_offset = max(0.001f * hit_t, 1e-4f);
                                    Float shadow_tmax = ite(sel_dist > 0.0f, sel_dist - s_offset, 1e10f);
                                    auto shadow_ray = make_ray(
                                        pos + x2_nee_ns * s_offset + sel_dir * (0.25f * s_offset),
                                        sel_dir, s_offset, shadow_tmax);
	                            Bool visible = def(true);
	                            if (hasTransparentShadowCasters == 0u) {
	                                // Opaque scene: any-hit occlusion is exact and skips the
	                                // closest-hit traversal + blocker material resolve below.
	                                visible = !render::trace_occluded(accel, shadow_ray
                    #if NT_ENABLE_PROCEDURAL
	                                    , proc_bindless
                    #endif
	                                );
	                            } else {
	                                auto shadow_hit = render::trace_closest(accel, shadow_ray
                    #if NT_ENABLE_PROCEDURAL
	                                    , proc_bindless
                    #endif
	                                );
	                                visible = shadow_hit->miss();
	                                $if(!visible) {
#if NT_ENABLE_PROCEDURAL
	                                    // Procedural blocker: inst is the shared proc TLAS
	                                    // slot (out of range for instance_buffer) —
	                                    // classify via the AABB's own material layers.
	                                    // Emissive passes; no alpha-cutout on procedural.
	                                    $if(shadow_hit.is_procedural) {
	                                        Var<scene::ProcInstanceData> s_proc = proc_bindless
	                                            .buffer<scene::ProcInstanceData>(render::kSlot_ProcInstances)
	                                            .read(shadow_hit.prim);
	                                        Var<MaterialData> s_mat = material_buffer.read(
	                                            Expr{ s_proc.material_layers & 0xFFu });
	                                        visible = (s_mat.type == 5u);
	                                    } $else {
#endif
	                                        UInt4 s_inst_data = instance_buffer.read(shadow_hit.inst);
	                                        Var<MaterialData> s_mat = material_buffer.read(Expr{ s_inst_data.y & 0xFFu });
	                                        visible = (s_mat.type == 5u) |
	                                            is_alpha_cutout(s_mat, vertex_bindless, tex_bindless, s_inst_data, shadow_hit.prim, shadow_hit.bary);
#if NT_ENABLE_PROCEDURAL
	                                    };
#endif
	                                };
	                            }
	                            $if(visible) {
	                                Float3 rad_x2 = (ris_w_sum / cast<Float>(ris_M)) * (sel_MC / max(sel_p_hat, 1e-8f));
	                                radiance = rad_x2;
	                            };
	                        };
	                    
#if NT_ENABLE_SHARC
	                        };
#endif

	                        seed = util::lcg_ui(seed);
	                    };
	                bounce.rad_x = radiance.x; bounce.rad_y = radiance.y; bounce.rad_z = radiance.z;
	            #if NT_ENABLE_SHARC
	                bounce.cache_status = ite(sharc_queried, ite(sharc_hit, 1u, 2u), 0u);
	            #endif
	                bounce.seed = seed;
	            };


	            UInt2 rsv       = dispatch_id().xy();
	            UInt2 rsv_res   = dispatch_size().xy();
	            UInt2 coord;
	            UInt2 resolution;
	            UInt  pixel_index;
	            if (_checkerboard) {
	                // When half-res (giScale > 1), initial pass runs at native half-res
	                // without checkerboard conversion - the upsample handles checkerboard mapping
	                if (giScale > 1u) {
	                    coord = rsv;
	                    resolution = rsv_res;
	                    pixel_index = rsv.y * rsv_res.x + rsv.x;
	                } else {
	                    coord = make_uint2(rsv.x << 1u, rsv.y);
	                    coord.x = coord.x + ((coord.y + cbField) & 1u);
	                    resolution = make_uint2(min(rsv_res.x * 2u, gbuf_vis.size().x), rsv_res.y);
	                    pixel_index = rsv.y * rsv_res.x + rsv.x;
	                }
	                $if(rsv.x >= rsv_res.x | rsv.y >= rsv_res.y) { $return(); };
	            } else {
	                coord = rsv;
	                resolution = rsv_res;
	                pixel_index = rsv.y * rsv_res.x + rsv.x;
	                $if(coord.x >= resolution.x | coord.y >= resolution.y) { $return(); };
	            }

	            UInt fullres_w = resolution.x * giScale;
	            UInt fullres_h = resolution.y * giScale;
	            UInt2 gbuf_coord = min(make_uint2(coord.x * giScale + giScale / 2u, coord.y * giScale + giScale / 2u),
	                                   make_uint2(fullres_w - 1u, fullres_h - 1u));

	            Var<GIReservoir> gi_r;
	            gi_r.px = 0.0f; gi_r.py = 0.0f; gi_r.pz = 0.0f;
	            gi_r.packed_normal   = 0u;
	            gi_r.packed_radiance = 0u;
				gi_r.weight_sum = 0.0f;
	            gi_r.target_pdf = 0.0f;
	            gi_r.packed_meta = 0u;
#if NT_ENABLE_SHARC
	            // P23e: per-thread SHARC hit-rate accumulators — the two global
	            // atomics per bounce collapse into one warp-level flush at the
	            // kernel tail (integer sums, identical totals).
	            UInt sharc_hits   = def(0u);
	            UInt sharc_misses = def(0u);
#endif

	            UInt4  vis = gbuf_vis.read(gbuf_coord);
	            UInt   inst_id = vis.x;
	            Bool   is_point = ((vis.y >> 30u) & 1u) > 0u;
	            Bool   is_procedural_gi = ((vis.y >> 29u) & 1u) > 0u;

	            // Glass pixels get GI initial (1 fresh sample/frame) but skip
	            // temporal and spatial reuse to prevent weight accumulation blowout.
	            // Point pixels skip GI entirely.
	            $if(inst_id != ~0u & !is_point) {
	                UInt   prim_id = vis.y & 0x3FFFFFFFu;
	                Bool   is_glass = (vis.y >> 31u) > 0u;
	                Float  depth = gbuf_depth.read(gbuf_coord).x;
	                Float2 bary = gbuf_bary_motion.read(gbuf_coord).xy();

	                auto   ray = camera->generate_ray(Expr{
	                    (make_float2(gbuf_coord) + 0.5f) / make_float2(Expr{make_uint2(fullres_w, fullres_h)}) * 2.0f - 1.0f
	                });
	                // For glass pixels, use the actual background surface position
	                // (from PSR's stored inst/prim/bary) instead of the virtual depth
	                // projection onto the camera ray -- avoids BRDF rays originating
	                // from a displaced position that can hit the glass sphere.
	                // Receiver material layers. Procedural receivers index the proc
	                // instance buffer instead (inst_id is an AABB index there — out
	                // of range for the mesh instance buffer).
	                UInt4 inst_data = def(make_uint4(0u));
	                UInt receiver_material_layers = def(0u);
#if NT_ENABLE_PROCEDURAL
	                $if(is_procedural_gi) {
	                    receiver_material_layers = proc_bindless
	                        .buffer<scene::ProcInstanceData>(render::kSlot_ProcInstances)
	                        .read(inst_id).material_layers;
	                } $else {
#endif
	                    inst_data = instance_buffer.read(inst_id);
	                    receiver_material_layers = inst_data.y;
#if NT_ENABLE_PROCEDURAL
	                };
#endif
	                Float3 wo = -normalize(ray->direction());

	                Float2 screen_uv = (make_float2(gbuf_coord) + 0.5f) / make_float2(resolution);
#if NT_ENABLE_RAYCONES
	                Float2 x1_cone = gbuf_ray_cone.read(gbuf_coord).xy();
#endif
	                SurfaceData surface;
#if NT_ENABLE_PROCEDURAL
	                $if(is_procedural_gi) {
	                    // Recompute bary at unjittered pixel center for stable texture sampling.
	                    auto gi_ray_unjit = camera->generate_ray(Expr{
	                        (make_float2(gbuf_coord) + 0.5f) / make_float2(Expr{make_uint2(fullres_w, fullres_h)}) * 2.0f - 1.0f - camera->jitter
	                    });
	                    $if(!is_glass) {
	                        bary = reconstruct_unjittered_bary_procedural(
	                            proc_bindless, inst_id, prim_id, bary,
	                            gi_ray_unjit->origin(), gi_ray_unjit->direction());
	                    };
	                    surface = resolve_procedural_surface_textured(
	                        resolver, proc_bindless, tex_bindless,
	                        inst_id, prim_id,
	                        ray->origin() + ray->direction() * depth, wo,
	                        material_buffer,
	                        bary,
	                        cast<Float>(frame_count), screen_uv, resolution.x, resolution.y
	                        #if NT_ENABLE_RAYCONES
	                        , cone_apply_lod_bias(x1_cone.x, tex_lod_bias)
	                        #endif
	                        );
	                } $else {
#endif
	                surface = resolve_surface_from_instance(
	                    resolver, vertex_bindless, tex_bindless,
	                    inst_data, prim_id, bary,
	                    material_buffer, wo,
	                    instance_transform_buffer.read(inst_id),
	                    cast<Float>(frame_count), screen_uv, resolution.x, resolution.y, inst_id
	                    #if NT_ENABLE_RAYCONES
	                    , cone_apply_lod_bias(x1_cone.x, tex_lod_bias)
	                    #endif
	                    );
#if NT_ENABLE_PROCEDURAL
                };
#endif

                // Blend-rolled-opaque reclass (see Shading.h) — GI initial must
                // trace BRDF rays for the diffuse side, not skip as delta glass.
                // world_pos follows the shade's convention: the resolved position
                // (the stored depth is unjittered-classification-ray depth).
                Bool gi_blend_rolled = ((surface.bsdf_type == 3u) |
                                        (surface.bsdf_type == 11u)) & !is_glass;
                reclass_blend_rolled_opaque(surface, is_glass);

                // For glass PSR: use actual background surface position.
                // The ray-based position lands on the camera ray at virtual depth, which is inside
                // the glass sphere -- GI bounces would start inside the glass.
                // (surface.position is already world-space after resolve_surface_from_instance.)
                Float3 world_pos = ite(is_glass | gi_blend_rolled,
                    surface.position,
                    ray->origin() + ray->direction() * depth);

	                Bool skip_gi_debug = def(false);
	                $if(giSuppressAwayFromLight != 0u & emissive_count > 0u) {
	                    auto first_light_verts = triangle_vertices.read(0u);
	                    Float3 light_centroid = (first_light_verts.v0 + first_light_verts.v1 + first_light_verts.v2) * (1.0f / 3.0f);
	                    Float3 to_light = light_centroid - world_pos;
	                    Float  light_dist = luisa::compute::length(to_light);
	                    Float3 light_dir = to_light * (1.0f / max(light_dist, 1e-6f));
	                    Float  facing_light = luisa::compute::dot(surface.ns, light_dir);
	                    skip_gi_debug = facing_light < giSuppressAwayFromLightThresh;
	                };

                // Glass attenuation, computed once and shared by all initial samples
                // (glass pixels DO run GI initial).
                Float glass_att_gi = def(1.0f);
                $if(is_glass) {
                    glass_att_gi = luminance(glass_throughput.read(gbuf_coord).xyz());
                };

	                // Unlit+GI (meta>=0.5) participates as Lambertian diffuse; only
	                // delta glass skips the BRDF ray.
		                auto material = material_buffer.read(Expr{ receiver_material_layers & 0xFFu });
	                $if(surface.bsdf_type != 3u
	                    & !(surface.bsdf_type == 12u & material.meta < 0.5f)
                    & !skip_gi_debug) {
	                    UInt sample_count = ite(is_glass, kGiGlassInitialSamples, 1u);
	                    Float ris_w_sum = def(0.0f);
	                    UInt  ris_M = def(0u);
	                    Float3 sel_pos = def(make_float3(0.0f));
	                    Float3 sel_nrm = def(make_float3(0.0f));
	                    Float3 sel_rad = def(make_float3(0.0f));
	                    Float  sel_target_pdf = def(0.0f);
                    Bool   sel_cache_hit = def(false);
	                    UInt base_seed = seed_image.read(gbuf_coord).x;

	                    // Runtime bound (sample_count: 1 for opaque,
	                    // kGiGlassInitialSamples for glass) — same DXC anti-unroll
	                    // rationale as the DI/GI spatial loops: a constant trip count
	                    // lets DXC unroll this ~600-line kernel body 2x.
	                    $for(sample_idx, 0u, sample_count) {
	                        UInt seed = util::xxhash32(make_uint3(base_seed, coord.x + sample_idx * 1337u, coord.y));
	                        UInt brdf_seed = util::xxhash32(make_uint3(seed, coord.x, coord.y + sample_idx * 31u));
	                        UInt coord_hash = util::xxhash32(make_uint2(coord.x + sample_idx * 17u, coord.y));
	                        auto pcg = util::pcg2d(make_uint2(brdf_seed, coord_hash));
	                        Float2 u_brdf = make_float2(
	                            util::uniform_uint_to_float(pcg.x),
	                            util::uniform_uint_to_float(pcg.y));
	                        seed = util::lcg_ui(seed);

	                        MaterialBSDF bsdf_mis = surface.make_bsdf();
	                        Float brdf_pdf = def(0.0f);
	                        Float3 wi = bsdf_mis.sample(wo, surface.ns, u_brdf, brdf_pdf);

	                        $if(brdf_pdf > 1e-6f & Expr{ dot(wi, surface.ns) } > 1e-4f) {
                                    Float offset = max(0.001f * depth, 1e-4f);
#if NT_ENABLE_RAYCONES
                                    // Non-delta scatter at x1: grow the cone angle by the BSDF-pdf
                                    // heuristic (RTXPT 0.3 factor; the >1e-6 pdf gate above means a
                                    // real lobe was sampled).
                                    Float cone_ang_b1 = min(
                                        x1_cone.y + cone_growth_by_scatter_pdf(brdf_pdf),
                                        6.28318530718f);
                                    // Firefly-threshold decay after the x1 scatter (RTXPT
                                    // ComputeNewScatterFireflyFilterK): tight lobes and deeper
                                    // paths clamp harder than the flat giMaxRadiance.
                                    Float firefly_k1 = cone_firefly_filter_k(1.0f, brdf_pdf);
#endif
                                    Float3 x1_ray_o = world_pos + surface.ns * offset;
                                    auto bounce1 = gi_bounce(x1_ray_o, wi, seed,
                                        is_procedural_gi, inst_id);

	                            $if((bounce1.valid & 1u) != 0u) {
	                                // P14d: pos reconstructed from the committed ray; the
	                                // normal comes from the resolve (x2_surface_gi below).
	                                Float3 x2_pos = x1_ray_o + wi * bounce1.hit_t;
	                                Var<MaterialData> x2_material = material_buffer.read(Expr{ bounce1.hit_inst_data_y & 0xFFu });
	                                Bool x2_is_unlit = x2_material.type == 12u;

	                                SurfaceData x2_surface_gi;
	                                gi_shade_hit(bounce1, x2_surface_gi, x2_material, seed, -wi,
	                                    x1_ray_o, wi,
	                                    surface.roughness,
#if NT_ENABLE_SHARC
	                                    sharcQueryOn
#else
	                                    0u
#endif
#if NT_ENABLE_RAYCONES
	                                    , x1_cone.x, cone_ang_b1
#endif
	                                    );
	                                Float3 x2_radiance = bounce1->rad();
#if NT_ENABLE_SHARC
	                                // SHARC panel hit-rate counters (P23e: accumulated per thread;
	                                // one warp-level flush at the kernel tail).
	                                $if(bounce1.cache_status == 1u) {
	                                    sharc_hits += 1u;
	                                } $elif(bounce1.cache_status == 2u) {
	                                    sharc_misses += 1u;
	                                };
#endif

                                // ======== Second bounce: x2 -> x3 ========
                                // Skipped when x2 terminated on the SHARC cache (the cached value
                                // already carries the converged multi-bounce tail) and for emissive
                                // x2 (no bounce off the emitter's degenerate BSDF).
                                if (oneBounce == 0u) {
                                    // ($if is a macro — the flag guard must wrap
                                    // whole statements, not sit in the condition.)
#if NT_ENABLE_SHARC
                                    $if(x2_material.type != 3u & !(x2_is_unlit & x2_material.meta < 0.5f)
                                        & (x2_material.type != 5u)
                                        & (bounce1.cache_status != 1u)) {
#else
                                    $if(x2_material.type != 3u & !(x2_is_unlit & x2_material.meta < 0.5f)
                                        & (x2_material.type != 5u)) {
#endif
	                                        UInt seed2 = util::xxhash32(make_uint3(bounce1.seed, coord.x + 7919u, coord.y + sample_idx * 53u));
	                                        UInt coord_hash2 = util::xxhash32(make_uint2(coord.x + 7919u, coord.y + sample_idx * 53u));
	                                        auto pcg2 = util::pcg2d(make_uint2(seed2, coord_hash2));
	                                        Float2 u_brdf2 = make_float2(
	                                            util::uniform_uint_to_float(pcg2.x),
	                                            util::uniform_uint_to_float(pcg2.y));
	                                        SurfaceData &x2_surface_b2 = x2_surface_gi;
	                                        MaterialBSDF bsdf_x2 = x2_surface_b2.make_bsdf();
	                                        Float brdf_pdf_x2 = def(0.0f);
	                                        Float3 x2_wo = -wi;
	                                        // The spec frame follows the CONSTRUCTION normal
	                                        // (x2_surface_b2.ns — normal-mapped by the resolver and
	                                        // unconditionally flipped against wo), satisfying the make_bsdf()
	                                        // normal contract (BSDF.h: entry-point normal == construction
	                                        // normal). The bounce payload's raw interpolated vertex normal
	                                        // (x2_ns) diverges from it on every normal-mapped and back-facing
	                                        // x2 hit, which fed the spec lobe a frame the view was never built
	                                        // with. References: RTXDI RAB_Surface.hlsli — RAB_GetSurfaceNormal
	                                        // (shading normal drives BSDF evaluation) :65-75,
	                                        // WorldToTangent/TangentToWorld (ONB from the same shading normal)
	                                        // :166-188, geoNormal used only as a shadow/leak guard :230; RTXPT
	                                        // PathTracerSurfaceBridgeDonut.hlsli :360-371 + ShadingData.hlsli
	                                        // :184/:225-226 (frame from the resolved normal-mapped/flipped N).
	                                        // P14d: the payload normal (raw interpolated) is gone — the
	                                        // cos gate, ray origin and reservoir normal all take the
	                                        // resolved frame (ns) / face normal (geo_ns), unifying what
	                                        // the old comment called an accepted frame mismatch.
	                                        Float3 wi_x2 = bsdf_x2.sample(x2_wo, x2_surface_b2.ns, u_brdf2, brdf_pdf_x2);
	                                        Float cos_wi_x2 = dot(wi_x2, x2_surface_gi.ns);
	                                        $if(brdf_pdf_x2 > 1e-6f & Expr{ cos_wi_x2 } > 1e-4f) {
#if NT_ENABLE_RAYCONES
                                            Float cone_w_x2 = cone_propagate(x1_cone.x, cone_ang_b1, bounce1.hit_t);
                                            Float cone_ang_b2 = min(
                                                cone_ang_b1 + cone_growth_by_scatter_pdf(brdf_pdf_x2),
                                                6.28318530718f);
#endif
                                            Float cos_x2 = luisa::compute::max(0.0f, cos_wi_x2);
                                            // Construction normal here too (see the sample() comment above) —
                                            // evaluate in the frame the view was built with. Hoisted above
                                            // the x2->x3 trace (P14c): every input is a pre-trace value, so
                                            // the evaluate overlaps the trace's memory latency.
                                            Float3 throughput_x2 = bsdf_x2.evaluate(x2_wo, wi_x2, x2_surface_b2.ns) * cos_x2 / brdf_pdf_x2;
                                            Float x2_off = max(0.001f * bounce1.hit_t, 1e-4f);
                                            Float3 x2_ray_o = x2_pos + x2_surface_gi.ns * x2_off;
                                            auto bounce2 = gi_bounce(x2_ray_o, wi_x2, bounce1.seed,
                                                bounce1->is_procedural(),
                                                ite(bounce1->is_procedural(), bounce1.hit_prim, bounce1.hit_inst)
                                            );
	                                            $if((bounce2.valid & 1u) != 0u) {
	                                                // No cache query at x3: the x2 hook already carries the multi-bounce
	                                                // tail on hit — query_allowed = 0u.
	                                                Var<MaterialData> x3_material = material_buffer.read(Expr{ bounce2.hit_inst_data_y & 0xFFu });
	                                                SurfaceData x3_surface_gi;
	                                                gi_shade_hit(bounce2, x3_surface_gi, x3_material, bounce1.seed, -wi_x2,
	                                                    x2_ray_o, wi_x2,
	                                                    x2_surface_b2.roughness, 0u
#if NT_ENABLE_RAYCONES
	                                                    , cone_w_x2, cone_ang_b2
#endif
	                                                    );
	                                                Float3 x3_radiance = bounce2->rad();
#if NT_ENABLE_RAYCONES
	                                                // x3 content is two scatters deep — clamp at the
	                                                // twice-decayed threshold (RTXPT applies the filter
	                                                // per accumulating path segment).
	                                                Float firefly_k2 = cone_firefly_filter_k(firefly_k1, brdf_pdf_x2);
	                                                Float x3_rad_lum = luminance(x3_radiance);
	                                                x3_radiance = ite(x3_rad_lum > p.giMaxRadiance * firefly_k2,
	                                                    x3_radiance * (p.giMaxRadiance * firefly_k2 / x3_rad_lum),
	                                                    x3_radiance);
#endif
	                                                x2_radiance = x2_radiance + throughput_x2 * x3_radiance;
	                                            };
	                                        };
	                                    };
	                                };

                                // RTXPT decays the firefly threshold per accumulating path segment —
                                // x3 is two scatters deep, so clamp at the twice-decayed threshold.
                                Float gi_firefly_threshold = p.giMaxRadiance
#if NT_ENABLE_RAYCONES
                                    * firefly_k1
#endif
                                    ;
                                Float x2_rad_lum = luminance(x2_radiance);
                                x2_radiance = ite(x2_rad_lum > gi_firefly_threshold,
                                    x2_radiance * (gi_firefly_threshold / x2_rad_lum), x2_radiance);

	                                Float p_hat = gi_evaluate_p_hat(
                                    bsdf_mis,
                                    wo, wi, surface.ns,
                                    x2_radiance);

	                                p_hat = p_hat * glass_att_gi;

	                                Float w = p_hat / brdf_pdf;
	                                ris_w_sum = ris_w_sum + w;
	                                ris_M = ris_M + 1u;
                                        UInt ris_seed = util::xxhash32(make_uint3(pixel_index, base_seed, sample_idx));
                                        Float ris_u = util::uniform_uint_to_float(ris_seed);
                                        // RTXDI_StreamSampleAndAccumulateWeight seeds the
                                        // reservoir with the first candidate unconditionally,
                                        // so M>0 always implies a selected sample even when
                                        // every w is zero (grazing/backfacing candidates).
                                        $if((ris_M == 1u) | (ris_u * ris_w_sum < w)) {
                                            sel_pos = x2_pos;
                                            // P14d: face normal from the resolve — double-sided x2
                                            // hits now carry the (flipped) geometric normal instead of
                                            // the raw interpolated vertex normal the payload used to
                                            // carry.
                                            sel_nrm = x2_surface_gi.geo_ns;
                                            sel_rad = x2_radiance;
                                            sel_target_pdf = p_hat;
#if NT_ENABLE_SHARC
                                            sel_cache_hit = bounce1.cache_status == 1u;
#endif
                                };
	                            };
	                        };

	                        };

	                    // Occlusion filter: without it, occluded GI samples propagate
	                    // through temporal/spatial reuse and produce noise patterns before
	                    // shade rejects them. Visible samples get visibility=1, vis_age=0;
	                    // the shade pass can skip the shadow trace when motion is below
	                    // threshold (RTXDI-style reuse).
	                    // RTXDI parity: reservoir validity is M != 0 (GI/Reservoir.hlsli
	                    // RTXDI_IsValidGIReservoir). Do NOT invalidate on tiny target_pdf —
	                    // grazing-angle/backfacing candidates then zero whole pixel
	                    // neighborhoods instead of staying valid with weight_sum = 0.
	                    // init_denom clamps the divide.
		                    $if(ris_M > 0u) {
		                        // P14b (PERF-02): no occlusion retrace. sel_pos is this
	                        // receiver's own winning bounce candidate (latched at the
	                        // ris_M==1 / StreamSampleAndAccumulateWeight arm above),
	                        // reached by an already-committed closest-hit traversal
	                        // along the same direction — the segment cannot
	                        // legitimately be blocked, and the transparent-caster
	                        // classifier passed glass/emissive/cutout anyway. The old
	                        // retrace could only reject through receiver
	                        // self-intersection at its offset origin (grazing
	                        // samples); it consumed a traversal per valid GI sample.
	                        Bool gi_vis = true;
	
	                        $if(gi_vis) {
	                            gi_r.px = sel_pos.x; gi_r.py = sel_pos.y; gi_r.pz = sel_pos.z;
	                            gi_r->set_nrm(sel_nrm);
	                            gi_r->set_rad(sel_rad);
	                            // Apply RTXDI OFF-mode finalize at write: weight_sum becomes
	                            // post-finalize form. For M=1 collapses to 1/brdf_pdf (matches
	                            // RTXDI MakeGIReservoir). For multi-candidate RIS produces
	                            // standard RIS W = (1/M) * sum(p_hat/pdf) / p_hat_sel.
	                            Float init_denom = cast<Float>(ris_M) * max(sel_target_pdf, 1e-6f);
	                            gi_r.weight_sum = min(ris_w_sum / init_denom, _giWSumCap);
	                            gi_r.target_pdf = sel_target_pdf;
                            gi_r->set_M(ris_M);
                            gi_r->set_age(0u);
                            gi_r->set_visibility(1u);
                            gi_r->set_vis_age(0u);
                            // SHARC estimator-domain tag: reuse passes exclude cache-sourced
                            // reservoirs.
                            gi_r->set_cache_hit(ite(sel_cache_hit, 1u, 0u));
	                            gi_r->set_roughness(cast<UInt>(luisa::compute::saturate(surface.roughness) * 63.0f + 0.5f));
	                        };
	                    };

	                    seed_image.write(gbuf_coord, make_uint4(util::xxhash32(make_uint2(pixel_index, base_seed))));
	                };
	            };

	            gi_reservoir_buffer.write(pixel_index, gi_r);
#if NT_ENABLE_SHARC
	            // P23e: flush the per-thread SHARC hit-rate counters once per
	            // warp. warp_active_sum covers exactly the lanes that ran the
	            // walk (bounds-guarded lanes returned above, before the
	            // accumulators exist); warp_is_first_active_lane elects one lane
	            // per warp to issue the adds in uniform control flow.
	            // Integer sums — the panel totals are unchanged.
	            UInt sharc_hits_w = warp_active_sum(sharc_hits);
	            UInt sharc_miss_w = warp_active_sum(sharc_misses);
	            $if(warp_is_first_active_lane()) {
	                $if(sharc_hits_w != 0u) {
	                    sharc_query_stats.atomic(0u).fetch_add(sharc_hits_w);
	                };
	                $if(sharc_miss_w != 0u) {
	                    sharc_query_stats.atomic(1u).fetch_add(sharc_miss_w);
	                };
	            };
#endif
	        });

	        if (!resolverOnly) {
	        //==========================================================================
	        // GI Upsample kernel (bilinear half-res -> full-res)
	        //==========================================================================
	        _giUpsampleShader = device.compile<2>([&](
	            BufferVar<GIReservoir> output_full,
	            BufferVar<GIReservoir> input_half,
	            UInt       half_width,
	            UInt       half_height,
	            UInt       full_width
	            ) noexcept {
	            set_name("GI_Upsample");
	            set_block_size(16u, 16u, 1u);
	            UInt2 rsv = dispatch_id().xy();
	            UInt2 rsv_res = dispatch_size().xy();
	            UInt2 coord;
	            UInt2 resolution;
	            UInt pixel_index;
	            if (_checkerboard) {
	                coord = make_uint2(rsv.x << 1u, rsv.y);
	                resolution = make_uint2(min(rsv_res.x * 2u, full_width), rsv_res.y);
	                pixel_index = rsv.y * rsv_res.x + rsv.x;
	                $if(rsv.x >= rsv_res.x | rsv.y >= rsv_res.y) { $return(); };
	            } else {
	                coord = rsv;
	                resolution = rsv_res;
	                pixel_index = coord.y * resolution.x + coord.x;
	                $if(coord.x >= resolution.x | coord.y >= resolution.y) { $return(); };
	            }

	            // Direct integer-div mapping: each 2x2 block shares one half-res reservoir.
	            // GI initial maps half-res (i,j) -> gbuf_coord (i*2+1, j*2+1),
	            // so inverse is coord/2 (integer division).
	            UInt half_idx = (coord.y / 2u) * half_width + (coord.x / 2u);
	            Var<GIReservoir> r = input_half.read(half_idx);

	            Var<GIReservoir> result;
	            $if(r->is_valid()) {
	                result = r;
	            } $else {
	                result.px = 0.0f; result.py = 0.0f; result.pz = 0.0f;
	                result.packed_normal   = 0u;
	                result.packed_radiance = 0u;
	                result.weight_sum = 0.0f;
	                result.target_pdf = 0.0f;
	                result.packed_meta = 0u;
                };

	            output_full.write(pixel_index, result);
	        });
	        }

	        //==========================================================================
	        // GI Temporal Reuse kernel (merge current with previous frame, Jacobian)
	        //==========================================================================
	        _giTemporalReuseShader = device.compile<2>([&](
	            BufferVar<GIParams> params,
	            BufferVar<GIReservoir> gi_reservoir_buffer,
	            BufferVar<GIReservoir> gi_initial_snapshot,
	            BufferVar<GIReservoir> gi_reservoir_prev,
	            ImageFloat gbuf_depth,
	            ImageUInt  gbuf_vis,
	            ImageFloat gbuf_bary_motion,
	            UInt       frame_count,
	            Var<util::CameraData> camera,
	            BindlessVar engine_bindless,   // M27 P2a: engine invariant slots
            BufferVar<luisa::uint4> instance_buffer,
            BufferVar<luisa::float4x4> instance_transform_buffer,
            BufferVar<newtype::render::MaterialData> material_buffer,
	            Var<SceneGeometryParams> scene_params,
	            ImageFloat gbuf_ray_cone,
	            BindlessVar vertex_bindless,
	            BindlessVar tex_bindless,
	            UInt       cbField,
	            ImageFloat glass_throughput,
            ImageFloat gbuf_depth_prev,
            ImageUInt  gbuf_vis_prev,
            ImageFloat denoise_normal_prev
#if NT_ENABLE_PROCEDURAL
	        ,
	        BindlessVar proc_bindless
		    #endif
	            ) noexcept {
            set_name("GI_Temporal");
                // LC array semantics are slot-population-sensitive: the engine-slot
                // array stays fully populated (no holes); prev stays slot 2
                // (temporal kernels).
                auto instance_transform_prev_buffer = newtype::render::engine_buffer<luisa::float4x4>(engine_bindless, newtype::render::kSlot_InstanceTransformPrev);
                auto sim_key_buffer                 = newtype::render::engine_buffer<luisa::float3>(engine_bindless, newtype::render::kSlot_SimKeyBuffer);
                Float tex_lod_bias                  = scene_params.tex_lod_bias;
            set_block_size(8u, 8u, 1u);  // P32b: swept winner
            auto p = params.read(0u);

            // Compile-time-specialized giScale, baked by compileImpl — flips
            // recompile via refreshSpecialization.
            const uint  giScale   = _bakedGiScale;
            const float invGiScale = 1.0f / static_cast<float>(giScale);
            const int   giScaleI  = static_cast<int>(giScale);
            // P23c: tier-3 bake (was a runtime kernel argument).
            const uint tier3BiasCorrectionEnabled = _bakedGiTier3;
	            UInt2 rsv       = dispatch_id().xy();
	            UInt2 rsv_res   = dispatch_size().xy();
	            UInt2 coord;
	            UInt2 resolution;
	            UInt  pixel_index;
	            if (_checkerboard) {
	                if (giScale > 1u) {
	                    coord = rsv;
	                    resolution = rsv_res;
	                    pixel_index = rsv.y * rsv_res.x + rsv.x;
	                } else {
	                    coord = make_uint2(rsv.x << 1u, rsv.y);
	                    coord.x = coord.x + ((coord.y + cbField) & 1u);
	                    resolution = make_uint2(min(rsv_res.x * 2u, gbuf_vis.size().x), rsv_res.y);
	                    pixel_index = rsv.y * rsv_res.x + rsv.x;
	                }
	                $if(rsv.x >= rsv_res.x | rsv.y >= rsv_res.y) { $return(); };
	            } else {
	                coord = rsv;
	                resolution = rsv_res;
	                pixel_index = rsv.y * rsv_res.x + rsv.x;
	                $if(coord.x >= resolution.x | coord.y >= resolution.y) { $return(); };
	            }

	            // Map dispatch coord to the full-res G-buffer coord (identity when
	            // giScale==1). `resolution` stays in dispatch space for reservoir
	            // indexing / candidate bounds; fullres_* drive all G-buffer taps,
	            // NDCs and screen UVs.
	            UInt  fullres_w = resolution.x * giScale;
	            UInt  fullres_h = resolution.y * giScale;
	            UInt2 gbuf_coord = min(make_uint2(coord.x * giScale + giScale / 2u, coord.y * giScale + giScale / 2u),
	                                   make_uint2(fullres_w - 1u, fullres_h - 1u));

	            UInt4  cur_vis = gbuf_vis.read(gbuf_coord);
	            UInt   cur_inst = cur_vis.x;
	            Bool   cur_is_glass = (cur_vis.y >> 31u) > 0u;
	            Bool   is_point_gi = ((cur_vis.y >> 30u) & 1u) > 0u;
	            Bool   is_procedural_gi_tp = ((cur_vis.y >> 29u) & 1u) > 0u;

            // Skip temporal reuse for glass pixels -- glass GI accumulates
            // incorrectly through temporal/spatial reuse (RTXDI-PT uses a
            // dedicated GlassPass instead). GI initial provides 1 fresh
            // sample/frame for glass.
            // Skip point/procedural pixels -- no bindless vertex data.
            // SHARC cache-hit reservoirs skip too (same pattern): their
            // radiance is the converged cache estimate, and merging it with the
            // NEE stream inflates W by the fresh-vs-winner p_hat ratio every
            // merge. The initial reservoir stays in this in-place buffer
            // untouched.
            // P23d: full-res reads this frame's initial estimate from the
            // snapshot (renderInitial writes it directly now) and the write
            // below still lands in the working slot; half-res (giScale is
            // compile-time baked, > 1 there) keeps the in-place read.
            Var<GIReservoir> current_early;
            if (giScale > 1u) {
                current_early = gi_reservoir_buffer.read(pixel_index);
            } else {
                current_early = gi_initial_snapshot.read(pixel_index);
            };
            $if(cur_inst != ~0u & !cur_is_glass & !is_point_gi
                & (current_early->cache_hit() == 0u)) {
                Var<GIReservoir> current = current_early;
	                // Initialize streaming accumulator via cross-form identity:
	                // weight_sum_post_finalize * M * target_pdf = raw_input.
	                // Matches RTXDI CombineGIReservoirs on empty accumulator with input
	                // as newReservoir (SpatialResampling.hlsli:46-49). Operand order
	                // (weight_sum, M, target_pdf) preserved for FP-associativity parity.
	                Float w_acc = current.weight_sum * cast<Float>(current->M()) * current.target_pdf;
	                UInt   M_acc = current->M();
	                Float  cur_depth = gbuf_depth.read(gbuf_coord).x;

	                Float2 ndc = (make_float2(gbuf_coord) + 0.5f) / make_float2(Expr{make_uint2(fullres_w, fullres_h)}) * 2.0f - 1.0f;
	                auto   ray = camera->generate_ray(ndc);
	                Float3 wo = -normalize(ray->direction());
	                UInt   cur_prim_id = cur_vis.y & 0x3FFFFFFFu;
	                Float4 bary_motion_t = gbuf_bary_motion.read(gbuf_coord);
	                Float2 cur_bary = bary_motion_t.xy();
	                UInt4 inst_data = def(make_uint4(0u));
	                UInt receiver_layers_tp = def(0u);
#if NT_ENABLE_PROCEDURAL
	                $if(is_procedural_gi_tp) {
	                    receiver_layers_tp = proc_bindless
	                        .buffer<scene::ProcInstanceData>(render::kSlot_ProcInstances)
	                        .read(cur_inst).material_layers;
	                } $else {
#endif
	                    inst_data = instance_buffer.read(cur_inst);
	                    receiver_layers_tp = inst_data.y;
#if NT_ENABLE_PROCEDURAL
	                };
#endif
	                Float3 cur_key_cache = sim_key_buffer.read(Expr{ receiver_layers_tp & 0xFFu });
	                Float3 world_pos;
#if NT_ENABLE_PROCEDURAL
	                $if(is_procedural_gi_tp) {
	                    world_pos = ray->origin() + ray->direction() * cur_depth;
	                } $else {
#endif
	                // cur_is_glass is excluded by the outer temporal gate, so this is
	                // always the non-glass ray-eqn path. world_pos is the camera-ray
	                // hit point in world space — no reconstruct_object_position needed.
	                world_pos = ray->origin() + ray->direction() * cur_depth;
#if NT_ENABLE_PROCEDURAL
	                };
#endif

	                // Object-motion-aware prev-depth reference: reproject the
	                // object-space hit through the previous instance transform so a
	                // surface moving toward/away from the camera still matches its
	                // prev-frame depth (the static-surface assumption in the depth
	                // test below rejected valid history for moving geometry).
	                // Procedural instances have no transform-buffer entry.
	                Float3 depth_ref_pos = world_pos;
#if NT_ENABLE_PROCEDURAL
	                $if(!is_procedural_gi_tp) {
#endif
	                Float3 obj_pos_gt = reconstruct_object_position(
	                    vertex_bindless, inst_data.z, inst_data.w, cur_prim_id, cur_bary);
	                Float4x4 prev_xform_gt = instance_transform_prev_buffer.read(cur_inst);
	                depth_ref_pos = (prev_xform_gt * make_float4(obj_pos_gt, 1.0f)).xyz();
#if NT_ENABLE_PROCEDURAL
	                };
#endif

	                Float2 motion = bary_motion_t.zw();
	                Float2 prev_uv = (ndc + motion + 1.0f) * 0.5f;
	                // Candidate search happens in dispatch space (half-res pixels
	                // when giScale=2); motion vectors live in full-res UV space.
	                        Float2 prevFloat = (prev_uv * make_float2(Expr{make_uint2(fullres_w, fullres_h)}) - 0.5f)
		                    * invGiScale;
	                // Stochastic rounding: add per-frame random jitter before flooring
	                // to break temporal lock along screen axes at near-zero motion
	                UInt sr_seed = util::xxhash32(make_uint3(pixel_index, frame_count, 17u));
	                Float rx = util::uniform_uint_to_float(sr_seed);
	                Float ry = util::uniform_uint_to_float(util::xxhash32(make_uint2(sr_seed, 1u)));
	                // Per-pixel randomized age limit: 0.5..1.0 * _giMaxAge
	                // Staggers reservoir expiration across frames to avoid coherent ghost patterns
	                UInt age_seed = util::xxhash32(make_uint3(pixel_index, frame_count, 99u));
	                Float maxAgeF = cast<Float>(p.giMaxAge) * (0.5f + 0.5f * util::uniform_uint_to_float(age_seed));
	                UInt maxAge = cast<uint>(maxAgeF);
	                Int2   prev_coord = make_int2(
	                    cast<int>(luisa::compute::floor(prevFloat.x + rx)),
	                    cast<int>(luisa::compute::floor(prevFloat.y + ry)));

	                Bool merged = def(false);

	                UInt    input_M             = current->M();
	                Float   input_target_pdf    = current.target_pdf;
	                Bool    merge_happened      = def(false);
	                Bool    merged_prev_won     = def(false);
	                UInt    merged_prev_M       = def(0u);
	                UInt2   merged_cand_uint    = def(make_uint2(0u));

	                // RTXDI-style 5+1 temporal candidate search (matching reference
	                // TemporalResampling.hlsli: 5 temporal + 1 fallback).
	                // Candidate 0: stochastic-rounded primary at motion vector
	                // Candidates 1-4: jittered cardinal offsets around motion vector
	                // Candidate 5: fallback at current pixel (disocclusion recovery)
	                UInt jit_seed = util::xxhash32(make_uint3(pixel_index, frame_count, 23u));
	                UInt jit_start = jit_seed & 3u;
	                Int jit_r = (_checkerboard ? 2 : 1) * giScaleI;

	                Bool surface_resolved = def(false);
                        SurfaceData surface;
                        Float glass_att_t = def(1.0f);

	                // Candidate-loop invariants hoisted: current.packed_radiance's
	                // only writer coincides with loop exit (the Tier-3 fill), and
	                // depth_ref_pos / camera.prev_position are per-pixel.
	                Float cur_rad_lum_h = luminance(current->rad());
	                Float3 to_prev_cam_h = depth_ref_pos - camera.prev_position;
	                Float expected_prev_depth = luisa::compute::length(to_prev_cam_h);

	                $for(ti, 6u) {
	                    $if(!merged) {
	                        Int2 cand_coord;
	                        $if(ti == 0u) {
	                            cand_coord = prev_coord;
	                        } $elif(ti == 5u) {
	                            cand_coord = make_int2(cast<int>(coord.x), cast<int>(coord.y));
	                        } $else {
	                            // 4 cardinal directions with per-pixel random rotation
	                            UInt d = (jit_start + ti - 1u) & 3u;
	                            Int dx = ite(d == 0u, 1, ite(d == 2u, -1, 0));
	                            Int dy = ite(d == 1u, 1, ite(d == 3u, -1, 0));
	                            cand_coord = prev_coord + make_int2(dx * jit_r, dy * jit_r);
	                        };

	                            // Checkerboard, giScale == 1 (the only compacted mode):
	                            // snap the tap to the PREVIOUS frame's active pixel of
	                            // its 2-px pair - the compacted index (x >> 1) is
	                            // unchanged, the paired G-buffer texel moves to the
	                            // active one. Half-res GI taps are not checkerboard-
	                            // compacted and keep raw coordinates.
	                            // BISECT(t1b-GI-snap): snap disabled for the crash hunt
	                            // if (_checkerboard && giScale == 1u)
	                            //     cand_coord.x = (cand_coord.x & ~1) | ((cand_coord.y + 3 - cast<Int>(cbField)) & 1);
	                    $if(cand_coord.x >= 0 & cand_coord.x < cast<int>(resolution.x)
	                           & cand_coord.y >= 0 & cand_coord.y < cast<int>(resolution.y)) {
	                                UInt2 cand_uint = make_uint2(cast<uint>(cand_coord.x), cast<uint>(cand_coord.y));
	                                UInt cand_pixel = cast<uint>(cand_coord.y) * resolution.x + cast<uint>(cand_coord.x);
                                if (_checkerboard) {
                                    if (giScale == 1u) {
                                        cand_pixel = cast<uint>(cand_coord.y) * rsv_res.x + (cast<uint>(cand_coord.x) >> 1u);
                                    }
                                }
	                                // Prev-frame G-buffer images are full-res: tap through the
	                                // same center-of-block mapping initial uses (identity at giScale==1).
	                                UInt2 cand_gbuf = min(make_uint2(cand_uint.x * giScale + giScale / 2u, cand_uint.y * giScale + giScale / 2u),
	                                                       make_uint2(fullres_w - 1u, fullres_h - 1u));
	                            // Surface-independent validation runs BEFORE the 32B
	                            // reservoir read: the ~20B prev G-buffer taps gate it, so
	                            // candidates rejected by the depth/instance tests (the
	                            // common case under motion) never touch the reservoir, and
	                            // pixels whose candidates all fail here skip the lazy
	                            // surface resolve below as well.
	                            //
	                            // Surface similarity (RTXDI_IsValidNeighbor parity).
	                            // Without this, a reservoir from a different surface can
	                            // leak through reprojection and stick at a screen pixel
	                            // as the camera moves.
                            //
                            // The ti==5 fallback (current-pixel coord): RTXDI's
                            // last temporal sample skips RTXDI_IsValidNeighbor
                            // (normal+depth) and keeps only the material test
                            // (TemporalResampling.hlsli:107-110), so the fallback
                            // skips the depth half here and the normal half below;
                            // surface compatibility is provided by the geometric
                            // Jacobian reject band, which distinguishes "same
	                            // face, few px off" (J≈1) from "different surface
	                            // toward x2" (J outside [0.1, 10]).
	                            Float prev_depth_at = gbuf_depth_prev.read(cand_gbuf).x;
		                            UInt4  prev_vis_at  = gbuf_vis_prev.read(cand_gbuf);
		                            // Compensate camera-z motion: prev_depth_at stores t along the
		                            // prev-frame primary ray. depth_ref_pos carries the object's
		                            // prev-transform reprojected position, so this also matches for
		                            // geometry moving under a static camera.
		                            Float  depth_diff         = luisa::compute::abs(prev_depth_at - expected_prev_depth)
		                                                  / max(max(prev_depth_at, expected_prev_depth), 0.01f);
	                            Bool   same_instance = (prev_vis_at.x == cur_inst);
	                            // Cross-instance material-similarity gate. Mirrors RTXDI
	                            // RAB_AreMaterialsSimilar (RAB_Material.hlsli:112-128). Procedural
	                            // instances are not in instance_buffer; skip material-similarity
	                            // lookup when current or prev is procedural.
	                            Bool prev_is_proc_t = ((prev_vis_at.y >> 29u) & 1u) > 0u;
	                            $if(!same_instance & !is_procedural_gi_tp & !prev_is_proc_t & prev_vis_at.x != ~0u) {
	                                UInt4 prev_inst_data = instance_buffer.read(prev_vis_at.x);
	                                Float3 prev_key = sim_key_buffer.read(Expr{ prev_inst_data.y & 0xFFu });
	                                same_instance = are_materials_similar_keys(
	                                    prev_key, cur_key_cache,
	                                    p.giMatSimRoughness, p.giMatSimF0, p.giMatSimAlbedo);
	                            };
                            // neighbor_ok's surface-independent half: false means the full
                            // gate below would reject this candidate anyway. The fallback
                            // (ti==5) is exempt from the depth half (RTXDI parity; J band
                            // covers it).
                            Bool pre_ok = same_instance
                                       & ((ti == 5u) | (depth_diff < p.spatialDepthThresh));
	                            $if(pre_ok) {
	                                Var<GIReservoir> prev_r = gi_reservoir_prev.read(cand_pixel);

	                                $if(prev_r->is_valid() & prev_r->age() < maxAge
                                    & (prev_r->cache_hit() == 0u)) {
	                                // Radiance freshness: smooth rejection for lighting changes.
	                                // Hoisted above the surface work — it reads only reservoir fields,
	                                // and gates before paying for the resolve/BSDF/normal tap. The M==0
	                                // / degenerate-pdf bypass stays: it is what lets disocclusion
	                                // recovery work.
	                                Float3 prev_rad = prev_r->rad();
	                                Float prev_rad_lum = luminance(prev_rad);
	                                Float cur_rad_lum = cur_rad_lum_h;
	                                Float freshnessWeight = def(1.0f);
	                                $if(current->M() > 0u & current.target_pdf > 1e-8f & prev_rad_lum > 1e-4f) {
	                                    Float rad_ratio = prev_rad_lum / max(cur_rad_lum, 1e-6f);
	                                    Float logRatio = luisa::compute::abs(luisa::compute::log2(max(rad_ratio, 1e-6f)));
	                                    // Knee'd curve (giFreshnessKnee, log2 units): full
	                                    // weight up to 2^knee divergence, zero at 2^(knee+2).
	                                    // knee <= 0 disables the gate (explicit check — the
	                                    // raw curve at knee 0 would be the STRICTEST setting,
	                                    // full reject at 4x, not the loosest).
	                                    Float kneeCurve = luisa::compute::saturate(1.0f - (logRatio - p.giFreshnessKnee) / 2.0f);
	                                    freshnessWeight = ite(p.giFreshnessKnee <= 0.0f, 1.0f, kneeCurve);
	                                };

	                                // Geometric Jacobian — RTXDI parity with the spatial pass
	                                // (PassGI.cpp spatial kernel, same fn): pure solid-angle ratio over
	                                // receiver motion only, sample normal from the reservoir; 0 outside
	                                // [0.1, 10], clamped to [1/3, 3] in band (GIShading.h
	                                // gi_geometric_jacobian). depth_ref_pos is the prev-transform
	                                // reprojection of the current hit — exactly where the primary
	                                // candidate's reservoir was created last frame; for cardinal
	                                // candidates it approximates the neighbor's prev receiver within
	                                // the candidate window (bounded by the reject band).
	                                // Anti-drift: only candidate 0's origin receiver is exact, so only
	                                // its Jacobian may exceed 1 — an exact-origin J product telescopes
	                                // across frames and cannot drift. Approximate-origin candidates may
	                                // reject or reduce, but never inflate.
	                                Float w_jac  = def(0.0f);
	                                Bool  jac_gate = def(false);
	                                {
	                                    Float jacobian = gi_geometric_jacobian(
	                                        world_pos, depth_ref_pos,
	                                        prev_r->pos(), prev_r->nrm());
	                                    jac_gate = jacobian > 0.0f;
	                                    w_jac = ite(ti == 0u, jacobian, min(jacobian, 1.0f));
	                                }

	                                // Early gate: J band + freshness hold before any surface
	                                // work, so out-of-band candidates skip the lazy resolve
	                                // (vertex/texture fetches), the p_hat BSDF eval and the
	                                // 8-16 B prev-normal tap.
	                                Bool early_gate = jac_gate & (freshnessWeight > 0.01f);
	                                $if(early_gate) {
	                                // Lazy surface resolve on first valid candidate
	                                $if(!surface_resolved) {
	                                    Float2 screen_uv_gt = (make_float2(gbuf_coord) + 0.5f) / make_float2(Expr{make_uint2(fullres_w, fullres_h)});
#if NT_ENABLE_PROCEDURAL
	                                    $if(is_procedural_gi_tp) {
	                                        // Recompute bary at unjittered pixel center for stable texture sampling.
	                                        auto gitp_ray_unjit = camera->generate_ray(Expr{ ndc - camera->jitter });
	                                        cur_bary = reconstruct_unjittered_bary_procedural(
	                                            proc_bindless, cur_inst, cur_prim_id, cur_bary,
	                                            gitp_ray_unjit->origin(), gitp_ray_unjit->direction());
	                                        surface = resolve_procedural_surface_textured(
	                                            resolver, proc_bindless, tex_bindless,
	                                            cur_inst, cur_prim_id, world_pos, wo,
	                                            material_buffer,
	                                            cur_bary,
	                                            cast<Float>(frame_count), screen_uv_gt, fullres_w, fullres_h
	                                            #if NT_ENABLE_RAYCONES
	                                            , cone_apply_lod_bias(gbuf_ray_cone.read(gbuf_coord).x, tex_lod_bias)
	                                            #endif
	                                            );
	                                    } $else {
#endif
	                                    surface = resolve_surface_from_instance(
	                                        resolver, vertex_bindless, tex_bindless,
	                                        inst_data, cur_prim_id, cur_bary,
	                                        material_buffer, wo,
	                                        instance_transform_buffer.read(cur_inst),
	                                        cast<Float>(frame_count), screen_uv_gt, fullres_w, fullres_h, cur_inst
	                                        #if NT_ENABLE_RAYCONES
	                                        , cone_apply_lod_bias(gbuf_ray_cone.read(gbuf_coord).x, tex_lod_bias)
	                                        #endif
	                                        );
#if NT_ENABLE_PROCEDURAL
	                                    };
#endif
                                            reclass_blend_rolled_opaque(surface, cur_is_glass);
                                            // glass_att_t stays 1.0f — the outer temporal gate excludes
                                            // cur_is_glass pixels.
                                            surface_resolved = def(true);
	                                };

                                        // BSDF view over the (now resolved) surface — the view
                                        // must be built where surface's locals already hold the
                                        // post-resolve phi values. Construction is free (pure
                                        // expression DAG); the t_rot/lobe-weight arithmetic rides
                                        // the p_hat evaluate below, which dominates this block.
	                                MaterialBSDF bsdf_mis = surface.make_bsdf();

	                                // Normal test needs the resolved surface, so it runs after the
	                                // lazy resolve; the depth/instance halves of the gate already ran
	                                // before the reservoir read. The fallback (ti==5) skips the normal
	                                // half too (RTXDI parity; the J band is the surface-compatibility
	                                // test for the fallback).
	                                Float3 prev_ns_at   = denoise_normal_prev.read(cand_gbuf).xyz();
	                                Float  n_dot        = luisa::compute::dot(surface.ns, prev_ns_at);
	                                Bool   neighbor_ok  = same_instance
	                                                     & ((ti == 5u) | (n_dot > p.spatialNormalThresh));

	                                Float3 to_sample = prev_r->pos() - world_pos;
	                                Float3 wi = to_sample * rsqrt(Expr{ max(dot(to_sample, to_sample), 1e-6f) });

	                                // P23a: the roughness band needs only the reservoir's packed
	                                // roughness and the center surface — test it (with neighbor_ok)
	                                // BEFORE the p̂ BSDF evaluation, which taps the gates reject
	                                // never consumed. Pure reorder: identical values.
	                                Float prev_rough_dec = cast<Float>(prev_r->roughness()) / 63.0f;
	                                Bool rough_ok_t = luisa::compute::abs(prev_rough_dec - surface.roughness) < p.giRoughnessInvalidationThresh;

	                                // J band + freshness already held via early_gate.
	                                $if(neighbor_ok & rough_ok_t) {
	                                    Float p_hat_new = gi_evaluate_p_hat(
	                                        bsdf_mis,
	                                        wo, wi, surface.ns, prev_rad);

	                                    p_hat_new = p_hat_new * glass_att_t;

	                                    $if(p_hat_new > 0.0f) {
	                                        // RTXDI combine: risWeight = targetPdf * weightSum * M with the
	                                        // Jacobian folded into weightSum first
	                                        // (GI/TemporalResampling.hlsli:151-156 + Reservoir.hlsli:214).
	                                        // prev.weight_sum is post-finalize so the formula folds in domain
	                                        // conversion. w_jac carries the clamped geometric J (capped at 1
	                                        // for approximate-origin candidates).
	                                        Float w_prev = p_hat_new * prev_r.weight_sum * cast<Float>(prev_r->M())
	                                                     * w_jac * freshnessWeight;
	                                        Float w_sum_merged = w_acc + w_prev;
	                                        UInt  M_merged = current->M() + prev_r->M();

	                                        Float w_c = current.target_pdf * cast<Float>(current->M());
	                                        Float w_p = p_hat_new * cast<Float>(prev_r->M());
	                                        Float mis_total = w_c + w_p;
	                                        Float u = util::uniform_uint_to_float(Expr{ util::xxhash32(make_uint2(pixel_index, frame_count)) });
	                                        Float threshold = ite(mis_total > 0.0f, w_p / mis_total, 0.0f);

	                                        Bool prev_won = u < threshold;
	                                        $if(prev_won) {
	                                            current.px = prev_r.px; current.py = prev_r.py; current.pz = prev_r.pz;
	                                            // Copy packed x2 fields verbatim: a decode→re-encode
	                                            // roundtrip here would re-quantize radiance/normal every
	                                            // frame the temporal winner persists.
	                                            current.packed_normal = prev_r.packed_normal;
	                                            current.packed_radiance = prev_r.packed_radiance;
	                                            current.target_pdf = p_hat_new;
	                                            // prev_r wins: inherit prev visibility (its shadow was
	                                            // traced for prev receiver position; vis_age advances).
	                                            // When current wins, current.sample stays but vis_age
	                                            // still advances one frame.
	                                            current->set_visibility(prev_r->visibility());
	                                            current->set_vis_age(prev_r->vis_age() + 1u);
	                                        } $else {
	                                            current->set_vis_age(current->vis_age() + 1u);
	                                        };

	                                        UInt M_capped = min(M_merged, p.giTemporalMaxM);
	                                        Float w_scale = cast<float>(M_capped) / cast<float>(max(M_merged, 1u));
	                                        w_acc = min(w_sum_merged * w_scale, p.giWSumCap);
	                                        M_acc = M_capped;
	                                        current->set_age(prev_r->age() + 1u);
	                                        merged = def(true);

	                                        merge_happened   = def(true);
	                                        merged_prev_won  = prev_won;
	                                        merged_prev_M    = prev_r->M();
	                                        merged_cand_uint = cand_uint;
	                                    };
	                                };
	                                };  // end $if(early_gate)
	                            };
	                            };
	                        };
	                    };
	                };

	                current.weight_sum = w_acc;
	                current->set_M(M_acc);
	                $if(surface_resolved) {
	                	current->set_roughness(cast<UInt>(luisa::compute::saturate(surface.roughness) * 63.0f + 0.5f));
	                };

	                // BASIC bias correction (RTXDI-BASIC, TemporalResampling.hlsli:185-217).
	                // Single-neighbor piSum MIS. Re-evaluates the winner's pdf at the merged
	                // neighbor's surface (inverse query), then rescales weight_sum via
	                // finalize_gi so weight() yields the bias-corrected multiplier at shade.
	                Bool bias_corrected_t = def(false);
	                        $if(tier3BiasCorrectionEnabled != 0u & merge_happened) {
	                            UInt2 merged_gbuf = min(make_uint2(merged_cand_uint.x * giScale + giScale / 2u, merged_cand_uint.y * giScale + giScale / 2u),
	                                                    make_uint2(fullres_w - 1u, fullres_h - 1u));
	                            UInt4 merged_vis_at   = gbuf_vis.read(merged_gbuf);
	                            Float merged_depth_at = gbuf_depth.read(merged_gbuf).x;
	                            Float2 merged_bary_at = gbuf_bary_motion.read(merged_gbuf).xy();
	                            UInt  merged_inst_at  = merged_vis_at.x;
	                            UInt  merged_prim_at  = merged_vis_at.y & 0x3FFFFFFFu;
	                            Bool  merged_is_proc  = ((merged_vis_at.y >> 29u) & 1u) > 0u;

	                            Float2 merged_ndc = (make_float2(merged_gbuf) + 0.5f) / make_float2(Expr{make_uint2(fullres_w, fullres_h)}) * 2.0f - 1.0f;
	                    auto   merged_ray = camera->generate_ray(merged_ndc);
	                    Float3 merged_world_pos = merged_ray->origin() + merged_ray->direction() * merged_depth_at;
	                    Float3 merged_wo = -normalize(merged_ray->direction());

	                    $if(merged_inst_at != ~0u) {
	                        UInt4   merged_inst_data = def(make_uint4(0u));
	                    Float2  merged_screen_uv = (make_float2(merged_gbuf) + 0.5f) / make_float2(Expr{make_uint2(fullres_w, fullres_h)});
	                        SurfaceData merged_surface;
#if NT_ENABLE_PROCEDURAL
	                        $if(merged_is_proc) {
	                            merged_surface = resolve_procedural_surface_textured(
	                                resolver, proc_bindless, tex_bindless,
	                                merged_inst_at, merged_prim_at, merged_world_pos, merged_wo,
	                                material_buffer, merged_bary_at,
	                                cast<Float>(frame_count), merged_screen_uv, fullres_w, fullres_h
	                                #if NT_ENABLE_RAYCONES
	                                , cone_apply_lod_bias(gbuf_ray_cone.read(merged_gbuf).x, tex_lod_bias)
	                                #endif
	                                );
	                        }
	                        $else {
#endif
	                            merged_inst_data = instance_buffer.read(merged_inst_at);
	                            merged_surface = resolve_surface_from_instance(
	                                resolver, vertex_bindless, tex_bindless,
	                                merged_inst_data, merged_prim_at, merged_bary_at,
	                                material_buffer, merged_wo,
	                                instance_transform_buffer.read(merged_inst_at),
	                                cast<Float>(frame_count), merged_screen_uv, fullres_w, fullres_h, merged_inst_at
	                                #if NT_ENABLE_RAYCONES
	                                , cone_apply_lod_bias(gbuf_ray_cone.read(merged_gbuf).x, tex_lod_bias)
	                                #endif
	                                );
#if NT_ENABLE_PROCEDURAL
	                        };
#endif
	                        reclass_blend_rolled_opaque(
	                            merged_surface, Expr{ (merged_vis_at.y >> 31u) > 0u });

                        MaterialBSDF merged_bsdf = merged_surface.make_bsdf();
	                        Float3 to_sample_m = current->pos() - merged_world_pos;
	                        Float3 wi_m = to_sample_m * rsqrt(Expr{ max(dot(to_sample_m, to_sample_m), 1e-6f) });
	                        Float ps_merged = gi_evaluate_p_hat(
                                merged_bsdf,
                                merged_wo, wi_m, merged_surface.ns, current->rad());

	                        // pi = winner's pdf at the surface that originated it.
	                        Float piSum = cast<Float>(input_M) * current.target_pdf
	                            + cast<Float>(merged_prev_M) * ps_merged;
	                        Float pi    = ite(merged_prev_won, ps_merged, current.target_pdf);

	                        // Divergence gate: skip bias correction when pdfs too similar.
	                        // BASIC inherently over-corrects similar distributions (wall-to-wall
	                        // diffuse) producing ~1/(M*p) amplification. Threshold 0 = always apply.
	                        Float pdf_max_t = max(current.target_pdf, ps_merged);
	                        Float pdf_min_t = max(min(current.target_pdf, ps_merged), 1e-6f);
	                        Float pdf_ratio_t = pdf_max_t / pdf_min_t;
	                        Bool  diverged_t = pdf_ratio_t >= p.giBiasCorrectionDivergenceThresh;

	                        $if(piSum > 1e-10f & diverged_t) {
	                            // RTXDI-faithful BASIC finalize; finalize_gi guards the zero denominator matching RTXDI.
	                            finalize_gi(current, pi, current.target_pdf * piSum);
	                            current.weight_sum = min(current.weight_sum, p.giWSumCap);  // app-specific re-cap
	                            bias_corrected_t = def(true);
	                        };
	                    };
	                };

                $if(!bias_corrected_t) {
	                    finalize_gi(current, 1.0f,
                                cast<Float>(current->M()) * max(current.target_pdf, 1e-6f));
	                };

	                gi_reservoir_buffer.write(pixel_index, current);
	            } $else {
	                // P23d: the working slot no longer receives this frame's
	                // initial write (renderInitial targets the snapshot in
	                // full-res), so pixels that skip temporal fusion — sky,
	                // glass, point primitives, SHARC cache hits — must still
	                // carry their fresh initial estimate into the working slot
	                // for boiling/spatial/shade. That is exactly the content
	                // this buffer held pre-P23d (the initial pass wrote it and
	                // the in-place flow left these pixels untouched); half-res
	                // writes current_early's own value back.
	                gi_reservoir_buffer.write(pixel_index, current_early);
	            };
	        });
			//==========================================================================
	        // GI Spatial Reuse kernel (share GI reservoirs with neighbors)
	        //==========================================================================
	        _giSpatialReuseShader = device.compile<2>([&](
	            BufferVar<GIParams> params,
	            BufferVar<GIReservoir> gi_reservoir_output,
	            BufferVar<GIReservoir> gi_reservoir_input,
	            ImageFloat gbuf_depth,
	            ImageUInt  gbuf_vis,
	            ImageFloat gbuf_bary_motion,
	            AccelVar   accel,
	            UInt       frame_count,
	            BindlessVar engine_bindless,   // M27 P2a: engine invariant slots
            BufferVar<luisa::uint4> instance_buffer,
            BufferVar<luisa::float4x4> instance_transform_buffer,
            BufferVar<newtype::render::MaterialData> material_buffer,
	            Var<SceneGeometryParams> scene_params,
	            ImageFloat gbuf_ray_cone,
	            BindlessVar vertex_bindless,
	            BindlessVar tex_bindless,
	            Var<util::CameraData> camera,
	            UInt       cbField,
	            ImageFloat glass_throughput,
	            ImageFloat denoise_normal
#if NT_ENABLE_PROCEDURAL
		        ,
		        BindlessVar proc_bindless
		    #endif
	            ) noexcept {
	            set_name("GI_Spatial");
                // M28: instance/transform/material are direct Buffer args again (slots
                // 0/1/3 signature-retired; the array KEEPS them populated - no holes:
                // the LC array semantics are slot-population-sensitive, M28 P1 record);
                // the dead prev hoist is deleted (temporal kernels only).
	                auto sim_key_buffer                 = newtype::render::engine_buffer<luisa::float3>(engine_bindless, newtype::render::kSlot_SimKeyBuffer);
	                Float tex_lod_bias                  = scene_params.tex_lod_bias;
	            set_block_size(8u, 8u, 1u);  // P32b: swept winner (ordinal-slip fix)
	            auto p = params.read(0u);
	            // P23c: tier-3 bake (was a runtime kernel argument).
	            const uint tier3BiasCorrectionEnabled = _bakedGiTier3;
	            UInt2 rsv       = dispatch_id().xy();
	            UInt2 rsv_res   = dispatch_size().xy();
	            UInt2 coord;
	            UInt2 resolution;
	            UInt  pixel_index;
	            if (_checkerboard) {
	                coord = make_uint2(rsv.x << 1u, rsv.y);
	                coord.x = coord.x + ((coord.y + cbField) & 1u);
	                resolution = make_uint2(min(rsv_res.x * 2u, gbuf_vis.size().x), rsv_res.y);
	                pixel_index = rsv.y * rsv_res.x + rsv.x;
	                $if(rsv.x >= rsv_res.x | rsv.y >= rsv_res.y) { $return(); };
	            } else {
	                coord = rsv;
	                resolution = rsv_res;
	                pixel_index = rsv.y * rsv_res.x + rsv.x;
	                $if(coord.x >= resolution.x | coord.y >= resolution.y) { $return(); };
	            }

	            Var<GIReservoir> r = gi_reservoir_input.read(pixel_index);

	            UInt4 vis = gbuf_vis.read(coord);
	            UInt  inst_id = vis.x;
	            Bool is_glass_sp = (vis.y >> 31u) > 0u;
	            Bool is_point_gi = ((vis.y >> 30u) & 1u) > 0u;
	            Bool is_procedural_gi_sp = ((vis.y >> 29u) & 1u) > 0u;

            // Excluded pixels (glass/point/SHARC cache-hit, gates mirroring the
            // temporal kernel) are forwarded by the unconditional write below.
            $if(inst_id != ~0u & !is_glass_sp & !is_point_gi
                & (r->cache_hit() == 0u)) {
	                // Save pre-merge state for post-merge visibility revert.
	                // If spatial merge replaces r's x2 with a neighbor's x2
	                // that's occluded from the current receiver, we restore
	                // r_pre to keep a usable (initial-verified) x2.
	                Var<GIReservoir> r_pre = r;
	                Float depth = gbuf_depth.read(coord).x;

	                auto   ray = camera->generate_ray(Expr{
	                    (make_float2(coord) + 0.5f) / make_float2(resolution) * 2.0f - 1.0f
	                    });
	                Float3 wo = -normalize(ray->direction());
	                UInt   prim_id_sp = vis.y & 0x3FFFFFFFu;
	                Float2 bary_sp = gbuf_bary_motion.read(coord).xy();
	                UInt4 inst_data = def(make_uint4(0u));
	                UInt receiver_layers_sp = def(0u);
#if NT_ENABLE_PROCEDURAL
	                $if(is_procedural_gi_sp) {
	                    receiver_layers_sp = proc_bindless
	                        .buffer<scene::ProcInstanceData>(render::kSlot_ProcInstances)
	                    .read(inst_id).material_layers;
	                } $else {
#endif
	                    inst_data = instance_buffer.read(inst_id);
	                    receiver_layers_sp = inst_data.y;
#if NT_ENABLE_PROCEDURAL
	                };
#endif
	                Float3 cur_key_cache_sp = sim_key_buffer.read(Expr{ receiver_layers_sp & 0xFFu });
	                // P23f: the center surface resolves LAZILY at the first
	                // gate-passing neighbor (the temporal kernel's surface_resolved
	                // pattern) — pixels whose taps all fail skip the vertex/texture
	                // fetches and the BSDF view entirely. world_pos is the camera-ray
	                // equation (no fetch) and stays eager; glass_att_s is a constant
	                // 1.0f (the outer spatial gate excludes glass pixels).
	                Float3 world_pos = ray->origin() + ray->direction() * depth;
	                SurfaceData surface;
	                Bool surface_resolved = def(false);
	                Float glass_att_s = def(1.0f);

	                // Spatial reuse: try merge with K random disk neighbors
	                // gi_spatial_count is a runtime UInt so DXC can't unroll the loop
	                // below. kGiSpatialNeighborCount remains the compile-time MAX the
	                // runtime value must not exceed.
	                const UInt gi_spatial_count = p.giSpatialNeighborCount;
	                UInt gi_spatial_radius = p.giSpatialRadius;
	                constexpr float golden_angle = 2.39996322973f; // pi * (3 - sqrt(5))

	                UInt base_seed = util::xxhash32(make_uint2(pixel_index, frame_count));
	                Float angle_offset = util::uniform_uint_to_float(base_seed) * 6.28318530718f;

	                UInt    input_M_sp         = r->M();
	                Int     selected_neighbor  = def(-1);
	                UInt    cached_mask        = def(0u);

	                // Initialize streaming accumulator via cross-form identity:
	                // weight_sum_post_finalize * M * target_pdf = raw_input.
	                // Matches RTXDI CombineGIReservoirs on empty accumulator with input
	                // as newReservoir. Operand order preserved for FP-associativity.
	                Float w_acc = r.weight_sum * cast<Float>(r->M()) * r.target_pdf;
	                UInt   M_acc = r->M();

	                $for(n, 0u, gi_spatial_count) {
	                    Float angle = angle_offset + cast<float>(n) * golden_angle;
	                    UInt r_seed = util::xxhash32(make_uint2(base_seed, n + 200u));
	                    Float r_disk = sqrt(Expr{ (cast<float>(n) + util::uniform_uint_to_float(r_seed)) / cast<float>(gi_spatial_count) }) * cast<float>(gi_spatial_radius);

	                    Int nc_x = cast<Int>(coord.x) + cast<Int>(r_disk * cos(angle));
	                    Int nc_y = cast<Int>(coord.y) + cast<Int>(r_disk * sin(angle));
	                    // Checkerboard: snap to the neighbour's ACTIVE pixel (same
	                    // 2-px pair, current frame's field); bounds check below
	                    // tests the snapped coordinate.
	                    // BISECT(t1b-GI-snap): snap disabled for the crash hunt
	                    // if (_checkerboard)
	                    //     nc_x = (nc_x & ~1) | ((nc_y + cast<Int>(cbField)) & 1);

	                    $if(Expr{ nc_x >= 0 & nc_x < cast<Int>(resolution.x)
	                            & nc_y >= 0 & nc_y < cast<Int>(resolution.y) }) {
	                        UInt2 nc_uint = make_uint2(cast<uint>(nc_x), cast<uint>(nc_y));
	                        UInt  n_pixel = cast<uint>(nc_y) * resolution.x + cast<uint>(nc_x);
	                        if (_checkerboard)
	                            n_pixel = cast<uint>(nc_y) * rsv_res.x + (cast<uint>(nc_x) >> 1u);

	                        Float n_depth = gbuf_depth.read(nc_uint).x;
	                        UInt4  n_vis = gbuf_vis.read(nc_uint);

	                        // Edge rejection. Procedural neighbors ARE allowed into the
	                        // first-pass merge — it doesn't resolve their surface (reads
	                        // denoise_normal + reservoir packed fields). They are excluded
	                        // from cached_mask below so the second-pass bias correction
	                        // (which calls resolve_surface_from_instance) never sees them.
	                        Float depth_diff = abs(n_depth - depth) / max(depth, 0.01f);

	                        Bool n_is_glass = (n_vis.y >> 31u) != 0u;
	                        Bool n_is_proc  = ((n_vis.y >> 29u) & 1u) > 0u;
	                        // Spatial cross-instance material-similarity gate. Mirrors RTXDI
	                        // RAB_AreMaterialsSimilar. Pools variance from neighbor surfaces
	                        // under high-contrast lighting (carpet + strong local light).
	                        Bool same_material = (n_vis.x == inst_id);
	                        $if(!same_material & !is_procedural_gi_sp & !n_is_proc & n_vis.x != ~0u) {
	                            UInt4 n_inst_data = instance_buffer.read(n_vis.x);
	                            Float3 n_key = sim_key_buffer.read(Expr{ n_inst_data.y & 0xFFu });
	                            same_material = are_materials_similar_keys(
	                                n_key, cur_key_cache_sp,
	                                p.giMatSimRoughness, p.giMatSimF0, p.giMatSimAlbedo);
	                        };
	                        Bool similar = same_material & (depth_diff < p.spatialDepthThresh) & (!n_is_glass);

	                        $if(similar) {
	                            // P23f: lazy center resolve at the first gate-passing tap.
	                            $if(!surface_resolved) {
#if NT_ENABLE_PROCEDURAL
	                                $if(is_procedural_gi_sp) {
	                                    // Recompute bary at unjittered pixel center for stable texture sampling.
	                                    auto gisp_ray_unjit = camera->generate_ray(Expr{
	                                        (make_float2(coord) + 0.5f) / make_float2(resolution) * 2.0f - 1.0f - camera->jitter
	                                    });
	                                    bary_sp = reconstruct_unjittered_bary_procedural(
	                                        proc_bindless, inst_id, prim_id_sp, bary_sp,
	                                        gisp_ray_unjit->origin(), gisp_ray_unjit->direction());
	                                    surface = resolve_procedural_surface_textured(
	                                        resolver, proc_bindless, tex_bindless,
	                                        inst_id, prim_id_sp, world_pos, wo,
	                                        material_buffer,
	                                        bary_sp,
	                                        cast<Float>(frame_count),
	                                        Expr{ (make_float2(coord) + 0.5f) / make_float2(resolution) },
	                                        resolution.x, resolution.y
	                                        #if NT_ENABLE_RAYCONES
	                                        , cone_apply_lod_bias(gbuf_ray_cone.read(coord).x, tex_lod_bias)
	                                        #endif
	                                        );
	                                } $else {
#endif
	                                // is_glass_sp is excluded by the outer spatial gate, so this
	                                // is always the non-glass ray-eqn path.
	                                Float2 screen_uv_gs = (make_float2(coord) + 0.5f) / make_float2(resolution);
	                                surface = resolve_surface_from_instance(
	                                    resolver, vertex_bindless, tex_bindless,
	                                    inst_data, prim_id_sp, bary_sp,
	                                    material_buffer, wo,
	                                    instance_transform_buffer.read(inst_id),
	                                    cast<Float>(frame_count), screen_uv_gs, resolution.x, resolution.y, inst_id
	                                    #if NT_ENABLE_RAYCONES
	                                    , cone_apply_lod_bias(gbuf_ray_cone.read(coord).x, tex_lod_bias)
	                                    #endif
	                                    );
#if NT_ENABLE_PROCEDURAL
	                                };
#endif
	                                    reclass_blend_rolled_opaque(surface, is_glass_sp);
	                                    surface_resolved = def(true);
	                            };
	                            // P23f: construction is free (pure expression DAG, emits no IR) —
	                            // built per gated tap, mirroring the temporal kernel.
	                            MaterialBSDF bsdf_mis = surface.make_bsdf();

	                            Float3 n_ns = denoise_normal.read(nc_uint).xyz();
	                            Float normal_dot = luisa::compute::dot(surface.ns, n_ns);

	                            $if(normal_dot > p.spatialNormalThresh) {
	                                Var<GIReservoir> nr = gi_reservoir_input.read(n_pixel);

                                $if(nr->is_valid()
                                    & (nr->cache_hit() == 0u)) {
	                                    // Radiance consistency: reject neighbors whose stored radiance
	                                    // diverges from the current pixel's radiance (e.g. stale bright
	                                    // data from a light that moved away). Same smooth curve as temporal.
	                                    Float3 nr_rad = nr->rad();
	                                    Float nr_rad_lum = luminance(nr_rad);
	                                    Float cur_rad_lum_sp = luminance(r->rad());
	                                    Float sp_freshness = def(1.0f);
	                                    $if(r->M() > 0u & r.target_pdf > 1e-8f & nr_rad_lum > 1e-4f) {
	                                        Float sp_ratio = nr_rad_lum / max(cur_rad_lum_sp, 1e-6f);
	                                        Float sp_logRatio = luisa::compute::abs(luisa::compute::log2(max(sp_ratio, 1e-6f)));
	                                        sp_freshness = luisa::compute::saturate(1.0f - (sp_logRatio - 1.0f) / 2.0f);
	                                    };

	                                    Float3 sample_pos = nr->pos();
	                                    Float3 sample_nrm = nr->nrm();
	                                    Float3 sample_rad = nr_rad;

	                                    Float3 to_sample = sample_pos - world_pos;
	                                    Float3 wi = to_sample * rsqrt(max(dot(to_sample, to_sample), 1e-6f));


	                                    // P23a: the Jacobian and the neighbor roughness band need
	                                    // only wi — hoist them above the p̂ BSDF evaluation; taps
	                                    // they reject never consume p̂. Pure reorder: identical values.
	                                    Float2 n_ndc = (make_float2(nc_uint) + 0.5f) / make_float2(resolution) * 2.0f - 1.0f;
	                                    auto   n_ray = camera->generate_ray(n_ndc);
	                                    Float3 n_world_pos = n_ray->origin() + n_ray->direction() * n_depth;

	                                    Float jacobian = gi_geometric_jacobian(
	                                        world_pos, n_world_pos, sample_pos, sample_nrm);

	                                    Float n_rough_dec = cast<Float>(nr->roughness()) / 63.0f;
	                                    Bool n_rough_ok = luisa::compute::abs(n_rough_dec - surface.roughness) < p.giRoughnessInvalidationThresh;
	                                    $if(jacobian > 0.0f & n_rough_ok & sp_freshness > 0.01f) {
	                                        Float p_hat_new = gi_evaluate_p_hat(
	                                            bsdf_mis,
	                                            wo, wi, surface.ns, sample_rad);

	                                        p_hat_new = p_hat_new * glass_att_s;

	                                        $if(p_hat_new > 0.0f) {
                                        // Pdf-ratio gate (matches the temporal kernel's flag-off
                                        // p_hat-ratio gate; the flag-on temporal path uses the geometric J
                                        // band alone). Without this, a neighbor whose selected sample has
                                        // very low target_pdf (high weight_sum post-finalize) dominates the
                                        // merge when current's surface sees the same sample at much higher
                                        // pdf.
	                                            Float pdf_ratio_s = p_hat_new / max(nr.target_pdf, 1e-6f);
	                                            Float log_pdf_ratio_s = luisa::compute::abs(luisa::compute::log2(max(pdf_ratio_s, 1e-6f)));
	                                            Float pdf_ratio_weight_s = luisa::compute::saturate(1.0f - log_pdf_ratio_s / 4.0f);

	                                            $if(pdf_ratio_weight_s > 0.01f) {
	                                                // nr.weight_sum is post-finalize (OFF-mode finalize at write) — the
	                                                // combine folds the domain conversion.
	                                                Float w_neighbor = p_hat_new * jacobian * nr.weight_sum
	                                                             * cast<Float>(nr->M()) * sp_freshness
	                                                             * pdf_ratio_weight_s;
	                                            Float w_sum_merged = w_acc + w_neighbor;

	                                            Float threshold = w_neighbor / max(w_sum_merged, 1e-10f);
	                                            Float u = util::uniform_uint_to_float(
	                                                util::xxhash32(make_uint3(pixel_index, frame_count, cast<UInt>(n) + 200u)));

	                                            $if(u < threshold) {
	                                                r.px = nr.px; r.py = nr.py; r.pz = nr.pz;
	                                                // Copy packed x2 fields verbatim: a decode→re-encode
	                                                // roundtrip here would re-quantize radiance/normal on
	                                                // every spatial merge that the neighbor wins.
	                                                r.packed_normal = nr.packed_normal;
	                                                r.packed_radiance = nr.packed_radiance;
	                                                r.target_pdf = p_hat_new;
	                                                // Neighbor wins: its shadow trace was for a
	                                                // different receiver position, so we cannot
	                                                // reuse it. Force a fresh trace in shade.
	                                                r->set_visibility(0u);
	                                                r->set_vis_age(0u);
	                                                // Record winning neighbor index for bias correction (single
	                                                // DSL assignment — host-side if/else chain only worked
	                                                // when n was a compile-time constant during unrolling).
	                                                selected_neighbor = cast<Int>(n);
	                                            };
	                                            UInt M_spatial_merged = M_acc + nr->M();
	                                            UInt M_spatial_capped = min(M_spatial_merged, p.giSpatialMaxM);
	                                            Float w_scale = cast<float>(M_spatial_capped) / cast<float>(max(M_spatial_merged, 1u));
	                                            w_acc = min(w_sum_merged * w_scale, p.giWSumCap);
	                                            M_acc = M_spatial_capped;

	                                                cached_mask = cached_mask | (1u << cast<UInt>(n));
	                                            };  // P23a: pdf-ratio weight gate
	                                        };  // P23a: p_hat > 0
	                                    };  // P23a: jacobian + rough + freshness
	                                };
	                            };
	                        };
	                    };
	                };

	                r.weight_sum = w_acc;
	                r->set_M(M_acc);
	                // P23f: the roughness encoding is texel-identical across all three
	                // GI kernels — skipping it for never-resolved pixels leaves the
	                // upstream (temporal/initial) value in the reservoir, the same bytes.
	                $if(surface_resolved) {
	                    r->set_roughness(cast<UInt>(luisa::compute::saturate(surface.roughness) * 63.0f + 0.5f));
	                };

	                // BASIC bias correction (RTXDI-BASIC, SpatialResampling.hlsli:122-180).
	                // 2nd-loop piSum MIS: re-resolve each merged neighbor's surface,
	                // evaluate winner's pdf at each, sum piSum. Procedural neighbors
	                // excluded via cached_mask (resolve_surface_from_instance is mesh-only).
	                Bool bias_corrected_s = def(false);
	                // Skip when any procedural neighbor merged -- can't resolve proc surface,
	                // so piSum would miss proc's pdf and multiplier would blow up W.
	                $if(tier3BiasCorrectionEnabled != 0u) {
	                    Float piSum = cast<Float>(input_M_sp) * r.target_pdf;
	                    Float pi    = r.target_pdf;  // default: input won
	                    Float max_ps_s = r.target_pdf;
	                    Float min_ps_s = r.target_pdf;
	                    Float3 r_pos_cached = r->pos();
	                    Float3 r_rad_cached = r->rad();

	                    $for(n, 0u, gi_spatial_count) {
	                        UInt bit_n = 1u << cast<UInt>(n);
	                        $if((cached_mask & bit_n) != 0u) {
	                            Float angle_n = angle_offset + cast<float>(n) * golden_angle;
	                            UInt  r_seed_n = util::xxhash32(make_uint2(base_seed, n + 200u));
	                            Float r_disk_n = sqrt(Expr{ (cast<float>(n) + util::uniform_uint_to_float(r_seed_n)) / cast<float>(gi_spatial_count) }) * cast<float>(gi_spatial_radius);
	                            Int   nc_x_n = cast<Int>(coord.x) + cast<Int>(r_disk_n * cos(angle_n));
	                            Int   nc_y_n = cast<Int>(coord.y) + cast<Int>(r_disk_n * sin(angle_n));
	                            UInt2  nc_uint_n = make_uint2(cast<uint>(nc_x_n), cast<uint>(nc_y_n));
	                            UInt   n_pixel_n = cast<uint>(nc_y_n) * resolution.x + cast<uint>(nc_x_n);
	                            if (_checkerboard)
	                            n_pixel_n = cast<uint>(nc_y_n) * rsv_res.x + (cast<uint>(nc_x_n) >> 1u);

	                            Float  n_depth_n = gbuf_depth.read(nc_uint_n).x;
	                            UInt4  n_vis_n   = gbuf_vis.read(nc_uint_n);
	                            Float2 n_bary_n  = gbuf_bary_motion.read(nc_uint_n).xy();

	                            Var<GIReservoir> nr_n = gi_reservoir_input.read(n_pixel_n);

	                            Float2 n_ndc_n = (make_float2(nc_uint_n) + 0.5f) / make_float2(resolution) * 2.0f - 1.0f;
	                            auto   n_ray_n = camera->generate_ray(n_ndc_n);
	                            Float3 n_world_pos_n = n_ray_n->origin() + n_ray_n->direction() * n_depth_n;
	                            Float3 n_wo_n = -normalize(n_ray_n->direction());
	                            UInt4   n_inst_data_n = def(make_uint4(0u));
	                            Float2  n_screen_uv_n = (make_float2(nc_uint_n) + 0.5f) / make_float2(resolution);
	                            UInt    n_prim_n = n_vis_n.y & 0x3FFFFFFFu;
#if NT_ENABLE_PROCEDURAL
	                            Bool    n_is_proc_n = ((n_vis_n.y >> 29u) & 1u) > 0u;
#endif
	                            SurfaceData n_surface_n;
#if NT_ENABLE_PROCEDURAL
	                            $if(n_is_proc_n) {
	                                n_surface_n = resolve_procedural_surface_textured(
	                                    resolver, proc_bindless, tex_bindless,
	                                    n_vis_n.x, n_prim_n, n_world_pos_n, n_wo_n,
	                                    material_buffer, n_bary_n,
	                                    cast<Float>(frame_count), n_screen_uv_n, resolution.x, resolution.y
	                                    #if NT_ENABLE_RAYCONES
	                                    , cone_apply_lod_bias(gbuf_ray_cone.read(nc_uint_n).x, tex_lod_bias)
	                                    #endif
	                                    );
	                            }
	                            $else {
#endif
	                                n_inst_data_n = instance_buffer.read(n_vis_n.x);
	                                n_surface_n = resolve_surface_from_instance(
	                                    resolver, vertex_bindless, tex_bindless,
	                                    n_inst_data_n, n_prim_n, n_bary_n,
	                                    material_buffer, n_wo_n,
	                                    instance_transform_buffer.read(n_vis_n.x),
	                                    cast<Float>(frame_count), n_screen_uv_n, resolution.x, resolution.y, n_vis_n.x
	                                    #if NT_ENABLE_RAYCONES
	                                    , cone_apply_lod_bias(gbuf_ray_cone.read(nc_uint_n).x, tex_lod_bias)
	                                    #endif
	                                    );
#if NT_ENABLE_PROCEDURAL
	                            };
#endif
	                            reclass_blend_rolled_opaque(
	                                n_surface_n, Expr{ (n_vis_n.y >> 31u) > 0u });

                            MaterialBSDF n_bsdf_n = n_surface_n.make_bsdf();
	                            Float3 to_sample_n = r_pos_cached - n_world_pos_n;
	                            Float3 wi_n = to_sample_n * rsqrt(Expr{ max(dot(to_sample_n, to_sample_n), 1e-6f) });
	                            Float ps_n = gi_evaluate_p_hat(
                                n_bsdf_n,
                                n_wo_n, wi_n, n_surface_n.ns, r_rad_cached);

	                            piSum = piSum + ps_n * cast<Float>(nr_n->M());
	                            max_ps_s = max(max_ps_s, ps_n);
	                            min_ps_s = min(min_ps_s, ps_n);
	                            $if(selected_neighbor == cast<Int>(n)) {
	                                pi = ps_n;
	                            };
	                        };
	                    };

	                    Float pdf_ratio_s = max_ps_s / max(min_ps_s, 1e-6f);
	                    Bool  diverged_s = pdf_ratio_s >= p.giBiasCorrectionDivergenceThresh;

	                    $if(piSum > 1e-10f & diverged_s) {
	                        // RTXDI-faithful BASIC finalize; finalize_gi guards the zero denominator matching RTXDI.
	                        finalize_gi(r, pi, r.target_pdf * piSum);
	                        r.weight_sum = min(r.weight_sum, p.giWSumCap);  // app-specific re-cap
	                        bias_corrected_s = def(true);
	                    };
	                };

                $if(!bias_corrected_s) {
                    finalize_gi(r, 1.0f,
                               cast<Float>(r->M()) * max(r.target_pdf, 1e-6f));
                };

                    // === Option 2: post-merge current→x2 visibility check ===
                    // If spatial merge replaced r's x2 with a neighbor's x2
                    // (selected_neighbor >= 0), verify the inherited x2 is
                    // visible from the current receiver. If occluded — e.g.,
                    // a wall pixel inherited an x2 whose line-of-sight from
                    // this pixel passes through the cornell-box sphere/cube —
                    // revert r to its pre-merge state. Pre-merge x2 was
                    // already verified visible by initial's shadow ray, so
                    // shade gets a usable sample instead of a persistent
                    // dark patch. Without this revert, occluded x2 persists
                    // across frames via temporal merge (giTemporalMaxM up
                    // to 64), producing the disocclusion shadow patterns.
                    $if(selected_neighbor >= 0) {
                        Float3 to_x2 = r->pos() - world_pos;
                        Float  x2_dist = luisa::compute::length(to_x2);
                        Float3 x2_dir = to_x2 * (1.0f / max(x2_dist, 1e-6f));
                        Float  x2_off = max(0.001f * depth, 1e-4f);
                        auto   x2_ray = make_ray(world_pos + surface.ns * x2_off,
                                                  x2_dir, 0.0f, x2_dist - x2_off);
                        Bool   x2_occluded = render::trace_occluded(accel, x2_ray
#if NT_ENABLE_PROCEDURAL
                            , proc_bindless
#endif
                        );
                        $if(x2_occluded) {
                            r = r_pre;
                        };
                    };
	            };

	            // Always write — glass/point/sky/invalid pixels skip spatial merge above
	            // but still need their input reservoir forwarded to the output slot. The
	            // GI reservoir buffer is double-buffered with a per-frame flip; if the
	            // skip path leaves the output slot unwritten, shade (which reads the
	            // post-flip slot) sees stale data from before. After a GI off->on
	            // toggle with camera motion, that manifests as stale GI inside glass
	            // objects while opaque looks fresh. Writing unchanged `r` for skipped
	            // pixels keeps the output slot in sync.
	            gi_reservoir_output.write(pixel_index, r);
	        });

	        if (!resolverOnly) {
	        //==========================================================================
	        // Boiling Filter (GI): discard outlier reservoirs within 16x16 blocks
	        //==========================================================================
	        _boilingFilterGI = device.compile<2>([&](
	            BufferVar<GIReservoir> gi_reservoir_buffer,
	            Float strength,
	            UInt cbField,
	            ImageFloat firefly_flag,
	            UInt firefly_replace
	            ) noexcept {
	            set_name("GI_BoilingFilter");
	            set_block_size(16u, 16u, 1u);
	            UInt2 rsv       = dispatch_id().xy();
	            UInt2 rsv_res   = dispatch_size().xy();
	            // OOB threads stay alive and contribute zeros so the wave/block
	            // reductions remain well-defined at screen edges. Early-return
	            // here would diverge the warp and break the block average.
	            Bool  in_bounds  = !(any(rsv >= rsv_res));
	            UInt  pixel_index = rsv.y * rsv_res.x + rsv.x;
	            UInt  local_id   = (dispatch_id().y % 16u) * 16u + (dispatch_id().x % 16u);

	            Shared<float> shared_warp_w(8u);
	            Shared<uint>  shared_warp_v(8u);

	            // All threads in half-res dispatch are active checkerboard pixels

	            Var<GIReservoir> r;
	            $if(in_bounds) {
	                r = gi_reservoir_buffer.read(pixel_index);
	            } $else {
	                r.px = 0.0f; r.py = 0.0f; r.pz = 0.0f;
	                r.packed_normal   = 0u;
	                r.packed_radiance = 0u;
	                r.weight_sum      = 0.0f;
	                r.target_pdf      = 0.0f;
	                r.packed_meta     = 0u;
	            };
	            // RTXDI parity: detect fireflies via the per-reservoir shade contribution
	            // proxy using the RAW weight_sum, matching RTXDI GI/BoilingFilter.hlsli:27
	            // (luminance(rad) * weightSum, uncapped). The shade path still applies the
	            // min(W, 20) cap from GIReservoir.h::weight() — that's a separate concern.
	            // Using weight() here would clip the firefly signature down into the noise
	            // floor and the BF couldn't distinguish a true firefly from a normal bright
	            // sample. Mask by in_bounds so OOB threads contribute zero to reductions.
	            Float contrib = ite(in_bounds, luminance(r->rad()) * r.weight_sum, 0.0f);
	            Bool  valid   = ite(in_bounds, r->is_valid(), false);

	            UInt warp_id = local_id / 32u;
	            UInt lane_id = local_id % 32u;

	            // Warp-level reduction -- no sync needed within a warp
	            Float warp_total_w = warp_active_sum(contrib);
	            UInt  warp_total_v = warp_active_sum(ite(valid, 1u, 0u));

	            $if(lane_id == 0u) {
	                shared_warp_w[warp_id] = warp_total_w;
	                shared_warp_v[warp_id] = warp_total_v;
	            };
	            sync_block();

	            // 8 cross-warp results: one smem entry per lane + warp shuffle
	            // reduction (was lane 0's serial 8-iteration sum while the rest
	            // of the warp idled). Index clamped so non-reader lanes stay in
	            // bounds; ite masks their contribution to zero. Note: shuffle
	            // reduction reorders the additions vs the serial loop, so avg_w
	            // can differ at ULP level.
	            Bool sum_reader = lane_id < 8u;
	            Float lane_w = ite(sum_reader, shared_warp_w[min(lane_id, 7u)], 0.0f);
	            UInt  lane_v = ite(sum_reader, shared_warp_v[min(lane_id, 7u)], 0u);
	            Float total_w = warp_active_sum(lane_w);
	            UInt  total_v = warp_active_sum(lane_v);

	            // warp_active_sum broadcasts the total to every lane directly
	            Float avg_w = total_w / max(cast<float>(total_v), 1.0f);

	            Float multiplier = 10.0f / max(strength, 1e-6f) - 9.0f;
	            Bool outlier = valid & (contrib > avg_w * multiplier);
	            // RTXDI 3.1 fireflyReplacementFilter: when decorrelation is
	            // active, flag outliers for the shade-time swap-to-initial
	            // (energy-preserving replacement) instead of culling them here
	            // (ref Decorrelation.hlsli RTXDI_PTDetectDecorrelationFireflies;
	            // deviation: our filter runs pre-spatial, so the flag marks the
	            // temporal reservoir that seeded the outlier).
	            $if(firefly_replace != 0u) {
	                firefly_flag.write(rsv, make_float4(ite(outlier, 1.0f, 0.0f)));
	            } $else {
	                $if(outlier) {
	                    r->set_M(0u);
	                    r.weight_sum = 0.0f;
	                    r.target_pdf = 0.0f;
	                };
	            };

	            // P23b: r changes only under the outlier kill above — skip the
	            // 32 B reservoir write-back for every non-outlier pixel (~59 MB
	            // per frame at 1440p carries no information). Under
	            // firefly_replace the reservoir is never touched; the flag
	            // texture carries the state. The buffer already holds the values
	            // non-outliers would write back.
	            $if(outlier & (firefly_replace == 0u)) {
	                gi_reservoir_buffer.write(pixel_index, r);
	            };
	        });

	        //==========================================================================
	        // Stagnancy Smoothing (RTXDI 3.1 RTXDI_PTComputeSmoothedDuplicationMap
	        // adaptation)
	        //==========================================================================
	        _stagnancySmoothShader = device.compile<2>([&](
	            BufferVar<GIParams> params,
	            BufferVar<GIReservoir> gi_reservoir_buffer,
	            ImageFloat gbuf_bary_motion,
	            ImageFloat gbuf_depth,
	            ImageUInt  gbuf_vis,
	            ImageFloat gbuf_depth_prev,
	            ImageUInt  gbuf_vis_prev,
	            ImageFloat stagnancy_prev,
	            ImageFloat stagnancy_out,
	            UInt cbField,
	            UInt reset_history
	            ) noexcept {
	            set_name("GI_SmoothStagnancy");
	            set_block_size(16u, 16u, 1u);
	            Var<GIParams> p = params.read(0u);
	            UInt2 rsv     = dispatch_id().xy();
	            UInt2 rsv_res = dispatch_size().xy();
	            // Same shaded-space mapping as the shade kernel's GI read:
	            // compacted dispatch -> full-res G-buffer coords (identical in
	            // full- and half-res GI modes — shade always reads the
	            // checkerboard-compacted reservoir buffer).
	            UInt2 coord;
	            UInt2 resolution;
	            if (_checkerboard) {
	                coord = make_uint2(rsv.x << 1u, rsv.y);
	                coord.x = coord.x + ((coord.y + cbField) & 1u);
	                resolution = make_uint2(min(rsv_res.x * 2u, gbuf_vis.size().x), rsv_res.y);
	            } else {
	                coord = rsv;
	                resolution = rsv_res;
	            }
	            UInt pixel_index = rsv.y * rsv_res.x + rsv.x;

	            // Current raw stagnancy: final reservoir age normalized by the
	            // expected lifetime (RTXDI stores age/40; we normalize by the
	            // tunable giMaxAge so FPS-aware derivation tracks automatically).
	            Var<GIReservoir> r = gi_reservoir_buffer.read(pixel_index);
	            Float current = ite(r->is_valid(),
	                saturate(cast<Float>(r->age()) / max(cast<Float>(p.giMaxAge), 1.0f)),
	                0.0f);

	            Float2 ndc     = (make_float2(coord) + 0.5f) / make_float2(resolution) * 2.0f - 1.0f;
	            Float2 motion  = gbuf_bary_motion.read(coord).zw();
	            Float2 prev_uv = (ndc + motion + 1.0f) * 0.5f;
	            Int2   prev_full = make_int2(prev_uv * make_float2(resolution) - 0.5f);

	            // Soft heuristic prev-validity gate (the stagnancy signal is a
	            // heuristic, not a correctness path): same instance + relative
	            // depth consistency at the reprojected tap. Failing it just
	            // bootstraps the smoothing from the current raw value.
	            Bool prev_valid = def(false);
	            Int2 prev_c = def(make_int2(0, 0));
	            $if(reset_history == 0u) {
	                $if(prev_full.x >= 0 & prev_full.x < cast<int>(resolution.x)
                  & prev_full.y >= 0 & prev_full.y < cast<int>(resolution.y)) {
                    UInt2 pf = make_uint2(cast<uint>(prev_full.x), cast<uint>(prev_full.y));
                    Float pd = gbuf_depth_prev.read(pf).x;
                    UInt4  pv = gbuf_vis_prev.read(pf);
                    Float cd = gbuf_depth.read(coord).x;
                    UInt4  cv = gbuf_vis.read(coord);
                    Float dd = luisa::compute::abs(pd - cd) / max(max(pd, cd), 0.01f);
                    prev_valid = (pv.x == cv.x) & (dd < 0.1f);
                    prev_c = make_int2(prev_full.x, prev_full.y);
                    if (_checkerboard) {
                        prev_c = make_int2(prev_full.x >> 1, prev_full.y);
                    }
                };
	            };

	            Float smoothed = def(current);
	            $if(prev_valid) {
	                // 5x5 a-trous box (step 2) around the reprojected tap (ref
	                // DuplicationMap.hlsli:47-107). Static taps — no dynamic indexing,
	                // tiny body (no DXC unroll hazard).
	                Float prev_sum    = def(0.0f);
	                Float weight_sum  = def(0.0f);
	            for (int dy = -2; dy <= 2; ++dy) {
	            for (int dx = -2; dx <= 2; ++dx) {
	                    Int tx = prev_c.x + dx * 2;
	                    Int ty = prev_c.y + dy * 2;
                        $if(tx >= 0 & tx < cast<Int>(rsv_res.x)
                          & ty >= 0 & ty < cast<Int>(rsv_res.y)) {
                            prev_sum = prev_sum
                                + stagnancy_prev.read(make_uint2(cast<uint>(tx), cast<uint>(ty))).x;
                            weight_sum = weight_sum + 1.0f;
                        };
                    };
	            };
                Float prev_avg = ite(weight_sum > 0.0f, prev_sum / weight_sum, current);
                Float ema = saturate(p.giDecorrelationEmaFactor);
                smoothed = ema * current + (1.0f - ema) * prev_avg;
	            };

	            stagnancy_out.write(rsv, make_float4(saturate(smoothed)));
	        });

	        //==========================================================================
	        // Zero-fill for stagnancy/firefly images (recycled-heap garbage
	        // otherwise — same rationale as the reservoir zero-fill).
	        //==========================================================================
	        _zeroFloatImageShader = device.compile<2>([&](
	            ImageFloat img,
	            UInt width,
	            UInt height
	            ) noexcept {
	            set_name("GI_ZeroFloatImage");
	            set_block_size(16u, 16u, 1u);
	            // Per-coordinate guard: dispatch_size().x is the backend-padded
	            // width, so an idx<count guard on the flattened id lets pad
	            // columns write outside the image.
	            $if(dispatch_id().x < width & dispatch_id().y < height) {
	                img.write(dispatch_id().xy(), make_float4(0.0f));
	            };
	        });
	        }

		}
	//==========================================================================
	// PassGI::createImages
	//==========================================================================

	void PassGI::createImages(luisa::compute::Device& device, uint width, uint height) {
		// Retire the previous generation (no-ops on first allocation): the
		// reservoir buffers are read by the previous frame's temporal pass.
		GpuGraveyard::instance().retire(std::move(_giResBuf[0]));
		GpuGraveyard::instance().retire(std::move(_giResBuf[1]));
		GpuGraveyard::instance().retire(std::move(_giResBufHalf[0]));
		GpuGraveyard::instance().retire(std::move(_giResBufHalf[1]));
		GpuGraveyard::instance().retire(std::move(_giReservoirBufferFull));
		GpuGraveyard::instance().retire(std::move(_giInitialSnapshot));
		GpuGraveyard::instance().retire(std::move(_giParamsBuf));
		for (auto& tex : _giStagnancy)
			GpuGraveyard::instance().retire(std::move(tex));
		GpuGraveyard::instance().retire(std::move(_giFireflyFlag));

		uint rsv_w = _checkerboard ? (width + 1u) / 2u : width;
		uint pixel_count = rsv_w * height;
		_giResBuf[0] = device.create_buffer<GIReservoir>(pixel_count);
		_giResBuf[1] = device.create_buffer<GIReservoir>(pixel_count);

	_halfWidth  = (width + 1u) / 2u;
	_halfHeight = (height + 1u) / 2u;
	uint half_pixel_count = _halfWidth * _halfHeight;
	_giResBufHalf[0]      = device.create_buffer<GIReservoir>(half_pixel_count);
	_giResBufHalf[1]      = device.create_buffer<GIReservoir>(half_pixel_count);
		_giReservoirBufferFull = device.create_buffer<GIReservoir>(pixel_count);
		_giInitialSnapshot     = device.create_buffer<GIReservoir>(pixel_count);
		_giParamsBuf           = device.create_buffer<GIParams>(1u);

	// Stagnancy decorrelation textures (RTXDI 3.1): smoothed-stagnancy
	// ping-pong pair + boiling-filter firefly flag, at the shade
	// (checkerboard-compacted) resolution — the same space the shade
	// kernel reads the GI reservoir buffer in, both GI modes.
	_stagnancyWidth  = rsv_w;
	_stagnancyHeight = height;
	for (auto& tex : _giStagnancy) {
		tex = device.create_image<float>(PixelStorage::HALF1, rsv_w, height, 1u, true);
	}
	_giFireflyFlag = device.create_image<float>(PixelStorage::HALF1, rsv_w, height, 1u, true);
}

	void PassGI::zeroInitBuffers() {
		// Recreated buffers contain recycled-heap bytes; is_valid()==M()>0
		// treats garbage as a live reservoir with a wild sample position,
		// which GI temporal/spatial and shade turn into degenerate rays.
		// Zeroed == M()==0 == invalid == "no history".
		if (!_giResBuf[0] || !_zeroGIReservoirShader) return;
		auto zero = [&](luisa::compute::Buffer<GIReservoir>& buf,
		                luisa::compute::CommandList& cl) {
			auto count = static_cast<luisa::uint>(buf.size());
			cl << _zeroGIReservoirShader(buf, count)
			      .dispatch(count);
		};
	auto cl = luisa::compute::CommandList::create();
	zero(_giResBuf[0], cl);
	zero(_giResBuf[1], cl);
	zero(_giResBufHalf[0], cl);
	zero(_giResBufHalf[1], cl);
	zero(_giReservoirBufferFull, cl);
	zero(_giInitialSnapshot, cl);
	// Stagnancy pair + firefly flag: garbage reads would fabricate high
	// decorrelation probabilities on the first frames after a resize.
	if (_stagnancyWidth != 0u && _zeroFloatImageShader) {
		auto zero_img = [&](luisa::compute::Image<float>& img,
		                    luisa::compute::CommandList& cl2) {
			cl2 << _zeroFloatImageShader(img, _stagnancyWidth, _stagnancyHeight)
			       .dispatch(_stagnancyWidth, _stagnancyHeight);
		};
		zero_img(_giStagnancy[0], cl);
		zero_img(_giStagnancy[1], cl);
		zero_img(_giFireflyFlag, cl);
	}
	Renderer::stream() << cl.commit();
}

void PassGI::release() {
    _giResBuf[0].release();
    _giResBuf[1].release();
    _giResBufHalf[0].release();
    _giResBufHalf[1].release();
    _giReservoirBufferFull.release();
    _giInitialSnapshot.release();
    _giStagnancy[0].release();
    _giStagnancy[1].release();
    _giFireflyFlag.release();
}

	//==========================================================================
	// PassGI::_populateGiParams
	//==========================================================================
	void PassGI::_populateGiParams(luisa::compute::CommandList& cmdlist) noexcept {
		if (_giAccumulationTimeEnabled) {
			float fps = util::clampSmoothedFps(
				ci::app::getWindow()->getApp()->getAverageFps());
			_giMaxAge = util::computeAccumulatedFrames(_giAccumulationTime, fps);
		}
		_giParamsCpu.giSpatialRadius                = _giSpatialRadius;
		_giParamsCpu.giSpatialNeighborCount         = kGiSpatialNeighborCount;
		_giParamsCpu.giWSumCap                      = _giWSumCap;
		_giParamsCpu.giMaxAge                       = _giMaxAge;
		_giParamsCpu.giTemporalMaxM                 = _giTemporalMaxM;
		_giParamsCpu.giSpatialMaxM                  = _giSpatialMaxM;
		_giParamsCpu.giMaxRadiance                  = _giMaxRadiance;
		_giParamsCpu.giRoughnessInvalidationThresh  = _giRoughnessInvalidationThresh;
		_giParamsCpu.giMatSimRoughness              = _giMatSimRoughness;
		_giParamsCpu.giMatSimF0                     = _giMatSimF0;
		_giParamsCpu.giMatSimAlbedo                 = _giMatSimAlbedo;
		_giParamsCpu.giMISRoughness                 = _giMISRoughness;
		_giParamsCpu.giBiasCorrectionDivergenceThresh = _giBiasCorrectionDivergenceThresh;
		_giParamsCpu.spatialNormalThresh            = _spatialNormalThresh;
		_giParamsCpu.spatialDepthThresh             = _spatialDepthThresh;
		_giParamsCpu.giSuppressAwayFromLight        = _giSuppressAwayFromLight ? 1u : 0u;
		_giParamsCpu.giSuppressAwayFromLightThresh  = _giSuppressAwayFromLightThresh;
		_giParamsCpu.giFreshnessKnee                = _giFreshnessKnee;
		_giParamsCpu.giDecorrelationEmaFactor       = _giDecorrelationEmaFactor;
		cmdlist << _giParamsBuf.copy_from(&_giParamsCpu);
	}

	//==========================================================================
	// PassGI::renderInitial
	//==========================================================================

	void PassGI::renderInitial(luisa::compute::CommandList& cmdlist, const FrameContext& ctx) {
		_populateGiParams(cmdlist);
		auto& ls = ctx.lightSampler;
		auto& geom = ctx.geometry;
		uint dw = _giHalfRes ? _halfWidth  : ctx.width;
		uint dh = _giHalfRes ? _halfHeight : ctx.height;
		// Checkerboard halving only for full-res dispatch (half-res initial fills entire buffer)
		if (_checkerboard && !_giHalfRes) dw = (dw + 1u) / 2u;
		// P23d: full-res writes the snapshot directly — the temporal kernel
		// reads it from there and shade keeps consuming it for initial-vs-
		// final MIS; the snapshotInitial copy pass is gone. Half-res has no
		// snapshot (MIS deferred) and keeps the in-place write.
		auto& buf = _giHalfRes ? halfReservoirBuffer() : _giInitialSnapshot;
		cmdlist << _giInitialShader(
			_giParamsBuf,
			buf,
			ctx.gbufDepth, ctx.gbufVis, ctx.gbufBaryMotion,
			ctx.seedImage,
			ctx.frameCount,
			ctx.geometry.tlas(),
			ctx.camera,
			*ctx.engineBindless,
			ls.triangle_buffer(),
			ctx.geometry.instance_buffer(), ctx.geometry.instance_transform_buffer(), ctx.materialPool.buffer(),
			SceneGeometryParams{ ctx.texLodBias }, ctx.gbufRayCone,
			geom.vertex_bindless(),
			ctx.materialPool.textures(),
			LightSamplingParams{ ls.emissive_triangle_count(), ls.total_power_inv(), ls.emissive_count_inv() },
			EnvLightParams{ ls.env_integral(), ls.env_integral_excl(),
                ls.env_sun_stream_valid() ? 1u : 0u,
                ls.env_sun_dir_local(), ls.env_sun_cos_radius(), ls.env_sun_inv_omega(),
                ls.env_width(), ls.env_height(), ls.env_rotation_matrix() },
#if GI_INITIAL_ENV_CANDIDATES
            ls.envmap_image(),
			ls.env_exposure(),
			*_presampleEnvTilesPtr,
			_presampleEnvTotalEntries,
#endif
			ctx.cbField,
			ctx.glassThroughput,
			// oneBounce/giScale/hasTransparentShadowCasters/sharcQueryOn are
			// compile-time baked (see compileImpl).
			_giSuppressAwayFromLight ? 1u : 0u,
			_giSuppressAwayFromLightThresh
#if NT_ENABLE_PROCEDURAL
	        , *_procBindlessPtr
#endif
#if NT_ENABLE_SHARC
			// Query bindings (wired by Pipeline after PassSharc createResources
			// — same lifetime assumption as the presample tiles above). Query
			// runs only when the cache is maintained.
			, *_sharcParamsPtr, *_sharcEntriesPtr, *_sharcResolvedPtr,
			*_sharcQueryStatsPtr
#endif
		).dispatch(dw, dh);
	}

	//==========================================================================
	// PassGI::renderTemporal
	//==========================================================================

	void PassGI::renderTemporal(luisa::compute::CommandList& cmdlist, const FrameContext& ctx) {
		auto& geom = ctx.geometry;
		auto& cur  = _giHalfRes ? halfReservoirBuffer()      : reservoirBuffer();
		auto& prev = _giHalfRes ? halfReservoirPrevBuffer()  : reservoirPrevBuffer();
		// P23d: the initial estimate now lives in the snapshot (renderInitial
		// writes it directly, full-res). Half-res keeps the in-place path —
		// the kernel's baked giScale arm reads cur there, so the binding is
		// cur itself (never dereferenced for the read in that specialization).
		auto& snap = _giHalfRes ? halfReservoirBuffer() : initialSnapshotBuffer();
		uint dw = _giHalfRes ? _halfWidth  : (_checkerboard ? (ctx.width + 1u) / 2u : ctx.width);
		uint dh = _giHalfRes ? _halfHeight : ctx.height;
		cmdlist << _giTemporalReuseShader(
			_giParamsBuf,
			cur,
			snap,
			prev,
			ctx.gbufDepth, ctx.gbufVis, ctx.gbufBaryMotion,
			ctx.frameCount,
			ctx.camera,
			*ctx.engineBindless,
			ctx.geometry.instance_buffer(), ctx.geometry.instance_transform_buffer(), ctx.materialPool.buffer(),
			SceneGeometryParams{ ctx.texLodBias }, ctx.gbufRayCone,
			geom.vertex_bindless(),
			ctx.materialPool.textures(),
			ctx.cbField,
			ctx.glassThroughput,
			ctx.gbufDepthPrev, ctx.gbufVisPrev, ctx.denoiseNormalPrev
			// giScale is compile-time baked (see compileImpl).
#if NT_ENABLE_PROCEDURAL
			, *_procBindlessPtr
#endif
		).dispatch(dw, dh);
	}

	//==========================================================================
	// PassGI::renderBoiling
	//==========================================================================

	void PassGI::renderBoiling(luisa::compute::CommandList& cmdlist, const FrameContext& ctx, float strength) {
		auto& buf = _giHalfRes ? halfReservoirBuffer() : reservoirBuffer();
		uint dw = _giHalfRes ? _halfWidth  : (_checkerboard ? (ctx.width + 1u) / 2u : ctx.width);
		uint dh = _giHalfRes ? _halfHeight : ctx.height;
		// Firefly flag is full-res-mode only: the half-res boiling dispatch
		// covers only half the flag texture's rows, so flagging there would
		// leave stale rows. Half-res keeps the cull behavior.
		uint firefly_replace = (!_giHalfRes && giFireflyReplaceActive()) ? 1u : 0u;
		cmdlist << _boilingFilterGI(
			buf,
			strength,
			ctx.cbField,
			_giFireflyFlag,
			firefly_replace
		).dispatch(dw, dh);
	}

	//==========================================================================
	// PassGI::renderStagnancySmooth
	//==========================================================================
	void PassGI::renderStagnancySmooth(luisa::compute::CommandList& cmdlist, const FrameContext& ctx) {
		if (_stagnancyWidth == 0u || !_stagnancySmoothShader) return;
		uint write_idx = 1u - _giStagnancyIdx;
		cmdlist << _stagnancySmoothShader(
			_giParamsBuf,
			reservoirBuffer(),               // final GI reservoirs (post pre-shade
			                                  // flip; the same buffer shade reads)
			ctx.gbufBaryMotion,
			ctx.gbufDepth,
			ctx.gbufVis,
			ctx.gbufDepthPrev,
			ctx.gbufVisPrev,
			_giStagnancy[_giStagnancyIdx],
			_giStagnancy[write_idx],
			ctx.cbField,
			hasTier(ctx.accumResetMask, AccumReset::TemporalGI) ? 1u : 0u
		).dispatch(_stagnancyWidth, _stagnancyHeight);
		_giStagnancyIdx = write_idx;
	}

	//==========================================================================
	// PassGI::renderSpatial
	//==========================================================================

	void PassGI::renderSpatial(luisa::compute::CommandList& cmdlist, const FrameContext& ctx) {
		auto& geom = ctx.geometry;
		cmdlist << _giSpatialReuseShader(
			_giParamsBuf,
			reservoirPrevBuffer(),
			reservoirBuffer(),
			ctx.gbufDepth, ctx.gbufVis, ctx.gbufBaryMotion,
			geom.tlas(),
			ctx.frameCount,
			*ctx.engineBindless,
			ctx.geometry.instance_buffer(), ctx.geometry.instance_transform_buffer(), ctx.materialPool.buffer(),
			SceneGeometryParams{ ctx.texLodBias }, ctx.gbufRayCone,
			geom.vertex_bindless(),
			ctx.materialPool.textures(),
			ctx.camera,
			ctx.cbField,
			ctx.glassThroughput,
			ctx.denoiseNormal
#if NT_ENABLE_PROCEDURAL
			, *_procBindlessPtr
#endif
		).dispatch(_checkerboard ? (ctx.width + 1u) / 2u : ctx.width, ctx.height);
	}

	//==========================================================================
	// PassGI::copyReservoirs
	//==========================================================================

	void PassGI::copyReservoirs(luisa::compute::CommandList& cmdlist) {
		// Debug early-return paths: copy this frame's output to the history
		// slot so next frame's temporal sees it (mimics the end-of-frame flip).
		if (_giHalfRes) cmdlist << halfReservoirBuffer().copy_to(halfReservoirPrevBuffer());
		else            cmdlist << reservoirBuffer().copy_to(reservoirPrevBuffer());
	}

	//==========================================================================
	// PassGI::renderUpsample
	//==========================================================================

	void PassGI::renderUpsample(luisa::compute::CommandList& cmdlist, uint width, uint height) {
		// Runs AFTER temporal+boiling in half-res mode, so read the current
		// half-res slot those passes wrote.
		cmdlist << _giUpsampleShader(
			_giReservoirBufferFull,
			halfReservoirBuffer(),
			_halfWidth,
			_halfHeight,
			width
		).dispatch(_checkerboard ? (width + 1u) / 2u : width, height);
	}

	//==========================================================================
	// PassGI::drawUi
	//==========================================================================

	void PassGI::drawUi() {
	    if (ImGui::CollapsingHeader("GI")) {
	        ImGui::Checkbox("Enable GI", &_enabled);
	        if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Master toggle for the ReSTIR GI pass.");
	        if (_enabled) {
	            ImGui::Checkbox("GI 1-Bounce", &_giOneBounce);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("ON = 1 bounce (faster, darker). OFF = 2 bounces.");
	            ImGui::Checkbox("GI Half-Resolution", &_giHalfRes);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("ON = initial+temporal+boiling run at half res, upsampled after boiling (~2x faster than before with checkerboard, ~4x without). OFF = full-res.");
	            ImGui::Checkbox("GI Tier 3 Bias Correction", &_giTier3BiasCorrectionEnabled);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("ON = reject cross-surface fireflies (may dim low-roughness metal). OFF by default.");
	            ImGui::SliderFloat("GI Freshness Knee (log2)", &_giFreshnessKnee, 0.0f, 8.0f);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Temporal radiance-divergence knee in log2 units: full merge weight up to 2^knee divergence, zero at 2^(knee+2).\n5 = default (32x/128x). 1 = strict curve (2x/8x). 0 = gate disabled.");
	            ImGui::SliderFloat("GI Bias Correction Divergence Thresh", &_giBiasCorrectionDivergenceThresh, 0.0f, 10.0f);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Higher = skip bias correction more often (preserves diffuse brightness, less firefly rejection). Lower = always apply.");
	            ImGui::SliderFloat("GI MIS Roughness", &_giMISRoughness, 0.0f, 1.0f);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Higher = stronger MIS (cleaner glossy bounces, dimmer). Lower = pure GI sampling (brighter, noisier).");
	            ImGui::Checkbox("Delta Branch NEE (mirror metals)", &_deltaBranchNEEEnabled);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("ON = run NEE at mirror-hit x2 for r<kMinRoughness metals (closes the 'reflected geometry stays black' gap). OFF by default = bit-identical to baseline.");
	            ImGui::Checkbox("GI Suppress Away From Light", &_giSuppressAwayFromLight);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("DEBUG. ON = zero GI on surfaces facing away from light. Leave OFF for normal use.");
	            ImGui::SliderFloat("GI Suppress Away-From-Light Thresh", &_giSuppressAwayFromLightThresh, -1.0f, 1.0f);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Higher = suppress GI on more grazing surfaces. Lower = stricter (only near-vertical-to-light).");
	            ImGui::SliderFloat("GI Roughness Invalidation Thresh", &_giRoughnessInvalidationThresh, 0.0f, 0.1f);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Higher = allow merges across larger roughness gaps (more reuse, possible leaking). Lower = sharper edges, more noise.");
	            ImGui::SliderFloat("GI Material Similarity Roughness", &_giMatSimRoughness, 0.0f, 1.0f);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Higher = allow merges between more different-roughness materials. Lower = stricter matching.");
	            ImGui::SliderFloat("GI Material Similarity F0", &_giMatSimF0, 0.0f, 1.0f);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Higher = allow merges between more different-F0 materials. Lower = stricter.");
	            ImGui::SliderFloat("GI Material Similarity Albedo", &_giMatSimAlbedo, 0.0f, 1.0f);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Higher = allow merges between more different-albedo materials. Lower = stricter.");
	            ImGui::SliderFloat("GI Max Radiance (firefly clamp)", &_giMaxRadiance, 1.0f, 20.0f);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Clamps x2 bounce radiance at initial. Lower = fewer/shorter fireflies on disocclusion; too low darkens legitimate bright GI.");
	            ImGui::Checkbox("FPS-aware GI accumulation", &_giAccumulationTimeEnabled);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("When ON, GI Max Age below is derived each frame from giAccumulationTime * live FPS.\nAlso drives DI visMaxAge (with /15 ratio). Wall-clock GI lag stays constant across framerates.");
	            if (_giAccumulationTimeEnabled) {
	                ImGui::SameLine();
	                ImGui::PushItemWidth(140.f);
	                ImGui::SliderFloat("GI accum (s)", &_giAccumulationTime, 0.1f, 1.5f, "%.3f");
	                if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Target GI temporal-blur tau in seconds. 0.5 = 30 frames @ 60 fps.");
	                ImGui::PopItemWidth();
	            }
	            ImGui::BeginDisabled(_giAccumulationTimeEnabled);
	            ImGui::SliderInt("GI Max Age (frames)", reinterpret_cast<int*>(&_giMaxAge), 1, 60);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Max reservoir age before forced reset. Higher = longer temporal reuse = faster disocclusion recovery. RTXDI default 30.");
	            ImGui::EndDisabled();
	            ImGui::SliderInt("GI Spatial Radius (px)", reinterpret_cast<int*>(&_giSpatialRadius), 4, 64);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Spatial-reuse neighbor disk radius. Higher = more candidates at screen-edge disocclusion; too high bleeds across edges. RTXDI default 32.");
	            ImGui::SeparatorText("Stagnancy Decorrelation (RTXDI 3.1)");
	            const char* decor_modes[] = { "None", "Uniform", "Stagnancy" };
	            int decor_mode_i = static_cast<int>(_giDecorrelationMode);
	            ImGui::Combo("Decorrelation Mode", &decor_mode_i, decor_modes, 3);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("RTXDI 3.1 final-shading decorrelation: with a per-pixel probability, shade swaps the reused GI reservoir for the frozen initial one (1-sample MIS) — decorrelates temporally-correlated input noise (ReLAX ghosting; DLSS-RR compatibility). Stagnancy scales the probability by how long the pixel kept its sample.");
	            _giDecorrelationMode = static_cast<uint>(decor_mode_i);
	            ImGui::SliderFloat("Decorrelation Factor", &_giDecorrelationFactor, 0.0f, 1.0f, "%.3f");
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Base swap probability (RTXDI: 0.05 RR-off / 0.1 RR-on). In Stagnancy mode p = saturate(4*factor*stagnancy^exponent).");
	            ImGui::SliderFloat("Decorrelation Stagnancy Exp", &_giDecorrelationStagnancyExponent, 0.0f, 4.0f, "%.2f");
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Stagnancy^exponent shaping (RTXDI: 1.5 RR-off / 1.0 RR-on). Higher = only very stagnant pixels swap.");
	            ImGui::SliderFloat("Decorrelation EMA Factor", &_giDecorrelationEmaFactor, 0.0f, 1.0f, "%.2f");
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("Stagnancy smoothing: 1 = raw age only, 0 = keep smoothed history indefinitely (RTXDI: 0.2 RR-off / 0.1 RR-on).");
	            ImGui::Checkbox("Firefly Replacement", &_giDecorrelationFirefly);
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("GI boiling-filter outliers get flagged and force-swapped to the initial reservoir at shade (energy-preserving) instead of being culled. Full-res GI mode only. Requires a decorrelation mode != None.");
	            ImGui::SliderFloat("Firefly Bias Bound", &_giDecorrelationMultiplyBound, 1.0f, 30.0f, "%.0f");
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("When a swap lands on a fresh reservoir (age 0), cap its weight at bound*current to bound the firefly-replacement bias (RTXDI default 10).");
	            if (ImGui::Button("Apply RR-style preset")) {
	                _giDecorrelationMode = 2u;
	                _giDecorrelationFactor = 0.1f;
	                _giDecorrelationStagnancyExponent = 1.0f;
	                _giDecorrelationEmaFactor = 0.1f;
	                _giDecorrelationFirefly = true;
	            }
	            if (ImGui::IsItemHovered()) ImGui::SetItemTooltip("RTXDI 3.1 DLSS-RR compatibility defaults (Stagnancy, 0.1/1.0/0.1, firefly replacement on) — the intended preset for a future DLSS-RR hookup.");
	        }
	    }
	}

	//==========================================================================
	// PassGI::Config serialization
	//==========================================================================

	void PassGI::toJson(ci::Json& j) const {
	    j = ci::Json{
	        {"enabled",                _enabled},
	        {"giOneBounce",            _giOneBounce},
	        {"giHalfRes",              _giHalfRes},
	        {"giSpatialRadius",        _giSpatialRadius},
	        {"giWSumCap",              _giWSumCap},
	        {"giMaxAge",               _giMaxAge},
	        {"giTemporalMaxM",         _giTemporalMaxM},
	        {"giSpatialMaxM",          _giSpatialMaxM},
	        {"giMaxRadiance",          _giMaxRadiance},
	        {"giRoughnessInvalidationThresh", _giRoughnessInvalidationThresh},
	        {"giMatSimRoughness",  _giMatSimRoughness},
	        {"giMatSimF0",         _giMatSimF0},
	        {"giMatSimAlbedo",     _giMatSimAlbedo},
	        {"giMISRoughness",          _giMISRoughness},
	        {"deltaBranchNEEEnabled",   _deltaBranchNEEEnabled},
	        {"giTier3BiasCorrectionEnabled", _giTier3BiasCorrectionEnabled},
	        {"giBiasCorrectionDivergenceThresh", _giBiasCorrectionDivergenceThresh},
	        {"giSuppressAwayFromLight", _giSuppressAwayFromLight},
	        {"giSuppressAwayFromLightThresh", _giSuppressAwayFromLightThresh},
	        {"giFreshnessKnee", _giFreshnessKnee},
	        {"giDecorrelationMode", _giDecorrelationMode},
	        {"giDecorrelationFactor", _giDecorrelationFactor},
	        {"giDecorrelationStagnancyExponent", _giDecorrelationStagnancyExponent},
	        {"giDecorrelationEmaFactor", _giDecorrelationEmaFactor},
	        {"giDecorrelationFirefly", _giDecorrelationFirefly},
	        {"giDecorrelationMultiplyBound", _giDecorrelationMultiplyBound},
	        {"spatialNormalThresh",    _spatialNormalThresh},
	        {"spatialDepthThresh",     _spatialDepthThresh},
	        {"giAccumulationTimeEnabled", _giAccumulationTimeEnabled},
	        {"giAccumulationTime",     _giAccumulationTime},
	    };
	}

	void PassGI::fromJson(const ci::Json& j) {
	    if (!j.is_object()) return;
	    _enabled                = j.value("enabled",                _enabled);
	    _giOneBounce            = j.value("giOneBounce",            _giOneBounce);
	    _giHalfRes              = j.value("giHalfRes",              _giHalfRes);
	    _giSpatialRadius        = j.value("giSpatialRadius",        _giSpatialRadius);
	    _giWSumCap              = j.value("giWSumCap",              _giWSumCap);
	    _giMaxAge               = j.value("giMaxAge",               _giMaxAge);
	    _giTemporalMaxM         = j.value("giTemporalMaxM",         _giTemporalMaxM);
	    _giSpatialMaxM          = j.value("giSpatialMaxM",          _giSpatialMaxM);
	    _giMaxRadiance          = j.value("giMaxRadiance",          _giMaxRadiance);
	    _giRoughnessInvalidationThresh = j.value("giRoughnessInvalidationThresh", _giRoughnessInvalidationThresh);
	    _giMatSimRoughness  = j.value("giMatSimRoughness",  _giMatSimRoughness);
	    _giMatSimF0         = j.value("giMatSimF0",         _giMatSimF0);
	    _giMatSimAlbedo     = j.value("giMatSimAlbedo",     _giMatSimAlbedo);
		_giMISRoughness          = j.value("giMISRoughness",          _giMISRoughness);
		_deltaBranchNEEEnabled   = j.value("deltaBranchNEEEnabled",   _deltaBranchNEEEnabled);
		_giTier3BiasCorrectionEnabled = j.value("giTier3BiasCorrectionEnabled", _giTier3BiasCorrectionEnabled);
		_giBiasCorrectionDivergenceThresh = j.value("giBiasCorrectionDivergenceThresh", _giBiasCorrectionDivergenceThresh);
	    _giSuppressAwayFromLight = j.value("giSuppressAwayFromLight", _giSuppressAwayFromLight);
	    _giSuppressAwayFromLightThresh = j.value("giSuppressAwayFromLightThresh", _giSuppressAwayFromLightThresh);
	    _giFreshnessKnee = j.value("giFreshnessKnee", _giFreshnessKnee);
	    _giDecorrelationMode = std::clamp(j.value("giDecorrelationMode", _giDecorrelationMode), 0u, 2u);
	    _giDecorrelationFactor = std::clamp(j.value("giDecorrelationFactor", _giDecorrelationFactor), 0.0f, 1.0f);
	    _giDecorrelationStagnancyExponent = std::max(j.value("giDecorrelationStagnancyExponent", _giDecorrelationStagnancyExponent), 0.0f);
	    _giDecorrelationEmaFactor = std::clamp(j.value("giDecorrelationEmaFactor", _giDecorrelationEmaFactor), 0.0f, 1.0f);
	    _giDecorrelationFirefly = j.value("giDecorrelationFirefly", _giDecorrelationFirefly);
	    _giDecorrelationMultiplyBound = std::max(j.value("giDecorrelationMultiplyBound", _giDecorrelationMultiplyBound), 1.0f);
	    _spatialNormalThresh    = j.value("spatialNormalThresh",    _spatialNormalThresh);
	    _spatialDepthThresh     = j.value("spatialDepthThresh",     _spatialDepthThresh);
	    _giAccumulationTimeEnabled = j.value("giAccumulationTimeEnabled", _giAccumulationTimeEnabled);
	    _giAccumulationTime    = j.value("giAccumulationTime",     _giAccumulationTime);
	}

	}
