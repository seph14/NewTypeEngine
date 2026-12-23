#pragma once

#include <luisa/luisa-compute.h>
#include <luisa/dsl/sugar.h>
#include "cinder/Json.h"
#include <luisa/runtime/image.h>
#include <luisa/runtime/bindless_array.h>
#include <unordered_map>
#include <string>
#include <filesystem>
#include <memory>
#include <functional>
#include <algorithm>

#include "newtype/render/TextureConverter.h"
#include "newtype/render/Material.h"
#if NT_ENABLE_RAYCONES
// Texture-index fields carry packed mip metadata (RayCones.h layout)
#include "newtype/render/RayCones.h"
#endif

//==============================================================================
// Forward Declarations
//==============================================================================

namespace newtype::render {
class MaterialPool;

/// Parse MaterialData from a config-style JSON object (the schema written by
/// materialDataToJson and by the external FBXImporter tool). Missing fields
/// keep `d`'s current values — start from a default-constructed MaterialData
/// when creating new materials (see scene::ModelLoader).
void materialDataFromJson(const ci::Json& j, MaterialData& d);
}

//==============================================================================
// LUISA_STRUCT Registration for MaterialData (must be at global scope)
//==============================================================================

LUISA_STRUCT(newtype::render::MaterialData,
              type, albedoTexIdx, normalTexIdx, rmaTexIdx,
              emissiveTexIdx, transmissionTexIdx, anisoTexIdx, meta,
              albedo, emission,
              roughness, metallic, ior, alphacut,
              specular_tint, specular_trans,
              clearcoat, clearcoat_gloss,
              sheen, sheen_tint,
              anisotropic, anisotropic_rot,
              flatness, diffuse_trans,
              iridescence, iridescence_ior,
              attenuation, conductor_k,
              attenuation_distance,
              iridescence_thickness, bsdf_type_override,
              fabric,
              iridescenceTexIdx, iridescence_thickness_max,
              dispersion) {

    //==========================================================================
    // Shader Methods - Material Evaluation
    // (No live callers in-tree — the resolve chain in Shading.h handles all
    // material texture fetches. Kept for API compatibility; the fetches
    // unpack the packed slot metadata and stay at fixed mip 0.)
    //==========================================================================

    [[nodiscard]] luisa::compute::Bool has_textures() noexcept {
        // P27h: iridescenceTexIdx added — its fetch (Shading.h irid block)
        // consumes cone_lambda like the other four.
        return (albedoTexIdx >= 0) | (normalTexIdx >= 0) |
               (rmaTexIdx >= 0) | (emissiveTexIdx >= 0) |
               (iridescenceTexIdx >= 0);
    }

    [[nodiscard]] luisa::compute::Float3 get_albedo(
        ::luisa::compute::Float2 uv,
        ::luisa::compute::BindlessArray textures) noexcept {

        luisa::compute::Float3 result;
        $if(albedoTexIdx >= 0) {
#if NT_ENABLE_RAYCONES
            auto tex_sample = textures->tex2d(newtype::render::unpack_tex_slot(albedoTexIdx).slot).sample(uv);
#else
            auto tex_sample = textures->tex2d(albedoTexIdx).sample(uv);
#endif
            result = albedo.xyz() * tex_sample.xyz();
        }
        $else {
            result = albedo.xyz();
        };
        return result;
    }

    [[nodiscard]] luisa::compute::Float get_albedo_alpha(
        ::luisa::compute::Float2 uv,
        ::luisa::compute::BindlessArray textures) noexcept {

        using luisa::compute::cast;
        luisa::compute::Float result;
        $if(albedoTexIdx >= 0) {
#if NT_ENABLE_RAYCONES
            result = albedo.w * textures->tex2d(newtype::render::unpack_tex_slot(albedoTexIdx).slot).sample(uv).w;
#else
            result = albedo.w * textures->tex2d(cast<uint>(albedoTexIdx)).sample(uv).w;
#endif
        }
        $else {
            result = albedo.w;
        };
        return result;
    }

    [[nodiscard]] luisa::compute::Float get_roughness(
        ::luisa::compute::Float2 uv,
        ::luisa::compute::BindlessArray textures) noexcept {

        luisa::compute::Float result;
        $if(rmaTexIdx >= 0) {
#if NT_ENABLE_RAYCONES
            result = textures->tex2d(newtype::render::unpack_tex_slot(rmaTexIdx).slot).sample(uv).x;
#else
            result = textures->tex2d(rmaTexIdx).sample(uv).x;
#endif
        }
        $else {
            result = roughness;
        };
        return result;
    }

    [[nodiscard]] luisa::compute::Float get_metallic(
        ::luisa::compute::Float2 uv,
        ::luisa::compute::BindlessArray textures) noexcept {

        luisa::compute::Float result;
        $if(rmaTexIdx >= 0) {
#if NT_ENABLE_RAYCONES
            result = textures->tex2d(newtype::render::unpack_tex_slot(rmaTexIdx).slot).sample(uv).y;
#else
            result = textures->tex2d(rmaTexIdx).sample(uv).y;
#endif
        }
        $else {
            result = metallic;
        };
        return result;
    }

    [[nodiscard]] luisa::compute::Float get_ao(
        ::luisa::compute::Float2 uv,
        ::luisa::compute::BindlessArray textures) noexcept {

        luisa::compute::Float result;
        $if(rmaTexIdx >= 0) {
#if NT_ENABLE_RAYCONES
            result = textures->tex2d(newtype::render::unpack_tex_slot(rmaTexIdx).slot).sample(uv).z;
#else
            result = textures->tex2d(rmaTexIdx).sample(uv).z;
#endif
        }
        $else {
            result = 1.0f;
        };
        return result;
    }

    [[nodiscard]] luisa::compute::Float3 get_emission(
        ::luisa::compute::Float2 uv,
        ::luisa::compute::BindlessArray textures) noexcept {

        luisa::compute::Float3 result;
        $if(emissiveTexIdx >= 0) {
#if NT_ENABLE_RAYCONES
            result = emission * textures->tex2d(newtype::render::unpack_tex_slot(emissiveTexIdx).slot).sample(uv).xyz();
#else
            result = emission * textures->tex2d(emissiveTexIdx).sample(uv).xyz();
#endif
        }
        $else {
            result = emission;
        };
        return result;
    }

    [[nodiscard]] luisa::compute::Bool is_emissive() noexcept {
        using luisa::compute::cast;
        return (cast<int>(emissiveTexIdx) >= 0) |
               ((emission.x > 0.0f) | (emission.y > 0.0f) | (emission.z > 0.0f));
    }

    [[nodiscard]] luisa::compute::Bool is_delta() noexcept {
        // Conductor or Dielectric with zero roughness
        return (type == 2u) | (type == 3u) | (type == 11u);
    }

    [[nodiscard]] luisa::compute::Bool has_normal_map() noexcept {
        return normalTexIdx >= 0;
    }

    // Semantic alias: for Conductor materials, attenuation holds the real part
    // of the complex IOR. Same bits — different meaning per material type.
    [[nodiscard]] luisa::compute::Float3 get_conductor_eta() noexcept {
        return attenuation;
    }
};

//==============================================================================
// Continue namespace
//==============================================================================

namespace newtype::render {

using namespace luisa;
using namespace luisa::compute;

//==============================================================================
// Material (CPU-side material with textures)
//==============================================================================

struct Material {
    /// First custom material-callback type id (alias of
    /// kFirstCustomMaterialType in Material.h, derived from the last built-in
    /// MaterialType). Reference this — never hardcode 14u — when assigning
    /// MaterialData::type for DLL/user-registered callables, so materials
    /// survive new built-in types (docs/custom_material_callables.md).
    static constexpr uint CustomType = kFirstCustomMaterialType;

    std::string       name;
    MaterialData      data;           // POD data for GPU
    MaterialTextures  textures;
    uint              poolIndex;

    Material() : poolIndex(0) {}
};

//==============================================================================
// MaterialPool
//==============================================================================

/**
 * @brief Centralized material management
 *
 * Manages all materials in the scene, providing:
 * - Material creation and registration
 * - Material lookup by name or index
 * - GPU buffer management for material data
 * - Bindless texture array management
 *
 * Maximum 256 materials (indices fit in uint8_t for layer packing).
 */
class MaterialPool {
public:
    static constexpr uint kMaxMaterials = 256u;

    //==========================================================================
    // Resolver runtime params
    //
    // Custom material callables read per-callable tuning params from a small
    // float4 buffer bound at a RESERVED SLOT of the texture bindless array
    // (the resolver already receives it as `tex`). Values live host-side and
    // upload on change — value edits never touch shader hashes (no DXC).
    //==========================================================================

    /// Bindless slot reserved for the params buffer (textures start at 2 —
    /// slot 1 is the per-instance params buffer below).
    static constexpr uint kResolverParamsBindlessSlot = 0u;
    /// Max registered custom callables with params.
    static constexpr uint kMaxResolverParamCallables = 16u;
    /// Per-callable scalar budget (packed into kResolverParamsPerCallable/4 float4s).
    static constexpr uint kResolverParamsPerCallable = 32u;

    //==========================================================================
    // Per-instance custom data
    //
    // Geometry authors 4-float4 rows (64 B/instance, matching ProcDeformState)
    // keyed by TLAS instance row; custom material callables read them via
    // instance_params(tex, s.instance_index, i) — unbounded per-instance
    // variation without material-pool pressure. The pool hosts the buffer
    // (it owns the texture bindless array the resolver receives as `tex`) at
    // reserved slot 1; it materializes on the first upload, so scenes that
    // never author per-instance data pay only a small zero-filled placeholder
    /// Bindless slot reserved for the per-instance params buffer.
    static constexpr uint kInstanceParamsBindlessSlot = 1u;
    /// float4s per instance (64 B rows).
    static constexpr uint kInstanceParamsPerInstance = 4u;
    /// Rows allocated at construction (zero-filled once, 4 MB). Sized above
    /// any realistic instance count so the bindless REBIND at slot 1 never
    /// runs during a scene's life (the growth path's rebind commit is a
    /// genuine cross-stream hazard — see uploadInstanceParams); the pre-size
    /// stays as defense in depth.
    static constexpr uint kInstanceParamsDefaultRows = 65536u;

    /// One named scalar tuning param (min/max/default drive the UI slider).
    struct ResolverParamDesc {
        std::string name;
        float min_v;
        float max_v;
        float def_v;
    };

    //==========================================================================
    // Construction
    //==========================================================================

    explicit MaterialPool(
        luisa::compute::Device& device,
        uint maxMaterials = kMaxMaterials,
        uint maxTextures = 4096u);

    ~MaterialPool();

    MaterialPool(const MaterialPool&) = delete;
    MaterialPool& operator=(const MaterialPool&) = delete;

    MaterialPool(MaterialPool&&) noexcept;
    MaterialPool& operator=(MaterialPool&&) noexcept;

    //==========================================================================
    // Material Creation
    //==========================================================================

    [[nodiscard]] uint createMaterial(
        const std::string& name,
        const MaterialData& data,
        MaterialTextures&& textures = {},
        const TextureCompressionSettings& compression = {},
        luisa::compute::Stream* uploadStream = nullptr);

    [[nodiscard]] uint createMaterial(
        const std::string& name,
        const luisa::float3& albedo,
        float roughness = 0.5f,
        float metallic = 0.0f,
        uint type = static_cast<uint>(MaterialType::Diffuse));

    /// `uploadStream` must be the stream the textures will be SAMPLED on
    /// (the pipeline compute stream). D3D12 tracks resource state per command
    /// queue; uploading on any other queue (the pool's own, or a throwaway
    /// temp stream) leaves the image in a state foreign to the sampler queue
    /// and intermittently removes the device once sampled. Null keeps the
    /// legacy pool-stream behavior.
    [[nodiscard]] uint createMaterialFromFolder(
        const std::string& name,
        const std::filesystem::path& textureFolder,
        const MaterialData& baseData = {},
        const TextureCompressionSettings& compression = {},
        luisa::compute::Stream* uploadStream = nullptr);

    [[nodiscard]] uint cloneMaterial(
        const std::string& newName,
        uint sourceIndex,
        const MaterialData* modifications = nullptr);

    //==========================================================================
    // Material Access
    //==========================================================================

    [[nodiscard]] const Material& getMaterial(uint index) const;
    [[nodiscard]] Material& getMaterial(uint index);

    [[nodiscard]] const Material& getMaterial(const std::string& name) const;
    [[nodiscard]] Material& getMaterial(const std::string& name);

    [[nodiscard]] uint getIndex(const std::string& name) const;

    [[nodiscard]] bool hasMaterial(const std::string& name) const;
    [[nodiscard]] bool hasMaterial(uint index) const;

    //==========================================================================
    // Material Update
    //==========================================================================

    /// resetAccumulation=false skips the material-edit callback (progressive
    /// accumulator + glass gather history reset) for callers that know the
    /// edit is a light-only emission step and prefer to keep converging
    /// (a briefly stale history that the ReSTIR/denoiser frame washes out).
    /// The light-sampler alias rebuild
    /// (mLightsNeedRebuild on emission change) still fires, as it must:
    /// power changed, sampling weights must re-weight. Every existing caller
    /// keeps the default and the contaminated-capture guarantee unchanged.
    void updateMaterialData(uint index, const MaterialData& data,
                            bool resetAccumulation = true);
    void updateMaterialTextures(uint index, MaterialTextures&& textures);

    //==========================================================================
    // UI
    //==========================================================================

    void drawUi();

    //==========================================================================
    // Resolver runtime params (see constants block above)
    //==========================================================================

    /// Register (or re-register after a DLL reload) a callable's param set.
    /// Name-keyed and stable across reloads: re-registration keeps current
    /// values, clamping them into the (possibly changed) [min,max] range.
    /// Returns the callable's float4 base in the params buffer — the shader
    /// side reads `resolver_params(tex, base, i)` — or ~0u when the budget
    /// (kMaxResolverParamCallables) is exhausted.
    [[nodiscard]] uint registerResolverParams(
        const std::string& callable,
        const luisa::vector<ResolverParamDesc>& descs);

    /// Set one param value by callable name + param index. Marks the buffer
    /// dirty; the next update() uploads (2KB). Returns false if unknown.
    [[nodiscard]] bool setResolverParamValue(
        const std::string& callable, uint paramIndex, float value);

    /// Re-apply the registered defaults (current descriptor def_v) for one
    /// callable — the UI "Reset" button; also the explicit way to pick up
    /// authored default changes without an engine restart. Returns false if
    /// unknown.
    [[nodiscard]] bool resetResolverParams(const std::string& callable);

    /// Registered callables in registration order (for UI iteration).
    [[nodiscard]] const luisa::vector<std::string>& resolverParamCallables() const noexcept {
        return mResolverParamNames;
    }
    /// Descriptors of one registered callable (nullptr when unknown).
    [[nodiscard]] const luisa::vector<ResolverParamDesc>* resolverParamDescs(
        const std::string& callable) const noexcept;
    /// Current value of one param (def_v when unknown).
    [[nodiscard]] float resolverParamValue(
        const std::string& callable, uint paramIndex) const noexcept;

    /// Commit hook for the params UI: invoked on slider-commit / param
    /// reset so the owner Pipeline can request a tiered accum reset
    /// (MaterialPool cannot reach it). Wired to the one-shot
    /// kAccumResetMaterialCommit tier: the drag tier plus a single SHARC
    /// clear, so committed value changes don't leave pre-edit radiance in
    /// the cache (entry keys carry no material identity).
    void setAccumResetCallback(std::function<void()> cb) noexcept {
        mAccumResetCb = std::move(cb);
    }

    /// Fired on every accepted updateMaterialData write (any material field,
    /// any source: UI/JSON/code). The owner Pipeline requests the
    /// kAccumResetMaterialEdit tier — progressive accumulator + glass
    /// gather history only, so composed-frame averages must not mix
    /// pre-edit and post-edit frames (contaminated A/B captures). It is
    /// deliberately narrower than mAccumResetCb (no SHARC clear, which
    /// would strobe on every drag tick): ReLAX/ReSTIR/SHARC stay
    /// converging so parameter dragging doesn't flicker.
    void setMaterialEditCallback(std::function<void()> cb) noexcept {
        mMaterialEditCb = std::move(cb);
    }

    //==========================================================================
    // Per-instance custom data (see constants block)
    //==========================================================================

    /// Upload full params rows in dense TLAS order (4 float4 per instance —
    /// rows.size() must be a multiple of kInstanceParamsPerInstance). Grows
    /// the capacity-bound buffer (rebind + bindless update on the given
    /// stream) when the instance count exceeds capacity; contents uploads
    /// are plain buffer writes. Called by Geometry alongside
    /// upload_instance_props via Pipeline::update.
    void uploadInstanceParams(
        luisa::compute::Stream& stream,
        luisa::span<const luisa::float4> rows);

    /// True once uploadInstanceParams has run at least once (rows resident
    /// for every TLAS instance). Geometry consults this to keep rows
    /// following swap-and-pop row moves.
    [[nodiscard]] bool instanceParamsResident() const noexcept {
        return mInstanceParamsResident;
    }

    /// --mv-stats diagnostics: the per-instance params buffer (4 float4
    /// rows per TLAS instance, dense).
    [[nodiscard]] const luisa::compute::Buffer<luisa::float4> &instanceParamsBuffer() const noexcept {
        return mInstanceParams;
    }

    //==========================================================================
    // Config serialization
    //==========================================================================

    ci::Json materialsToJson() const;
    void materialsFromJson(const ci::Json& j);

    //==========================================================================
    // GPU Synchronization
    //==========================================================================

    /// Flush pending edits (dirty rows / rebuild / resolver params) to the GPU
    /// on `stream`. Returns true when anything was enqueued — the per-frame
    /// caller uploads on the compute stream and signals the geom-update event
    /// on true, ordering this frame's render-stream reads behind the writes.
    [[nodiscard]] bool update(luisa::compute::Stream& stream);
    void rebuild(luisa::compute::Stream& stream);

    //==========================================================================
    // Light rebuild tracking
    //==========================================================================

    [[nodiscard]] bool lightsNeedRebuild() const noexcept { return mLightsNeedRebuild; }
    // Request the runtime light rebuild path
    // (PipelineUpdate's matLightsDirty branch) without a UI emission edit.
    void setLightsNeedRebuildForValidation() noexcept { mLightsNeedRebuild = true; }
    void clearLightsNeedRebuild() noexcept {
        mLightsNeedRebuild = false;
        mLightsDirtyMaterials.clear();
    }

    /// Material indices flushed by update()/rebuild() while
    /// mLightsNeedRebuild was set — the emission-edit set for
    /// LightSampler::update_emissions' partial refresh. Take-and-clear; an
    /// empty result (flag set outside updateMaterialData, or a full pool
    /// rebuild that bypassed the per-material flush) tells the caller to use
    /// the full update_weights refresh instead.
    [[nodiscard]] luisa::vector<uint> takeLightsDirtyMaterials() noexcept {
        luisa::vector<uint> ids = std::move(mLightsDirtyMaterials);
        mLightsDirtyMaterials.clear();
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        return ids;
    }

    //==========================================================================
    // Structural-change tracking (type / bsdf_type_override / alphacut crossing)
    // — drives Geometry's deferred _has_visible_glass recompute via Pipeline bridge
    //==========================================================================

    [[nodiscard]] bool structureDirty() const noexcept { return mStructureDirty; }
    void clearStructureDirty() noexcept { mStructureDirty = false; }

    //==========================================================================
    // External texture registration
    // Registers a caller-owned Image<float> at the next available bindless slot
    // and returns the slot index. The caller retains ownership of the image.
    //==========================================================================

    [[nodiscard]] uint register_external_image(
        luisa::compute::Image<float> const& image,
        luisa::compute::Sampler sampler = luisa::compute::Sampler::linear_linear_mirror());

    //==========================================================================
    // GPU Resource Access (for shader binding)
    //==========================================================================

    [[nodiscard]] luisa::compute::Buffer<MaterialData>& buffer() { return mMaterialBuffer; }
    [[nodiscard]] const luisa::compute::Buffer<MaterialData>& buffer() const { return mMaterialBuffer; }

    // Packed per-material similarity keys {roughness, luminance(F0), luminance(albedo)}
    // for the ReSTIR GI neighbor gates — 12 bytes instead of a 192-byte MaterialData
    // read per comparison. Kept in lockstep with mMaterialBuffer on every upload path.
    [[nodiscard]] luisa::compute::Buffer<luisa::float3>& simKeyBuffer() { return mSimKeyBuffer; }
    [[nodiscard]] const luisa::compute::Buffer<luisa::float3>& simKeyBuffer() const { return mSimKeyBuffer; }

    [[nodiscard]] luisa::compute::BindlessArray& textures() { return mTextureBindless; }
    [[nodiscard]] const luisa::compute::BindlessArray& textures() const { return mTextureBindless; }

    [[nodiscard]] luisa::compute::Stream& stream() { return mStream; }

    [[nodiscard]] uint count() const { return static_cast<uint>(mMaterials.size()); }

    //==========================================================================
    // Defaults
    //==========================================================================

    [[nodiscard]] uint defaultMaterialIndex() const { return mDefaultMaterialIndex; }
    [[nodiscard]] uint errorMaterialIndex() const { return mErrorMaterialIndex; }

private:
    // syncAfter=false: the caller's batch ends in mTextureBindless.update()
    // anyway (update() runs behind _signalGeomUpdate on _computeStream) - a
    // host synchronize there would stall the frame.
    // reuseSlots=true: only for in-place texture swaps from
    // updateMaterialTextures; new materials always allocate fresh slots.
    void uploadMaterialTextures(Material& material, luisa::compute::Stream& stream,
                                bool syncAfter = true, bool reuseSlots = false);
    void markDirty(uint index);

    luisa::compute::Device& mDevice;
    luisa::compute::Stream  mStream;

    luisa::vector<std::unique_ptr<Material>> mMaterials;
    luisa::unordered_map<std::string, uint>  mNameToIndex;

    luisa::compute::Buffer<MaterialData>     mMaterialBuffer;
    luisa::compute::Buffer<luisa::float3>    mSimKeyBuffer;
    luisa::compute::BindlessArray            mTextureBindless;

    uint                mNextTextureSlot = 0;
    luisa::vector<uint> mDirtyMaterials;
    // updateMaterialTextures callers: the image upload + bindless re-point
    // must run on the caller-supplied stream inside update(), not on mStream.
    luisa::vector<uint> mDirtyTextureMaterials;

    // Resolver runtime params (see public constants block)
    luisa::compute::Buffer<luisa::float4>            mResolverParams;      // 16*8 float4
    luisa::vector<luisa::float4>                     mResolverParamShadow;
    bool                                             mResolverParamsDirty = false;
    luisa::vector<std::string>                       mResolverParamNames;
    luisa::unordered_map<std::string, uint>          mResolverParamIndex;
    struct ResolverParamEntry {
        luisa::vector<ResolverParamDesc> descs;
        luisa::vector<float>             values;   // kResolverParamsPerCallable
    };
    luisa::vector<ResolverParamEntry>                mResolverParamEntries;
    std::function<void()>                            mAccumResetCb;
    std::function<void()>                            mMaterialEditCb;

    // Pack one entry's scalar values into its float4 block of the shadow.
    void _packResolverParamShadow(uint idx, const ResolverParamEntry& entry);

    // Per-instance custom data: placeholder-bound at construction,
    // materialized by uploadInstanceParams; capacity grows to cover the full
    // instance count once any row is authored.
    luisa::compute::Buffer<luisa::float4> mInstanceParams;
    uint                                  mInstanceParamsCapacityRows = 0u;
    bool                                  mInstanceParamsResident = false;

    uint mDefaultMaterialIndex = 0;
    uint mErrorMaterialIndex   = 0;

    bool mNeedsRebuild = false;
    bool mLightsNeedRebuild = false;
    // Emission-edited material ids collected at flush time for the partial
    // light-sampler refresh (see takeLightsDirtyMaterials).
    luisa::vector<uint> mLightsDirtyMaterials;
    bool mStructureDirty = false;  // type/bsdf_override/alphacut crossed — Geometry glass recompute needed
};

}
