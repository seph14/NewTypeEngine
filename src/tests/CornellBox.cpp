//==============================================================================
// CornellBox — classic Cornell box with animated contents
//
// Red/green walls and a gray back panel lit by a warm ceiling area light.
// Contents: a clearcoat-layered checker cube, a gold sphere, a glass cube and
// an orbiting gold occluder — the animated objects exercise ReSTIR temporal
// reuse, motion vectors and glass refraction under motion.
//
// The materials preamble (checker/gray/red/green/emissive/custom/layer) is
// shared with the room scene; raster-feature and procedural test blocks in
// NewTypeEngine.cpp pick these up by name via publish_material().
//==============================================================================" (drops the "(src/tests/CornellBox.cpp)" self-reference line)

#include "cinder/app/App.h"
#include "cinder/ObjLoader.h"
#include "cinder/GeomIo.h"

#include "TestScenes.h"
#include "newtype/core/Pipeline.h"
#include "newtype/core/Renderer.h"
#include "newtype/scene/MeshShape.h"
#include "newtype/scene/LightShape.h"
#include "newtype/render/Material.h"
#include "newtype/render/MaterialPool.h"
#include "newtype/render/MetalData.h"
#include "newtype/render/TextureConverter.h"
#include "newtype/util/TypeConv.h"

#include <cstdlib>

using namespace luisa;
using namespace luisa::compute;
using namespace nt;
using namespace ci;
using namespace ci::app;

// 1 = box walls + light only (pure Cornell box)
#define RASTER_TEST 0

namespace {

class CornellBoxScene : public nt::test::TestScene {
public:
    const char* name() const override { return "cornell"; }

    void build(core::Pipeline& pipeline) override {
        auto& device = core::Renderer::device();
        auto& stream = core::Renderer::stream();
        auto matPool = pipeline.material();

        //======================================================================
        // Materials
        //======================================================================
        auto whitemat = render::make_conductor();

        // Checkerboard — procedural albedo tiling (see CheckerboardResolver
        // in NewTypeEngine.cpp for the CPU-registered callable variant).
        render::MaterialData checkerMat = render::make_conductor();
        checkerMat.alphacut = 0.f;     // trigger G-Buffer alpha check path
#if RT_RUNTIME
        checkerMat.type = 14u;
#endif
        uint checkerMatIdx = pipeline.addMaterial("boxc", checkerMat);

        // M10 §10.2 divergence-class content (NT_CORNELL_ROUGH_PLASTIC=1):
        // the walls become rough gate-open dielectrics (plastic, ior 1.5,
        // roughness 0.6 ≥ kCheapPhatRoughness) — the eligible ∧ spec-gate-open
        // class the cheap-p̂ target exists for, which the library otherwise
        // lacks entirely (§10.1(b): make_diffuse bakes ior=1 ⇒ spec_gate=0 ⇒
        // full p̂ ≡ cheap target bit-for-bit). Env-gated so the perf-reference
        // cornell baselines (M2/M6/quick-wins) stay valid; default off =
        // the historical bit-identical scene.
        static const bool sRoughPlasticWalls =
            std::getenv("NT_CORNELL_ROUGH_PLASTIC") != nullptr;
        CI_LOG_I("cornell rough-plastic walls gate: "
                 << (sRoughPlasticWalls ? 1 : 0)
                 << " (env '" << (std::getenv("NT_CORNELL_ROUGH_PLASTIC") ? "set" : "unset") << "')");
        auto grayMatIdx = pipeline.addMaterial("gray",
            sRoughPlasticWalls ? render::make_plastic(luisa::make_float3(1.f, 1.f, 1.f), 0.6f)
                               : render::make_diffuse(luisa::make_float3(1.f, 1.f, 1.f)));

        auto redMatIdx = pipeline.addMaterial("red",
            sRoughPlasticWalls ? render::make_plastic(luisa::make_float3(0.8f, 0.1f, 0.1f), 0.6f)
                               : render::make_diffuse(luisa::make_float3(0.8f, 0.1f, 0.1f)));

        auto greenMatIdx = pipeline.addMaterial("green",
            sRoughPlasticWalls ? render::make_plastic(luisa::make_float3(0.1f, 0.8f, 0.1f), 0.6f)
                               : render::make_diffuse(luisa::make_float3(0.1f, 0.8f, 0.1f)));

        _litMatIdx = pipeline.addMaterial("cyan",
            render::make_emissive(luisa::make_float3(10.0f, 10.0f, 10.0f)));

        auto orangeMatIdx = pipeline.addMaterial("orange",
            render::make_emissive(luisa::make_float3(400.0f, 28.0f, 8.0f)));

        render::MaterialTextures textures;
        textures.albedo = render::TextureConverter::loadAsset("textures/streetview.png", device);// , & matPool->stream());
        render::TextureCompressionSettings compression;
        compression.enableCompression = true;

        uint whiteMatIdx;
        if (external_albedo_slot() >= 0) {
            // video player / splash sim output as albedo
            whitemat.albedoTexIdx = static_cast<uint>(external_albedo_slot());
            whiteMatIdx = matPool->createMaterial("custom", whitemat);
        }
        else {
            whiteMatIdx = matPool->createMaterial("custom", whitemat, std::move(textures), compression);
        }

        auto layermat = render::make_clearcoat();
        layermat.meta = .5f;
        auto layerMatIdx = pipeline.addMaterial("layerc", layermat);

        // Material indices used by the optional experimental blocks in
        // NewTypeEngine.cpp (raster features / procedural geometry).
        publish_material("checker", checkerMatIdx);
        publish_material("red", redMatIdx);
        publish_material("green", greenMatIdx);
        publish_material("white", whiteMatIdx);

        //======================================================================
        // Cornell box walls
        //======================================================================
        scene::StaticTransform cubeTransform;
        {
            auto leftMesh = scene::MeshShape::create(device, redMatIdx);
            leftMesh->load_from(ObjLoader(app::loadAsset("models/left.obj")));
            leftMesh->build(stream);
            pipeline.addShape(std::move(leftMesh), &cubeTransform);

            auto rightMesh = scene::MeshShape::create(device, greenMatIdx);
            rightMesh->load_from(ObjLoader(app::loadAsset("models/right.obj")));
            rightMesh->build(stream);
            pipeline.addShape(std::move(rightMesh), &cubeTransform);

            auto backMesh = scene::MeshShape::create(device, grayMatIdx);
            backMesh->load_from(ObjLoader(app::loadAsset("models/box.obj")));
            backMesh->build(stream);
            pipeline.addShape(std::move(backMesh), &cubeTransform);
        }

#if !RASTER_TEST
        //======================================================================
        // Contents
        //======================================================================
        auto sphMatIdx = pipeline.addMaterial("sphere_conductor",
            render::make_conductor_metal(render::MetalPreset::Gold)
        );

#if RT_RUNTIME
                // Glass-blend verification: the center sphere uses the DLL
                // glass_blend_resolver; its world-x band blends glass (left) <->
                // amber diffuse (right) with a static-IGN dithered midband;
                // bsdf_type_override = 3 routes through the PSR glass branch. The
                // resolver tag must be resolved at runtime — registration order is
                // the DLL's ABI, not the scene's business." (drops the "(docs/glass_blend_plan.md)" pointer, "M19:" prefix, the "resolved by name below" narration, and the "Expect: ..." walkthrough derivable from the band description)
        uint sphBlendIdx = ~0u;
        const int glassBlendTag = pipeline.customResolverTag("glass_blend");
        if (glassBlendTag < 0) {
            CI_LOG_W("scene 'cornell': resolver 'glass_blend' not registered "
                     "- skipping material");
        } else {
            render::MaterialData blendMat = render::make_dielectric(
                luisa::make_float3(1.f), 1.5f, 0.f);
            blendMat.type               = static_cast<uint>(glassBlendTag);
            blendMat.bsdf_type_override = 3.f;  // classify as Dielectric for PSR
            blendMat.roughness          = 0.f;
            sphBlendIdx = pipeline.addMaterial("sphere_blend", blendMat);
        }
#endif

        {
            scene::StaticTransform identity;
            auto sphTransform = scene::StaticTransform::create(tolc(glm::translate(vec3(.0f, 0.f, .0f))));
            auto cubeMesh = scene::MeshShape::create(device, whiteMatIdx);
            cubeMesh->set_layer(1, layerMatIdx);
            cubeMesh->load_from(ObjLoader(app::loadAsset("models/obj1.obj")));
            cubeMesh->build(stream);
            pipeline.setShapeName(
                pipeline.addShape(std::move(cubeMesh), &identity), "center");

#if RT_RUNTIME
            auto sphMesh = scene::MeshShape::create(
                device, sphBlendIdx != ~0u ? sphBlendIdx : sphMatIdx);
#else
            auto sphMesh = scene::MeshShape::create(device, sphMatIdx);
#endif
            sphMesh->load_from(ObjLoader(app::loadAsset("models/sphere.obj")));
            sphMesh->build(stream);
            pipeline.setShapeName(
                pipeline.addShape(std::move(sphMesh), sphTransform.get()), "sphere");
        }

        {
            auto sphGlassIdx = pipeline.addMaterial("sphere_glass",
                render::make_dielectric(luisa::make_float3(1.f, 1.f, 1.f))
            );

            auto cubeMesh = scene::MeshShape::create(device, sphGlassIdx);
            cubeMesh->load_from(geom::Cube().size(vec3(.15f)));
            cubeMesh->build(stream);
            _glassTrans = nt::scene::AnimatedTransform::create(tolc(glm::translate(vec3(-.5f, -.4f, 0.f))));
            pipeline.setShapeName(
                pipeline.addShape(std::move(cubeMesh), _glassTrans.get()), "glass_cube");
        }

        {
            auto cubeMesh = scene::MeshShape::create(device, sphMatIdx);
            cubeMesh->load_from(geom::Cube().size(vec3(.35f)));
            cubeMesh->build(stream);
            _occluderTrans = nt::scene::AnimatedTransform::create(tolc(glm::translate(vec3(.0f, 1.f, 1.f))));
            pipeline.setShapeName(
                pipeline.addShape(std::move(cubeMesh), _occluderTrans.get()), "occluder");
        }
#endif

        //======================================================================
        // Ceiling area light
        //======================================================================
        {
            TriMesh whiteLightMesh = ObjLoader(app::loadAsset("models/arealight.obj"));
            auto whiteLight = scene::make_light(device, whiteLightMesh, _litMatIdx);

            auto whiteLightTransform = scene::StaticTransform::create(tolc(glm::scale(glm::vec3(1.5f, 1.f, 1.5f))));
            _litID = pipeline.addLightShape(std::move(whiteLight), whiteLightTransform.get());
            pipeline.setShapeName(_litID, "area_light");
        }
    }

    void update(float time, float, core::Pipeline& pipeline) override {
        if (_occluderTrans)
            _occluderTrans->set_position(vec3(glm::sin(time), 1.f, glm::cos(time)));

        // NT_CORNELL_EDIT_STORM=1 (R2 acceptance, render-pipeline-perf-plan):
        // hard-toggle the area light at ~1.2 Hz. A light EDIT lands
        // frame-wide on converged tiles — the danger case for the atrous
        // tile fast path (a tile flagged converged the frame the light
        // changes must lose its flag within one classify refresh; trailing
        // shows in the --perf-seq capture A/B vs fast-path-off). Uses shape
        // VISIBILITY (triangle_lights re-upload, pdf==0 hidden — the
        // contribution goes to exactly zero) rather than material emission,
        // which the light sampler bakes at build. Default off = no-op.
        static const bool sEditStorm = std::getenv("NT_CORNELL_EDIT_STORM") != nullptr;
        if (sEditStorm && _litID != scene::kInvalidShapeId) {
            const bool lit = (glm::cos(time * 7.5f) > 0.f);
            if (lit != _lightVisible) {
                _lightVisible = lit;
                pipeline.setShapeVisibility(_litID, lit);
            }
        }
    }

private:
    // Animated transforms are polled by the pipeline every frame — they must
    // stay alive for the lifetime of the scene.
    nt::scene::AnimTransPtr _glassTrans, _occluderTrans;
    nt::scene::ShapeId _litID = scene::kInvalidShapeId;
    bool _lightVisible = true;
    uint _litMatIdx;
};

} // anonymous namespace

namespace newtype::test {
ScenePtr createCornellBoxScene() { return std::make_unique<CornellBoxScene>(); }
}
