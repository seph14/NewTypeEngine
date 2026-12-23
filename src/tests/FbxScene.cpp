//==============================================================================
// FbxScene — renders an FBXImporter conversion (src/tests/FbxScene.cpp)
//
// Loads `assets/fbx/model.json` produced by the external FBXImporter tool
// (D:\Projects\FBXImporter):
//
//   FBXImporter.exe --input model.fbx --out <engine>/assets/fbx
//
// (rename the resulting model.json accordingly, or name the FBX "model.fbx").
// Both conversion modes work: merge-by-material (baked transforms) and
// --hierarchy (the node transform chain is rebuilt and owned here).
// The first FBX camera record is applied via applyCamera() unless the
// artist's assets/scene.json overrides it.
//==============================================================================

#include "cinder/Log.h"
#include "cinder/app/App.h"

#include "TestScenes.h"
#include "newtype/core/Pipeline.h"
#include "newtype/scene/ModelLoader.h"
#include "newtype/util/Camera.h"

namespace {

namespace fs = std::filesystem;

class FbxScene : public newtype::test::TestScene {
public:
    const char* name() const override { return "fbx"; }

    void build(newtype::core::Pipeline& pipeline) override {
        // Import-agnostic: GLTFImporter writes scene.json, FBXImporter writes
        // model.json. Try each candidate in turn (getAssetPath returns an
        // empty path for missing files — always check it before exists()).
        static const char* kModelCandidates[] = {
            "gltf/rx-78nt-1_gundam_alex/scene_imported/scene.json",
            "gltf/rx-78nt-1_gundam_alex/scene_imported/model.json",
            "fbx/model.json",
        };
        for (const char* candidate : kModelCandidates) {
            auto path = ci::app::getAssetPath(candidate);
            if (!path.empty() && fs::exists(path)) {
                _modelJson = std::move(path);
                break;
            }
        }
        if (_modelJson.empty()) {
            CI_LOG_E("--scene fbx: no imported model found (looked for "
                "scene.json / model.json under "
                "gltf/rx-78nt-1_gundam_alex/scene_imported, and fbx/model.json). "
                "Convert one with GLTFImporter.exe / FBXImporter.exe");
            return;
        }
        CI_LOG_I("--scene fbx: loading '" << _modelJson.string() << "'");
        newtype::scene::ModelLoader::load(pipeline, _modelJson,
            /*camera=*/nullptr, &_nodeTransforms);
    }

    void applyCamera(newtype::util::Camera& camera) override {
        if (fs::exists(_modelJson))
            newtype::scene::ModelLoader::applyFirstCamera(_modelJson, camera);
    }

private:
    fs::path _modelJson;
    std::vector<newtype::scene::StaticTransPtr> _nodeTransforms;   // owns hierarchy nodes
};

}

namespace newtype::test {
ScenePtr createFbxScene() { return std::make_unique<FbxScene>(); }
}
