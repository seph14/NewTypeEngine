#pragma once
#include <luisa/luisa-compute.h>
#include "newtype/core/IFeature.h"

namespace newtype::feature {

// Presentation uber pass (vignette + film grain + quantization dither) on the
// tone-mapped LDR display target, in one dispatch: one BYTE4 read+write per
// pixel, no temp image. Runs after FXAA (register order) so grain sits on the
// AA'd image, and before the gizmo so the editor overlay stays clean of grain.
// The dither add is the last operation before the write — the float→unorm8
// quantization happens at the BYTE4 store itself, so ±0.5/255 is exactly the
// right amplitude to de-band 8-bit gradients.
class PresentationFeature : public core::IFeature {
public:
    using ShaderType = luisa::compute::Shader<2,
        luisa::compute::Image<float>,  // 0: display target (in-place RMW, own pixel only)
        luisa::compute::uint,          // 1: frame index (grain animation)
        float,                         // 2: vignette amount (0=off, 1=full corner darkening)
        float,                         // 3: vignette radius (falloff end, fraction of center→corner)
        float,                         // 4: vignette softness (falloff start = radius*(1-softness))
        float,                         // 5: grain amount
        float                          // 6: dither amount (scale of the 1/255 amplitude)
    >;

    [[nodiscard]] core::FeaturePoint point() const override {
        return core::FeaturePoint::AfterToneMap;
    }
    void onInit(luisa::compute::Device& device) override;
    void onExecute(luisa::compute::Stream& stream, const core::FeatureContext& ctx) override;
    void drawUi() override;

    // Never claim the FXAA tonemap temp route: this pass read-modify-writes
    // the display target in place (Gizmo-proven pattern); claiming the route
    // would leave the display target unwritten on routed frames.
    [[nodiscard]] bool wantsTonemapTempRoute(const core::Pipeline&) const noexcept override {
        return false;
    }

    void load(const nlohmann::json& file) override;
    [[nodiscard]] nlohmann::json toJson() const override;

    // Parameters (defaults: presentation-neutral — only dither on)
    bool  vignetteEnabled  = false;
    float vignetteAmount   = 0.5f;
    float vignetteRadius   = 0.75f;
    float vignetteSoftness = 0.35f; // 0 = hard ring at radius, 1 = falloff from center
    bool  grainEnabled     = false;
    float grainAmount      = 0.25f;
    bool  ditherEnabled    = true;
    float ditherAmount     = 1.0f;

private:
    ShaderType _shader;
    bool _compiled = false;
};

}
