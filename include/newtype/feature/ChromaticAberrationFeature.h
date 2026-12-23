#pragma once
#include <luisa/luisa-compute.h>
#include "newtype/core/IFeature.h"

namespace newtype::feature {

// Physics-based chromatic aberration on the post-bloom HDR render target.
//
// Models a virtual compound lens whose glass follows the engine's Cauchy/Abbe
// dispersion convention (BSDF.h dispersed_ior_wavelength — the same closed
// form the path tracer uses for dispersive refraction). Each wavelength sees
// a different focal length f(λ) = f_d·(n_d−1)/(n(λ)−1), which produces the
// two physical CA components:
//  - lateral: first-order transverse color — fractional image scale error
//    f(λ)/f_d − 1 applied along the field vector from the optical axis
//    (grows linearly with field height, independent of focus);
//  - axial: longitudinal color — per-wavelength image distance vs the sensor
//    plane, differenced against the d-line so the common defocus (DoF's job)
//    cancels and only the differential fringe remains. Zero-mean around the
//    focus plane, sign-flipped in front of it.
// Object distance per pixel comes from the G-buffer (view-space metric depth).
// A spectral gather (sampleCount taps across 460–630 nm) with bilinear taps
// turns the continuous offset sweep into the color fringe.
class ChromaticAberrationFeature : public core::IFeature {
public:
    using ShaderType = luisa::compute::Shader<2,
        luisa::compute::Image<float>,   // 0: output (renderTarget, in-place via temp)
        luisa::compute::Image<float>,   // 1: input  (temp copy of renderTarget)
        luisa::compute::Image<float>,   // 2: G-buffer depth (R32F, view-space metric)
        float,                          // 3: camera vertical FOV (degrees)
        float,                          // 4: abbe number V (lower = stronger dispersion)
        float,                          // 5: lateral strength multiplier
        float,                          // 6: axial strength multiplier
        float,                          // 7: focus distance (world units)
        float,                          // 8: aperture diameter (m, scales axial fringe)
        luisa::float2,                  // 9: optical axis center (UV)
        luisa::uint                     // 10: spectral sample count
    >;

    [[nodiscard]] core::FeaturePoint point() const override {
        return core::FeaturePoint::AfterGlassTint;
    }
    void onInit(luisa::compute::Device& device) override;
    void onResize(luisa::compute::Device& device, uint width, uint height) override;
    void onExecute(luisa::compute::Stream& stream, const core::FeatureContext& ctx) override;
    void drawUi() override;

    void load(const nlohmann::json& file) override;
    [[nodiscard]] nlohmann::json toJson() const override;

    float  abbe            = 30.0f;    // Abbe number V of the virtual lens (5–100; flint ~30, crown ~60)
    float  lateralStrength = 1.0f;     // artistic multiplier on the lateral component (1 = physical)
    float  axialStrength   = 1.0f;     // artistic multiplier on the axial component (1 = physical)
    float  focusDistance   = 5.0f;     // world-space focus plane (axial CA is zero-mean around it)
    float  aperture        = 0.01f;    // aperture diameter in meters (scales the axial fringe)
    uint   sampleCount     = 6u;       // spectral taps across 460–630 nm (≥1)
    luisa::float2 center {0.5f, 0.5f}; // optical axis in UV; default = screen center

private:
    ShaderType _shader;
    uint _width = 0, _height = 0;
    bool _compiled = false;
};

}
