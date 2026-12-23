#include "newtype/render/BSDF.h"
#include "newtype/render/Sampling.h"
#include "newtype/core/Config.h"
#include <luisa/dsl/sugar.h>

namespace newtype::render {

using namespace luisa;
using namespace luisa::compute;

//==============================================================================
// Fresnel Terms
//==============================================================================

Float fresnel_schlick(Expr<float> R0, Expr<float> cos_theta) noexcept {
    static Callable impl = [](Float R0, Float cos_theta) noexcept {
        auto pow5 = [](auto&& v) { return sqr(sqr(v)) * v; };
        return R0 + (1.0f - R0) * pow5(max(1.0f - cos_theta, 0.0f));
    };
    return impl(R0, cos_theta);
}

Float fresnel_dielectric(Expr<float> cos_theta_i, Expr<float> eta_i, Expr<float> eta_t) noexcept {
    static Callable impl = [](Float cos_theta_i, Float eta_i, Float eta_t) noexcept {
        auto cos_i = clamp(cos_theta_i, -1.0f, 1.0f);
        auto entering = cos_i > 0.0f;
        auto eta_i_actual = ite(entering, eta_i, eta_t);
        auto eta_t_actual = ite(entering, eta_t, eta_i);
        cos_i = abs(cos_i);

        auto sin_i = sqrt(max(0.0f, 1.0f - sqr(cos_i)));
        auto sin_t = eta_i_actual / eta_t_actual * sin_i;
        auto cos_t = sqrt(max(0.0f, 1.0f - sqr(sin_t)));

        auto R_parl = (eta_t_actual * cos_i - eta_i_actual * cos_t) /
                      (eta_t_actual * cos_i + eta_i_actual * cos_t);
        auto R_perp = (eta_i_actual * cos_i - eta_t_actual * cos_t) /
                      (eta_i_actual * cos_i + eta_t_actual * cos_t);

        return ite(sin_t < 1.0f, (R_parl * R_parl + R_perp * R_perp) * 0.5f, 1.0f);
    };
    return impl(cos_theta_i, eta_i, eta_t);
}

/// P27e: fresnel_dielectric specialized to what every BSDF.cpp call site
/// satisfies — eta_i = 1 (entering from air) and an absolute cosine. Drops
/// the entering test, the two ite-selects, the clamp and the abs; the op
/// sequence for the surviving path is unchanged (same divides, same
/// association), so entering values are bit-identical. The shared Callable
/// stays for the genuinely two-sided callers (PassDI, PipelineInit, Shading).
[[nodiscard]] inline Float fresnel_dielectric_entering_from_air(
    Expr<float> abs_cos_theta_i, Expr<float> eta_t) noexcept {
    static Callable impl = [](Float cos_i, Float eta_t) noexcept {
        auto sin_i = sqrt(max(0.0f, 1.0f - sqr(cos_i)));
        auto sin_t = 1.0f / eta_t * sin_i;
        auto cos_t = sqrt(max(0.0f, 1.0f - sqr(sin_t)));

        auto R_parl = (eta_t * cos_i - cos_t) / (eta_t * cos_i + cos_t);
        auto R_perp = (cos_i - eta_t * cos_t) / (cos_i + eta_t * cos_t);

        return ite(sin_t < 1.0f, (R_parl * R_parl + R_perp * R_perp) * 0.5f, 1.0f);
    };
    return impl(abs_cos_theta_i, eta_t);
}

//==============================================================================
// GGX Microfacet Distribution
//==============================================================================

Float3 eval_thin_film_iridescence(
    Expr<float> cos_theta_d,
    Expr<float> thin_film_ior,
    Expr<float> thickness) noexcept {
    static Callable impl = [](Float cos_theta_d, Float thin_film_ior, Float thickness) noexcept {
        auto pow5 = [](auto&& v) { return sqr(sqr(v)) * v; };

        // Snell's law: transmitted angle inside film
        Float sin2_t = (1.0f - cos_theta_d * cos_theta_d) /
                       (thin_film_ior * thin_film_ior);
        Float cos_theta_t = sqrt(max(1.0f - sin2_t, 0.0f));

        // Schlick Fresnel at air->film (R12) and film->substrate (R23)
        Float R0 = sqr((thin_film_ior - 1.0f) / (thin_film_ior + 1.0f));
        Float R12 = R0 + (1.0f - R0) * pow5(max(1.0f - cos_theta_d, 0.0f));
        Float R23 = R0 + (1.0f - R0) * pow5(max(1.0f - cos_theta_t, 0.0f));

        // Optical path difference (nm): 2 * n_film * d * cos(theta_t)
        Float opd = 2.0f * thin_film_ior * thickness * cos_theta_t;

        // Phase for 3 wavelengths: R=630nm, G=530nm, B=460nm
        Float3 phase = 2.0f * 3.14159265359f * opd /
                       make_float3(630.0f, 530.0f, 460.0f);

        // Airy reflectance:
        // R = (R12 + R23 + 2*sqrt(R12*R23)*cos(phase))
        //   / (1 + R12*R23 + 2*sqrt(R12*R23)*cos(phase))
        Float sqrt_R12_R23 = sqrt(max(R12 * R23, 1e-10f));
        Float3 cos_phase = cos(phase);
        Float3 numer = make_float3(R12 + R23) + 2.0f * sqrt_R12_R23 * cos_phase;
        Float3 denom = make_float3(1.0f + R12 * R23) + 2.0f * sqrt_R12_R23 * cos_phase;

        return numer / max(denom, make_float3(1e-6f));
    };
    return impl(cos_theta_d, thin_film_ior, thickness);
}

#if NT_ENABLE_BELCOUR_IRIDESCENCE

//==============================================================================
// Thin-Film Iridescence — Belcour & Barla 2017
// (port of the KHR_materials_iridescence reference implementation)
//==============================================================================

// Gaussian fit of the CIE XYZ color matching functions. Maps an optical path
// difference (nm) plus phase shift to a linear Rec.709 RGB sensitivity — the
// analytic spectral integration kernel of the thin-film model.
Float3 eval_iridescence_sensitivity(Expr<float> opd, Expr<float3> shift) noexcept {
    static Callable impl = [](Float opd, Float3 shift) noexcept {
        constexpr float kPi = 3.14159265359f;
        Float phase = 2.0f * kPi * opd * 1.0e-9f;

        Float3 val = make_float3(5.4856e-13f, 4.4201e-13f, 5.2481e-13f);
        Float3 pos = make_float3(1.6810e+06f, 1.7953e+06f, 2.2084e+06f);
        Float3 var = make_float3(4.3278e+09f, 9.3046e+09f, 6.6121e+09f);

        Float3 xyz = val * sqrt(make_float3(2.0f * kPi) * var)
                   * cos(pos * phase + shift)
                   * exp(-sqr(make_float3(phase)) * var);
        // Extra Gaussian correcting the x-bar double lobe
        xyz.x += 9.7470e-14f * sqrt(2.0f * kPi * 4.5282e+09f)
               * cos(2.2399e+06f * phase + shift.x)
               * exp(-4.5282e+09f * sqr(phase));
        xyz /= 1.0685e-7f;

        // XYZ -> linear Rec.709
        return make_float3(
            dot(make_float3( 3.2404542f, -1.5371385f, -0.4985314f), xyz),
            dot(make_float3(-0.9692660f,  1.8760108f,  0.0415560f), xyz),
            dot(make_float3( 0.0556434f, -0.2040259f,  1.0572252f), xyz));
    };
    return impl(opd, shift);
}

Float3 eval_iridescence_fresnel(
    Expr<float> cos_theta1,
    Expr<float> outside_ior,
    Expr<float> film_ior,
    Expr<float> thickness_nm,
    Expr<luisa::float3> base_f0) noexcept {
    static Callable impl = [](Float cos_theta1, Float outside_ior, Float film_ior,
                              Float thickness_nm, Float3 base_f0) noexcept {
        constexpr float kPi = 3.14159265359f;
        auto pow5 = [](auto&& v) { return sqr(sqr(v)) * v; };

        // Snell into the film
        Float sin2_theta2 = sqr(outside_ior / film_ior) * max(1.0f - sqr(cos_theta1), 0.0f);
        Float cos_theta2  = sqrt(max(1.0f - sin2_theta2, 0.0f));

        // First interface (outside -> film), scalar Schlick
        Float R0_12 = sqr((film_ior - outside_ior) / (film_ior + outside_ior));
        Float R12   = R0_12 + (1.0f - R0_12) * pow5(max(1.0f - cos_theta1, 0.0f));
        Float T121  = 1.0f - R12;

        // Second interface (film -> substrate): recover the substrate IOR from
        // the base F0 (+ guard against F0 == 1), then Schlick per channel.
        // This is what makes the model substrate-aware: a film over gold and a
        // film over black plastic now interfere differently.
        Float3 sqrt_f0 = sqrt(base_f0 + 1e-4f);
        Float3 base_ior = (make_float3(1.0f) + sqrt_f0) / (make_float3(1.0f) - sqrt_f0);
        Float3 R0_23 = sqr((base_ior - film_ior) / (base_ior + film_ior));
        Float3 R23   = R0_23 + (make_float3(1.0f) - R0_23) * pow5(max(1.0f - cos_theta2, 0.0f));

        // Phase flips: half-cycle loss when crossing into an optically denser medium
        Float  phi12 = ite(film_ior < outside_ior, kPi, 0.0f);
        Float  phi21 = kPi - phi12;
        Float3 phi23 = ite(base_ior < film_ior, make_float3(kPi), make_float3(0.0f));
        Float3 phi   = make_float3(phi21) + phi23;

        Float opd = 2.0f * film_ior * thickness_nm * cos_theta2;

        // Analytic spectral integration: DC term (m = 0) + two Dirac pairs
        Float3 R123 = clamp(R12 * R23, make_float3(1e-5f), make_float3(0.9999f));
        Float3 r123 = sqrt(R123);
        Float3 Rs   = sqr(T121) * R23 / (make_float3(1.0f) - R123);

        Float3 I  = R12 + Rs;    // m = 0
        Float3 Cm = Rs - T121;
        Cm *= r123;              // m = 1
        I += Cm * 2.0f * eval_iridescence_sensitivity(opd, phi);
        Cm *= r123;              // m = 2
        I += Cm * 2.0f * eval_iridescence_sensitivity(2.0f * opd, 2.0f * phi);

        Float3 F = max(I, make_float3(0.0f));
        return ite(sin2_theta2 > 1.0f, make_float3(1.0f), F);   // TIR -> white
    };
    return impl(cos_theta1, outside_ior, film_ior, thickness_nm, base_f0);
}

#endif

Float3 fresnel_conductor(
    Expr<float> c_i, Expr<float3> eta_in, Expr<float3> k_in) noexcept {
    static Callable impl = [](Float c_i, Float3 eta, Float3 k) noexcept {
        // P27f: algebraic closed form over N = eta + i*k — the complex-step
        // chain expanded into one |N^2 - sin^2| sqrt and the a/b sqrt pair.
        // With P = Re(N^2), Q = Im(N^2), w = sqrt(N^2 - sin^2) = a + i*b:
        //   R_perp = |(c - w) / (c + w)|^2
        //   R_parl = |(N^2*c - w) / (N^2*c + w)|^2,  F = (R_perp + R_parl)/2
        // ULP-class vs the complex form (harness rows within a few ULP).
        Float  cos_i = clamp(c_i, 0.0f, 1.0f);
        Float3 P = sqr(eta) - sqr(k);
        Float3 Q = 2.0f * eta * k;
        Float  sin2 = max(1.0f - sqr(cos_i), 0.0f);
        Float3 A = P - sin2;
        Float3 M = sqrt(sqr(A) + sqr(Q));
        Float3 a = sqrt(max(0.5f * (M + A), 0.0f));
        Float3 b = sqrt(max(0.5f * (M - A), 0.0f));

        // R_perp = |(c - a - i*b) / (c + a + i*b)|^2
        Float3 rq_re = cos_i - a;
        Float3 rq_im = -b;
        Float3 dq_re = cos_i + a;
        Float3 dq_im = b;
        Float3 rq = (sqr(rq_re) + sqr(rq_im)) / (sqr(dq_re) + sqr(dq_im));
        // R_parl = |((P + i*Q)*c - w) / ((P + i*Q)*c + w)|^2
        Float3 ec_re = P * cos_i;
        Float3 ec_im = Q * cos_i;
        Float3 np_re = ec_re - a;
        Float3 np_im = ec_im - b;
        Float3 dp_re = ec_re + a;
        Float3 dp_im = ec_im + b;
        Float3 rp = (sqr(np_re) + sqr(np_im)) / (sqr(dp_re) + sqr(dp_im));

        return 0.5f * (rq + rp);
    };
    return impl(c_i, eta_in, k_in);
}

Float ggx_distribution(Expr<float3> wh, Expr<float2> alpha) noexcept {
    static Callable impl = [](Float3 wh, Float2 alpha) noexcept {
        
        auto ax2 = sqr(alpha.x);
        auto ay2 = sqr(alpha.y);
        auto T = sqr(wh.z) * ax2 * ay2 + sqr(wh.x) * ay2 + sqr(wh.y) * ax2;
        auto axy = alpha.x * alpha.y;
        auto d = sqr(axy) * axy / (pi * sqr(T));
        return ite(sqr(wh.z) * 1e30f < 1.0f - sqr(wh.z), 0.0f, d);
    };
    return impl(wh, alpha);
}

Float ggx_lambda(Expr<float3> w, Expr<float2> alpha) noexcept {
    static Callable impl = [](Float3 w, Float2 alpha) noexcept {
        
        auto A = sqr(alpha.x) * sqr(w.x) + sqr(alpha.y) * sqr(w.y);
        return (-1.0f + sqrt(1.0f + A / sqr(w.z))) * 0.5f;
    };
    return impl(w, alpha);
}

Float ggx_G1(Expr<float3> w, Expr<float2> alpha) noexcept {
    return 1.0f / (1.0f + ggx_lambda(w, alpha));
}

Float ggx_G(Expr<float3> wo, Expr<float3> wi, Expr<float2> alpha) noexcept {
    return 1.0f / (1.0f + ggx_lambda(wo, alpha) + ggx_lambda(wi, alpha));
}

// ---- P27j (SM-3): isotropic GGX in the WORLD frame ----
// The scalar-alpha lobes (Clearcoat / ThinDielectric / MicrofacetTransmission)
// splat one alpha and never need an azimuth: D and Smith lambda collapse to
// NoH / NoW dot products (the SheenBSDF shape), deleting the basis build and
// the two transposed mat-vec products per evaluate/pdf. The local-frame
// identities wh.z == NoH, w.x^2 + w.y^2 == 1 - NoW^2 hold on the unit
// sphere; the reassociation is ULP-class, not bit-exact.
Float ggx_lambda_iso_world(Expr<float> NoW, Expr<float> alpha) noexcept {
    static Callable impl = [](Float NoW, Float alpha) noexcept {
        auto a2 = sqr(alpha);
        auto A = a2 * (1.0f - sqr(NoW));
        return (-1.0f + sqrt(1.0f + A / sqr(NoW))) * 0.5f;
    };
    return impl(NoW, alpha);
}

Float ggx_G1_iso_world(Expr<float> NoW, Expr<float> alpha) noexcept {
    return 1.0f / (1.0f + ggx_lambda_iso_world(NoW, alpha));
}

Float ggx_G_iso_world(
    Expr<float> NoV, Expr<float> NoL, Expr<float> alpha) noexcept {
    return 1.0f / (1.0f + ggx_lambda_iso_world(NoV, alpha)
                       + ggx_lambda_iso_world(NoL, alpha));
}

Float ggx_distribution_iso_world(Expr<float> NoH, Expr<float> alpha) noexcept {
    // Same op shape as ggx_distribution's splatted path (ax2 = ay2 = a2,
    // axy = a2) with wh.x^2 + wh.y^2 folded to 1 - NoH^2; the grazing guard
    // keeps its local-frame form.
    static Callable impl = [](Float NoH, Float alpha) noexcept {
        auto a2 = sqr(alpha);
        auto T = sqr(NoH) * a2 * a2 + (1.0f - sqr(NoH)) * a2;
        auto d = sqr(a2) * a2 / (pi * sqr(T));
        return ite(sqr(NoH) * 1e30f < 1.0f - sqr(NoH), 0.0f, d);
    };
    return impl(NoH, alpha);
}

Float ggx_pdf_iso_world(
    Expr<float> NoV, Expr<float> NoH, Expr<float> dot_wo_wh,
    Expr<float> alpha) noexcept {
    return ggx_distribution_iso_world(NoH, alpha)
         * ggx_G1_iso_world(NoV, alpha)
         * abs(dot_wo_wh) / NoV;
}

Float3 sample_ggx_wh(Expr<float3> wo, Expr<float2> alpha, Expr<float2> u) noexcept {
    static Callable impl = [](Float3 wo, Float2 alpha, Float2 u) noexcept {
        auto wo_stretched = normalize(make_float3(
            alpha.x * wo.x, alpha.y * wo.y, wo.z));

        // Sample P22_{wi}(slope_x, slope_y)
        auto cos_theta = wo_stretched.z;
        auto slope = def(make_float2());

        $if(cos_theta > (1.0f - 1e-6f)) {
            // Special case: normal incidence
            auto r = sqrt(u.x / (1.0f - u.x));
            auto phi = 2.0f * pi * u.y;
            slope = r * make_float2(cos(phi), sin(phi));
        }
        $else {
            auto sin_theta = sqrt(max(0.0f, 1.0f - sqr(cos_theta)));
            auto tan_theta = sin_theta / cos_theta;
            auto a = 1.0f / tan_theta;
            auto G1 = 2.0f / (1.0f + sqrt(1.0f + 1.0f / sqr(a)));

            auto A = 2.0f * u.x / G1 - 1.0f;
            auto tmp = min(1.0f / (sqr(A) - 1.0f), 1e10f);
            auto B = tan_theta;
            auto D = sqrt(max(sqr(B * tmp) - (sqr(A) - sqr(B)) * tmp, 0.0f));
            auto slope_x_1 = B * tmp - D;
            auto slope_x_2 = B * tmp + D;
            auto slope_x = ite(
                (A < 0.0f) | (slope_x_2 * tan_theta > 1.0f),
                slope_x_1, slope_x_2);

            auto S = ite(u.y > 0.5f, 1.0f, -1.0f);
            auto U2 = ite(u.y > 0.5f, 2.0f * (u.y - 0.5f), 2.0f * (0.5f - u.y));
            auto z = (U2 * (U2 * (U2 * 0.27385f - 0.73369f) + 0.46341f)) /
                     (U2 * (U2 * (U2 * 0.093073f + 0.309420f) - 1.000000f) + 0.597999f);
            auto slope_y = S * z * sqrt(1.0f + sqr(slope_x));
            slope = make_float2(slope_x, slope_y);
        };

        // P27d: the rotation's cos/sin are the normalized xy of
        // wo_stretched (SM-5) — no atan2/sincos. The $else arm guarantees
        // x^2+y^2 > 0; the ite keeps exact normal incidence (x = y = 0) on
        // today's atan2(0,0) -> (cos 1, sin 0) pass-through.
        Float2 wo_xy = make_float2(wo_stretched.x, wo_stretched.y);
        Float xy_len2 = dot(wo_xy, wo_xy);
        Float inv_r = rsqrt(xy_len2);
        Float cos_phi = ite(xy_len2 > 0.0f, wo_xy.x * inv_r, 1.0f);
        Float sin_phi = ite(xy_len2 > 0.0f, wo_xy.y * inv_r, 0.0f);
        slope = make_float2(
            cos_phi * slope.x - sin_phi * slope.y,
            sin_phi * slope.x + cos_phi * slope.y);
        slope = alpha * slope;

        return normalize(make_float3(-slope, 1.0f));
    };
    return impl(wo, alpha, u);
}

Float ggx_pdf(Expr<float3> wo, Expr<float3> wh, Expr<float2> alpha) noexcept {
    return ggx_distribution(wh, alpha) * ggx_G1(wo, alpha) *
           abs_dot(wo, wh) / abs_cos_theta(wo);
}

//==============================================================================
// Kulla-Conty Multiple-Scattering Energy Compensation (NT_ENABLE_MS_GGX)
//==============================================================================
#if NT_ENABLE_MS_GGX

namespace {

// Local-struct Float arrays follow the LobeList pattern (Lobe.h) — host-side
// C-style arrays of Var<T> misbehave, plain Float members with compile-time
// indices are the proven layout.
struct MSFitBasis {
    static constexpr uint kN = 7u;
    Float t[kN];
};


constexpr float kMSChebCoeffs[7][7] = {
    { +0.1822246f, +0.2372415f, +0.0595624f, -0.0026065f, -0.0101111f, +0.0014082f, +0.0019110f },
    { +0.0874631f, +0.1648525f, +0.0658129f, -0.0170852f, -0.0050772f, -0.0037959f, +0.0024035f },
    { -0.0378095f, -0.0593319f, -0.0009097f, +0.0121639f, -0.0135601f, +0.0037665f, +0.0037637f },
    { +0.0163236f, +0.0216826f, -0.0063927f, +0.0008143f, +0.0100183f, -0.0093410f, +0.0000332f },
    { -0.0073146f, -0.0081628f, +0.0049467f, -0.0035710f, -0.0040303f, +0.0076933f, -0.0041857f },
    { +0.0025082f, +0.0023050f, -0.0025235f, +0.0021471f, +0.0012351f, -0.0039253f, +0.0031632f },
    { -0.0012487f, -0.0003251f, +0.0031632f, -0.0024450f, +0.0005353f, +0.0017418f, -0.0069061f },
};

}

Float ggx_directional_albedo_fit(Expr<float> mu_in, Expr<float> alpha_in) noexcept {
    constexpr float kRMin = 0.03f;
    constexpr float kRMax = 1.0f;

    Float r = sqrt(clamp(alpha_in, kRMin * kRMin, kRMax * kRMax));
    Float u = 2.0f * clamp(mu_in, 0.0f, 1.0f) - 1.0f;
    Float v = 2.0f * (r - kRMin) / (kRMax - kRMin) - 1.0f;

    MSFitBasis bu, bv;
    bu.t[0] = 1.0f;
    bu.t[1] = u;
    bv.t[0] = 1.0f;
    bv.t[1] = v;
    for (uint k = 2u; k < MSFitBasis::kN; ++k) {
        bu.t[k] = 2.0f * u * bu.t[k - 1u] - bu.t[k - 2u];
        bv.t[k] = 2.0f * v * bv.t[k - 1u] - bv.t[k - 2u];
    }

    Float g = def(0.0f);
    for (uint i = 0u; i < MSFitBasis::kN; ++i) {
        for (uint j = 0u; j < MSFitBasis::kN; ++j) {
            g += kMSChebCoeffs[i][j] * bu.t[i] * bv.t[j];
        }
    }
    return clamp(1.0f - g, 0.0f, 1.0f);
}

Float ggx_avg_albedo_fit(Expr<float> alpha_in) noexcept {
    // Deg-5 polynomial in alpha, tools/ms_ggx_fit.py [3]. Max abs err 8e-4.
    Float a = clamp(alpha_in, 0.0f, 1.0f);
    Float ev = 1.13749187f * a * a * a * a * a
             - 3.46793205f * a * a * a * a
             + 4.28363453f * a * a * a
             - 2.47468621f * a * a
             - 0.07002561f * a
             + 0.99994954f;
    return clamp(ev, 0.0f, 1.0f);
}

Float3 schlick_f_avg(Expr<float3> F0) noexcept {
    return F0 + (1.0f - F0) * (1.0f / 21.0f);
}

#endif

//==============================================================================
// Lambertian BSDF
//==============================================================================

Float3 LambertianBSDF::evaluate(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    // Local z-component of an orthonormal-basis transform is dot(v, normal),
    // so the hemisphere test needs no basis at all.
    return ite(dot(wo, normal) * dot(wi, normal) > 0.0f,
        albedo * inv_pi, make_float3(0.0f));
}

template<bool WantPdf>
Float3 LambertianBSDF::sample(
    Expr<float3> wo,
    Expr<float3> normal,
    Expr<float2> u,
    Float& out_pdf) const noexcept {

    Float3 wi_local = sample_cosine_hemisphere(u);

    wi_local.z *= sign(dot(wo, normal));

    Float3x3 tnb = make_orthonormal_basis(normal);
    Float3 wi = tnb * wi_local;

    if constexpr (WantPdf) {
        
        out_pdf = ite(dot(wo, normal) * wi_local.z > 0.0f,
            abs(wi_local.z) * inv_pi, 0.0f);
    }
    return wi;
}

Float LambertianBSDF::pdf(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    return ite(dot(wo, normal) * dot(wi, normal) > 0.0f,
        abs(dot(wi, normal)) * inv_pi, 0.0f);
}

//==============================================================================
// Microfacet BSDF
//==============================================================================

Float3 MicrofacetBSDF::evaluate(
    Expr<float3> wo,
    Expr<float3> wi) const noexcept {

    Float3 result = def(make_float3(0.0f));

    Float3 wo_local = transpose(tnb) * wo;
    Float3 wi_local = transpose(tnb) * wi;

    $if(same_hemisphere(wo_local, wi_local)) {
        Float3 wh = normalize(wo_local + wi_local);

        Float3 F = def(make_float3(0.0f));
        $if(metallic > 0.5f) {
            // k != 0 is the per-material sentinel for complex-IOR mode. Legacy
            // conductors (k=0) fall through to Schlick; the FrComplex math would
            // divide by zero in sq_mag2 if entered with eta=k=0.
            Bool use_complex = any(conductor_k != 0.0f);
            $if(use_complex) {
                // Complex-IOR Fresnel — attenuation holds eta_re (overloaded storage)
                Float cos_wh = abs_dot(wi_local, wh);
                F = fresnel_conductor(cos_wh, conductor_eta, conductor_k);
            }
            $else {
                auto pow5 = [](auto&& v) { return sqr(sqr(v)) * v; };
                Float3 one_minus_cos5 = make_float3(pow5(max(1.0f - abs_dot(wi_local, wh), 0.0f)));
                F = albedo + (1.0f - albedo) * one_minus_cos5;
            };
        }
        $else {
            F = make_float3(fresnel_dielectric_entering_from_air(abs_dot(wi_local, wh), ior));
        };

        $if(iridescence > 0.0f & iridescence_thickness > 0.0f) {
            // P27g: the substrate F0 feeds only this block — compute it here
            // instead of on every evaluate (same expressions, same inputs;
            // the branch predicates re-evaluate identically).
            Float3 base_f0 = def(make_float3(0.04f));
            $if(metallic > 0.5f) {
                Bool use_complex = any(conductor_k != 0.0f);
                $if(use_complex) {
                    // base_f0 = |(eta + ik) - 1|^2 / |(eta + ik) + 1|^2 per channel
                    base_f0 = (sqr(conductor_eta - 1.0f) + sqr(conductor_k)) /
                              (sqr(conductor_eta + 1.0f) + sqr(conductor_k));
                }
                $else {
                    base_f0 = albedo;
                };
            }
            $else {
                base_f0 = make_float3(sqr((ior - 1.0f) / (ior + 1.0f)));
            };
            Float cos_theta_d = abs_dot(wi_local, wh);
#if NT_ENABLE_BELCOUR_IRIDESCENCE
            // Belcour-Barla 2017 (KHR reference): substrate-aware two-interface
            // thin film, analytically integrated to RGB via Gaussian-fit CIE curves.
            Float3 F_thin = eval_iridescence_fresnel(
                cos_theta_d, 1.0f, iridescence_ior, iridescence_thickness, base_f0);
#else
            Float3 F_thin = eval_thin_film_iridescence(
                cos_theta_d, iridescence_ior, iridescence_thickness);
#endif
            F = F * (1.0f - iridescence) + F_thin * iridescence;
        };

        Float D = ggx_distribution(wh, alpha);
        Float G = ggx_G(wo_local, wi_local, alpha);

        // For metals: albedo is already baked into F (as F0), so no separate multiply.
        // For dielectrics: F is scalar white — no albedo tint on specular reflection.
        // Kulla-Conty f_ms is NOT added here — it lives in MaterialBSDF's spec
        // blocks using the resolve_surface-hoisted invariants (docs/ms_ggx_compensation.md).
        result = F * D * G / (4.0f * abs_cos_theta(wo_local) * abs_cos_theta(wi_local));
    };

    return result;
}

template<bool WantPdf>
Float3 MicrofacetBSDF::sample(
    Expr<float3> wo,
    Expr<float2> u,
    Float& out_pdf) const noexcept {

    Float3 wo_local = transpose(tnb) * wo;

    Float3 wh_local = sample_ggx_wh(wo_local, alpha, u);
    Float3 wi_local = reflect(-wo_local, wh_local);

    Float3 wi = tnb * wi_local;

    if constexpr (WantPdf) {
        
        out_pdf = ite(wi_local.z * wo_local.z > 0.0f,
            ggx_distribution(wh_local, alpha) * ggx_G1(wo_local, alpha)
                / (4.0f * abs_cos_theta(wo_local)),
            0.0f);
    }
    return wi;
}

Float MicrofacetBSDF::pdf(
    Expr<float3> wo,
    Expr<float3> wi) const noexcept {

    Float3 wo_local = transpose(tnb) * wo;
    Float3 wi_local = transpose(tnb) * wi;

    Float p = def(0.0f);

    $if(same_hemisphere(wo_local, wi_local)) {
        
        Float3 wh = normalize(wo_local + wi_local);
        p = ggx_distribution(wh, alpha) * ggx_G1(wo_local, alpha)
            / (4.0f * abs_cos_theta(wo_local));
    };

    return p;
}

//==============================================================================
// Sheen BSDF (Charlie distribution, KHR_materials_sheen)
//==============================================================================

// Smith lambda for the Charlie distribution — rational fit from Conty Estevez
// & Kulla, "Production Friendly Microfacet Sheen BRDF" (SIGGRAPH 2017), as
// codified in the KHR_materials_sheen reference implementation. Valid for
// |cos| < 0.5; mirrored beyond via the extrapolation exp(2*l(0.5) - l(1-x)).
static Float charlie_lambda(Expr<float> cos_theta, Expr<float> alpha) noexcept {
    static Callable impl = [](Float cos_theta, Float alpha) noexcept {
        Float a_cos = abs(cos_theta);
        Float t = (1.0f - alpha) * (1.0f - alpha);
        Float a = lerp(21.5473f, 25.3245f, t);
        Float b = lerp(3.82987f, 3.32435f, t);
        Float c = lerp(0.19823f, 0.16801f, t);
        Float d = lerp(-1.97760f, -1.27393f, t);
        Float e = lerp(-4.32054f, -4.85967f, t);
        auto l = [&](Float x) noexcept { return a / (1.0f + b * pow(x, c)) + d * x + e; };
        // P27c: the ite evaluated both arms (three l() calls, each a pow
        // and a division, and two exp) for one result; $if/$else runs the
        // taken arm only. Each domain keeps its exact expression.
        Float lm = def(0.0f);
        $if(a_cos < 0.5f) {
            lm = exp(l(a_cos));
        } $else {
            lm = exp(2.0f * l(0.5f) - l(1.0f - a_cos));
        };
        return lm;
    };
    return impl(cos_theta, alpha);
}

Float3 SheenBSDF::evaluate(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    Float3 result = def(make_float3(0.0f));

    // wh / NoH and the NoV/NoL cosines are frame-invariant — evaluate
    // entirely in world space.
    $if(dot(wo, normal) * dot(wi, normal) > 0.0f) {
        Float3 wh = normalize(wo + wi);
        Float NoH = dot(normal, wh);
        Float NoV = abs(dot(wo, normal));
        Float NoL = abs(dot(wi, normal));

        Float alpha = max(roughness * roughness, 1e-3f);
        Float inv_alpha = 1.0f / alpha;

        // Charlie distribution: (2 + inv_alpha)/(2*pi) * sin(theta_h)^inv_alpha
        Float sin2_h = max(1.0f - NoH * NoH, 0.0f);
        Float D = (2.0f + inv_alpha) * pow(sin2_h, inv_alpha * 0.5f) / (2.0f * pi);

        Float G = 1.0f / (1.0f + charlie_lambda(NoV, alpha) + charlie_lambda(NoL, alpha));

        Float3 sheen_color = make_float3(1.0f) * (1.0f - sheen_tint) + albedo * sheen_tint;
        result = sheen_strength * D * G / max(4.0f * NoV * NoL, 1e-6f) * sheen_color;
    };

    return result;
}

template<bool WantPdf>
Float3 SheenBSDF::sample(
    Expr<float3> wo,
    Expr<float3> normal,
    Expr<float2> u,
    Float& out_pdf) const noexcept {

    // Cosine-weighted hemisphere — the Charlie lobe is broad, so cosine
    // sampling is a close (and cheapest) match. Mirrors LambertianBSDF::sample.
    Float3 wi_local = sample_cosine_hemisphere(u);
    wi_local.z *= sign(dot(wo, normal));

    Float3x3 tnb = make_orthonormal_basis(normal);
    Float3 wi = tnb * wi_local;

    if constexpr (WantPdf) {
        
        out_pdf = ite(dot(wo, normal) * wi_local.z > 0.0f,
            abs(wi_local.z) * inv_pi, 0.0f);
    }
    return wi;
}

Float SheenBSDF::pdf(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    return ite(dot(wo, normal) * dot(wi, normal) > 0.0f,
        abs(dot(wi, normal)) * inv_pi, 0.0f);
}

//==============================================================================
// Clearcoat BSDF (Disney Principled)
//==============================================================================

Float3 ClearcoatBSDF::evaluate(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    Float3 result = def(make_float3(0.0f));

    // P27j: world-frame iso path — no basis, no transposed products.
    Float NoV = abs(dot(wo, normal));
    Float NoL = abs(dot(wi, normal));

    $if(dot(wo, normal) * dot(wi, normal) > 0.0f) {
        Float3 wh = normalize(wo + wi);
        Float cos_theta_d = abs(dot(wi, wh));

        // Roughness from gloss: gloss=0 → roughness=0.1, gloss=1 → roughness=0.001
        Float roughness_cc = 0.1f - 0.099f * clearcoat_gloss;
        Float2 alpha_cc = roughness_to_alpha(make_float2(roughness_cc));

        Float R0 = sqr((coat_ior - 1.0f) / (coat_ior + 1.0f));
        auto pow5 = [](auto&& v) { return sqr(sqr(v)) * v; };
        Float F_cc = R0 + (1.0f - R0) * pow5(1.0f - cos_theta_d);

        Float D_cc = ggx_distribution_iso_world(dot(normal, wh), alpha_cc.x);
        Float G_cc = ggx_G_iso_world(NoV, NoL, alpha_cc.x);

        result = make_float3(clearcoat_strength * F_cc * D_cc * G_cc /
                   (4.0f * NoV * NoL));
    };

    return result;
}

template<bool WantPdf>
Float3 ClearcoatBSDF::sample(
    Expr<float3> wo,
    Expr<float3> normal,
    Expr<float2> u,
    Float& out_pdf) const noexcept {

    Float3x3 tnb = make_orthonormal_basis(normal);
    Float3 wo_local = transpose(tnb) * wo;

    Float roughness_cc = 0.1f - 0.099f * clearcoat_gloss;
    // Same kMinRoughness floor as evaluate() — keep the three call shapes identical.
    Float2 alpha_cc = roughness_to_alpha(make_float2(roughness_cc));

    Float3 wh_local = sample_ggx_wh(wo_local, alpha_cc, u);
    Float3 wi_local = reflect(-wo_local, wh_local);
    Float3 wi = tnb * wi_local;

    if constexpr (WantPdf) out_pdf = pdf(wo, wi, normal);
    return wi;
}

Float ClearcoatBSDF::pdf(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    // P27j: world-frame iso path.
    Float NoV = abs(dot(wo, normal));

    Float p = def(0.0f);

    $if(dot(wo, normal) * dot(wi, normal) > 0.0f) {
        Float roughness_cc = 0.1f - 0.099f * clearcoat_gloss;
        // Same kMinRoughness floor as evaluate() — keep the three call shapes identical.
        Float2 alpha_cc = roughness_to_alpha(make_float2(roughness_cc));
        Float3 wh = normalize(wo + wi);
        p = ggx_distribution_iso_world(dot(normal, wh), alpha_cc.x)
            * ggx_G1_iso_world(NoV, alpha_cc.x)
            / (4.0f * NoV);
    };

    return p;
}

//==============================================================================
// Subsurface BSDF (Hanrahan-Krueger + Thin Transmission)
//==============================================================================

Float3 SubsurfaceBSDF::evaluate(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    Float3 result = def(make_float3(0.0f));

    Float cos_i = abs(dot(wi, normal));
    Float cos_o = abs(dot(wo, normal));
    // Mutual-grazing guard: cos_i + cos_o -> 0 makes f blow up to inf/NaN.
    Float cos_sum = max(cos_i + cos_o, 1e-4f);

    // Same branch probability as sample()/pdf(): transmission is picked with
    // p_trans, so the reflection lobe only carries the remaining (1 - p_trans)
    // energy. Without this, thin materials (paper) reflect ~full albedo AND
    // transmit diffuse_trans on top — total energy exceeds the albedo budget.
    Float F = fresnel_dielectric_entering_from_air(cos_o, ior);
    Float p_trans = diffuse_trans * (1.0f - F);

    $if(dot(wo, normal) * dot(wi, normal) > 0.0f) {
        // Hanrahan-Krueger reflection: f = (1 - p_trans) * albedo / (pi * (cos_i + cos_o))
        result = (1.0f - p_trans) * albedo / (pi * cos_sum);
    }
    $else {
        // Diffuse transmission: (1-F) * transmission_color * diffuse_trans / (pi * (cos_i + cos_o))
        $if(diffuse_trans > 0.0f) {
            result = (1.0f - F) * transmission_color * diffuse_trans / (pi * cos_sum);
        };
    };

    return result;
}

template<bool WantPdf>
Float3 SubsurfaceBSDF::sample(
    Expr<float3> wo,
    Expr<float3> normal,
    Expr<float2> u,
    Float& out_pdf) const noexcept {

    Float3x3 tnb = make_orthonormal_basis(normal);
    Float3 wo_local = transpose(tnb) * wo;
    Float cos_o = abs_cos_theta(wo_local);

    Float F = fresnel_dielectric_entering_from_air(cos_o, ior);
    Float p_trans = diffuse_trans * (1.0f - F);

    Float3 wi_local = def(make_float3(0.0f));

    $if(u.x < p_trans) {
        Float2 u_trans = make_float2(u.x / max(p_trans, 1e-6f), u.y);
        Float3 wi_trans = sample_cosine_hemisphere(u_trans);
        wi_trans.z = -abs(wi_trans.z) * sign(cos_theta(wo_local));
        wi_local = wi_trans;
        if constexpr (WantPdf) out_pdf = p_trans * abs_cos_theta(wi_local) * inv_pi;
    }
    $else {
        
        Float2 u_refl = make_float2((u.x - p_trans) / max(1.0f - p_trans, 1e-6f), u.y);
        Float3 wi_refl = sample_cosine_hemisphere(u_refl);
        wi_refl.z *= sign(cos_theta(wo_local));
        wi_local = wi_refl;
        if constexpr (WantPdf) out_pdf = (1.0f - p_trans) * abs_cos_theta(wi_local) * inv_pi;
    };

    return tnb * wi_local;
}

Float SubsurfaceBSDF::pdf(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    Float cos_o = abs(dot(wo, normal));
    Float F = fresnel_dielectric_entering_from_air(cos_o, ior);
    Float p_trans = diffuse_trans * (1.0f - F);

    Float cos_i = abs(dot(wi, normal));
    return ite(dot(wo, normal) * dot(wi, normal) > 0.0f,
        (1.0f - p_trans), p_trans) * cos_i * inv_pi;
}

//==============================================================================
// Fabric Diffuse BSDF (Ashikhmin-Premoze / Disney Fabric)
//==============================================================================

Float3 FabricDiffuseBSDF::evaluate(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    Float3 result = def(make_float3(0.0f));

    $if(dot(wo, normal) * dot(wi, normal) > 0.0f) {
        auto pow5 = [](auto&& v) { return sqr(sqr(v)) * v; };
        Float cos_o = abs(dot(wo, normal));
        Float cos_i = abs(dot(wi, normal));

        // Ashikhmin-Premoze: grazing-angle enhancement
        // f(wo, wi) = (21 / (20*pi)) * albedo * (1 - (1-cos_o)^5) * (1 - (1-cos_i)^5)
        Float f_wo = 1.0f - pow5(1.0f - cos_o);
        Float f_wi = 1.0f - pow5(1.0f - cos_i);
        result = albedo * (21.0f / (20.0f * pi)) * f_wo * f_wi;
    };

    return result;
}

template<bool WantPdf>
Float3 FabricDiffuseBSDF::sample(
    Expr<float3> wo,
    Expr<float3> normal,
    Expr<float2> u,
    Float& out_pdf) const noexcept {

    Float r = sqrt(u.x);
    Float phi = 2.0f * pi * u.y;
    Float3 wi_local = make_float3(r * cos(phi), r * sin(phi), sqrt(1.0f - u.x));
    Float3x3 tnb = make_orthonormal_basis(normal);
    Float3 wi = tnb * wi_local;
    if constexpr (WantPdf) {
        
        out_pdf = ite(dot(wo, normal) * wi_local.z > 0.0f,
            abs(wi_local.z) * inv_pi, 0.0f);
    }
    return wi;
}

Float FabricDiffuseBSDF::pdf(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    return ite(dot(wo, normal) * dot(wi, normal) > 0.0f,
        abs(dot(wi, normal)) / pi, 0.0f);
}

//==============================================================================
// Thin Dielectric BSDF
//==============================================================================

Float3 ThinDielectricBSDF::evaluate(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    Float3 result = def(make_float3(0.0f));

    // P27j: world-frame iso path — no basis, no transposed products.
    Float cos_theta_o = abs(dot(wo, normal));
    Float cos_theta_i = abs(dot(wi, normal));

    $if(cos_theta_o > 0.0f & cos_theta_i > 0.0f) {
        // Fresnel at normal incidence (thin wall: use average angle).
        // BUG-22(b): wi == -wo makes wo + wi the zero vector and
        // normalize() of it a NaN — build the half-vector with a guarded
        // rsqrt instead (wh degenerates to 0, F lands at the grazing limit).
        Float3 s = wo + wi;
        Float3 wh = s * rsqrt(max(dot(s, s), 1e-12f));
        Float cos_theta_d = abs_dot(wi, wh);
        Float F = fresnel_dielectric_entering_from_air(cos_theta_d, ior);

        $if(dot(wo, normal) * dot(wi, normal) > 0.0f) {
            $if(roughness < 1e-4f) {
                // Delta reflection: only non-zero if wi == reflect(-wo, n)
                // In practice, for discrete evaluation this is ~0 unless wi is exactly the reflection
                // For integration with ReSTIR, we return 0 (delta lobe sampled, not evaluated)
                result = make_float3(0.0f);
            }
            $else {
                Float2 alpha = roughness_to_alpha(make_float2(roughness));
                Float D = ggx_distribution_iso_world(dot(normal, wh), alpha.x);
                Float G = ggx_G_iso_world(cos_theta_o, cos_theta_i, alpha.x);
                result = make_float3(F) * D * G /
                         (4.0f * cos_theta_o * cos_theta_i);
            };
        }
        $else {
            result = (1.0f - F) * albedo * inv_pi;
        };
    };

    return result;
}

template<bool WantPdf>
Float3 ThinDielectricBSDF::sample(
    Expr<float3> wo,
    Expr<float3> normal,
    Expr<float2> u,
    Float& out_pdf) const noexcept {

    Float3x3 tnb = make_orthonormal_basis(normal);
    Float3 wo_local = transpose(tnb) * wo;
    // BUG-22(c): a back-face wo (thin wall hit from below) fed negative-z
    // wo_local into the GGX half-vector sample and pushed transmitted
    // directions into the SAME hemisphere as wo. Flip wo into the upper
    // hemisphere for the lobe math, remember the side, and restore it on
    // wi_local at the return.
    Bool wo_back = wo_local.z < 0.0f;
    wo_local.z = ite(wo_back, -wo_local.z, wo_local.z);
    Float cos_theta_o = abs_cos_theta(wo_local);

    Float F = fresnel_dielectric_entering_from_air(cos_theta_o, ior);

    Float3 wi_local = def(make_float3(0.0f));
    Float pdf_reflect = def(0.0f);
    Float pdf_transmit = def(0.0f);
    Bool chose_reflect = u.x < F;
    Float2 u_remapped = ite(chose_reflect,
        make_float2(u.x / max(F, 1e-6f), u.y),
        make_float2((u.x - F) / max(1.0f - F, 1e-6f), u.y));

    $if(chose_reflect) {
        $if(roughness < 1e-4f) {
            wi_local = make_float3(-wo_local.x, -wo_local.y, wo_local.z);
            if constexpr (WantPdf) pdf_reflect = 1.0f;
        }
        $else {
            Float2 alpha = roughness_to_alpha(make_float2(roughness));
            Float3 wh_local = sample_ggx_wh(wo_local, alpha, u_remapped);
            wi_local = reflect(-wo_local, wh_local);
            if constexpr (WantPdf) {
                
                pdf_reflect = ggx_distribution(wh_local, alpha) *
                    ggx_G1(wo_local, alpha) / (4.0f * abs_cos_theta(wo_local));
            }
        };
    }
    $else {
        Float3 wi_trans = sample_cosine_hemisphere(u_remapped);
        // BUG-22(c): transmission goes opposite the (flipped) wo — the old
        // `* sign(cos_theta_o)` term was +1 even for back-face wo.
        wi_trans.z = -abs(wi_trans.z);
        wi_local = wi_trans;
        if constexpr (WantPdf) pdf_transmit = abs_cos_theta(wi_local) * inv_pi;
    };

    if constexpr (WantPdf) out_pdf = F * pdf_reflect + (1.0f - F) * pdf_transmit;

    // BUG-22(c): restore the incident side. Under the mirror flip of the
    // local frame reflection lands back on the side wo came from and
    // transmission on the opposite one, for either entry side.
    wi_local.z = ite(wo_back, -wi_local.z, wi_local.z);
    return tnb * wi_local;
}

Float ThinDielectricBSDF::pdf(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    // P27j: world-frame iso path.
    Float NoV = abs(dot(wo, normal));
    Float F = fresnel_dielectric_entering_from_air(NoV, ior);

    Float pdf_reflect = def(0.0f);
    Float pdf_transmit = def(0.0f);

    $if(dot(wo, normal) * dot(wi, normal) > 0.0f) {
        $if(roughness < 1e-4f) {
            // Delta: zero PDF for non-exact directions (will never be queried in practice)
            pdf_reflect = 0.0f;
        }
        $else {
            Float2 alpha = roughness_to_alpha(make_float2(roughness));

            // BUG-22(b): guarded half-vector (see ThinDielectricBSDF::evaluate)
            Float3 s = wo + wi;
            Float3 wh = s * rsqrt(max(dot(s, s), 1e-12f));
            pdf_reflect = ggx_distribution_iso_world(dot(normal, wh), alpha.x)
                * ggx_G1_iso_world(NoV, alpha.x)
                / (4.0f * NoV);
        };
    }
    $else {
        pdf_transmit = abs(dot(wi, normal)) * inv_pi;
    };

    return F * pdf_reflect + (1.0f - F) * pdf_transmit;
}

//==============================================================================
// Material BSDF (Combined)
//==============================================================================


LobeList build_standard_lobe_list(
    Expr<float> metallic,
    Expr<float> specular_trans,
    Expr<float> flatness,
    Expr<float> sheen,
    Expr<float> fabric,
    Expr<float> clearcoat,
    Expr<uint> bsdf_type,
    Expr<float> spec_gate) noexcept {
    using UL = LobeType;

    // --- Disney canonical weights (standard-layered path) ---
    auto one_minus_metallic   = 1.f - metallic;
    auto one_minus_spec_trans = 1.f - specular_trans;
    auto one_minus_flat       = 1.f - flatness;
    // Sheen weight: Disney 0.25 scale (same convention as the coat slot). The
    // same fraction is taken out of the diffuse-family budget below so the
    // additive Charlie lobe cannot push total reflectance past 1.
    auto sheen_w              = 0.25f * one_minus_metallic * sheen;
    auto one_minus_sheen      = 1.f - sheen_w;
    auto diffuse_pool_budget  = one_minus_metallic * one_minus_spec_trans * one_minus_flat
                              * one_minus_sheen;

    auto is_delta   = (bsdf_type == 11u) | (bsdf_type == 3u);
    auto tf0 = ite(is_delta,
        pack_lobe(static_cast<uint>(UL::DeltaDielectric),
                  kLobeIsReflection | kLobeIsTransmission),
        pack_lobe(static_cast<uint>(UL::SpecularMetal), kLobeIsReflection));
    // Sampling-pool weight = metallic * spec_gate — NOT spec_gate alone: the
    // product preserves the mixture exactly on open surfaces (metallic, as
    // before) and drops closed lobes from the pool consistently with their
    // gated eval. The eval-presence guard (spec_gate by itself) lives in
    // evaluate/evaluate_split's slot-0 blocks — two distinct quantities,
    // never fold them (see MaterialBSDF::spec_gate).
    auto w0  = ite(is_delta, 1.f, metallic * spec_gate);

    auto not_delta = !is_delta;
    auto tf1 = pack_lobe(static_cast<uint>(UL::Diffuse), kLobeIsReflection);
    auto w1  = ite(not_delta, diffuse_pool_budget * (1.f - fabric), 0.f);
    auto tf2 = pack_lobe(static_cast<uint>(UL::Fabric), kLobeIsReflection);
    auto w2  = ite(not_delta, diffuse_pool_budget * fabric, 0.f);
    auto tf3 = pack_lobe(static_cast<uint>(UL::Subsurface), kLobeIsReflection);
    auto w3  = ite(not_delta,
        one_minus_metallic * one_minus_spec_trans * flatness * one_minus_sheen, 0.f);
    auto tf4 = pack_lobe(static_cast<uint>(UL::Transmission), kLobeIsTransmission);
    auto w4  = ite(not_delta, one_minus_metallic * specular_trans, 0.f);
    auto tf5 = pack_lobe(static_cast<uint>(UL::Sheen), kLobeIsReflection);
    auto w5  = ite(not_delta, sheen_w, 0.f);
    auto tf6 = pack_lobe(static_cast<uint>(UL::Clearcoat),
                         kLobeIsAdditive | kLobeIsReflection);
    auto w6  = ite(not_delta, 0.25f * clearcoat, 0.f);

    auto tf_null = pack_lobe(static_cast<uint>(UL::Diffuse), 0u);

    return LobeList{
        {w0, w1, w2, w3, w4, w5, w6, 0.f, 0.f, 0.f},
        {tf0, tf1, tf2, tf3, tf4, tf5, tf6, tf_null, tf_null, tf_null},
        ite(is_delta, 1u, 7u)};
}


Float3 MaterialBSDF::evaluate(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    Float3 f = def(make_float3(0.f));
    evaluate_split(wo, wi, normal, f, f);
    return f;
}


void MaterialBSDF::evaluate_split(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal,
    Float3& out_diffuse,
    Float3& out_specular) const noexcept {
    out_diffuse  = def(make_float3(0.f));
    out_specular = def(make_float3(0.f));

    $if(has_composed_lobe_list) {
        using UL = LobeType;

        // base_scale = (1-F12)·(1-F23): forwarded from resolve_surface_layered.
        // Dielectric coats (which don't set clearcoat_val) attenuate the base too;
        // coat_F12 / coat_F23 default to 0 → base_scale = 1 when no coat.
        Float base_scale_es = (1.f - coat_F12) * (1.f - coat_F23)
                            * (1.f - lobe_list.weights[8]);

        
        $if(lobe_list.weights[0] > 0.f) {
            $if(coat_bsdf_type == 3u) {
                Float2 coat_alpha = roughness_to_alpha(make_float2(coat_roughness));
                
                MicrofacetBSDF coat_microfacet{
                    make_float3(1.f), coat_alpha, 0.f, coat_ior,
                    0.f, 1.3f, 0.f,
                    coat_tnb_val,
                    attenuation_val, conductor_k_val};
                out_specular += lobe_list.weights[0] * coat_microfacet.evaluate(wo, wi);
            } $else {
                ClearcoatBSDF cc{1.0f, coat_clearcoat_gloss_val, coat_ior};
                out_specular += lobe_list.weights[0] * cc.evaluate(wo, wi, coat_normal);
            };
        };

        
        {
            UInt t1 = lobe_type(lobe_list.type_flags[1]);
            $if(t1 == static_cast<uint>(UL::SpecularMetal) & (spec_gate > 0.f)) {
                
                MicrofacetBSDF spec{albedo, alpha_val, metallic, ior,
                                    iridescence_val, iridescence_ior_val, iridescence_thickness_val,
                                    tnb_val,
                                    attenuation_val, conductor_k_val};
                Float3 spec_eval = spec.evaluate(wo, wi);
                out_specular += base_scale_es * spec_eval * spec_tint_color_val;
#if NT_ENABLE_MS_GGX
                // Kulla-Conty f_ms — invariants hoisted to resolve_surface;
                // only the E_i fit is per-call. See docs/ms_ggx_compensation.md.
                $if(dot(ms_f_avg, ms_f_avg) > 0.f) {
                    Float E_i_ms = ggx_directional_albedo_fit(
                        abs(dot(wi, normal)), sqrt(alpha_val.x * alpha_val.y));
                    out_specular += base_scale_es * ms_f_avg * ((1.f - ms_e_o) * (1.f - E_i_ms)
                                                                / (pi * max(1.f - ms_e_avg, 1e-3f)));
                };
#endif
            }
            $elif(t1 == static_cast<uint>(UL::DeltaDielectric)) {
                $if(lobe_list.weights[1] > 0.f) {
                    Bool is_refl = dot(wo, normal) * dot(wi, normal) > 0.0f;
                    $if(bsdf_type == 11u) {
                        ThinDielectricBSDF thin{albedo, roughness, ior};
                        Float3 eval = thin.evaluate(wo, wi, normal);
                        out_specular += lobe_list.weights[1] * ite(is_refl, eval, make_float3(0.f));
                        out_diffuse  += lobe_list.weights[1] * ite(is_refl, make_float3(0.f), eval);
                    }
                    $else {
                        DielectricBSDF di{attenuation_val, roughness, ior};
                        Float3 di_eval = di.evaluate(wo, wi, normal);
                        out_specular += lobe_list.weights[1] * ite(is_refl, di_eval, make_float3(0.f));
                        out_diffuse  += lobe_list.weights[1] * ite(is_refl, make_float3(0.f), di_eval * specular_trans_val);
                    };
                };
            };
        };

        $if(lobe_list.weights[2] > 0.f) {
            LambertianBSDF diffuse{albedo};
            out_diffuse += lobe_list.weights[2] * diffuse.evaluate(wo, wi, normal);
        };

        $if(lobe_list.weights[3] > 0.f) {
            FabricDiffuseBSDF fabric{albedo};
            out_diffuse += lobe_list.weights[3] * fabric.evaluate(wo, wi, normal);
        };

        $if(lobe_list.weights[4] > 0.f) {
            SubsurfaceBSDF sss{albedo * attenuation_val, sss_tx_color_val,
                                ite(flatness_val > 0.f, diffuse_trans_val, 0.f), ior};
            out_diffuse += lobe_list.weights[4] * sss.evaluate(wo, wi, normal);
        };

        $if(lobe_list.weights[5] > 0.f) {
            MicrofacetTransmissionBSDF tx{
                attenuation_val,
                roughness_to_alpha(make_float2(roughness)),
                1.f / ior, ior};
            out_diffuse += lobe_list.weights[5] * tx.evaluate(wo, wi, normal);
        };

        
        $if(lobe_list.weights[6] > 0.f) {
            SheenBSDF sheen{1.0f, sheen_tint_val, albedo, roughness};
            out_specular += lobe_list.weights[6] * sheen.evaluate(wo, wi, normal);
        };

        $if(lobe_list.weights[7] > 0.f) {
            ClearcoatBSDF cc{1.0f, clearcoat_gloss_val, 1.5f};
            out_specular += lobe_list.weights[7] * cc.evaluate(wo, wi, normal);
        };

        
        $if(lobe_list.weights[8] > 0.f) {
            SheenBSDF sheen{1.0f, fuzz_sheen_tint_val, fuzz_albedo, fuzz_sheen_roughness_val};
            out_specular += lobe_list.weights[8] * sheen.evaluate(wo, wi, normal);
        };
    }
    $else {
        
        $if(lobe_list.count == 1u) {
            Float w0 = lobe_list.weights[0];
            $if(w0 > 0.f) {
                Bool is_refl = dot(wo, normal) * dot(wi, normal) > 0.0f;
                $if(bsdf_type == 11u) {
                    ThinDielectricBSDF thin{albedo, roughness, ior};
                    Float3 eval = thin.evaluate(wo, wi, normal);
                    out_specular += w0 * ite(is_refl, eval, make_float3(0.f));
                    out_diffuse  += w0 * ite(is_refl, make_float3(0.f), eval);
                }
                $else {
                    DielectricBSDF di{attenuation_val, roughness, ior};
                    Float3 di_eval = di.evaluate(wo, wi, normal);
                    out_specular += w0 * ite(is_refl, di_eval, make_float3(0.f));
                    out_diffuse  += w0 * ite(is_refl, make_float3(0.f), di_eval * specular_trans_val);
                };
            };
        }
        $else {
            
            $if(spec_gate > 0.f) {
                
                MicrofacetBSDF spec{albedo, alpha_val, metallic, ior,
                                    iridescence_val, iridescence_ior_val, iridescence_thickness_val,
                                    tnb_val,
                                    attenuation_val, conductor_k_val};
                Float3 spec_eval = spec.evaluate(wo, wi);
                out_specular += spec_eval * spec_tint_color_val;
#if NT_ENABLE_MS_GGX
                // Kulla-Conty f_ms — invariants hoisted to resolve_surface;
                // only the E_i fit is per-call. See docs/ms_ggx_compensation.md.
                $if(dot(ms_f_avg, ms_f_avg) > 0.f) {
                    Float E_i_ms = ggx_directional_albedo_fit(
                        abs(dot(wi, normal)), sqrt(alpha_val.x * alpha_val.y));
                    out_specular += ms_f_avg * ((1.f - ms_e_o) * (1.f - E_i_ms)
                                                / (pi * max(1.f - ms_e_avg, 1e-3f)));
                };
#endif
            };

            $if(lobe_list.weights[1] > 0.f) {
                LambertianBSDF diffuse{albedo};
                out_diffuse += lobe_list.weights[1] * diffuse.evaluate(wo, wi, normal);
            };

            $if(lobe_list.weights[2] > 0.f) {
                FabricDiffuseBSDF fabric{albedo};
                out_diffuse += lobe_list.weights[2] * fabric.evaluate(wo, wi, normal);
            };

            $if(lobe_list.weights[3] > 0.f) {
                SubsurfaceBSDF sss{albedo * attenuation_val, sss_tx_color_val,
                                    ite(flatness_val > 0.f, diffuse_trans_val, 0.f), ior};
                out_diffuse += lobe_list.weights[3] * sss.evaluate(wo, wi, normal);
            };

        $if(lobe_list.weights[4] > 0.f) {
            MicrofacetTransmissionBSDF tx{
                attenuation_val,
                roughness_to_alpha(make_float2(roughness)),
                1.f / ior, ior};
            out_diffuse += lobe_list.weights[4] * tx.evaluate(wo, wi, normal);
        };

        
        $if(lobe_list.weights[5] > 0.f) {
            SheenBSDF sheen{1.0f, sheen_tint_val, albedo, roughness};
            out_specular += lobe_list.weights[5] * sheen.evaluate(wo, wi, normal);
        };

        $if(lobe_list.weights[6] > 0.f) {
            ClearcoatBSDF cc{1.0f, clearcoat_gloss_val, 1.5f};
            out_specular += lobe_list.weights[6] * cc.evaluate(wo, wi, normal);
        };
        };
    };
}


Float3 MaterialBSDF::sample(
    Expr<float3> wo,
    Expr<float3> normal,
    Expr<float2> u,
    Float& out_pdf) const noexcept {
    Float r = u.x;
    Float3 wi = def(make_float3(0.f));

    $if(has_composed_lobe_list) {
        
        using UL = LobeType;

        Float threshold = def(0.f);
        UInt  chosen = def(1u);
        Float weight_chosen = def(0.f);
        Float threshold_chosen = def(0.f);
        Bool  found = def(false);
        Float last_weight = def(0.f);
        Float last_threshold = def(0.f);
        UInt  last_chosen = def(1u);
        Bool  any_valid = def(false);

#if NT_ENABLE_COAT_SAMPLING || NT_ENABLE_SHEEN_SAMPLING
        // Pool renormalization: composed pool weights sum to base_scale (< 1),
        // and the coat weight can push the sum above 1 — rescale r by the pool
        // sum so the picker always lands on a real lobe instead of falling
        // through to a zero-weight transmission dispatch. Both flags off →
        // r_cmp = r (bit-identical).
        Float pool_sum = def(0.f);
#if NT_ENABLE_COAT_SAMPLING
        
        Float coat_pool_w = lobe_list.weights[0] * coat_F12;
        pool_sum += coat_pool_w;
#endif
        pool_sum += lobe_list.weights[1];
        pool_sum += lobe_list.weights[2];
        pool_sum += lobe_list.weights[3];
        pool_sum += lobe_list.weights[4];
        pool_sum += lobe_list.weights[5];
#if NT_ENABLE_SHEEN_SAMPLING
        pool_sum += lobe_list.weights[6];
        pool_sum += lobe_list.weights[8];
#endif
        Float r_cmp = r * max(pool_sum, 1e-6f);
#else
        Float r_cmp = r;
#endif

#if NT_ENABLE_COAT_SAMPLING
        {
            Float w = coat_pool_w;
            threshold += w;
            last_weight = w; last_threshold = threshold; last_chosen = 0u;
            $if(!found & (r_cmp < threshold)) {
                chosen = 0u; weight_chosen = w; threshold_chosen = threshold; found = true;
            };
        };
#endif
        {
            Float w = lobe_list.weights[1];
            threshold += w;
            last_weight = w; last_threshold = threshold; last_chosen = 1u;
            any_valid = true;
            $if(!found & (r_cmp < threshold)) {
                chosen = 1u; weight_chosen = w; threshold_chosen = threshold; found = true;
            };
        };
        {
            Float w = lobe_list.weights[2];
            threshold += w;
            last_weight = w; last_threshold = threshold; last_chosen = 2u;
            $if(!found & (r_cmp < threshold)) {
                chosen = 2u; weight_chosen = w; threshold_chosen = threshold; found = true;
            };
        };
        {
            Float w = lobe_list.weights[3];
            threshold += w;
            last_weight = w; last_threshold = threshold; last_chosen = 3u;
            $if(!found & (r_cmp < threshold)) {
                chosen = 3u; weight_chosen = w; threshold_chosen = threshold; found = true;
            };
        };
        {
            Float w = lobe_list.weights[4];
            threshold += w;
            last_weight = w; last_threshold = threshold; last_chosen = 4u;
            $if(!found & (r_cmp < threshold)) {
                chosen = 4u; weight_chosen = w; threshold_chosen = threshold; found = true;
            };
        };
        {
            Float w = lobe_list.weights[5];
            threshold += w;
            last_weight = w; last_threshold = threshold; last_chosen = 5u;
            $if(!found & (r_cmp < threshold)) {
                chosen = 5u; weight_chosen = w; threshold_chosen = threshold; found = true;
            };
        };
#if NT_ENABLE_SHEEN_SAMPLING
        {
            Float w = lobe_list.weights[6];
            threshold += w;
            last_weight = w; last_threshold = threshold; last_chosen = 6u;
            $if(!found & (r_cmp < threshold)) {
                chosen = 6u; weight_chosen = w; threshold_chosen = threshold; found = true;
            };
        };
        {
            Float w = lobe_list.weights[8];
            threshold += w;
            last_weight = w; last_threshold = threshold; last_chosen = 8u;
            $if(!found & (r_cmp < threshold)) {
                chosen = 8u; weight_chosen = w; threshold_chosen = threshold; found = true;
            };
        };
#endif
        $if(!found & any_valid) {
            chosen = last_chosen;
            weight_chosen = last_weight;
            threshold_chosen = last_threshold;
        };

        Float threshold_before = threshold_chosen - weight_chosen;
        Float r_offset = clamp(r_cmp - threshold_before, 0.f, weight_chosen);
        Float2 u_local = make_float2(r_offset / max(weight_chosen, 1e-6f), u.y);

        Float lobe_pdf_sink = def(0.f);
#if NT_ENABLE_COAT_SAMPLING
        
        $if(chosen == 0u) {
            $if(coat_bsdf_type == 3u) {
                Float2 coat_alpha = roughness_to_alpha(make_float2(coat_roughness));
                
                MicrofacetBSDF coat_microfacet{
                    make_float3(1.f), coat_alpha, 0.f, coat_ior,
                    0.f, 1.3f, 0.f,
                    coat_tnb_val,
                    attenuation_val, conductor_k_val};
                wi = coat_microfacet.sample<false>(wo, u_local, lobe_pdf_sink);
            } $else {
                ClearcoatBSDF cc{1.0f, coat_clearcoat_gloss_val, coat_ior};
                wi = cc.sample<false>(wo, coat_normal, u_local, lobe_pdf_sink);
            };
        };
#endif
        $if(chosen == 1u) {
            UInt t1 = lobe_type(lobe_list.type_flags[1]);
            $if(t1 == static_cast<uint>(UL::SpecularMetal)) {
                
                MicrofacetBSDF spec{albedo, alpha_val, metallic, ior,
                                    iridescence_val, iridescence_ior_val, iridescence_thickness_val,
                                    tnb_val,
                                    attenuation_val, conductor_k_val};
                wi = spec.sample<false>(wo, u_local, lobe_pdf_sink);
            }
            $elif(t1 == static_cast<uint>(UL::DeltaDielectric)) {
                $if(bsdf_type == 11u) {
                    ThinDielectricBSDF thin{albedo, roughness, ior};
                    wi = thin.sample<false>(wo, normal, u_local, lobe_pdf_sink);
                }
                $else {
                    DielectricBSDF di{attenuation_val, roughness, ior};
                    Bool discard_is_tx;
                    wi = di.sample<false>(wo, normal, u_local, lobe_pdf_sink, discard_is_tx);
                };
            };
        }
        $elif(chosen == 2u) {
            LambertianBSDF diffuse{albedo};
            wi = diffuse.sample<false>(wo, normal, u_local, lobe_pdf_sink);
        }
        $elif(chosen == 3u) {
            FabricDiffuseBSDF fabric{albedo};
            wi = fabric.sample<false>(wo, normal, u_local, lobe_pdf_sink);
        }
        $elif(chosen == 4u) {
            SubsurfaceBSDF sss{albedo * attenuation_val, sss_tx_color_val,
                                ite(flatness_val > 0.f, diffuse_trans_val, 0.f), ior};
            wi = sss.sample<false>(wo, normal, u_local, lobe_pdf_sink);
        }
        $elif(chosen == 5u) {
            MicrofacetTransmissionBSDF tx{
                attenuation_val,
                roughness_to_alpha(make_float2(roughness)),
                1.f / ior, ior};
            Bool discard_is_tx;
            wi = tx.sample<false>(wo, normal, u_local, lobe_pdf_sink, discard_is_tx);
        }
#if NT_ENABLE_SHEEN_SAMPLING
        $elif(chosen == 6u) {
            SheenBSDF sheen{1.0f, sheen_tint_val, albedo, roughness};
            wi = sheen.sample<false>(wo, normal, u_local, lobe_pdf_sink);
        }
        $elif(chosen == 8u) {
            SheenBSDF sheen{1.0f, fuzz_sheen_tint_val, fuzz_albedo, fuzz_sheen_roughness_val};
            wi = sheen.sample<false>(wo, normal, u_local, lobe_pdf_sink);
        }
#endif
        ;

    }
    $else {
        // ==============================================================
        // Phase 1 slot-specialized path (single-layer).
        // ==============================================================
#if NT_ENABLE_SHEEN_SAMPLING
        // Pool renorm (see composed path): slots 0-4 sum to <= 1 and the
        // sheen weight pushes the sum past 1 — rescale r so the picker always
        // lands on a real lobe. Delta path (count==1): pool sums to 1 → no-op.
        Float pool_sum_sl = def(0.f);
        pool_sum_sl += lobe_list.weights[0];
        pool_sum_sl += lobe_list.weights[1];
        pool_sum_sl += lobe_list.weights[2];
        pool_sum_sl += lobe_list.weights[3];
        pool_sum_sl += lobe_list.weights[4];
        pool_sum_sl += lobe_list.weights[5];
        r = r * max(pool_sum_sl, 1e-6f);
#endif
        Float threshold = def(0.f);
        UInt  chosen = def(0u);
        Float weight_chosen = def(0.f);
        Float threshold_chosen = def(0.f);
        Bool  found = def(false);
        Float last_weight = def(0.f);
        Float last_threshold = def(0.f);
        UInt  last_chosen = def(0u);
        Bool  any_valid = def(false);

        {
            Float w = lobe_list.weights[0];
            threshold += w;
            last_weight = w; last_threshold = threshold; last_chosen = 0u;
            any_valid = true;
            $if(!found & (r < threshold)) {
                chosen = 0u; weight_chosen = w; threshold_chosen = threshold; found = true;
            };
        };
        $if(1u < lobe_list.count) {
            Float w = lobe_list.weights[1];
            threshold += w;
            last_weight = w; last_threshold = threshold; last_chosen = 1u;
            $if(!found & (r < threshold)) {
                chosen = 1u; weight_chosen = w; threshold_chosen = threshold; found = true;
            };
        };
        $if(2u < lobe_list.count) {
            Float w = lobe_list.weights[2];
            threshold += w;
            last_weight = w; last_threshold = threshold; last_chosen = 2u;
            $if(!found & (r < threshold)) {
                chosen = 2u; weight_chosen = w; threshold_chosen = threshold; found = true;
            };
        };
        $if(3u < lobe_list.count) {
            Float w = lobe_list.weights[3];
            threshold += w;
            last_weight = w; last_threshold = threshold; last_chosen = 3u;
            $if(!found & (r < threshold)) {
                chosen = 3u; weight_chosen = w; threshold_chosen = threshold; found = true;
            };
        };
        $if(4u < lobe_list.count) {
            Float w = lobe_list.weights[4];
            threshold += w;
            last_weight = w; last_threshold = threshold; last_chosen = 4u;
            $if(!found & (r < threshold)) {
                chosen = 4u; weight_chosen = w; threshold_chosen = threshold; found = true;
            };
        };
#if NT_ENABLE_SHEEN_SAMPLING
        $if(5u < lobe_list.count) {
            Float w = lobe_list.weights[5];
            threshold += w;
            last_weight = w; last_threshold = threshold; last_chosen = 5u;
            $if(!found & (r < threshold)) {
                chosen = 5u; weight_chosen = w; threshold_chosen = threshold; found = true;
            };
        };
#endif

        $if(!found & any_valid) {
            chosen = last_chosen;
            weight_chosen = last_weight;
            threshold_chosen = last_threshold;
        };

        Float threshold_before = threshold_chosen - weight_chosen;
        Float r_offset = clamp(r - threshold_before, 0.f, weight_chosen);
        Float2 u_local = make_float2(r_offset / max(weight_chosen, 1e-6f), u.y);

        Float lobe_pdf_sink = def(0.f);

        $if(chosen == 0u) {
            $if(lobe_list.count == 1u) {
                $if(bsdf_type == 11u) {
                    ThinDielectricBSDF thin{albedo, roughness, ior};
                    wi = thin.sample<false>(wo, normal, u_local, lobe_pdf_sink);
                }
                $else {
                    DielectricBSDF di{attenuation_val, roughness, ior};
                    Bool discard_is_tx;
                    wi = di.sample<false>(wo, normal, u_local, lobe_pdf_sink, discard_is_tx);
                };
            }
            $else {
                
                MicrofacetBSDF spec{albedo, alpha_val, metallic, ior,
                                    iridescence_val, iridescence_ior_val, iridescence_thickness_val,
                                    tnb_val,
                                    attenuation_val, conductor_k_val};
                wi = spec.sample<false>(wo, u_local, lobe_pdf_sink);
            };
        }
        $elif(chosen == 1u) {
            LambertianBSDF diffuse{albedo};
            wi = diffuse.sample<false>(wo, normal, u_local, lobe_pdf_sink);
        }
        $elif(chosen == 2u) {
            FabricDiffuseBSDF fabric{albedo};
            wi = fabric.sample<false>(wo, normal, u_local, lobe_pdf_sink);
        }
        $elif(chosen == 3u) {
            SubsurfaceBSDF sss{albedo * attenuation_val, sss_tx_color_val,
                                ite(flatness_val > 0.f, diffuse_trans_val, 0.f), ior};
            wi = sss.sample<false>(wo, normal, u_local, lobe_pdf_sink);
        }
        $elif(chosen == 4u) {
            MicrofacetTransmissionBSDF tx{
                attenuation_val,
                roughness_to_alpha(make_float2(roughness)),
                1.f / ior, ior};
            Bool discard_is_tx;
            wi = tx.sample<false>(wo, normal, u_local, lobe_pdf_sink, discard_is_tx);
        }
#if NT_ENABLE_SHEEN_SAMPLING
        $elif(chosen == 5u) {
            SheenBSDF sheen{1.0f, sheen_tint_val, albedo, roughness};
            wi = sheen.sample<false>(wo, normal, u_local, lobe_pdf_sink);
        }
#endif
        ;

    };

    
    out_pdf = pdf(wo, wi, normal);
    return wi;
}

Float MaterialBSDF::pdf(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {
    Float p = def(0.f);

    $if(has_composed_lobe_list) {
        
        using UL = LobeType;

#if NT_ENABLE_COAT_SAMPLING || NT_ENABLE_SHEEN_SAMPLING
        // Same pool sum as sample()'s picker pool (the one intentional
        // remaining mirror — sample keeps its own copy for r_cmp); the
        // mixture below must be divided by it to report the true sampling
        // density.
        Float pool_sum = def(0.f);
#if NT_ENABLE_COAT_SAMPLING
        // Fresnel-gated coat pool weight — MUST be the same expression as
        // the picker's in sample() (weights[0] * coat_F12) or the sampling
        // density goes biased against this pdf.
        Float coat_pool_w = lobe_list.weights[0] * coat_F12;
        pool_sum += coat_pool_w;
#endif
        pool_sum += lobe_list.weights[1];
        pool_sum += lobe_list.weights[2];
        pool_sum += lobe_list.weights[3];
        pool_sum += lobe_list.weights[4];
        pool_sum += lobe_list.weights[5];
#if NT_ENABLE_SHEEN_SAMPLING
        pool_sum += lobe_list.weights[6];
        pool_sum += lobe_list.weights[8];
#endif
#endif

#if NT_ENABLE_COAT_SAMPLING
        $if(lobe_list.weights[0] > 0.f) {
            $if(coat_bsdf_type == 3u) {
                Float2 coat_alpha = roughness_to_alpha(make_float2(coat_roughness));
                
                MicrofacetBSDF coat_microfacet{
                    make_float3(1.f), coat_alpha, 0.f, coat_ior,
                    0.f, 1.3f, 0.f,
                    coat_tnb_val,
                    attenuation_val, conductor_k_val};
                p += coat_pool_w * coat_microfacet.pdf(wo, wi);
            } $else {
                ClearcoatBSDF cc{1.0f, coat_clearcoat_gloss_val, coat_ior};
                p += coat_pool_w * cc.pdf(wo, wi, coat_normal);
            };
        };
#endif

        $if(lobe_list.weights[1] > 0.f) {
            UInt t1 = lobe_type(lobe_list.type_flags[1]);
            $if(t1 == static_cast<uint>(UL::SpecularMetal)) {
                
                MicrofacetBSDF spec{albedo, alpha_val, metallic, ior,
                                    iridescence_val, iridescence_ior_val, iridescence_thickness_val,
                                    tnb_val,
                                    attenuation_val, conductor_k_val};
                p += lobe_list.weights[1] * spec.pdf(wo, wi);
            }
            $elif(t1 == static_cast<uint>(UL::DeltaDielectric)) {
                $if(bsdf_type == 11u) {
                    ThinDielectricBSDF thin{albedo, roughness, ior};
                    p += lobe_list.weights[1] * thin.pdf(wo, wi, normal);
                }
                $else {
                    DielectricBSDF di{attenuation_val, roughness, ior};
                    Float di_pdf = di.pdf(wo, wi, normal);
                    Bool is_tx = dot(wo, normal) * dot(wi, normal) < 0.0f;
                    p += lobe_list.weights[1] * ite(is_tx, di_pdf * specular_trans_val, di_pdf);
                };
            };
        };

        $if(lobe_list.weights[2] > 0.f) {
            LambertianBSDF diffuse{albedo};
            p += lobe_list.weights[2] * diffuse.pdf(wo, wi, normal);
        };

        $if(lobe_list.weights[3] > 0.f) {
            FabricDiffuseBSDF fabric{albedo};
            p += lobe_list.weights[3] * fabric.pdf(wo, wi, normal);
        };

        $if(lobe_list.weights[4] > 0.f) {
            SubsurfaceBSDF sss{albedo * attenuation_val, sss_tx_color_val,
                                ite(flatness_val > 0.f, diffuse_trans_val, 0.f), ior};
            p += lobe_list.weights[4] * sss.pdf(wo, wi, normal);
        };

        $if(lobe_list.weights[5] > 0.f) {
            MicrofacetTransmissionBSDF tx{
                attenuation_val,
                roughness_to_alpha(make_float2(roughness)),
                1.f / ior, ior};
            p += lobe_list.weights[5] * tx.pdf(wo, wi, normal);
        };
#if NT_ENABLE_SHEEN_SAMPLING
        
        $if(lobe_list.weights[6] > 0.f) {
            SheenBSDF sheen{1.0f, sheen_tint_val, albedo, roughness};
            p += lobe_list.weights[6] * sheen.pdf(wo, wi, normal);
        };
        $if(lobe_list.weights[8] > 0.f) {
            SheenBSDF sheen{1.0f, fuzz_sheen_tint_val, fuzz_albedo, fuzz_sheen_roughness_val};
            p += lobe_list.weights[8] * sheen.pdf(wo, wi, normal);
        };
#endif
#if NT_ENABLE_COAT_SAMPLING || NT_ENABLE_SHEEN_SAMPLING
        
        p = p / max(pool_sum, 1e-6f);
#endif
    }
    $else {
        // ==============================================================
        // Phase 1 slot-specialized path (single-layer).
        // ==============================================================
#if NT_ENABLE_SHEEN_SAMPLING
        // Single-layer pool sum (weights 0-5) — same expression as sample()'s
        // picker pool copy (the one intentional remaining mirror).
        Float pool_sum_sl = def(0.f);
        pool_sum_sl += lobe_list.weights[0];
        pool_sum_sl += lobe_list.weights[1];
        pool_sum_sl += lobe_list.weights[2];
        pool_sum_sl += lobe_list.weights[3];
        pool_sum_sl += lobe_list.weights[4];
        pool_sum_sl += lobe_list.weights[5];
#endif
        $if(lobe_list.count == 1u) {
            Float w0 = lobe_list.weights[0];
            $if(w0 > 0.f) {
                $if(bsdf_type == 11u) {
                    ThinDielectricBSDF thin{albedo, roughness, ior};
                    p = w0 * thin.pdf(wo, wi, normal);
                }
                $else {
                    DielectricBSDF di{attenuation_val, roughness, ior};
                    Float di_pdf = di.pdf(wo, wi, normal);
                    Bool is_tx = dot(wo, normal) * dot(wi, normal) < 0.0f;
                    p = w0 * ite(is_tx, di_pdf * specular_trans_val, di_pdf);
                };
            };
        }
        $else {
            $if(lobe_list.weights[0] > 0.f) {
                
                MicrofacetBSDF spec{albedo, alpha_val, metallic, ior,
                                    iridescence_val, iridescence_ior_val, iridescence_thickness_val,
                                    tnb_val,
                                    attenuation_val, conductor_k_val};
                p += lobe_list.weights[0] * spec.pdf(wo, wi);
            };

            $if(lobe_list.weights[1] > 0.f) {
                LambertianBSDF diffuse{albedo};
                p += lobe_list.weights[1] * diffuse.pdf(wo, wi, normal);
            };
            $if(lobe_list.weights[2] > 0.f) {
                FabricDiffuseBSDF fabric{albedo};
                p += lobe_list.weights[2] * fabric.pdf(wo, wi, normal);
            };
            $if(lobe_list.weights[3] > 0.f) {
                SubsurfaceBSDF sss{albedo * attenuation_val, sss_tx_color_val,
                                    ite(flatness_val > 0.f, diffuse_trans_val, 0.f), ior};
                p += lobe_list.weights[3] * sss.pdf(wo, wi, normal);
            };
            $if(lobe_list.weights[4] > 0.f) {
                MicrofacetTransmissionBSDF tx{
                    attenuation_val,
                    roughness_to_alpha(make_float2(roughness)),
                    1.f / ior, ior};
                p += lobe_list.weights[4] * tx.pdf(wo, wi, normal);
            };
#if NT_ENABLE_SHEEN_SAMPLING
            $if(lobe_list.count > 5u & lobe_list.weights[5] > 0.f) {
                SheenBSDF sheen{1.0f, sheen_tint_val, albedo, roughness};
                p += lobe_list.weights[5] * sheen.pdf(wo, wi, normal);
            };
#endif
        };
#if NT_ENABLE_SHEEN_SAMPLING
        
        p = p / max(pool_sum_sl, 1e-6f);
#endif
    };
    return p;
}

//==============================================================================
// Microfacet Transmission BSDF (Walter 2007)
//==============================================================================

Float3 MicrofacetTransmissionBSDF::evaluate(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    Float3 result = def(make_float3(0.0f));

    // P27j: world-frame iso path — no basis, no transposed products.
    Float NoV = abs(dot(wo, normal));
    Float NoL = abs(dot(wi, normal));

    $if(!(dot(wo, normal) * dot(wi, normal) > 0.0f)) {
        Float3 wh = normalize(wo + eta * wi);

        wh = ite(dot(wo, wh) < 0.0f, -wh, wh);

        Float F = fresnel_dielectric_entering_from_air(abs_dot(wo, wh), ior);
        Float D = ggx_distribution_iso_world(dot(normal, wh), alpha.x);
        Float G = ggx_G_iso_world(NoV, NoL, alpha.x);

        Float dot_wo_wh = dot(wo, wh);
        Float dot_wi_wh = dot(wi, wh);

        // Walter 2007 BTDF: (1-F) * D * G * |wo.wh| * |wi.wh| / (|wo.n| * |wi.n| * (wo.wh + eta*wi.wh)^2)
        Float denom = dot_wo_wh + eta * dot_wi_wh;
        Float btdf = (1.0f - F) * D * G * abs(dot_wo_wh) * abs(dot_wi_wh) /
                     (NoV * NoL * denom * denom);

        result = albedo * btdf;
    };

    return result;
}

template<bool WantPdf>
Float3 MicrofacetTransmissionBSDF::sample(
    Expr<float3> wo,
    Expr<float3> normal,
    Expr<float2> u,
    Float& out_pdf,
    Bool& out_is_transmission) const noexcept {
    // Dispersion-aware path with the feature neutralized (dispersion = 0):
    // value-identical to the monochromatic body — eta_tx collapses to `eta`
    // and the tint stays 1. The sink is a local; no caller reads it.
    Float3 tint_sink = def(make_float3(1.0f));
    return sample<WantPdf>(wo, normal, u, 0.5f, 0.0f,
                           out_pdf, out_is_transmission, tint_sink);
}

template<bool WantPdf>
Float3 MicrofacetTransmissionBSDF::sample(
    Expr<float3> wo,
    Expr<float3> normal,
    Expr<float2> u,
    Expr<float> u_disp,
    Expr<float> dispersion,
    Float& out_pdf,
    Bool& out_is_transmission,
    Float3& out_dispersion_tint) const noexcept {

    Float3x3 tnb = make_orthonormal_basis(normal);
    Float3 wo_local = transpose(tnb) * wo;

    // Stochastic dispersion pick (KHR_materials_dispersion). The Fresnel
    // branch split and the reflection lobe below stay at the d-line `ior` /
    // `eta` members — only the refraction geometry switches to the channel
    // IOR, so reflection-side p_hat stays RGB-stable. `eta` is a ratio
    // (eta_i/eta_t): reconstruct the glass-side absolute index, disperse it,
    // and rebuild the ratio with the same orientation. dispersion <= 0 →
    // dispersed_ior returns n_d and the ite forces the exact original `eta`.
#if NT_ENABLE_DISPERSION
    UInt  channel     = pick_dispersion_channel(u_disp);
    Bool  disp_on     = dispersion > 0.0f;
    Float glass_side  = ite(eta < 1.0f, 1.0f / max(eta, 1e-4f), eta);
    Float glass_side_c = dispersed_ior(glass_side, dispersion, channel);
    Float eta_tx      = ite(disp_on & (eta < 1.0f), 1.0f / glass_side_c,
                       ite(disp_on, glass_side_c, eta));
#else
    (void)u_disp;
    (void)dispersion;
    Float eta_tx = eta;
#endif

    // Sample microfacet normal
    Float3 wh_local = sample_ggx_wh(wo_local, alpha, u);
    Float F = fresnel_dielectric_entering_from_air(abs_dot(wo_local, wh_local), ior);

    Float3 wi_local = def(make_float3(0.0f));
    Float pdf_reflect = def(0.0f);
    Float pdf_transmit = def(0.0f);
    Bool is_transmission = def(false);

    // BUG-22(c): u.x also drives sample_ggx_wh above, so a plain `u.x < F`
    // correlates the lobe choice with the half-vector sample. Derive the
    // choice from a hash of the full u pair instead — threading a third
    // uniform through every bsdf.sample caller would shift the random
    // stream engine-wide, so the hash keeps the signature unchanged.
    Float u_lobe = fract(52.9829189f * fract(u.x * 0.06711056f + u.y * 0.00583715f));
    Bool chose_reflect = u_lobe < F;

    $if(chose_reflect) {
        // Reflection lobe (d-line IOR — dispersion in reflection is negligible)
        wi_local = reflect(-wo_local, wh_local);
        is_transmission = false;
    }
    $else {
        // Transmission lobe — refract through microfacet with the channel IOR
        Float cos_i = dot(wo_local, wh_local);
        Float sin2_t = eta_tx * eta_tx * (1.0f - cos_i * cos_i);
        $if(sin2_t < 1.0f) {
            wi_local = refract_dir(-wo_local, wh_local, eta_tx);
            // Make sure wi is on the opposite side from wo
            wi_local = ite(same_hemisphere(wo_local, wi_local), -wi_local, wi_local);
        }
        $else {
            // Total internal reflection
            wi_local = reflect(-wo_local, wh_local);
            is_transmission = false;
        };
        is_transmission = sin2_t < 1.0f;
    };

    // Compute PDFs for both lobes
    if constexpr (WantPdf) {
        Float d_wh = ggx_distribution(wh_local, alpha);
        Float g1_wo = ggx_G1(wo_local, alpha);
        Float pdf_wh = d_wh * g1_wo * abs_dot(wo_local, wh_local) / abs_cos_theta(wo_local);

        Float pdf_r = pdf_wh / (4.0f * abs_dot(wo_local, wh_local));

        // Transmission PDF: pdf_wh * |wi.wh| * eta^2 / (wo.wh + eta*wi.wh)^2
        // (eta-Jacobian at the channel ratio — matches the direction above)
        Float dot_wi_wh = abs_dot(wi_local, wh_local);
        Float dot_wo_wh = abs_dot(wo_local, wh_local);
        Float denom_t = dot_wo_wh + eta_tx * dot_wi_wh;
        Float pdf_t = pdf_wh * dot_wi_wh * eta_tx * eta_tx / max(denom_t * denom_t, 1e-10f);

        out_pdf = F * pdf_r + (1.0f - F) * pdf_t;
    }
    out_is_transmission = is_transmission;

#if NT_ENABLE_DISPERSION
    // 3·e_c on a dispersive transmitted pick; 1 otherwise (reflection / TIR /
    // dispersion off — value-identical to the monochromatic sample).
    out_dispersion_tint = ite(is_transmission & disp_on,
                              dispersion_channel_weight(channel),
                              make_float3(1.0f));
#else
    out_dispersion_tint = make_float3(1.0f);
#endif

    Float3 wi = tnb * wi_local;
    return wi;
}

Float MicrofacetTransmissionBSDF::pdf(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    // P27j: world-frame iso path — no basis, no transposed products.
    Float NoV = abs(dot(wo, normal));

    Float p = def(0.0f);

    Float3 wh = normalize(wo + eta * wi);
    wh = ite(dot(wo, wh) < 0.0f, -wh, wh);

    Float F = fresnel_dielectric_entering_from_air(abs_dot(wo, wh), ior);

    // Reflection PDF
    Float pdf_r = def(0.0f);
    $if(dot(wo, normal) * dot(wi, normal) > 0.0f) {
        // SM-7: |wo·wh|/(4·|wo·wh|) cancelled.
        Float3 wh_r = normalize(wo + wi);
        pdf_r = ggx_distribution_iso_world(dot(normal, wh_r), alpha.x)
            * ggx_G1_iso_world(NoV, alpha.x)
            / (4.0f * NoV);
    };

    // Transmission PDF
    Float pdf_t = def(0.0f);
    $if(!(dot(wo, normal) * dot(wi, normal) > 0.0f)) {
        Float dot_wo_wh = abs_dot(wo, wh);
        Float dot_wi_wh = abs_dot(wi, wh);
        Float denom = dot_wo_wh + eta * dot_wi_wh;
        pdf_t = ggx_pdf_iso_world(NoV, dot(normal, wh), dot(wo, wh), alpha.x)
            * dot_wi_wh * eta * eta / max(denom * denom, 1e-10f);
    };

    p = F * pdf_r + (1.0f - F) * pdf_t;
    return p;
}

//==============================================================================
// Dielectric BSDF (Combined Reflection + Transmission)
//==============================================================================

Float3 DielectricBSDF::evaluate(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    // All 10 fields explicit (view members carry no defaults) — trailing
    // values are the historical default member initializers. Third
    // construction class (M10 P2 taxonomy): fixed tangent (1,0,0)/sign 1
    // over `normal`, and the LOCAL ISOTROPIC alpha — never the view's
    // aspect-based alpha_val or rotated tnb_val.
    Float3x3 reflection_tnb = make_orthonormal_basis_tangent(
        luisa::compute::make_float3(1.f, 0.f, 0.f), 1.0f, normal);
    MicrofacetBSDF reflection{
        albedo, roughness_to_alpha(make_float2(roughness)), 0.0f, ior,
        0.0f, 1.3f, 0.0f,
        reflection_tnb,
        luisa::compute::make_float3(1.f, 1.f, 1.f),
        luisa::compute::make_float3(0.f, 0.f, 0.f)};
    MicrofacetTransmissionBSDF transmission{albedo, roughness_to_alpha(make_float2(roughness)),
                                             1.0f / ior, ior};

    Float3 F_eval = reflection.evaluate(wo, wi);
    Float3 T_eval = transmission.evaluate(wo, wi, normal);

    return F_eval + T_eval;
}

template<bool WantPdf>
Float3 DielectricBSDF::sample(
    Expr<float3> wo,
    Expr<float3> normal,
    Expr<float2> u,
    Float& out_pdf,
    Bool& out_is_transmission) const noexcept {

    MicrofacetTransmissionBSDF bsdf{albedo, roughness_to_alpha(make_float2(roughness)),
                                    1.0f / ior, ior};
    return bsdf.sample<WantPdf>(wo, normal, u, out_pdf, out_is_transmission);
}

template<bool WantPdf>
Float3 DielectricBSDF::sample(
    Expr<float3> wo,
    Expr<float3> normal,
    Expr<float2> u,
    Expr<float> u_disp,
    Expr<float> dispersion,
    Float& out_pdf,
    Bool& out_is_transmission,
    Float3& out_dispersion_tint) const noexcept {

    MicrofacetTransmissionBSDF bsdf{albedo, roughness_to_alpha(make_float2(roughness)),
                                    1.0f / ior, ior};
    return bsdf.sample<WantPdf>(wo, normal, u, u_disp, dispersion,
                                out_pdf, out_is_transmission, out_dispersion_tint);
}

Float DielectricBSDF::pdf(
    Expr<float3> wo,
    Expr<float3> wi,
    Expr<float3> normal) const noexcept {

    MicrofacetTransmissionBSDF bsdf{albedo, roughness_to_alpha(make_float2(roughness)),
                                    1.0f / ior, ior};
    return bsdf.pdf(wo, wi, normal);
}

}
