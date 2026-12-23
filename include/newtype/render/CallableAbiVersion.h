#pragma once

#include <cstdint>
#include <tuple>

#include <luisa/core/basic_types.h>

namespace newtype::render {

/// Layout version for everything that crosses the material-callable DLL
/// boundary by header inclusion: SurfaceData, MaterialData, and the
/// SurfaceResolveFn signature. The hot-reloader rebuilds a DLL only when its
/// SOURCE .cpp timestamp changes — a header-only layout change would leave a
/// stale-layout DLL loaded (silent UB). Every callable DLL exports
/// ntCallableAbiVersion() returning the version it was built against;
/// CallableDLLLoader::loadDLL force-rebuilds on mismatch or absence.
///
/// BUMP THIS whenever SurfaceData / MaterialData / the resolver signature
/// changes layout.
inline constexpr std::uint32_t kCallableAbiVersion = 3u;

/// LuisaCompute DSL layout fingerprint, derived from the headers so a
/// LuisaCompute update that changes the cross-boundary DSL ABI cannot
/// silently load a stale DLL. The incident this guards (2026-12-10
/// bfloat16 insertion): the upstream `basic_types` tuple grew by the
/// bfloat16/bfloat162/3/4 types, shifting every `LiteralExpr::Value`
/// variant alternative index — a DLL built against the old headers
/// constructed `float3` literals that the new luisa-ast read back as
/// `double2` ("Type mismatch: declared as vector<float,3>, got
/// vector<double,2>" in FunctionBuilder::literal). The alternative list of
/// that variant IS `luisa::basic_types`, so its element count changes on
/// exactly that class of edit. (A same-count reorder would slip through;
/// membership changes — the shape such ABI breaks actually take — cannot.)
///
/// `kCallableAbiVersion` stays the manually-bumped engine-layout half; the
/// composite below is what both sides actually export/compare.
inline constexpr std::uint32_t kCallableDslLayoutToken =
    static_cast<std::uint32_t>(std::tuple_size_v<luisa::basic_types>);

inline constexpr std::uint32_t kCallableAbiCheck =
    kCallableAbiVersion | (kCallableDslLayoutToken << 8u);

}
