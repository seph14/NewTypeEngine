#include "newtype/render/TextureConverter.h"
#include <optional>
#include "newtype/util/PixelOps.h"
#include "newtype/util/ParallelFor.h"
#include "cinder/app/App.h"
#include "cinder/ImageIo.h"
#include "cinder/Log.h"
#include <luisa/core/clock.h>
#include <cmath>
#include <algorithm>
#include <cstring>

namespace newtype::render {

using namespace luisa;
using namespace luisa::compute;

//==============================================================================
// TextureConverter - Texture Compression
//==============================================================================

namespace {

// Max mip levels for a compressed texture. The chain stops well before 1x1
// so every level stays a whole number of BC blocks.
constexpr uint kMaxCompressionMipLevels = 8u;

// Band sizes for util::parallel_for — thread spin-up only pays off above these.
constexpr uint64_t kRowGrain = 16u;          // rows per band (band iterators)
constexpr uint64_t kElementGrain = 65536u;   // float/half elements per band

// Shared gate checks for both compression entry points, so their skip
// decisions — and the caller's uncompressed fallback — always agree.
bool compression_gates_pass(uint2 size, PixelStorage storage, Device &device) {
    // BCn operates on 4x4 blocks and every mip level must be block-aligned,
    // so only accept sources >= 4x4 with both dimensions multiples of 4.
    if (size.x < 4u || size.y < 4u ||
        (size.x & 3u) != 0u || (size.y & 3u) != 0u) {
        CI_LOG_D("Skipping compression of " << size.x << "x" << size.y
                 << " texture (BCn requires dimensions >= 4 and multiples of 4)");
        return false;
    }
    // DX12 buffer->texture copies require a 256-byte-aligned row pitch, and
    // the DX backend aborts on violation. BC6/BC7 block rows are (w/4)*16
    // bytes and the BYTE4/HALF4 intermediates are w*4/w*8 bytes, so every
    // uploaded level — including level 0 — needs a width that is a multiple
    // of 64 to stay copyable.
    if ((size.x & 63u) != 0u) {
        CI_LOG_D("Skipping compression of " << size.x << "x" << size.y
                 << " texture (DX12 copy row-pitch alignment requires width % 64 == 0)");
        return false;
    }
    // The compressor input images are HALF4/BYTE4; level data in any other
    // layout would reinterpret the bytes.
    if (storage != PixelStorage::HALF4 && storage != PixelStorage::FLOAT4) {
        CI_LOG_D("Skipping compression: unsupported source storage (need HALF4 or FLOAT4)");
        return false;
    }
    if (!device.extension<TexCompressExt>()) {
        CI_LOG_W("TexCompressExt not available, skipping compression");
        return false;
    }
    return true;
}

// Mip count: keep halving while the level stays a whole number of blocks
// AND keeps a 256-byte-aligned row pitch (mip width % 64 == 0, see the
// level-0 check above). Samplers are trilinear with implicit-LOD
// sampling, so every level of the compressed image must be initialized —
// leaving any level unwritten feeds garbage to minified pixels.
uint compression_mip_levels(uint2 size) {
    uint levels = 1u;
    while (levels < kMaxCompressionMipLevels) {
        uint mw = size.x >> levels;
        uint mh = size.y >> levels;
        if (mw < 64u || (mw & 63u) != 0u || mh < 4u || (mh & 3u) != 0u) break;
        ++levels;
    }
    return levels;
}

// Shared compression core. Caller has passed the gates and provides level 0
// as a borrowed span (no copy of the largest buffer); this builds the CPU
// mip chain (box-filtered 2x2 — exact here since dimensions halve), uploads
// the compressor input, runs GPU compression per level and returns the
// compressed image (invalid on compression failure — caller keeps the
// uncompressed data). srcStorage only feeds the reduction log line.
Image<float> compress_levels(uint2 size, uint levels,
                             luisa::span<const luisa::float4> level0,
                             PixelStorage srcStorage,
                             Device &device, Stream &stream,
                             PixelStorage format) {
    // Mip levels 1..levels-1 (level 0 stays borrowed from the caller).
    std::vector<luisa::float4> levelPixels[kMaxCompressionMipLevels];
    for (uint l = 1u; l < levels; ++l) {
        uint sw = size.x >> (l - 1u), sh = size.y >> (l - 1u);
        uint dw = size.x >> l,        dh = size.y >> l;
        const auto* src = (l == 1u) ? level0.data() : levelPixels[l - 1u].data();
        auto& dst = levelPixels[l];
        dst.resize(static_cast<size_t>(dw) * dh);
        util::parallel_for(dh, kRowGrain, [&](uint64_t y0, uint64_t y1) {
            util::boxDownsample2x2(src + 2u * y0 * sw, sw,
                                   dst.data() + y0 * dw, dw,
                                   static_cast<uint>(y1 - y0));
        });
    }

    // Compressor input per target format:
    // - BC7 is UNORM: quantize each level to 8-bit on the CPU (lossless for 8-bit-origin data).
    // - BC6H is HDR half: keep the full range so emissive survives.
    const bool isHdr = (format == PixelStorage::BC6);
    Image<float> mipped = device.create_image<float>(
        isHdr ? PixelStorage::HALF4 : PixelStorage::BYTE4, size, levels, true);  // sim-access
    for (uint l = 0u; l < levels; ++l) {
        const auto* level = (l == 0u) ? level0.data() : levelPixels[l].data();
        size_t n = static_cast<size_t>(size.x >> l) * (size.y >> l);
        if (isHdr) {
            vector<half4> pixels(n);
            auto* src = reinterpret_cast<const float*>(level);
            auto* dst = reinterpret_cast<luisa::half*>(pixels.data());
            util::parallel_for(n * 4u, kElementGrain, [&](uint64_t a, uint64_t b) {
                util::f32ToF16(src + a, dst + a, static_cast<size_t>(b - a));
            });
            stream << mipped.view(l).copy_from(pixels.data());
        } else {
            // BYTE4 = 4 bytes/texel in RGBA order
            std::vector<uint8_t> pixels(n * 4u);
            util::parallel_for(n, kElementGrain, [&](uint64_t a, uint64_t b) {
                util::quantizeUnorm8(level + a, pixels.data() + a * 4u,
                                     static_cast<size_t>(b - a));
            });
            stream << mipped.view(l).copy_from(pixels.data());
        }
    }

    // Run GPU compression per level. BC6/BC7 blocks are 16 bytes; with all
    // levels block-aligned, level l is (w/4)*(h/4) blocks = w*h bytes.
    Clock clk;
    clk.tic();

    auto tex_ext = device.extension<TexCompressExt>();
    size_t totalUints = 0u;
    for (uint l = 0u; l < levels; ++l) {
        totalUints += static_cast<size_t>(size.x >> l) * (size.y >> l) / 4u;
    }
    Buffer<uint> staging = device.create_buffer<uint>(totalUints);

    TexCompressExt::Result result = TexCompressExt::Result::Success;
    size_t offset = 0u;
    for (uint l = 0u; l < levels && result == TexCompressExt::Result::Success; ++l) {
        size_t uints = static_cast<size_t>(size.x >> l) * (size.y >> l) / 4u;
        result = isHdr
            ? tex_ext->compress_bc6h(stream, mipped.view(l), staging.view(offset, uints))
            // BC7 — alpha_importance=0 for albedo/RMA, could be higher for alpha textures
            : tex_ext->compress_bc7(stream, mipped.view(l), staging.view(offset, uints), 0.0f);
        offset += uints;
    }
    stream << synchronize();

    if (result != TexCompressExt::Result::Success) {
        CI_LOG_W("Texture compression failed (format="
                 << (isHdr ? "BC6H" : "BC7")
                 << "), keeping uncompressed");
        return {};
    }

    auto compressed = device.create_image<float>(format, size, levels, true);  // sim-access (compute+graphics reads)
    offset = 0u;
    for (uint l = 0u; l < levels; ++l) {
        size_t uints = static_cast<size_t>(size.x >> l) * (size.y >> l) / 4u;
        stream << compressed.view(l).copy_from(staging.view(offset, uints));
        offset += uints;
    }
    stream << synchronize();

    auto elapsed = clk.toc();
    auto texelCount = static_cast<size_t>(size.x) * size.y;
    auto srcBytes = static_cast<uint64_t>(texelCount) *
        (srcStorage == PixelStorage::HALF4 ? 8u : 16u);
    auto dstBytes = static_cast<uint64_t>(totalUints) * 4u;
    CI_LOG_D("Compressed " << size.x << "x" << size.y << " texture to "
             << (isHdr ? "BC6H" : "BC7") << " (" << levels << " mips) in "
             << elapsed << " ms"
             << " (" << srcBytes << " -> " << dstBytes << " bytes, "
             << (srcBytes / std::max(dstBytes, uint64_t{1})) << "x reduction)");

    return compressed;
}

// ===== Mipchain generation (uncompressed path) =====

// Build mip levels 1..levels-1 as float4 from a borrowed level 0. Box
// filter with edge clamping (util::boxDownsampleMip) — the exact-halving
// case is bit-identical to the BCn chain builder above.
std::vector<std::vector<luisa::float4>> build_mip_chain(
    uint2 size, uint levels, luisa::span<const luisa::float4> level0) {
    std::vector<std::vector<luisa::float4>> chain(levels);
    for (uint l = 1u; l < levels; ++l) {
        uint sw = std::max(size.x >> (l - 1u), 1u);
        uint sh = std::max(size.y >> (l - 1u), 1u);
        uint dw = std::max(size.x >> l, 1u);
        uint dh = std::max(size.y >> l, 1u);
        const auto* src = (l == 1u) ? level0.data() : chain[l - 1u].data();
        auto& dst = chain[l];
        dst.resize(static_cast<size_t>(dw) * dh);
        // Band [y0, y1) covers DESTINATION rows; destination row y reads
        // source rows 2y/2y+1, so the band must start 2*y0 source rows in
        // (same as compress_levels' boxDownsample2x2 call) and hand the
        // helper the remaining height — boxDownsampleMip clamps its last
        // row against `sh` relative to the pointer it receives.
        util::parallel_for(dh, kRowGrain, [&](uint64_t y0, uint64_t y1) {
            util::boxDownsampleMip(src + 2u * y0 * sw, sw,
                                   sh - 2u * static_cast<uint>(y0),
                                   dst.data() + y0 * dw, dw,
                                   static_cast<uint>(y1 - y0));
        });
    }
    return chain;
}

}

uint TextureConverter::full_mip_levels(uint width, uint height) noexcept {
    uint largest = std::max(width, height);
    uint levels = 1u;
    while (largest > 1u) {
        largest >>= 1u;
        ++levels;
    }
    return levels;
}

void TextureConverter::upload_image_with_mips(
    Image<float>& image,
    luisa::span<const luisa::float4> level0,
    Device& device,
    Stream* stream) {

    auto size = image.size();
    uint levels = image.mip_levels();
    auto storage = image.storage();

    switch (storage) {
        case PixelStorage::FLOAT4: case PixelStorage::HALF4:
        case PixelStorage::FLOAT1: case PixelStorage::HALF1:
            break;
        default:
            CI_LOG_E("upload_image_with_mips: unsupported storage for "
                     << size.x << "x" << size.y << " image, skipping upload");
            return;
    }

    auto chain = build_mip_chain(size, levels, level0);

    // Caller's stream: enqueue without sync (queues with the caller's
    // subsequent bindless update). Null stream: synchronized throwaway
    // stream so the image is fully resident on return — createTexture's
    // discipline. Per-level conversion buffers are transient (the DX
    // backend consumes host memory at record time, as compress_levels'
    // loop-local vectors already rely on).
    Stream localStream;
    if (stream == nullptr) {
        localStream = device.create_stream(StreamTag::GRAPHICS);
    }
    Stream& s = stream ? *stream : localStream;

    for (uint l = 0u; l < levels; ++l) {
        const auto* level = (l == 0u) ? level0.data() : chain[l].data();
        size_t n = static_cast<size_t>(std::max(size.x >> l, 1u)) *
                   std::max(size.y >> l, 1u);
        switch (storage) {
            case PixelStorage::FLOAT4: {
                s << image.view(l).copy_from(level);
                break;
            }
            case PixelStorage::HALF4: {
                vector<half4> pixels(n);
                auto* src = reinterpret_cast<const float*>(level);
                auto* dst = reinterpret_cast<luisa::half*>(pixels.data());
                util::parallel_for(n * 4u, kElementGrain, [&](uint64_t a, uint64_t b) {
                    util::f32ToF16(src + a, dst + a, static_cast<size_t>(b - a));
                });
                s << image.view(l).copy_from(pixels.data());
                break;
            }
            case PixelStorage::FLOAT1: {
                vector<float> pixels(n);
                util::parallel_for(n, kElementGrain, [&](uint64_t a, uint64_t b) {
                    for (uint64_t i = a; i < b; i++) pixels[i] = level[i].x;
                });
                s << image.view(l).copy_from(pixels.data());
                break;
            }
            case PixelStorage::HALF1: {
                vector<luisa::half> pixels(n);
                util::parallel_for(n, kElementGrain, [&](uint64_t a, uint64_t b) {
                    for (uint64_t i = a; i < b; i++) pixels[i] = static_cast<luisa::half>(level[i].x);
                });
                s << image.view(l).copy_from(pixels.data());
                break;
            }
            default:
                break;
        }
    }

    if (stream == nullptr) {
        s << synchronize();
    }
}



Image<float> TextureConverter::compressTexture(
    const Image<float>& source,
    Device& device,
    Stream& stream,
    PixelStorage format) {

    if (!source.valid()) {
        return {};
    }
    auto size = source.size();
    if (!compression_gates_pass(size, source.storage(), device)) {
        return {};  // Caller keeps the uncompressed texture
    }
    uint levels = compression_mip_levels(size);

    std::vector<luisa::float4> level0;
    size_t texelCount = static_cast<size_t>(size.x) * size.y;
    if (source.storage() == PixelStorage::HALF4) {
        vector<half4> tmp(texelCount);
        stream << source.view(0).copy_to(luisa::span{tmp})
               << synchronize();
        level0.resize(texelCount);
        auto* src = reinterpret_cast<const luisa::half*>(tmp.data());
        auto* dst = reinterpret_cast<float*>(level0.data());
        util::parallel_for(texelCount * 4u, kElementGrain,
                           [&](uint64_t a, uint64_t b) {
                               util::f16ToF32(src + a, dst + a,
                                              static_cast<size_t>(b - a));
                           });
    } else {
        level0.resize(texelCount);
        stream << source.view(0).copy_to(luisa::span{level0})
               << synchronize();
    }

    return compress_levels(size, levels, luisa::span{level0},
                           source.storage(), device, stream, format);
}

Image<float> TextureConverter::compressTextureCPU(
    uint width,
    uint height,
    const float* rgba,
    Device& device,
    Stream& stream,
    PixelStorage format) {

    if (rgba == nullptr) {
        return {};
    }
    auto size = luisa::make_uint2(width, height);
    // CPU float data is FLOAT4 by construction.
    if (!compression_gates_pass(size, PixelStorage::FLOAT4, device)) {
        return {};
    }
    uint levels = compression_mip_levels(size);

    // Copy into an aligned float4 buffer — the caller's float array is only
    // guaranteed 4-byte aligned.
    std::vector<luisa::float4> level0(static_cast<size_t>(width) * height);
    std::memcpy(level0.data(), rgba, level0.size() * sizeof(luisa::float4));

    return compress_levels(size, levels, luisa::span{level0},
                           PixelStorage::FLOAT4, device, stream, format);
}

Image<float> TextureConverter::compressTextureCPU(
    uint width,
    uint height,
    const luisa::float4* rgba,
    Device& device,
    Stream& stream,
    PixelStorage format) {

    if (rgba == nullptr) {
        return {};
    }
    auto size = luisa::make_uint2(width, height);
    if (!compression_gates_pass(size, PixelStorage::FLOAT4, device)) {
        return {};
    }
    uint levels = compression_mip_levels(size);

    // Borrow the caller's buffer — no level-0 copy (128 MiB at 4K). The
    // buffer is only read; the caller keeps it valid for its own uses
    // (fallback upload, CDF build) afterwards.
    return compress_levels(size, levels,
                           luisa::span{rgba, static_cast<size_t>(width) * height},
                           PixelStorage::FLOAT4, device, stream, format);
}

//==============================================================================
// MaterialTextureLoader
//==============================================================================

MaterialTextureLoader::MaterialTextureLoader(Device& device)
    : mDevice(device) {
}

MaterialTextures MaterialTextureLoader::loadMaterial(
    const std::filesystem::path& folderPath,
    const std::string& name,
    const TextureCompressionSettings& compression,
    Stream* uploadStream) {

    CI_LOG_D("Loading material '" << name << "' from " << folderPath
             << (compression.enableCompression ? " (with BCn compression)" : ""));

    MaterialTextures textures;

    // Capture CPU pixels for the textures this load will compress, deferring their upload: the compressor then runs straight from the captured float4 buffer and the uncompressed GPU upload is skipped entirely when compression succeeds. Textures whose compress flag is off — and everything when compression is disabled — upload immediately.
    auto captureIf = [&](bool compressFlag, luisa::vector<luisa::float4>& pixels) {
        return (compression.enableCompression && compressFlag) ? &pixels
                                                               : nullptr;
    };

    // Try to load each texture type with multiple suffix variations.
    // sRGB decode is applied to color data only (albedo/emissive); normals
    // and RMA are non-color data and must not be converted.
    textures.albedo = tryLoadTexture(folderPath, name, {
        "_albedo", "_diffuse", "_color", "_basecolor", "_base_color",
        "_Albedo", "_Diffuse", "_Color", "",  // Empty suffix tries {name}.png directly
    }, true, uploadStream, captureIf(compression.compressAlbedo, textures.albedoPixels));

    textures.normal = tryLoadTexture(folderPath, name, {
        "_normal", "_nrm", "_n", "_Normal", "_N"
    }, false, uploadStream, captureIf(compression.compressNormal, textures.normalPixels));

    textures.emissive = tryLoadTexture(folderPath, name, {
        "_emissive", "_emission", "_emi", "_e",
        "_Emissive", "_Emission", "_E"
    }, true, uploadStream, captureIf(compression.compressEmissive, textures.emissivePixels));

    Image<float> combinedRMA = tryLoadTexture(folderPath, name, {
        "_rma", "_orm", "_rmo", "_RMA", "_ORM", "_RMO"
    }, false, uploadStream, captureIf(compression.compressRMA, textures.rmaPixels));

    if (combinedRMA.valid() && combinedRMA.size().x >= 4u) {
        CI_LOG_D("  Using combined RMA texture");
        textures.rma = std::move(combinedRMA);
    } else {
        // No combined RMA found — try separate roughness/metallic/AO maps.
        // The separate sources upload immediately — packRMA reads them back from the GPU (three downloads, independent of compression).
        Image<float> roughness = tryLoadTexture(folderPath, name, {
            "_roughness", "_rough", "_r", "_Roughness", "_R"
        }, false, uploadStream);
        Image<float> metallic = tryLoadTexture(folderPath, name, {
            "_metallic", "_metal", "_m", "_Metallic", "_M"
        }, false, uploadStream);
        Image<float> ao = tryLoadTexture(folderPath, name, {
            "_ao", "_ambient_occlusion", "_occlusion", "_AO",
            "_AmbientOcclusion", "_Occlusion"
        }, false, uploadStream);

        if (roughness.valid() || metallic.valid() || ao.valid()) {
            CI_LOG_D("  No combined RMA found, packing separate textures");
            textures.rma = packRMA(roughness, metallic, ao,
                                   captureIf(compression.compressRMA, textures.rmaPixels),
                                   uploadStream);
        } else {
            // No RMA data on disk — leave the slot invalid so the shader-side
            // -1 fallback samples the material's own roughness/metallic
            // constants (a bound default placeholder would override them).
            // Drop any stale capture (e.g. a loaded-but-too-small combined
            // RMA) so tryCompress never uploads pixels without an image.
            textures.rmaPixels.clear();
            textures.rmaPixels.shrink_to_fit();
            CI_LOG_D("  No RMA texture found - shader falls back to material "
                     "roughness/metallic constants");
        }
    }

    if (compression.enableCompression) {
        // Compress on the caller's upload stream when available; otherwise a
        // synchronized throwaway stream (compress_levels syncs before return).
        luisa::compute::Stream fallbackStream;
        if (!uploadStream)
            fallbackStream = mDevice.create_stream(StreamTag::GRAPHICS);
        Stream& compressStream = uploadStream ? *uploadStream : fallbackStream;

        // Fallback for a deferred (created-but-empty) image whose compression was skipped or failed: upload the captured pixels — with the full mip chain (deferred images are created with all levels, and every level must be initialized or trilinear sampling reads garbage). upload_image_with_mips stream discipline: caller's stream with no sync, else a synchronized throwaway stream. HALF4 images round-trip the halfs through f32ToF16, which is lossless on half-origin values.
        auto uploadCaptured = [&](Image<float>& tex,
                                  const luisa::vector<luisa::float4>& pixels) {
            TextureConverter::upload_image_with_mips(
                tex, luisa::span{pixels}, mDevice, uploadStream);
        };

        auto tryCompress = [&](Image<float>& tex,
                               luisa::vector<luisa::float4>& pixels,
                               bool shouldCompress, PixelStorage format) {
            if (!pixels.empty()) {
                // Pixels captured at decode: compress straight from CPU
                // memory (no uncompressed GPU round trip); the gates re-check
                // inside, so skip/failure falls through to the upload.
                if (shouldCompress && tex.valid()) {
                    auto size = tex.size();
                    auto compressed = TextureConverter::compressTextureCPU(
                        size.x, size.y, pixels.data(), mDevice, compressStream, format);
                    if (compressed.valid()) {
                        tex = std::move(compressed);
                    } else {
                        uploadCaptured(tex, pixels);
                    }
                } else {
                    uploadCaptured(tex, pixels);
                }
                pixels.clear();
                pixels.shrink_to_fit();
            } else if (shouldCompress && tex.valid() &&
                       tex.size().x >= 4u && tex.size().y >= 4u) {
                // No captured pixels (texture arrived pre-uploaded) — the GPU download path.
                auto compressed = TextureConverter::compressTexture(tex, mDevice, compressStream, format);
                if (compressed.valid()) {
                    tex = std::move(compressed);
                }
            }
        };

        tryCompress(textures.albedo,   textures.albedoPixels,   compression.compressAlbedo,   PixelStorage::BC7);
        tryCompress(textures.normal,   textures.normalPixels,   compression.compressNormal,   PixelStorage::BC7);
        tryCompress(textures.rma,      textures.rmaPixels,      compression.compressRMA,      PixelStorage::BC7);
        tryCompress(textures.emissive, textures.emissivePixels, compression.compressEmissive, PixelStorage::BC6);
    }

    // Bindless indices stay -1 until actually emplaced into a BindlessArray
    // (MaterialPool::uploadMaterialTextures or MaterialTextureLoader::addToBindless).
    textures.albedoIdx   = -1;
    textures.normalIdx   = -1;
    textures.rmaIdx      = -1;
    textures.emissiveIdx = -1;

    return textures;
}

uint MaterialTextureLoader::addToBindless(
    MaterialTextures& textures,
    BindlessArray& bindless,
    Stream& stream) {

    uint nextIdx = 0;

    auto assignSlot = [&](const Image<float>& img, int& idx) {
        if (img.valid() && idx < 0) {
            uint slot = nextIdx++;
            bindless.emplace_on_update(slot, img, Sampler::linear_linear_mirror());
#if NT_ENABLE_RAYCONES
            // Pack like MaterialPool::uploadMaterialTextures — shader fetch
            // sites unpack {slot, mipLevels, baseLOD} from these indices
            // (RayCones.h). A raw slot here would decode mipLevels=0 and
            // silently clamp every fetch of this texture to mip 0.
            auto sz = img.size();
            idx = TextureConverter::pack_texture_slot(
                slot, img.mip_levels(), sz.x, sz.y);
#else
            idx = static_cast<int>(slot);
#endif
        }
    };

    assignSlot(textures.albedo, textures.albedoIdx);
    assignSlot(textures.normal, textures.normalIdx);
    assignSlot(textures.rma, textures.rmaIdx);
    assignSlot(textures.emissive, textures.emissiveIdx);

    stream << bindless.update();

    return nextIdx;
}

Image<float> MaterialTextureLoader::tryLoadTexture(
    const std::filesystem::path& folder,
    const std::string& name,
    const std::vector<std::string>& suffixes,
    bool srgbToLinear,
    Stream* uploadStream,
    luisa::vector<luisa::float4>* outPixels) {

    const std::vector<std::string> extensions = {
        ".png", ".jpg", ".jpeg", ".tga", ".bmp", ".tif", ".tiff", ".exr", ".hdr"
    };

    for (const auto& suffix : suffixes) {
        for (const auto& ext : extensions) {
            auto path = folder / (name + suffix + ext);

            try {
                if (std::filesystem::exists(path)) {
                    CI_LOG_V("  Loading texture: " << path);
                    return TextureConverter::loadFile(path, mDevice, uploadStream,
                                                      srgbToLinear, outPixels,
                                                      outPixels != nullptr);
                }
            } catch (...) {
            }

            try {
                auto assetPath = path.string();
                // Remove leading "assets/" if present for Cinder's loadAsset
                if (assetPath.find("assets/") == 0) {
                    assetPath = assetPath.substr(7);
                }

                auto source = ci::app::loadAsset(assetPath);
                if (source) {
                    CI_LOG_V("  Loading asset texture: " << assetPath);
                    return TextureConverter::loadAsset(path, mDevice, uploadStream,
                                                       true, srgbToLinear, outPixels,
                                                       outPixels != nullptr);
                }
            } catch (...) {
            }
        }
    }

    // Return an invalid image on miss — the existing shader-side -1 fallbacks
    // take over (geometric normal, constant roughness/metallic, emission).
    // A white placeholder would decode to a tilted tangent normal (1,1,0)
    // for normal maps and tint every missing channel.
    CI_LOG_V("  Texture not found: " << (folder / name));
    return {};
}

Image<float> MaterialTextureLoader::createPlaceholderTexture(float value) {
    const float pixels[] = {value, value, value, 1.0f};

    auto image = mDevice.create_image<float>(PixelStorage::FLOAT4, 1, 1, 1u, true);  // sim-access
    auto stream = mDevice.create_stream(StreamTag::GRAPHICS);
    stream << image.copy_from(pixels)
           << synchronize();

    return image;
}

Image<float> MaterialTextureLoader::createPlaceholderRMATexture() {
    // Default RMA values: R=0.5 (medium roughness), G=0.0 (non-metallic), B=1.0 (full AO)
    const float pixels[] = {0.5f, 0.0f, 1.0f, 1.0f};

    auto image = mDevice.create_image<float>(PixelStorage::FLOAT4, 1, 1, 1u, true);  // sim-access
    auto stream = mDevice.create_stream(StreamTag::GRAPHICS);
    stream << image.copy_from(pixels)
           << synchronize();

    return image;
}

Image<float> MaterialTextureLoader::createPlaceholderNormalTexture() {
    // Flat normal pointing in +Z direction (0, 0, 1) in tangent space
    // Stored as (R, G, B) = (X, Y, Z) mapped to [0, 1]
    // So (0, 0, 1) becomes (0.5, 0.5, 1.0)
    const float pixels[] = {0.5f, 0.5f, 1.0f, 1.0f};

    auto image = mDevice.create_image<float>(PixelStorage::FLOAT4, 1, 1, 1u, true);  // sim-access
    auto stream = mDevice.create_stream(StreamTag::GRAPHICS);
    stream << image.copy_from(pixels)
           << synchronize();

    return image;
}

Image<float> MaterialTextureLoader::packRMA(
    const Image<float>& roughness,
    const Image<float>& metallic,
    const Image<float>& ao,
    luisa::vector<luisa::float4>* outPixels,
    luisa::compute::Stream* uploadStream) {

    bool allPlaceholders = true;
    uint width = 1, height = 1;

    auto checkAndGetSize = [&](const Image<float>& img, float placeholderValue) {
        if (img.valid()) {
            uint2 size = img.size();
            if (size.x > 1 || size.y > 1) {
                allPlaceholders = false;
                width = std::max(width, size.x);
                height = std::max(height, size.y);
            }
        }
    };

    checkAndGetSize(roughness, 0.5f);
    checkAndGetSize(metallic, 0.0f);
    checkAndGetSize(ao, 1.0f);

    if (allPlaceholders) {
        CI_LOG_V("  All RMA textures are placeholders, using default");
        // The placeholder uploads itself; drop any stale capture (e.g. from a
        // loaded-but-too-small combined RMA) so the caller never sees pixels
        // that don't match the returned image.
        if (outPixels) {
            outPixels->clear();
            outPixels->shrink_to_fit();
        }
        return createPlaceholderRMATexture();
    }

    CI_LOG_V("  Packing RMA texture: " << width << "x" << height);

    // Same-stream FIFO: the caller's upload stream orders each copy_to
    // behind the uploads that produced these images. Creating an unsynchronized
    // stream here raced the async upload path (BUG-22e): the downloads could
    // read textures whose copy_from had not completed. With no caller stream
    // the uploads were already synchronized, so a private stream stays safe.
    std::optional<luisa::compute::Stream> owned_stream;
    if (uploadStream == nullptr)
        owned_stream.emplace(mDevice.create_stream(StreamTag::GRAPHICS));
    luisa::compute::Stream& stream = uploadStream ? *uploadStream : *owned_stream;

    // Create combined RMA texture (with mip chain when ray cones are on —
    // the RMA fetches at the cone-selected LOD like every other material map)
    const uint mip_levels =
#if NT_ENABLE_RAYCONES
        TextureConverter::full_mip_levels(width, height);
#else
        1u;
#endif
    Image<float> rma = mDevice.create_image<float>(PixelStorage::HALF4, width, height, mip_levels, true);  // sim-access

    // Helper to read a texture channel as floats resampled to the target
    // size. Downloads in the texture's native storage (a fixed float4 buffer
    // would either trip the debug size assertion or reinterpret half data as
    // float garbage), extracts the R channel, and converts in bulk.
    auto readChannel = [&](const Image<float>& tex, float defaultValue) -> vector<float> {
        vector<float> channel(static_cast<size_t>(width) * height, defaultValue);

        if (!tex.valid()) return channel;
        uint2 texSize = tex.size();
        if (texSize.x <= 1u && texSize.y <= 1u) return channel;

        size_t texelCount = static_cast<size_t>(texSize.x) * texSize.y;
        vector<float> chan(texelCount);
        if (tex.storage() == PixelStorage::HALF4) {
            vector<half4> tmp(texelCount);
            stream << tex.copy_to(luisa::span{tmp}) << synchronize();
            // Strided gather of the R channel into contiguous halfs, then one
            // bulk half->float pass (F16C 8-wide when available)
            vector<luisa::half> xs(texelCount);
            util::parallel_for(static_cast<uint64_t>(texelCount), kElementGrain,
                               [&](uint64_t a, uint64_t b) {
                for (uint64_t i = a; i < b; i++) xs[i] = tmp[i].x;
            });
            util::parallel_for(static_cast<uint64_t>(texelCount), kElementGrain,
                               [&](uint64_t a, uint64_t b) {
                util::f16ToF32(xs.data() + a, chan.data() + a,
                               static_cast<size_t>(b - a));
            });
        } else if (tex.storage() == PixelStorage::FLOAT4) {
            vector<float4> tmp(texelCount);
            stream << tex.copy_to(luisa::span{tmp}) << synchronize();
            util::parallel_for(static_cast<uint64_t>(texelCount), kElementGrain,
                               [&](uint64_t a, uint64_t b) {
                for (uint64_t i = a; i < b; i++) chan[i] = tmp[i].x;
            });
        } else {
            CI_LOG_W("  packRMA: unsupported texture storage, using default channel");
            return channel;
        }

        util::parallel_for(static_cast<uint64_t>(height), kRowGrain,
                           [&](uint64_t y0, uint64_t y1) {
            for (uint64_t y = y0; y < y1; ++y) {
                for (uint x = 0; x < width; ++x) {
                    uint srcX = (x * texSize.x) / width;
                    uint srcY = (static_cast<uint>(y) * texSize.y) / height;
                    channel[y * width + x] = chan[srcY * texSize.x + srcX];
                }
            }
        });
        return channel;
    };

    auto roughnessChannel = readChannel(roughness, 0.5f);
    auto metallicChannel = readChannel(metallic, 0.0f);
    auto aoChannel = readChannel(ao, 1.0f);

    // Interleave channels as float4 (kept alive for the mip upload below),
    // then one bulk float->half pass into the HALF4 capture buffer
    vector<half4> rmaPixels(static_cast<size_t>(width) * height);
    std::vector<luisa::float4> combined(static_cast<size_t>(width) * height);
    util::parallel_for(static_cast<uint64_t>(width) * height, kElementGrain,
                       [&](uint64_t a, uint64_t b) {
        for (uint64_t i = a; i < b; i++) {
            combined[i] = make_float4(
                roughnessChannel[i],   // R: Roughness
                metallicChannel[i],    // G: Metallic
                aoChannel[i],          // B: AO
                1.0f);                 // A: Unused
        }
    });
    {
        auto* src = reinterpret_cast<const float*>(combined.data());
        auto* dst = reinterpret_cast<luisa::half*>(rmaPixels.data());
        util::parallel_for(static_cast<uint64_t>(width) * height * 4u, kElementGrain,
                           [&](uint64_t a, uint64_t b) {
            util::f32ToF16(src + a, dst + a, static_cast<size_t>(b - a));
        });
    }

    if (outPixels) {
        // Deferred-upload capture: emit f16ToF32 of the built halfs — the exact pixels the compressor consumes — and skip the upload; loadMaterial compresses from this buffer or uploads it on fallback.
        size_t texelCount = static_cast<size_t>(width) * height;
        outPixels->resize(texelCount);
        auto* src = reinterpret_cast<const luisa::half*>(rmaPixels.data());
        auto* dst = reinterpret_cast<float*>(outPixels->data());
        util::parallel_for(static_cast<uint64_t>(texelCount) * 4u, kElementGrain,
                           [&](uint64_t a, uint64_t b) {
            util::f16ToF32(src + a, dst + a,
                           static_cast<size_t>(b - a));
        });
    } else {
        // Upload combined texture. The chain filters the float4 combined values; level 0 converts through f32ToF16.
        TextureConverter::upload_image_with_mips(
            rma, luisa::span{combined}, mDevice, nullptr);
    }

    return rma;
}

//==============================================================================
// TextureConverter - Pixel Format Conversion
//==============================================================================

// Note: GPU alignment requires 4-component formats (BYTE4, FLOAT4)
// even for RGB images without alpha. Single-channel images use BYTE1/FLOAT1.

PixelStorage TextureConverter::getStorageFormat(const ci::Surface8u& surface) {
    // Always use BYTE4 for GPU alignment (RGB images padded with alpha=1.0f)
    return PixelStorage::BYTE4;
}

PixelStorage TextureConverter::getStorageFormat(const ci::Surface32f& surface) {
    // Always use FLOAT4 for GPU alignment (RGB images padded with alpha=1.0f)
    return PixelStorage::FLOAT4;
}

PixelStorage TextureConverter::getStorageFormat(const ci::Channel8u& channel) {
    return PixelStorage::BYTE1;
}

PixelStorage TextureConverter::getStorageFormat(const ci::Channel32f& channel) {
    return PixelStorage::FLOAT1;
}

//==============================================================================
// TextureConverter - Surface8u
//==============================================================================

Image<float> TextureConverter::createTexture(
    const ci::Surface8u& surface,
    Device& device,
    Stream* stream,
    bool srgbToLinear,
    luisa::vector<luisa::float4>* captureParity,
    bool deferUpload,
    bool generateMipmaps) {

    auto width = surface.getWidth();
    auto height = surface.getHeight();

    CI_LOG_V("Creating Image from Surface8u: " << width << "x" << height
             << " (HALF4, uint8->float"
             << (srgbToLinear ? " + sRGB->linear decode" : "")
             << (generateMipmaps ? " + mip chain" : "") << ")");

    // Use HALF4 storage for compatibility with bindless arrays on all backends
    const uint mip_levels = generateMipmaps ? full_mip_levels(width, height) : 1u;
    Image<float> image = device.create_image<float>(
        PixelStorage::HALF4, width, height, mip_levels, true);  // sim-access

    // Decode into a float4 staging buffer first (band-parallel, LUT-decoded
    // sRGB), then bulk-convert to half4 — per-texel half casts and a pow per
    // channel dominate Debug load time otherwise.
    size_t texelCount = static_cast<size_t>(width) * height;
    std::vector<luisa::float4> staging(texelCount);
    vector<half4> pixels(texelCount);

    const auto& lut = util::srgbDecodeLut();
    const bool hasAlpha = surface.hasAlpha();

    util::parallel_for(static_cast<uint64_t>(height), kRowGrain,
                       [&](uint64_t y0, uint64_t y1) {
        // Per-band iterator over just this row range — threads never share
        // iterator state and write disjoint output rows.
        auto iter = surface.getIter(ci::Area(0, static_cast<int>(y0),
                                             width, static_cast<int>(y1)));
        auto* out = staging.data() + y0 * width;
        if (srgbToLinear) {
            if (hasAlpha) {
                while (iter.line()) {
                    auto* p = out;
                    out += width;
                    while (iter.pixel()) {
                        *p++ = make_float4(
                            lut[iter.r()], lut[iter.g()], lut[iter.b()],
                            static_cast<float>(iter.a()) / 255.0f);
                    }
                }
            } else {
                while (iter.line()) {
                    auto* p = out;
                    out += width;
                    while (iter.pixel()) {
                        *p++ = make_float4(
                            lut[iter.r()], lut[iter.g()], lut[iter.b()], 1.f);
                    }
                }
            }
        } else {
            if (hasAlpha) {
                while (iter.line()) {
                    auto* p = out;
                    out += width;
                    while (iter.pixel()) {
                        *p++ = make_float4(
                            static_cast<float>(iter.r()) / 255.0f,
                            static_cast<float>(iter.g()) / 255.0f,
                            static_cast<float>(iter.b()) / 255.0f,
                            static_cast<float>(iter.a()) / 255.0f);
                    }
                }
            } else {
                while (iter.line()) {
                    auto* p = out;
                    out += width;
                    while (iter.pixel()) {
                        *p++ = make_float4(
                            static_cast<float>(iter.r()) / 255.0f,
                            static_cast<float>(iter.g()) / 255.0f,
                            static_cast<float>(iter.b()) / 255.0f, 1.f);
                    }
                }
            }
        }
    });

    {
        auto* src = reinterpret_cast<const float*>(staging.data());
        auto* dst = reinterpret_cast<luisa::half*>(pixels.data());
        util::parallel_for(texelCount * 4u, kElementGrain,
                           [&](uint64_t a, uint64_t b) {
                               util::f32ToF16(src + a, dst + a,
                                              static_cast<size_t>(b - a));
                           });
    }
    // `staging` is dead past the half conversion — free before the capture /
    // mip paths allocate their full-size buffers so peak stays at two live
    // buffers (64 MB per 4K texture).
    staging.clear();
    staging.shrink_to_fit();

    // Parity capture: the compression path's level-0 input is what the GPU image holds, i.e. f16ToF32(the uploaded halfs) — rebuild it from the half buffer, not from `staging`.
    if (captureParity) {
        captureParity->resize(texelCount);
        auto* src = reinterpret_cast<const luisa::half*>(pixels.data());
        auto* dst = reinterpret_cast<float*>(captureParity->data());
        util::parallel_for(texelCount * 4u, kElementGrain,
                           [&](uint64_t a, uint64_t b) {
                               util::f16ToF32(src + a, dst + a,
                                              static_cast<size_t>(b - a));
                           });
    }

    if (!deferUpload) {
        if (mip_levels > 1u) {
            // Chain filters the exact GPU content (f16ToF32 of the uploaded
            // halfs) — the same input compress_levels uses for the BCn chain.
            std::vector<luisa::float4> level0f(texelCount);
            {
                auto* src = reinterpret_cast<const luisa::half*>(pixels.data());
                auto* dst = reinterpret_cast<float*>(level0f.data());
                util::parallel_for(texelCount * 4u, kElementGrain,
                                   [&](uint64_t a, uint64_t b) {
                                       util::f16ToF32(src + a, dst + a,
                                                      static_cast<size_t>(b - a));
                                   });
            }
            upload_image_with_mips(image, luisa::span{level0f}, device, stream);
        } else if (stream) {
            // Use caller's stream — lets the upload queue-order with the caller's
            // subsequent work (bindless update, compression) without a sync.
            *stream << image.copy_from(pixels.data());
        } else {
            // No stream provided — upload on a temporary stream and synchronize
            // before returning, so the returned image is fully resident. The temp
            // stream is destroyed after the sync; textures must not be used by
            // any stream before this returns (the sync guarantees it).
            auto localStream = device.create_stream(StreamTag::GRAPHICS);
            localStream << image.copy_from(pixels.data())
                        << synchronize();
        }
    }

    return image;
}

//==============================================================================
// TextureConverter - Surface32f (HDR)
//==============================================================================

Image<float> TextureConverter::createTexture(
    const ci::Surface32f& surface,
    Device& device,
    Stream* stream,
    bool generateMipmaps,
    luisa::vector<luisa::float4>* captureParity,
    bool deferUpload) {

    auto width = surface.getWidth();
    auto height = surface.getHeight();
    auto storage = getStorageFormat(surface);

    CI_LOG_V("Creating Image from Surface32f (HDR): " << width << "x" << height
             << " (FLOAT4 - RGB padded with alpha=1.0f for GPU alignment"
             << (generateMipmaps ? " + mip chain" : "") << ")");

    const uint mip_levels = generateMipmaps ? full_mip_levels(width, height) : 1u;
    auto image = device.create_image<float>(storage, width, height, mip_levels, true);  // sim-access

    // Float surfaces are already linear, just copy (band-parallel — the
    // sequential iterator walk over a 4K envmap is visible in Debug loads)
    vector<float4> pixels(static_cast<size_t>(width) * height);

    util::parallel_for(static_cast<uint64_t>(height), kRowGrain,
                       [&](uint64_t y0, uint64_t y1) {
        auto iter = surface.getIter(ci::Area(0, static_cast<int>(y0),
                                             width, static_cast<int>(y1)));
        auto* out = pixels.data() + y0 * width;
        while (iter.line()) {
            auto* p = out;
            out += width;
            while (iter.pixel()) {
                *p++ = make_float4(iter.r(), iter.g(), iter.b(), iter.a());
            }
        }
    });

    if (!deferUpload) {
        if (mip_levels > 1u) {
            upload_image_with_mips(image, luisa::span{pixels}, device, stream);
        } else {
            auto uploadStream = device.create_stream(StreamTag::GRAPHICS);
            uploadImage(image, pixels.data(), pixels.size(), uploadStream);
        }
    }
    if (captureParity) {
        // Native float4 move — no conversion; the capture is the exact uploaded (GPU) content. (Ordered after the upload so a capture-without-defer caller still uploads.)
        *captureParity = std::move(pixels);
    }

    return image;
}

//==============================================================================
// TextureConverter - Channel8u (Grayscale)
//==============================================================================

Image<float> TextureConverter::createTexture(
    const ci::Channel8u& channel,
    Device& device,
    bool generateMipmaps) {

    auto width = channel.getWidth();
    auto height = channel.getHeight();

    CI_LOG_V("Creating Image from Channel8u: " << width << "x" << height);

    const uint mip_levels = generateMipmaps ? full_mip_levels(width, height) : 1u;
    auto image = device.create_image<float>(PixelStorage::HALF1, width, height, mip_levels, true);  // sim-access

    size_t texelCount = static_cast<size_t>(width) * height;
    vector<half> pixels;
    pixels.reserve(texelCount);

    auto iter = channel.getIter();
    while (iter.line()) {
        while (iter.pixel()) {
            pixels.push_back(static_cast<half>(static_cast<float>(iter.v()) / 255.0f));
        }
    }

    if (mip_levels > 1u) {
        // Shared float4 chain builder; the per-level upload reduces to .x
        std::vector<luisa::float4> level0f(texelCount, make_float4());
        util::parallel_for(texelCount, kElementGrain, [&](uint64_t a, uint64_t b) {
            for (uint64_t i = a; i < b; i++)
                level0f[i] = make_float4(static_cast<float>(pixels[i]), 0.f, 0.f, 0.f);
        });
        upload_image_with_mips(image, luisa::span{level0f}, device, nullptr);
    } else {
        auto stream = device.create_stream(StreamTag::GRAPHICS);
        uploadImage(image, pixels.data(), pixels.size(), stream);
    }

    return image;
}

//==============================================================================
// TextureConverter - Channel32f (Grayscale Float)
//==============================================================================

Image<float> TextureConverter::createTexture(
    const ci::Channel32f& channel,
    Device& device,
    bool generateMipmaps) {

    auto width = channel.getWidth();
    auto height = channel.getHeight();

    CI_LOG_V("Creating Image from Channel32f: " << width << "x" << height);

    const uint mip_levels = generateMipmaps ? full_mip_levels(width, height) : 1u;
    auto image = device.create_image<float>(PixelStorage::FLOAT1, width, height, mip_levels, true);  // sim-access

    size_t texelCount = static_cast<size_t>(width) * height;
    if (mip_levels > 1u) {
        std::vector<luisa::float4> level0f(texelCount, make_float4());
        util::parallel_for(texelCount, kElementGrain, [&](uint64_t a, uint64_t b) {
            for (uint64_t i = a; i < b; i++)
                level0f[i] = make_float4(channel.getData()[i], 0.f, 0.f, 0.f);
        });
        upload_image_with_mips(image, luisa::span{level0f}, device, nullptr);
    } else {
        auto stream = device.create_stream(StreamTag::GRAPHICS);
        uploadImage(image, channel.getData(), width * height, stream);
    }

    return image;
}

//==============================================================================
// TextureConverter - Asset Loading
//==============================================================================

namespace {

// Shared format dispatch for loadAsset / loadFile / loadResource. Float formats
// are already linear — srgbToLinear only affects 8-bit data.
Image<float> loadFromSource(
    const ci::DataSourceRef& source,
    const std::string& ext,
    Device& device,
    Stream* stream,
    bool generateMipmaps,
    bool srgbToLinear,
    luisa::vector<luisa::float4>* captureParity,
    bool deferUpload) {

    if (ext == ".exr" || ext == ".hdr" || ext == ".hdri") {
        auto surface = ci::Surface32f(ci::loadImage(source));
        return TextureConverter::createTexture(surface, device, stream,
                                               generateMipmaps,
                                               captureParity, deferUpload);
    }

    auto surface = ci::Surface8u(ci::loadImage(source));
    return TextureConverter::createTexture(surface, device, stream, srgbToLinear,
                                           captureParity, deferUpload,
                                           generateMipmaps);
}

std::string lowerExtension(const std::filesystem::path& path) {
    auto ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    return ext;
}

}

Image<float> TextureConverter::loadAsset(
    const std::filesystem::path& assetPath,
    Device& device,
    Stream* stream,
    bool generateMipmaps,
    bool srgbToLinear,
    luisa::vector<luisa::float4>* captureParity,
    bool deferUpload) {

    CI_LOG_D("Loading texture asset: " << assetPath);

    auto source = ci::app::loadAsset(assetPath.string());
    return loadFromSource(source, lowerExtension(assetPath), device, stream,
                          generateMipmaps, srgbToLinear, captureParity, deferUpload);
}

Image<float> TextureConverter::loadFile(
    const std::filesystem::path& filePath,
    Device& device,
    Stream* stream,
    bool srgbToLinear,
    luisa::vector<luisa::float4>* captureParity,
    bool deferUpload) {

    CI_LOG_D("Loading texture file: " << filePath);

    auto source = ci::loadFile(filePath);
    return loadFromSource(source, lowerExtension(filePath), device, stream,
                          true, srgbToLinear, captureParity, deferUpload);
}

Image<float> TextureConverter::loadResource(
    const std::filesystem::path& resourcePath,
    int mswID,
    const std::string& mswType,
    Device& device,
    Stream* stream,
    bool generateMipmaps,
    bool srgbToLinear,
    luisa::vector<luisa::float4>* captureParity,
    bool deferUpload) {

    CI_LOG_D("Loading texture resource: " << resourcePath
              << " id:" << mswID << " type:" << mswType);

    auto source = ci::app::loadResource(resourcePath, mswID, mswType);
    return loadFromSource(source, lowerExtension(resourcePath), device, stream,
                          generateMipmaps, srgbToLinear, captureParity, deferUpload);
}

//==============================================================================
// TextureConverter - Bindless Array
//==============================================================================

BindlessArray TextureConverter::createBindlessArray(
    vector<Image<float>>& images,
    Device& device) {

    auto bindless = device.create_bindless_array(images.size());

    for (size_t i = 0; i < images.size(); ++i) {
        if (images[i].valid()) {
            bindless.emplace_on_update(i, images[i], Sampler::linear_linear_mirror());
        }
    }

    auto stream = device.create_stream(StreamTag::GRAPHICS);
    stream << bindless.update()
           << synchronize();

    return bindless;
}

}
