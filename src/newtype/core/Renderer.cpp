#include "newtype/core/Renderer.h"
#include "newtype/util/Recorder.h"
#include "newtype/core/ShaderManager.h"
#include "cinder/Log.h"
#include <algorithm>
#include "cinder/CinderAssert.h"
#include <luisa/luisa-compute.h>
#include <iostream>

#if NT_ALLOW_CUDA
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <cuda.h>
#endif

#include "newtype/core/DxGLInterop.h"
#include "newtype/core/DxPresent.h"
#include <luisa/backends/ext/dx_config_ext.h>
#include "newtype/util/CompileProfiler.h"
#include <spdlog/sinks/basic_file_sink.h>

namespace newtype::core {
using namespace luisa;

#if NT_PROFILING
namespace {
    newtype::util::CompileProfiler g_compile_profiler;
}
#endif

namespace {
    // Holds a COM reference to an adopted Cinder ID3D12Device. Luisa's Device
    // is static and destructs at process exit — potentially AFTER the Cinder
    // renderer (the device's owner) is gone. Luisa adopts the device
    // non-owning (DirectXDeviceConfigExt), so this ref keeps the object alive
    // until Luisa's runtime has finished releasing its child objects. Must be
    // declared BEFORE Renderer's static members so it destructs after them.
    Microsoft::WRL::ComPtr<ID3D12Device> g_AdoptedDeviceRef;
}

luisa::compute::Device   Renderer::_device;
luisa::compute::Context* Renderer::_context = nullptr;
luisa::compute::Stream   Renderer::_stream;

Renderer::Renderer(uint32_t width, uint32_t height, Backend backend, bool enableValidation,
                   ci::app::RendererD3d12* dx12Renderer)
    : _width (width),
      _height(height),
      _type  (TextureType::Float32),
      _backend(backend),
      _enableValidation(enableValidation),
      _dx12Renderer(dx12Renderer),
      _presentMode(dx12Renderer ? PresentMode::Dx12 : PresentMode::Gl) {

    initLuisaContext();
    if (_presentMode == PresentMode::Dx12) {
        _dxPresent = std::make_unique<DxPresent>();
        if (!_dxPresent->init(_dx12Renderer))
            CI_LOG_E("DxPresent initialization failed - no frames will be presented");
    }
    updateRenderSize();
    const char* backendName = (_backend == Backend::DirectX) ? "DX12" : "CUDA";
    const char* presentName = (_presentMode == PresentMode::Dx12) ? "D3D12 swap chain" : "GL interop";
    CI_LOG_I("NewTypeRenderer: Created " << width << "x" << height << " renderer ("
             << backendName << ", " << presentName << ")");
}

Renderer::Renderer(ci::ivec2 size, Backend backend, bool enableValidation,
                   ci::app::RendererD3d12* dx12Renderer)
    : _width(size.x),
      _height (size.y),
      _type   (TextureType::Float32),
      _backend(backend),
      _enableValidation(enableValidation),
      _dx12Renderer(dx12Renderer),
      _presentMode(dx12Renderer ? PresentMode::Dx12 : PresentMode::Gl) {

    initLuisaContext();
    if (_presentMode == PresentMode::Dx12) {
        _dxPresent = std::make_unique<DxPresent>();
        if (!_dxPresent->init(_dx12Renderer))
            CI_LOG_E("DxPresent initialization failed - no frames will be presented");
    }
    updateRenderSize();
    const char* backendName = (_backend == Backend::DirectX) ? "DX12" : "CUDA";
    const char* presentName = (_presentMode == PresentMode::Dx12) ? "D3D12 swap chain" : "GL interop";
    CI_LOG_I("NewTypeRenderer: Created " << size.x << "x" << size.y << " renderer ("
             << backendName << ", " << presentName << ")");
}

Renderer::~Renderer() {
    _dxPresent.reset();
    _recorder.reset();
    _captureFbo.reset();
    destroyFrameResources();

    if (_context) {
        delete _context;
        _context = nullptr;
    }

    // Tear the Luisa statics down NOW, while the Cinder app (windows, WndProc,
    // app heap) is still alive. Left to exit()'s atexit phase, _device dies
    // after the app is destroyed: the D3D12MA leak-assert inside the DX device
    // teardown then pops a MessageBox, whose modal message pump re-enters the
    // already-destroyed Cinder WndProc (AppImplMsw::setWindow assigns a
    // shared_ptr<Window> on freed memory) and crashes at exit with
    // 0xC000041D. By this point the Pipeline (streams synced, graveyard
    // drained) and every Renderer-owned resource above are gone, so the
    // device's refcount is the last one.
#if NT_PROFILING
    g_compile_profiler.dump_live_allocations("Renderer dtor, before device teardown (NT_LEAK_REPORT)");
#endif
    ShaderManager::instance().clear(); // compiled shaders are device resources
    ShaderManager::setDevice(nullptr); // renderer is a friend; avoids dangling use
    _stream = luisa::compute::Stream{};
    _device = luisa::compute::Device{};
    // Luisa's runtime has finished releasing its child objects; drop our
    // keeping-alive ref to Cinder's ID3D12Device (see g_AdoptedDeviceRef).
    g_AdoptedDeviceRef.Reset();
}

void Renderer::initLuisaContext() {
    // Mirror Luisa's runtime log (device errors, assert backtraces with
    // file:line before abort()) into a file. The default console sink is lost
    // in windowed runs and in stderr redirects (Cinder's console support
    // reopens stdout); err-level messages flush before abort so the assert
    // trail survives crashes. Compiled out of the prebuilt distro lib
    // (NT_ENGINE_FILE_LOG=0 there) so consumer apps don't sprout a build/
    // dir — see Config.h.
    if constexpr (config::kEngineFileLog) {
        static bool sLuisaFileSinkAdded = false;
        if (!sLuisaFileSinkAdded) {
            sLuisaFileSinkAdded = true;
            try {
                luisa::detail::default_logger_add_sink(
                    std::make_shared<spdlog::sinks::basic_file_sink_mt>(
                        "build/luisa_log.txt", /*truncate=*/true));
            } catch (...) {
                CI_LOG_W("Could not attach Luisa file log sink (build/luisa_log.txt)");
            }
        }
    }

    char exePath[MAX_PATH];
    GetModuleFileNameA(NULL, exePath, MAX_PATH);

    _context = new (std::nothrow) compute::Context(exePath);
    CI_ASSERT_MSG(_context != nullptr, "Failed to create LuisaCompute Context");

#if NT_ALLOW_CUDA
    const char* backendName = (_backend == Backend::DirectX) ? "dx" : "cuda";
#else
    const char* backendName = "dx";
    _backend = Backend::DirectX;
#endif

#if NT_ENABLE_VALIDATION
    _enableValidation = true;
#endif

    try {
        luisa::compute::DeviceConfig config{};
        config.inqueue_buffer_limit = false;
#if NT_PROFILING
        config.profiler = &g_compile_profiler;
#endif

        // Dx12 present mode: Luisa adopts Cinder's ID3D12Device (its
        // production external-device path, used by the Unreal integration).
        // Single device → the per-frame handoff to the swap chain is a plain
        // CopyTextureRegion on Cinder's queue (no shared heap, no GL fence).
        struct CinderDeviceExt final : public luisa::compute::DirectXDeviceConfigExt {
            ci::app::RendererD3d12* renderer = nullptr;
            [[nodiscard]] luisa::optional<ExternalDevice> CreateExternalDevice() noexcept override {
                if (ID3D12Device* device = renderer->getDevice()) {
                    ExternalDevice ext{};
                    ext.device  = device;
                    ext.adapter = nullptr; // backend resolves by device LUID
                    ext.factory = nullptr; // backend creates its own factory
                    return ext;
                }
                return {};
            }
        };
        if (_presentMode == PresentMode::Dx12 && _backend == Backend::DirectX) {
            auto ext = luisa::make_unique<CinderDeviceExt>();
            ext->renderer = _dx12Renderer;
            config.extension = std::move(ext);
        }

        _device = _context->create_device(backendName, &config, _enableValidation);
        if (_device) {
            _stream = _device.create_stream();
            ShaderManager::setDevice(&_device);
            if (_presentMode == PresentMode::Dx12) {
                // Keep the adopted device alive past Luisa's static teardown
                g_AdoptedDeviceRef = _dx12Renderer->getDevice();
                CI_LOG_I("LuisaCompute " << backendName
                    << " backend initialized on Cinder RendererD3d12 device");
            } else {
                CI_LOG_I("LuisaCompute " << backendName << " backend initialized successfully");
            }
        } else {
            CI_LOG_E("Failed to create " << backendName << " device");
            return;
        }
    } catch (const std::exception &e) {
        CI_LOG_EXCEPTION("Exception creating device", e);
    } catch (...) {
        CI_LOG_E("Unknown exception creating device");
    }
}

bool Renderer::appendInteropTexture(std::string_view name, const ci::uvec2 size, ci::gl::Texture::Format& type) {
    string strname = string(name);
    if (_sharedTextures.find(strname) != _sharedTextures.end())
        return false;

    _sharedTextures[strname] = std::move(createFrameInterop(ci::uvec2(_width, _height), type));
    return true;
}

[[nodiscard]] const ci::gl::Texture2dRef Renderer::getInteropTex(std::string_view name) {
    string strname = string(name);
    auto it = _sharedTextures.find(strname);
    if (it  == _sharedTextures.end())
        return nullptr;
    return it->second->texture;
}

[[nodiscard]] const luisa::compute::Image<float>& Renderer::getInteropImage(std::string_view name) {
    string strname = string(name);
    auto it = _sharedTextures.find(strname);
    return it->second->render_target;
}


void Renderer::initialize(TextureType type) {
    _type = type;
    createFrameResources(type);

    // Create visual recorder for screenshot/video capture
    // (GL readback only under the GL present path; Dx12 downloads via Luisa.
    // Sized to the PRESENT dims — render-res capture while a size override
    // is active, window-res otherwise.)
    _recorder = std::make_unique<util::VisualRecorder>(
        ci::ivec2(_presentWidth, _presentHeight), _presentMode == PresentMode::Gl);
}

FrmRscPtr Renderer::createFrameInterop(ci::uvec2 size, ci::gl::Texture2d::Format& fmt) {
    auto ciFmt = fmt.getInternalFormat();
    auto luFmt = luisa::compute::PixelStorage::FLOAT4;
    if (ciFmt == GL_RGBA8)
        luFmt = luisa::compute::PixelStorage::BYTE4;
    else if(ciFmt == GL_RGBA16F)
        luFmt = luisa::compute::PixelStorage::HALF4;

    auto frm = std::make_unique<FrameResource>();

    frm->render_target = _device.create_image<float>(
        luFmt, luisa::uint2(size.x, size.y));

    if (_backend == Backend::DirectX && _presentMode == PresentMode::Gl) {
        // DX12-GL path: create shared texture + GL import via DxGLInterop
        // (Dx12-present mode needs none of this — DxPresent copies on-device)
        auto dxDevice = static_cast<ID3D12Device*>(_device.native_handle());

        DXGI_FORMAT dxFormat = DXGI_FORMAT_R32G32B32A32_FLOAT;
        if (ciFmt == GL_RGBA16F)       dxFormat = DXGI_FORMAT_R16G16B16A16_FLOAT;
        else if (ciFmt == GL_RGBA8)    dxFormat = DXGI_FORMAT_R8G8B8A8_UNORM;

        frm->dx_interop = std::make_unique<gl_interop::DxGLInterop>(
            dxDevice, size.x, size.y, dxFormat, ciFmt);
        frm->texture = frm->dx_interop->gl_texture();

        CI_LOG_D("Created DX12-GL interop: " << size.x << "x" << size.y);
    }
#if NT_ALLOW_CUDA
    else {
        frm->texture = ci::gl::Texture2d::create(size.x, size.y, fmt);
        frm->cuda_interop = std::make_unique<gl_interop::LuisaGLInterop>(
            frm->texture, cudaGraphicsMapFlagsWriteDiscard);

        CI_LOG_D("Created CUDA-GL texture=" << frm->texture->getId() <<
                 "<->" << frm->render_target.handle());
    }
#endif

    return frm;
}

void Renderer::createFrameResources(TextureType type) {
    static const vector<uint32_t> ciFmt = {
        GL_RGBA32F,
        GL_RGBA16F,
        GL_RGBA8
    };

    const auto glFmt  = ciFmt[static_cast<int>(type)];

    for (size_t i = 0; i < FRAME_COUNT; ++i) {
        if (type == TextureType::Int8) {
            // RGBA8 dual-path: RGBA16F render target (no interop) + BYTE4 display target (with interop).
            // Render target is at RENDER resolution (display * renderScale) — the upscaler
            // stage reads it and produces the display-res HDR frame the tonemap consumes.
            auto frm = std::make_unique<FrameResource>();

            // 1. RGBA16F render target — the composed-HDR tail runs on
                        //    half storage: every writer is bounded (≤256 shaded via the
                        //    DI_Shade clamp, ≤65504 sky via the composite clamp) and
                        //    the signal is post-denoise, 8-bit-destined (11-bit mantissa
                        //    ≈ 8× the 1/255 output step). Engine-internal image — never
                        //    interop'd (the Int8 interop surface is display_target).
            frm->render_target = _device.create_image<float>(
                luisa::compute::PixelStorage::HALF4, luisa::uint2(_renderWidth, _renderHeight));

            // 2. BYTE4 display target — tone-mapped output for the interop
                        //    copy. PRESENT dims: window-res normally, render-res while a
                        //    render-size override is active (recorder then captures at
                        //    render resolution; DxPresent letterboxes the preview).
                        //    Simultaneous access: DxPresent samples it on Cinder's
                        //    DIRECT queue gated only by the render tail fence — a cross-
                        //    queue read that must stay barrier-free (COMMON promotion).
            frm->display_target = _device.create_image<float>(
                luisa::compute::PixelStorage::BYTE4, luisa::uint2(_presentWidth, _presentHeight),
                1u, true);

            // 3. GL_RGBA8 texture + interop for display_target
            //    (Dx12-present mode: display_target stays a plain Luisa image;
            //    DxPresent copies it into the swap chain back buffer)
            if (_backend == Backend::DirectX && _presentMode == PresentMode::Gl) {
                auto dxDevice = static_cast<ID3D12Device*>(_device.native_handle());
                frm->dx_display_interop = std::make_unique<gl_interop::DxGLInterop>(
                    dxDevice, _presentWidth, _presentHeight, DXGI_FORMAT_R8G8B8A8_UNORM, GL_RGBA8);
                frm->display_texture = frm->dx_display_interop->gl_texture();
            }
#if NT_ALLOW_CUDA
            else {
                ci::gl::Texture2d::Format rgba8Fmt;
                rgba8Fmt.internalFormat(GL_RGBA8).dataType(GL_UNSIGNED_BYTE)
                    .wrap(GL_CLAMP_TO_EDGE)
                    .minFilter(GL_LINEAR).magFilter(GL_LINEAR);
                frm->display_texture = ci::gl::Texture2d::create(_presentWidth, _presentHeight, rgba8Fmt);
                frm->cuda_display_interop = std::make_unique<gl_interop::LuisaGLInterop>(
                    frm->display_texture, cudaGraphicsMapFlagsWriteDiscard);
            }
#endif

            // currentTexture() returns this — point to the RGBA8 display texture
            frm->texture = frm->display_texture;

            _frames[i] = std::move(frm);
            CI_LOG_D("Created RGBA8 dual-path frame " << i);
        } else {
            ci::gl::Texture2d::Format fmt;
            fmt.internalFormat(glFmt).dataType(GL_FLOAT)
                .wrap(GL_CLAMP_TO_EDGE)
                .minFilter(GL_LINEAR).magFilter(GL_LINEAR);
            _frames[i] = std::move(createFrameInterop(ci::uvec2(_width, _height), fmt));
        }
    }

    CI_LOG_D("NewTypeRenderer: Created " << FRAME_COUNT << " frame resources (type=" << static_cast<int>(type) << ")");

    // Create capture FBO wrapping the display texture for PBO readback
    // (GL present mode only — Dx12 recorder reads the Luisa display target)
    if (_presentMode == PresentMode::Gl) {
        auto& displayTex = _frames[0]->texture;
        auto fboFmt = ci::gl::Fbo::Format()
            .attachment(GL_COLOR_ATTACHMENT0, displayTex)
            .disableDepth();
        _captureFbo = ci::gl::Fbo::create(_presentWidth, _presentHeight, fboFmt);
    }
}

void Renderer::destroyFrameResources() {
    for (size_t i = 0; i < FRAME_COUNT; ++i) {
        if (_frames[i]) {
            _frames[i].reset();
        }
    }
}

void Renderer::updateRenderSize() noexcept {
    // Round to nearest, never below 1 pixel. Scale is clamped defensively;
        // the Pipeline owns the "renderScale < 1 requires an active upscaler
    _renderScale  = std::clamp(_renderScale, 1.0f / 3.0f, 1.0f);
    if (_renderSizeOverride) {
        // Explicit decoupled resolution (non-perspective projections):
        // renderScale is meaningless here — the override wins.
        _renderWidth  = std::max(1u, _renderSizeOverride->x);
        _renderHeight = std::max(1u, _renderSizeOverride->y);
    } else {
        uint32_t rw = std::max(1u, static_cast<uint32_t>(_width  * _renderScale + 0.5f));
        uint32_t rh = std::max(1u, static_cast<uint32_t>(_height * _renderScale + 0.5f));
        // Render-size lattice alignment: every ReLAX SMEM kernel runs fixed
                // thread blocks (8x16 TA / 8x8 atrous-family / 16x16 prefilter /
                // 16x16 tile grid) dispatched at rect size, and partial edge blocks
                // corrupt the ping-pong/history edge region. Rounding the render
                // dims UP to multiples of 16 removes partial blocks on both axes
                // entirely. Cost is <= ~1.4 % extra pixels at 1080p-class sizes;
                // presenting the extra rows rides the existing render!=present
                // support (tonemap's OOB display writes are discarded, DxPresent
                // aspect-fits when src != backbuffer). The alignment also keeps
                // dims even, which subsumes the DLSS odd-dimension guard (NVSDK's
                // 2-pixel phase grid).
        rw = std::max(16u, (rw + 15u) & ~15u);
        rh = std::max(16u, (rh + 15u) & ~15u);
        _renderWidth  = rw;
        _renderHeight = rh;
    }
    // Display/capture target: render-res while decoupled (recorder captures
    // at render resolution; the present path letterboxes), window-res else.
    if (_renderSizeOverride) {
        _presentWidth  = _renderWidth;
        _presentHeight = _renderHeight;
    } else {
        _presentWidth  = _width;
        _presentHeight = _height;
    }
}

void Renderer::setRenderSizeOverride(const std::optional<luisa::uint2>& size) {
    std::optional<luisa::uint2> sane;
    if (size) sane = luisa::uint2{ std::max(1u, size->x), std::max(1u, size->y) };
    const bool same = sane.has_value() == _renderSizeOverride.has_value() &&
        (!sane || (sane->x == _renderSizeOverride->x &&
                   sane->y == _renderSizeOverride->y));
    if (same)
        return;

    _stream << luisa::compute::synchronize();
    _renderSizeOverride = sane;
    _renderScale = 1.0f; // mutually exclusive with scaled rendering
    updateRenderSize();

    destroyFrameResources();
    createFrameResources(_type);
    _presentSkip = true;
    if (_recorder) {
        _recorder.reset();
        _recorder = std::make_unique<util::VisualRecorder>(
            ci::ivec2(_presentWidth, _presentHeight), _presentMode == PresentMode::Gl);
    }

    CI_LOG_I("NewTypeRenderer: Render size override "
        << (sane ? std::to_string(sane->x) + "x" + std::to_string(sane->y) : std::string("off"))
        << " -> render " << _renderWidth << "x" << _renderHeight
        << ", present/capture " << _presentWidth << "x" << _presentHeight
        << ", display " << _width << "x" << _height);
}

void Renderer::setRenderScale(float scale) {
    const float clamped = std::clamp(scale, 1.0f / 3.0f, 1.0f);
    if (clamped == _renderScale)
        return;

    _stream << luisa::compute::synchronize();
    _renderScale = clamped;
    updateRenderSize();

    destroyFrameResources();
    createFrameResources(_type);
    _presentSkip = true;

    CI_LOG_I("NewTypeRenderer: Render scale " << _renderScale
        << " -> render " << _renderWidth << "x" << _renderHeight
        << ", display " << _width << "x" << _height);
}

void Renderer::beginUiFrame(float deltaTime, uint32_t width, uint32_t height) {
    if (_dxPresent)
        _dxPresent->beginUiFrame(deltaTime, width, height);
}

void Renderer::updateRecorder() {
    if (!_recorder)
        return;
    if (_presentMode == PresentMode::Dx12) {
        if (_type == TextureType::Int8) {
            // Downloads the last-presented (ready) frame on the render
            // stream: FIFO orders the copy behind that frame's tail fence,
            // and the blocking synchronize below covers it — correct under
            // pipelined submission without any drained-stream assumption.
            // The wait is inherent to a blocking recorder and only paid on
            // frames with an active capture consumer.
            _recorder->updateDx(_frames[_ready_frame_index]->display_target);
        }
    } else {
        _recorder->update(_captureFbo);
    }
}

FrameResource& Renderer::beginFrame() {
    _current_frame_index = (_current_frame_index + 1) % FRAME_COUNT;
    return *_frames[_current_frame_index];
}

void Renderer::markFrameReady(uint64_t renderTailFenceValue) {
    _ready_frame_index = _current_frame_index;
    _frames[_ready_frame_index]->fence_value = renderTailFenceValue;
}

void Renderer::endFrame() {
    // First endFrame after frame-resource recreation: _ready_frame_index is
    // stale and may alias the frame render() is writing right now — copying
    // it on the interop queue would race the render stream (see
    // _presentSkip). Skip; the next frame resumes the normal ready cadence.
    if (_presentMode == PresentMode::Dx12) {
        if (!_dxPresent || !_dxPresent->valid())
            return;
        if (_presentSkip) {
            _presentSkip = false;
            // Still record a clear + UI: with FLIP_DISCARD, executing nothing
            // would present an undefined back buffer.
            _dxPresent->presentFrame(nullptr, 0, 0);
            return;
        }
        auto& ready_frame = *_frames[_ready_frame_index];
        if (_type == TextureType::Int8) {
            // RGBA8 path: present the BYTE4 display_target (tone-mapped by
                        // Pipeline) — same format as the swap chain back buffer. Source
                        // dims are the PRESENT dims: equal to the back buffer normally;
                        // under a render-size override DxPresent letterboxes the smaller/
                        // larger image into the window. The blit is execution-ordered
                        // against the render COMPUTE queue via the tail fence —
                        // frames still in flight are legal to hand over here.
            _dxPresent->presentFrame(
                static_cast<ID3D12Resource*>(ready_frame.display_target.native_handle()),
                _presentWidth, _presentHeight,
                _renderTailEvent != nullptr
                    ? static_cast<ID3D12Fence*>(_renderTailEvent->native_handle())
                    : nullptr,
                ready_frame.fence_value);
        } else {
            // Swap chain is R8G8B8A8; only the tonemapped BYTE4 display target
            // matches. Float display modes are not wired for Dx12 present.
            static bool sFloatModeWarned = false;
            if (!sFloatModeWarned) {
                sFloatModeWarned = true;
                CI_LOG_W("endFrame: Dx12 present supports TextureType::Int8 only - showing clear");
            }
            _dxPresent->presentFrame(nullptr, 0, 0);
        }
        return;
    }

    if (_presentSkip) {
        _presentSkip = false;
        return;
    }
    auto& ready_frame = *_frames[_ready_frame_index];

    // The interop copy queue is not fence-ordered against Luisa's render
    // queue, so the pipelined handoff's GPU-side wait (Dx12 path above) has
    // no equivalent here: host-wait the ready frame's tail value before the
    // copy. Usually long-completed (the recorder / present lag submission);
    // costs a real CPU wait only when the render stream is genuinely ahead.
    if (_renderTailEvent != nullptr && ready_frame.fence_value != 0u)
        _renderTailEvent->synchronize(ready_frame.fence_value);

    if (_type == TextureType::Int8) {
        if (_backend == Backend::DirectX) {
            auto source = static_cast<ID3D12Resource*>(ready_frame.display_target.native_handle());
            ready_frame.dx_display_interop->copy_to_gl(source, _width, _height);
            ready_frame.dx_display_interop->wait_for_copy();
        }
#if NT_ALLOW_CUDA
        else {
            auto map        = ready_frame.cuda_display_interop->map(_stream);
            auto cuda_array = map.get_mipmapped_array(0, 0);
            copyImageToGlArray(_stream, ready_frame.display_target,
                               cuda_array.get(), _width, _height, 4);
        }
#endif
    } else {
        if (_backend == Backend::DirectX) {
            auto source = static_cast<ID3D12Resource*>(ready_frame.render_target.native_handle());
            ready_frame.dx_interop->copy_to_gl(source, _width, _height);
            ready_frame.dx_interop->wait_for_copy();
        }
#if NT_ALLOW_CUDA
        else {
            auto map        = ready_frame.cuda_interop->map(_stream);
            auto cuda_array = map.get_mipmapped_array(0, 0);
            copyImageToGlArray(_stream, ready_frame.render_target,
                               cuda_array.get(), _width, _height);
        }
#endif
    }
}

const ci::gl::Texture2dRef& Renderer::currentTexture() const {
    return _frames[_ready_frame_index]->texture;
}

const luisa::compute::Image<float>& Renderer::currentRenderTarget() const {
    return _frames[_current_frame_index]->render_target;
}

void Renderer::resize(uint32_t width, uint32_t height) {
    if (width == _width && height == _height)
        return;

    CI_LOG_D("NewTypeRenderer: Resizing to " << width << "x" << height);

    // Sync any in-flight GPU work before destroying frame resources
    _stream << luisa::compute::synchronize();

    _width  = width;
    _height = height;
    updateRenderSize();

    destroyFrameResources();
    createFrameResources (_type);
    _presentSkip = true;

    _recorder = std::make_unique<util::VisualRecorder>(
        ci::ivec2(_presentWidth, _presentHeight), _presentMode == PresentMode::Gl);
}

#if NT_ALLOW_CUDA
void copyImageToGlArray(
    luisa::compute::Stream& stream,
    const luisa::compute::Image<float>& source,
    cudaArray_t dest_array,
    uint32_t width,
    uint32_t height,
    size_t bytes_per_pixel) {

    // The native_handle() returns the CUDA array (CUarray) directly, not a pointer to CUDATexture
    // From cuda_device.cpp: native_handle = reinterpret_cast<void *>(p->handle())
    // where handle() returns _base_array, which for single-level images IS the CUarray
    CUarray src_array = reinterpret_cast<CUarray>(source.native_handle());
    CI_ASSERT_MSG(src_array != nullptr,
        "Warning: LuisaCompute Image has invalid CUDA array (native_handle is null)");

    // bytes_per_pixel: 16 for RGBA32F, 8 for RGBA16F, 4 for RGBA8
    size_t width_in_bytes = width * bytes_per_pixel;

    // Get CUDA stream handle from LuisaCompute Stream
    CUstream cuda_stream = reinterpret_cast<CUstream>(stream.native_handle());

    // Use CUDA Driver API to copy from CUDA array (LuisaCompute) to CUDA array (OpenGL)
    CUDA_MEMCPY2D copy_params   = {};
    copy_params.srcMemoryType   = CU_MEMORYTYPE_ARRAY;
    copy_params.srcArray        = src_array;
    copy_params.srcXInBytes     = 0;
    copy_params.srcY            = 0;
    copy_params.dstMemoryType   = CU_MEMORYTYPE_ARRAY;
    copy_params.dstArray        = reinterpret_cast<CUarray>(dest_array);
    copy_params.dstXInBytes     = 0;
    copy_params.dstY            = 0;
    copy_params.WidthInBytes    = width_in_bytes;
    copy_params.Height          = height;
    CUresult result = cuMemcpy2DAsync(&copy_params, cuda_stream);

    if (result != CUDA_SUCCESS) {
        const char* error_str = nullptr;
        cuGetErrorString(result, &error_str);
        std::cerr << "cuMemcpy2DAsync failed: " << error_str << " (result=" << result << ")" << std::endl;
    }
}
#endif

}
