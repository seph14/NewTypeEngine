#pragma once

#include <luisa/luisa-compute.h>
#include <cinder/Log.h>
#include <string>
#include <functional>
#include <memory>
#include <mutex>
#include <atomic>
#include <vector>
#include <unordered_map>
#include <filesystem>

#ifdef _WIN32
#include <windows.h>
#endif

namespace newtype::runtime {

/**
 * @brief Callback type for shader reload events
 *
 * Called when a shader is successfully reloaded. The app can
 * use this to reset accumulation buffers or update state.
 */
using ReloadCallback = std::function<void(std::string_view)>;

/**
 * @brief Manages hot-reloading of shader DLLs
 *
 * This class handles:
 * - Loading/unloading DLLs at runtime
 * - Building DLLs using MSBuild when source changes
 * - Proper cleanup of Windows DLL resources
 * - Thread-safe operations
 *
 * Usage:
 * @code
 *   DLLHotReload loader("MyShader");
 *   loader.load(device);
 *   auto* shader = loader.getShader<MyShaderType>();
 *
 *   // In update loop:
 *   if (loader.checkAndReload(device)) {
 *       // Shader was reloaded, reset accumulation
 *       frame_index = 0;
 *   }
 * @endcode
 */
class DLLHotReload {
public:
    /**
     * @brief Construct a DLL hot-reload manager
     *
     * @param shaderName Name/identifier of the shader (for logging)
     * @param dllPath Path to the DLL file (relative or absolute)
     * @param projectPath Path to the .vcxproj for building
     * @param sourcePath Path to the .cpp source file to watch for changes
     */
    DLLHotReload(
        std::string shaderName,
        std::string dllPath,
        std::string projectPath,
        std::string sourcePath);

    ~DLLHotReload();

    DLLHotReload(const DLLHotReload&) = delete;
    DLLHotReload& operator=(const DLLHotReload&) = delete;
    DLLHotReload(DLLHotReload&&) = delete;
    DLLHotReload& operator=(DLLHotReload&&) = delete;

    bool load(luisa::compute::Device& device);

    void unload();

    /**
     * @brief Poll the source file for changes (watch thread).
     *
     * Lightweight: stat the source file, compare to the last-seen mtime, and
     * set an internal pending-reload flag if it has advanced. The actual
     * destroy+rebuild+compile work happens later when the main thread calls
     * performReload(). This split exists so the heavy reload runs on the
     * render thread, where the shader is guaranteed not to be in use by an
     * in-flight stream command.
     *
     * @return true if a change was detected (flag set)
     */
    bool checkForChanges();

    /**
     * @brief Whether a reload is pending (watch thread set the flag).
     *
     * Lets the render loop drain its in-flight tail BEFORE calling
     * processPendingReloads (pipelined submission keeps the previous frame
     * in flight; performReload's stream sync covers only the stream it is
     * given). Read-only; the flag is still consumed by performReload.
     */
    [[nodiscard]] bool hasPendingReload() const noexcept { return _pendingReload.load(); }

    /**
     * @brief Perform the actual reload if one is pending (main thread).
     *
     * Single-shader convenience = prepareReload() + buildTargets({this}) +
     * finishReload() — see those for the sequence and the last-good
     * guarantee (M14). ShaderManager::processPendingReloads uses the split
     * directly so one multi-shader edit round pays ONE MSBuild (M14c).
     *
     * @param device LuisaCompute device
     * @param stream Stream to synchronize before destroying the old shader
     * @return true if a new build was swapped in (false = nothing pending, or
     *         failed and last-good was restored)
     */
    bool performReload(luisa::compute::Device& device, luisa::compute::Stream& stream);

    /**
     * @brief Reload step 1/3 (main thread): consume the pending flag, sync
     * the stream, destroy the old shader, unload the DLL (releasing the
     * Windows file lock) and snapshot/backup the DLL on disk.
     *
     * Idempotent drain: calling this for several loaders in a row syncs the
     * first stream and no-ops afterwards (the loaders share the stream).
     *
     * @return true if this loader had a pending reload and is now prepared
     *         (its target should join the next buildTargets round)
     */
    bool prepareReload(luisa::compute::Stream& stream);

    /**
     * @brief Reload step 3/3 (main thread): load whatever the build round
     * left on disk, with the last-good guarantee (M14).
     *
     * Per-loader decision, independent of the batched build's overall exit
     * code: a fresh DLL (mtime past the pre-build snapshot taken in
     * prepareReload) is loaded, swapped in and reported via the callback
     * (true); an unchanged DLL (this target failed while another succeeded,
     * or nothing needed rebuilding) is reloaded as last-good (false); a fresh
     * but unloadable DLL falls back to the .bak backup (false). Never throws.
     */
    bool finishReload(luisa::compute::Device& device);

    /**
     * @brief Reload step 2/3: ONE MSBuild invocation for several shader-DLL
     * targets (M14c) — project-load overhead is paid once per edit round
     * instead of once per shader.
     *
     * Targets are the loaders' project names, `;`-joined into a single
     * /t: argument; the solution is discovered from any loader's project
     * path (all shader DLLs live in the same repo/solution). Includes the
     * post-build file-system settle. MSBuild builds targets sequentially, so
     * a failing target leaves the earlier targets' DLLs freshly built on
     * disk — finishReload's per-loader freshness check turns that into
     * "failed shader stays last-good, successful ones still swap".
     *
     * @return true if MSBuild exited 0 (per-target outcomes are decided by
     *         finishReload, not by this return value)
     */
    static bool buildTargets(const std::vector<DLLHotReload *>& loaders);

    template<uint dim, typename... Args>
    [[nodiscard]] auto getShader() const {
        return dynamic_cast<const luisa::compute::Shader<dim, Args...>*>(_shaderPtr.get());
    }

    [[nodiscard]] bool isLoaded() const noexcept { return _module != nullptr; }
    [[nodiscard]] bool isValid() const noexcept { return _shaderPtr != nullptr; }

    [[nodiscard]] const std::string& getShaderName() const noexcept { return _shaderName; }

    void setReloadCallback(ReloadCallback callback) { _reloadCallback = std::move(callback); }

    /**
     * @brief Enable/disable automatic rebuilding
     *
     * When disabled, a pending reload still unloads and reloads the DLL on
     * disk, but its target never joins a buildTargets() round (no MSBuild).
     */
    void setAutoRebuild(bool enabled) noexcept { _autoRebuild = enabled; }
    [[nodiscard]] bool autoRebuild() const noexcept { return _autoRebuild; }

    [[nodiscard]] const std::string& getLastError() const noexcept { return _lastError; }

private:
    // Lock-free core of load(); caller holds _mutex. Also the Step-3 body of
    // finishReload (load the freshly built DLL) — the split keeps both
    // callers deadlock-free: the reload paths hold _mutex and must not
    // re-enter the locking public load().
    bool loadLocked(luisa::compute::Device& device);

    // Last-good fallback (M14), caller holds _mutex: copy the pre-build
    // <dll>.bak back over the DLL path and reload it. No backup / restore
    // load failure -> logError and stay unloaded; never throws.
    bool restoreLastGood(luisa::compute::Device& device);

    [[nodiscard]] std::filesystem::file_time_type getLastWriteTime(
        const std::filesystem::path& path) const;

    void logError(std::string_view msg);

    [[nodiscard]] static std::string findMSBuild();

    std::string _shaderName;
    std::string _dllPath;
    std::string _projectPath;
    std::string _sourcePath;
    std::string _lastError;

    HMODULE _module = nullptr;

    // Shader pointer (owned by the DLL/Device)
    luisa::unique_ptr<luisa::compute::Resource> _shaderPtr = nullptr;

    // Function pointers to DLL exports
    // Returns Resource* (Shader<dim, ...> inherits from Resource)
    using CreateFunc        = luisa::compute::Resource* (*)(luisa::compute::Device&);
    using DestroyFunc       = void (*)(luisa::compute::Resource*);
    CreateFunc _createFunc  = nullptr;
    DestroyFunc _destroyFunc = nullptr;

    // File tracking
    std::filesystem::file_time_type _lastDllModTime;
    // Snapshot taken in prepareReload (right before the build round): the
    // per-loader freshness signal for finishReload — a target that failed in
    // a multi-target MSBuild leaves its DLL unchanged on disk, so "mtime
    // advanced past this snapshot" is what separates "swap in the new build"
    // from "reload last-good".
    std::filesystem::file_time_type _preBuildDllTime{};
    std::unordered_map<std::string, std::filesystem::file_time_type> _sourceModTimes;
    bool _initialized = false;

    // Set by the watch thread (checkForChanges), consumed and cleared by the
    // main thread (performReload). Atomic so the two threads don't need to
    // coordinate via the mutex just to read this flag.
    std::atomic<bool> _pendingReload{false};

    // Settings
    bool _autoRebuild = true;
    ReloadCallback _reloadCallback;

    // Thread safety
    mutable std::mutex _mutex;

    // Generate function names from shader name
    // e.g., "MyShader" -> "createMyShader", "destroyMyShader"
    [[nodiscard]] std::string getCreateFuncName() const;
    [[nodiscard]] std::string getDestroyFuncName() const;
    [[nodiscard]] std::string getProjectTargetName() const;
};

}
