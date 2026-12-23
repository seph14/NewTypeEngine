#include "newtype/core/ShaderManager.h"
#include "newtype/core/Renderer.h"
#include "cinder/Log.h"
#include <fstream>
#include <sstream>
#include <chrono>
#include <iostream>
#include <filesystem>

// Runtime-only includes
#ifdef _DEBUG
#include "newtype/runtime/DLLHotReload.h"
#endif

namespace newtype::core {

luisa::compute::Device* ShaderManager::sDevice = nullptr;

//==============================================================================
// ShaderManager Implementation
//==============================================================================

ShaderManager& ShaderManager::instance() {
    static ShaderManager instance;
    return instance;
}

ShaderManager::ShaderManager() {
}

ShaderManager::~ShaderManager() {
#ifdef _DEBUG
    stopWatchThread();
#endif
    CI_LOG_D("ShaderManager: Destroyed");
}

void ShaderManager::clear() {
    {
        std::lock_guard lock(_shadersMutex);
        _shaders.clear();
        ++_generation;
    }
#ifdef _DEBUG
    std::lock_guard dllLock(_dllMutex);
    _dllLoaders.clear();
#endif
    CI_LOG_D("ShaderManager: Cleared all shaders");
}

bool ShaderManager::hasShader(std::string_view name) const {
    {
        std::lock_guard lock(_shadersMutex);

        auto sIt = _shaders.find(std::string(name));
        if (sIt != _shaders.end() && sIt->second.valid)
            return true;
    }

#ifdef _DEBUG
    {
        std::lock_guard dllLock(_dllMutex);

        auto dIt = _dllLoaders.find(std::string(name));
        if (dIt != _dllLoaders.end() && dIt->second->isValid())
            return true;
    }
#endif

    return false;
}

std::vector<std::string> ShaderManager::shaderNames() const {
    std::vector<std::string> names;

    {
        std::lock_guard lock(_shadersMutex);
        names.reserve(_shaders.size());
        for (const auto& [name, _] : _shaders)
            names.push_back(name);
    }

#ifdef _DEBUG
    {
        std::lock_guard dllLock(_dllMutex);

        names.reserve(names.size() + _dllLoaders.size());
        for (const auto& [name, _] : _dllLoaders)
            names.push_back(name);
    }
#endif

    return names;
}

void ShaderManager::launch() {
#ifdef _DEBUG
    std::lock_guard dllLock(_dllMutex);
    if (_running)
        return;
    _running     = true;
    _watchThread = std::thread(&ShaderManager::watchThreadFunc, this);
#endif
}

//==============================================================================
// Runtime-Only Implementation (_DEBUG — machinery for DLL shader hot reload)
//==============================================================================

#ifdef _DEBUG
void ShaderManager::setReloadCallback(ReloadCallback callback) {
    std::lock_guard dllLock(_dllMutex);
    for (auto& shaderPtr : _dllLoaders)
        shaderPtr.second->setReloadCallback(std::move(callback));
}

void ShaderManager::stopWatchThread() {
    _running = false;
    if (_watchThread.joinable())
        _watchThread.join();
    CI_LOG_D("ShaderManager: File watch thread stopped");
}

void ShaderManager::watchThreadFunc() {
    constexpr auto check_interval = std::chrono::milliseconds(500);

    while (_running) {
        // Watch thread ONLY polls files. The heavy reload (destroy + rebuild
        // + compile) runs on the main thread via processPendingReloads, so
        // that the shader is never destroyed while the render loop has
        // in-flight stream commands holding its pointer.
        if (sDevice) {
            std::lock_guard dllLock(_dllMutex);
            for (auto& shaderPtr : _dllLoaders) {
                if (shaderPtr.second->checkForChanges())
                    CI_LOG_D("ShaderManager: " <<
                        shaderPtr.second->getShaderName()
                        << " changed - will reload on main thread");
            }
        }

        std::this_thread::sleep_for(check_interval);
    }
}

bool ShaderManager::hasPendingReloads() const noexcept {
    if (!sDevice) return false;
    std::lock_guard dllLock(_dllMutex);
    for (const auto& shaderPtr : _dllLoaders)
        if (shaderPtr.second->hasPendingReload())
            return true;
    return false;
}

bool ShaderManager::processPendingReloads(luisa::compute::Stream& stream) {
    if (!sDevice) return false;
    std::lock_guard dllLock(_dllMutex);
    if (_dllLoaders.empty()) return false;

    // Collect pending loaders, then run the round in three steps (M14c):
    // prepare all (the stream drains once — later prepares sync an idle
    // stream), ONE MSBuild for every target, then load per loader with
    // independent last-good restore (M14). The render thread stays blocked
    // for the round by design; batching is what keeps that block ~one build
    // long instead of N.
    std::vector<runtime::DLLHotReload*> pending;
    pending.reserve(_dllLoaders.size());
    for (auto& shaderPtr : _dllLoaders)
        if (shaderPtr.second->hasPendingReload())
            pending.push_back(shaderPtr.second.get());
    if (pending.empty()) return false;

    std::vector<runtime::DLLHotReload*> prepared;
    prepared.reserve(pending.size());
    for (auto* loader : pending)
        if (loader->prepareReload(stream))
            prepared.push_back(loader);
    if (prepared.empty()) return false;

    std::vector<runtime::DLLHotReload*> toBuild;
    toBuild.reserve(prepared.size());
    for (auto* loader : prepared)
        if (loader->autoRebuild())
            toBuild.push_back(loader);
    if (!toBuild.empty())
        runtime::DLLHotReload::buildTargets(toBuild);

    bool reloaded = false;
    for (auto* loader : prepared) {
        if (loader->finishReload(*sDevice)) {
            reloaded = true;
            CI_LOG_I("ShaderManager: " <<
                loader->getShaderName() << " reloaded via DLL");
        }
    }
    // Every prepared loader destroyed and recreated its shader object —
    // successful swaps AND last-good restores — so invalidate every
    // outstanding ShaderHandle even when nothing reloaded.
    ++_generation;
    return reloaded;
}

#endif

//==============================================================================
// Utility Functions
//==============================================================================

std::filesystem::file_time_type ShaderManager::getLastModified(
    const std::filesystem::path& path) {
    return std::filesystem::last_write_time(path);
}

void ShaderManager::logError(std::string_view msg) {
    CI_LOG_E("ShaderManager: " << msg);
    std::cerr << "[ShaderManager ERROR] " << msg << std::endl;
}

}
