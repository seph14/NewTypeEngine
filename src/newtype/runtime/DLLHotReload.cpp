#include "newtype/runtime/DLLHotReload.h"
#include "cinder/app/App.h"
#include <fstream>
#include <sstream>
#include <chrono>
#include <thread>
#include <filesystem>
#include <cstdio>

#ifdef _WIN32
extern "C" {
    FILE* _popen(const char* command, const char* mode);
    int _pclose(FILE* stream);
}
#endif

namespace newtype::runtime {

//==============================================================================
// DLLHotReload Implementation
//==============================================================================

DLLHotReload::DLLHotReload(
    std::string shaderName,
    std::string dllPath,
    std::string projectPath,
    std::string sourcePath)
    : _shaderName   (std::move(shaderName))
    , _dllPath      (std::move(dllPath))
    , _projectPath  (std::move(projectPath))
    , _sourcePath   (std::move(sourcePath)) {

    // Resolve relative paths to absolute
    // Paths are expected to be relative to the working directory (vc2022/x64/Debug_Runtime/)
    auto currentPath = std::filesystem::current_path();

    {
        auto absPath = std::filesystem::weakly_canonical(currentPath / _dllPath);
        if (std::filesystem::exists(absPath)) 
            _dllPath = absPath.string();
    }

    {
        auto absPath = std::filesystem::weakly_canonical(currentPath / _projectPath);
        if (std::filesystem::exists(absPath)) 
            _projectPath = absPath.string();
    }

    {
        auto absPath = std::filesystem::weakly_canonical(currentPath / _sourcePath);
        if (std::filesystem::exists(absPath)) 
            _sourcePath = absPath.string();
    }

    if (std::filesystem::exists(_dllPath)) 
        _lastDllModTime = getLastWriteTime(_dllPath);
    
    CI_LOG_D("DLLHotReload: Initialized for '" << _shaderName
             << "' (DLL: " << _dllPath << ", Source: " << _sourcePath << ")");
}

DLLHotReload::~DLLHotReload() {
    unload();
}

bool DLLHotReload::load(luisa::compute::Device& device) {
    std::lock_guard lock(_mutex);
    return loadLocked(device);
}

bool DLLHotReload::loadLocked(luisa::compute::Device& device) {
    if (_module != nullptr) {
        CI_LOG_W("DLLHotReload: DLL already loaded for '" << _shaderName << "'");
        return true;
    }

    if (!std::filesystem::exists(_dllPath)) {
        logError("DLL not found: " + _dllPath);
        return false;
    }

    _module = LoadLibraryA(_dllPath.c_str());
    if (_module == nullptr) {
        DWORD error = GetLastError();
        std::ostringstream ss;
        ss << "Failed to load DLL '" << _dllPath << "' (error code: " << error << ")";
        logError(ss.str());
        return false;
    }

    auto createFuncName  = getCreateFuncName();
    auto destroyFuncName = getDestroyFuncName();

    _createFunc = reinterpret_cast<CreateFunc>(
        GetProcAddress(_module, createFuncName.c_str()));
    _destroyFunc = reinterpret_cast<DestroyFunc>(
        GetProcAddress(_module, destroyFuncName.c_str()));

    if (_createFunc == nullptr || _destroyFunc == nullptr) {
        logError("Failed to find exported functions in DLL '" + _dllPath
                 + "' (expected '" + createFuncName + "' and '"
                 + destroyFuncName + "')");
        FreeLibrary(_module);
        _module      = nullptr;
        _createFunc  = nullptr;
        _destroyFunc = nullptr;
        return false;
    }

    // Create the shader (CreateFunc returns Resource*)
    _shaderPtr = luisa::unique_ptr<luisa::compute::Resource>(
        static_cast<luisa::compute::Resource*>(_createFunc(device)));
    if (_shaderPtr == nullptr) {
        logError("DLL create function returned nullptr");
        FreeLibrary(_module);
        _module      = nullptr;
        _createFunc  = nullptr;
        _destroyFunc = nullptr;
        return false;
    }

    _lastDllModTime = getLastWriteTime(_dllPath);

    CI_LOG_I("DLLHotReload: Successfully loaded '" << _shaderName << "' from " << _dllPath);
    return true;
}

bool DLLHotReload::restoreLastGood(luisa::compute::Device& device) {
    // Last-good guarantee (M14): a reload that got this far destroyed the old
    // shader and DLL — put the pre-build backup back so dispatch keeps
    // working. Never throws: worst case (no backup / restore fails too) the
    // loader stays unloaded and the failure is a startup-style error by the
    // time anyone dispatches it (ShaderManager::shader logs + throws).
    const auto backupPath = _dllPath + ".bak";
    if (!std::filesystem::exists(backupPath)) {
        logError("No last-good backup to restore (" + backupPath
                 + ") - staying unloaded; see the errors above");
        return false;
    }
    std::error_code ec;
    std::filesystem::copy_file(backupPath, _dllPath,
                               std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        logError("Failed to restore backup: " + ec.message());
        return false;
    }
    CI_LOG_W("DLLHotReload: Restoring last-good DLL for '" << _shaderName << "'");
    if (!loadLocked(device)) {
        logError("Last-good DLL failed to load too - staying unloaded");
        return false;
    }
    return true;
}

void DLLHotReload::unload() {
    std::lock_guard lock(_mutex);

    if (_module == nullptr) 
        return;

    if (_destroyFunc != nullptr && _shaderPtr != nullptr) {
        auto* p = _shaderPtr.release();   // give up ownership so the deleter won't double-free
        _destroyFunc(p);                   // DLL deletes p (calls ~ShaderBase → device->destroy_shader)
    }
    _shaderPtr   = nullptr;
    _createFunc  = nullptr;
    _destroyFunc = nullptr;

    FreeLibrary(_module);
    _module = nullptr;

    CI_LOG_D("DLLHotReload: Unloaded '" << _shaderName << "'");
}

bool DLLHotReload::checkForChanges() {
    std::lock_guard lock(_mutex);

    if (!_initialized) {
        if (std::filesystem::exists(_sourcePath)) {
            _sourceModTimes[_sourcePath] = getLastWriteTime(_sourcePath);
            _initialized = true;
            CI_LOG_D("DLLHotReload: Watching source file: " << _sourcePath);
        }
    }
    if (!_initialized) return false;

    // Poll the source file mtime and set the pending-reload flag if it has
    // advanced. The actual reload happens later on the main thread via
    // performReload — never inside this watch-thread call.
    auto currentTime = getLastWriteTime(_sourcePath);
    auto it = _sourceModTimes.find(_sourcePath);
    if (it != _sourceModTimes.end() && currentTime > it->second) {
        it->second = currentTime;
        _pendingReload.store(true, std::memory_order_release);
        CI_LOG_D("DLLHotReload: Detected change in source file: " << _shaderName);
        return true;
    }
    return false;
}

bool DLLHotReload::performReload(luisa::compute::Device& device, luisa::compute::Stream& stream) {
    // Single-shader path (M14c): the full cycle through the split steps.
    // ShaderManager::processPendingReloads uses the steps directly so a
    // multi-shader edit round pays ONE MSBuild.
    if (!prepareReload(stream)) return false;
    if (_autoRebuild)
        // The overall exit code does not decide this loader's outcome —
        // finishReload checks whether OUR DLL actually changed.
        (void)buildTargets({this});
    return finishReload(device);
}

bool DLLHotReload::prepareReload(luisa::compute::Stream& stream) {
    if (!_pendingReload.load(std::memory_order_acquire)) return false;

    std::lock_guard lock(_mutex);
    if (!_pendingReload.load(std::memory_order_relaxed)) return false;
    _pendingReload.store(false, std::memory_order_release);

    // CRITICAL: drain in-flight GPU commands before destroying the old shader.
    // Dispatch commands hold the shader pointer as a uint64 handle
    // (LuisaCompute LCCmdBuffer.cpp: reinterpret_cast<ComputeShader*>(cmd->handle())),
    // and destroy_shader deletes the object synchronously with no deferred
    // queue — any pending command that resolves the handle after we delete
    // would touch freed memory and stall or crash the device. Preparing
    // several loaders in a row drains once; the later syncs see an idle
    // stream and return immediately.
    stream << luisa::compute::synchronize();

    // CRITICAL: On Windows, you CANNOT overwrite a DLL while it's loaded!
    // The sequence must be:
    // 1. Unload the DLL (releases file lock)          <- this function
    // 2. Build the new DLLs (now MSBuild can overwrite) <- buildTargets
    // 3. Load the new DLL                               <- finishReload

    if (_module != nullptr) {
        CI_LOG_D("DLLHotReload: Unloading old DLL to allow rebuild...");

        if (_destroyFunc != nullptr && _shaderPtr != nullptr) {
            auto* p = _shaderPtr.release();   // give up ownership so the deleter won't double-free
            _destroyFunc(p);                   // DLL deletes p (calls ~ShaderBase → device->destroy_shader)
        }
        _shaderPtr  = nullptr;
        _createFunc = nullptr;
        _destroyFunc= nullptr;

        FreeLibrary(_module);
        _module = nullptr;

        // Give Windows time to release the file lock (per-DLL: each loader's
        // own DLL must be unlocked before the shared build round starts).
        std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }

    // Snapshot the pre-build state and back the DLL up. The snapshot is the
    // per-loader freshness signal for finishReload; the backup only comes
    // into play when a FRESH DLL fails to load (export mismatch etc.) or the
    // DLL vanished — a target that simply failed to build left the old bytes
    // in place, and reloading those is the restore. COPY, not rename: the
    // original stays in place, keeping the linker's incremental state valid
    // — renaming forced a full link (full PDB rewrite) every reload, which
    // collides with locked/corrupt PDBs.
    if (std::filesystem::exists(_dllPath)) {
        _preBuildDllTime = getLastWriteTime(_dllPath);
        auto backupPath = _dllPath + ".bak";
        std::error_code ec;
        std::filesystem::copy_file(_dllPath, backupPath,
                                   std::filesystem::copy_options::overwrite_existing, ec);
        if (ec)
            CI_LOG_W("DLLHotReload: Failed to backup old DLL: " << ec.message());
    } else {
        _preBuildDllTime = {};
    }
    return true;
}

bool DLLHotReload::finishReload(luisa::compute::Device& device) {
    std::lock_guard lock(_mutex);

    // Did THIS loader's target produce a new DLL? The build round's overall
    // exit code is the wrong signal in a multi-target round: MSBuild stops
    // at the first failing target, so earlier targets DID rebuild. The DLL
    // mtime vs the pre-build snapshot decides per loader.
    const bool fresh =
        std::filesystem::exists(_dllPath) &&
        getLastWriteTime(_dllPath) > _preBuildDllTime;

    if (!fresh) {
        // No new build for this shader (target failed, or nothing to do):
        // the on-disk DLL is still the last-good bytes — reload it. Only a
        // missing/unloadable DLL needs the backup copy.
        if (!std::filesystem::exists(_dllPath) || !loadLocked(device))
            restoreLastGood(device);
        return false;
    }

    // Fresh DLL: load it; every failure (DLL missing, LoadLibrary, exports,
    // create() null — logged by loadLocked with path and expected export
    // names) falls back to the backup: the loader must never sit empty
    // mid-session, or the next shader() dispatch throws from inside
    // noexcept Pipeline::render (M14 last-good guarantee).
    if (!loadLocked(device)) {
        restoreLastGood(device);
        return false;
    }

    {
        auto backupPath = _dllPath + ".bak";
        std::error_code ec;
        if (std::filesystem::exists(backupPath))
            std::filesystem::remove(backupPath, ec);
    }

    CI_LOG_I("DLLHotReload: Successfully reloaded '" << _shaderName << "'!");

    if (_reloadCallback) {
        try {
            _reloadCallback(_shaderName);
        } catch (const std::exception& e) {
            CI_LOG_E("DLLHotReload: Reload callback threw exception: " << e.what());
        }
    }

    return true;
}

bool DLLHotReload::buildTargets(const std::vector<DLLHotReload *>& loaders) {
    if (loaders.empty()) return true;

    CI_LOG_D("DLLHotReload: Building " << loaders.size() << " shader DLL(s)...");

    std::string msbuildPath = findMSBuild();
    if (msbuildPath.empty()) {
        CI_LOG_E("DLLHotReload: MSBuild not found. Please add MSBuild to PATH "
                 "or install Visual Studio.");
        return false;
    }

    // All shader DLLs live in the same repo/solution — any loader's project
    // path locates the .sln. projectPath is at:
    // D:/Projects/NewTypeEngine/runtime_shaders/MyShader/MyShader.vcxproj
    // We need to go up 3 levels: vcxproj → shader folder → runtime_shaders
    // → (project root) → vc2022
    const auto& projectPath = std::filesystem::path(loaders.front()->_projectPath);
    if (!std::filesystem::exists(projectPath)) {
        CI_LOG_E("DLLHotReload: Project file not found: " << projectPath.string());
        return false;
    }
    auto solutionDir = projectPath.parent_path().parent_path().parent_path() / "vc2022";
    solutionDir = std::filesystem::weakly_canonical(solutionDir);

    // Discover the .sln file dynamically (works across projects)
    std::filesystem::path slnPath;
    if (std::filesystem::exists(solutionDir) && std::filesystem::is_directory(solutionDir)) {
        for (const auto& entry : std::filesystem::directory_iterator(solutionDir)) {
            if (entry.path().extension() == ".sln") {
                slnPath = entry.path();
                break;
            }
        }
    }
    if (slnPath.empty() || !std::filesystem::exists(slnPath)) {
        CI_LOG_E("DLLHotReload: Solution file not found in: " << solutionDir.string());
        return false;
    }

    // One MSBuild invocation for the whole edit round (M14c): targets joined
    // into a single /t:A;B;C — project-load overhead is paid once, not once
    // per shader. Build the SOLUTION file, not the project files: this
    // ensures $(SolutionDir) and output directories resolve correctly.
    // INCREMENTAL build (no :Rebuild): the reload flow has already unloaded
    // the DLLs by this point, so MSBuild can overwrite them; changed sources
    // recompile the single TU and relink. A full :Rebuild paid ~9-10s per
    // hot reload for a one-file project.
    std::ostringstream targets;
    for (size_t i = 0; i < loaders.size(); ++i) {
        if (i != 0) targets << ";";
        targets << loaders[i]->getProjectTargetName();
    }

    std::ostringstream cmdLine;
    cmdLine << "\"" << msbuildPath << "\""
             << " \"" << slnPath.string() << "\""
             << " /t:" << targets.str()
             << " /p:Configuration=Debug_Runtime"
             << " /p:Platform=x64"
             << " /v:minimal"
             << " /nologo";

    auto start = std::chrono::steady_clock::now();

    STARTUPINFOA si;
    PROCESS_INFORMATION pi;
    SECURITY_ATTRIBUTES sa;

    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    ZeroMemory(&pi, sizeof(pi));
    ZeroMemory(&sa, sizeof(sa));

    HANDLE hReadPipe, hWritePipe;
    sa.nLength = sizeof(SECURITY_ATTRIBUTES);
    sa.bInheritHandle = TRUE;
    sa.lpSecurityDescriptor = NULL;

    if (!CreatePipe(&hReadPipe, &hWritePipe, &sa, 0)) {
        CI_LOG_E("DLLHotReload: Failed to create pipe for MSBuild output");
        return false;
    }

    SetHandleInformation(hReadPipe, HANDLE_FLAG_INHERIT, 0);

    si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
    si.hStdOutput = hWritePipe;
    si.hStdError = hWritePipe;
    si.wShowWindow = SW_HIDE;

    // CreateProcessA requires a mutable command-line buffer
    std::string cmdLineStr = cmdLine.str();
    std::vector<char> cmdLineBuf(cmdLineStr.begin(), cmdLineStr.end());
    cmdLineBuf.push_back('\0');

    BOOL success = CreateProcessA(
        NULL,
        cmdLineBuf.data(),
        NULL,
        NULL,
        TRUE,  // Inherit handles
        CREATE_NO_WINDOW,
        NULL,
        NULL,
        &si,
        &pi
    );

    CloseHandle(hWritePipe);

    if (!success) {
        DWORD error = GetLastError();
        std::ostringstream ss;
        ss << "Failed to execute MSBuild (error code: " << error << ")";
        CI_LOG_E("DLLHotReload: " << ss.str());
        CloseHandle(hReadPipe);
        return false;
    }

    std::string output;
    char buffer[1024];
    DWORD bytesRead;
    size_t totalRead = 0;

    while (ReadFile(hReadPipe, buffer, sizeof(buffer) - 1, &bytesRead, NULL) && bytesRead > 0) {
        buffer[bytesRead] = '\0';
        output += buffer;
        totalRead += bytesRead;
        if (totalRead > 50000) {
            output += "\n... (output truncated)";
            break;
        }
    }
    CloseHandle(hReadPipe);

    WaitForSingleObject(pi.hProcess, INFINITE);

    DWORD exitCode;
    GetExitCodeProcess(pi.hProcess, &exitCode);

    CloseHandle(pi.hProcess);
    CloseHandle(pi.hThread);

    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - start).count();

    if (exitCode != 0) {
        // Not fatal for every loader: MSBuild stops at the first failing
        // target, so targets before it may have rebuilt — each loader's
        // finishReload checks its own DLL freshness and keeps failed ones on
        // last-good (M14).
        CI_LOG_E("DLLHotReload: MSBuild failed (exit code: " << exitCode
                 << ", targets: " << targets.str() << ")");
        if (!output.empty())
            CI_LOG_E("Output:\n" << output);
        else
            CI_LOG_E("No output captured");
        return false;
    }

    CI_LOG_D("DLLHotReload: Build completed in " << elapsed << "ms ("
             << loaders.size() << " target(s))");

    // Wait for the file system to settle after the build — once per round
    // (was once per loader), before any finishReload touches the DLLs.
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    return true;
}

std::filesystem::file_time_type DLLHotReload::getLastWriteTime(
    const std::filesystem::path& path) const {

    try {
        return std::filesystem::last_write_time(path);
    } catch (const std::exception& e) {
        CI_LOG_W("DLLHotReload: Failed to get write time for " << path.string()
                 << ": " << e.what());
        return std::filesystem::file_time_type{};
    }
}

void DLLHotReload::logError(std::string_view msg) {
    _lastError = msg;
    CI_LOG_E("DLLHotReload [" << _shaderName << "]: " << msg);
    std::cerr << "[DLLHotReload ERROR] " << _shaderName << ": " << msg << std::endl;
}

std::string DLLHotReload::findMSBuild() {
    const std::vector<std::string> searchPaths = {
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\MSBuild\\Current\\Bin\\MSBuild.exe",
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\Professional\\MSBuild\\Current\\Bin\\MSBuild.exe",
        "C:\\Program Files\\Microsoft Visual Studio\\2022\\Enterprise\\MSBuild\\Current\\Bin\\MSBuild.exe",
        "C:\\Program Files (x86)\\Microsoft Visual Studio\\2019\\Community\\MSBuild\\Current\\Bin\\MSBuild.exe",
        "C:\\Program Files (x86)\\Microsoft Visual Studio\\2019\\Professional\\MSBuild\\Current\\Bin\\MSBuild.exe",
        "C:\\Program Files (x86)\\Microsoft Visual Studio\\2019\\Enterprise\\MSBuild\\Current\\Bin\\MSBuild.exe",
    };

    for (const auto& path : searchPaths) {
        if (std::filesystem::exists(path)) {
            CI_LOG_D("DLLHotReload: Found MSBuild at " << path);
            return path;
        }
    }

    const char* pathEnv = std::getenv("PATH");
    if (pathEnv) {
        std::istringstream pathStream(pathEnv);
        std::string dir;
        while (std::getline(pathStream, dir, ';')) {
            auto msbuild = std::filesystem::path(dir) / "MSBuild.exe";
            if (std::filesystem::exists(msbuild)) {
                CI_LOG_D("DLLHotReload: Found MSBuild in PATH at " << msbuild.string());
                return msbuild.string();
            }
        }
    }

    return "";
}

//==============================================================================
// Dynamic Function Name Generation
//==============================================================================

std::string DLLHotReload::getCreateFuncName() const {
    return "create" + _shaderName;
}

std::string DLLHotReload::getDestroyFuncName() const {
    return "destroy" + _shaderName;
}

std::string DLLHotReload::getProjectTargetName() const {
    // If shader name already ends with "Shader", return as-is
    // Otherwise append "Shader" for the project target name
    if (_shaderName.length() >= 7 &&
        _shaderName.substr(_shaderName.length() - 7) == "Shader") {
        return _shaderName;
    }
    return _shaderName + "Shader";
}

}
