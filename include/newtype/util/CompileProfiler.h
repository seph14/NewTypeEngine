#pragma once

#include <luisa/luisa-compute.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <string>
#include "cinder/Log.h"

namespace newtype::util {

    // Captures per-shader compile and cache-load durations. Methods are invoked
    // from LC's compile path (potentially concurrent across std::async threads),
    // so an internal mutex guards the start-time map.
    //
    // Hooked events:
    //   before/after_compile_shader_bytecode  → DXC compile (HLSL → DXIL)
    //   before/after_compile_shader_cache      → D3D12 PSO creation from cached DXIL
    //   before/after_load_shader_bytecode      → cache READ for DXIL blob
    //   before/after_load_shader_cache         → cache READ for PSO blob
    //
    // Enable by setting DeviceConfig::profiler at device creation (Renderer.cpp).
    class CompileProfiler : public luisa::compute::Profiler {
        using clock = std::chrono::steady_clock;
        using time_point = clock::time_point;

        struct Entry {
            time_point start;
            int        category;  // 0=bytecode, 1=cache, 2=load_bytecode, 3=load_cache
        };

        mutable std::mutex             _mtx;
        std::unordered_map<std::string, Entry> _pending;

        static const char* cat_name(int c) noexcept {
            switch (c) {
            case 0: return "DXC   ";
            case 1: return "PSO   ";
            case 2: return "CBCLD ";
            case 3: return "PSOLD ";
            default:return "????  ";
            }
        }

        void begin(std::string_view name, int cat) noexcept {
            std::lock_guard lk(_mtx);
            _pending[std::string{ name }] = Entry{ clock::now(), cat };
        }

        void end(std::string_view name) noexcept {
            auto t1 = clock::now();
            std::string key{ name };
            std::lock_guard lk(_mtx);
            if (auto it = _pending.find(key); it != _pending.end()) {
                auto dt_ms = std::chrono::duration<double, std::milli>(t1 - it->second.start).count();
                CI_LOG_I("[lcprof] " << cat_name(it->second.category)
                    << " " << dt_ms << " ms  " << key);
                // Cold-compile timings also append to build/lcprof_log.txt:
                                // cinder's console sink is lost in windowed Release runs and
                                // the DBWIN single-buffer listener drops the async-thread
                                // burst during JIT. One line per cache-miss compile; silent
                                // on warm runs.
                if (FILE *f = fopen("build/lcprof_log.txt", "a"); f != nullptr) {
                    fprintf(f, "%s %.3f %s\n",
                            cat_name(it->second.category), dt_ms,
                            key.empty() ? "(unnamed)" : key.c_str());
                    fclose(f);
                }
                _pending.erase(it);
            }
        }

    public:
        // --- Compile (cache-miss path) ---
        void before_compile_shader_bytecode(luisa::string_view name) noexcept override { begin(name, 0); }
        void after_compile_shader_bytecode(luisa::string_view name) noexcept override { end(name); }
        void before_compile_shader_cache(luisa::string_view name, luisa::string_view) noexcept override {
            begin(name, 1);
        }
        void after_compile_shader_cache(luisa::string_view name, luisa::string_view) noexcept override { end(name); }

        // --- Load (cache-hit path) ---
        void before_load_shader_bytecode(luisa::string_view name) noexcept override { begin(name, 2); }
        void after_load_shader_bytecode(luisa::string_view, bool) noexcept override { /* no name in after — skip
    per-event log */
        }
        void before_load_shader_cache(luisa::string_view name, luisa::string_view) noexcept override { begin(name, 3); }
        void after_load_shader_cache(luisa::string_view, luisa::string_view, bool) noexcept override {}

        // --- Resource lifecycle ---
        // Every GpuAllocator heap allocation/free flows through here (Debug
        // builds, NT_PROFILING). NT_LEAK_REPORT keeps a live registry and
        // dumps it on demand — used to attribute the D3D12MA
        // "allocations were not freed" assert at device teardown.
        struct LiveAlloc {
            size_t      size;
            std::string name;
            std::string trace; // top allocation-site frames
        };
        std::unordered_map<uint64_t, LiveAlloc> _live;
        bool _trackAllocs = std::getenv("NT_LEAK_REPORT") != nullptr;

        void allocate(uint64_t handle, uint64_t, size_t size, luisa::string_view name,
                      luisa::vector<luisa::compute::TraceItem> &&trace) noexcept override {
            if (!_trackAllocs) return;
            std::lock_guard lk(_mtx);
            std::string top;
            for (auto i = 0u; i < trace.size() && i < 8u; i++) {
                top += trace[i].symbol.empty() ? trace[i].module : trace[i].symbol;
                top += " <- ";
            }
            _live[handle] = LiveAlloc{ size, std::string{ name }, std::move(top) };
        }
        void free(uint64_t handle) noexcept override {
            if (!_trackAllocs) return;
            std::lock_guard lk(_mtx);
            _live.erase(handle);
        }

    public:
        /// Log every allocation still registered at `when` (e.g. right
        /// before device teardown). Empty when NT_LEAK_REPORT is unset.
        /// Appends to build/leak_report.txt (the CI console sink is lost in
        /// windowed runs; same rationale as lcprof_log.txt above).
        void dump_live_allocations(const char *when) noexcept {
            if (!_trackAllocs) return;
            std::lock_guard lk(_mtx);
            char line[2048];
            if (FILE *f = fopen("build/leak_report.txt", "a"); f != nullptr) {
                snprintf(line, sizeof(line), "=== %d live GPU heap allocations at %s ===\n",
                         static_cast<int>(_live.size()), when);
                fputs(line, f);
                for (const auto &[handle, a] : _live) {
                    snprintf(line, sizeof(line),
                             "0x%016llx  %9zu bytes  \"%s\"  %s\n",
                             static_cast<unsigned long long>(handle),
                             a.size, a.name.c_str(), a.trace.c_str());
                    fputs(line, f);
                }
                fclose(f);
            }
            CI_LOG_W("[leak-report] " << _live.size()
                << " live GPU heap allocations at " << when);
        }
    };

}