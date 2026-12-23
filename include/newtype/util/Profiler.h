#pragma once

/*

  Profiler â unified GPU + CPU pass timing.

  GPU: wraps StatsExt (set_next_dispatch_name) for per-dispatch GPU timestamps.
  CPU: scoped wall-clock timers on a stack; rows are self time.

  Usage:
    auto& profiler = Profiler::instance();
    profiler.begin_profiling();               // start GPU stats + reset CPU map

    // GPU pass naming (existing)
    profiler.set_pass("DI/G-Buffer");

    // CPU scoped timing (new)
    {
        CpuScopedTimer _("DI/G-Buffer");      // start_cpu_pass / end_cpu_pass
        // ... host work ...
    }

    profiler.end_profiling();                 // finalize GPU stats
    profiler.draw_ui();                       // shows both GPU + CPU tables
  */

#include <luisa/backends/ext/stats_ext.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/stream.h>
#include <chrono>
#include <optional>
#include "newtype/core/Renderer.h"
#include "newtype/core/Config.h"

namespace newtype::util {
	class Profiler {
	public:
		Profiler(const Profiler&) = delete;
		Profiler& operator=(const Profiler&) = delete;
		Profiler(Profiler&&) = delete;
		Profiler& operator=(Profiler&&) = delete;

		static Profiler& instance();

		void begin_profiling();
		void set_pass		(luisa::string_view name);
		void end_profiling	();
		void draw_ui		();

		void begin_cpu_frame	();
		void start_cpu_pass	(luisa::string_view name);
		void end_cpu_pass	();
		void end_cpu_frame	();

		// Perf-harness accessors: last frame's raw
		// per-stream GPU scopes (empty without NT_ENABLE_VALIDATION — GPU
		// per-pass timing rides the validation DLL by design) and the CPU
		// pass-timing map, for CSV export by the --perf harness.
		[[nodiscard]] const luisa::unordered_map<uint64_t, luisa::compute::StreamStats>&
			last_gpu_stats() const noexcept { return _res; }
		[[nodiscard]] const luisa::unordered_map<luisa::string, double>&
			cpu_timings() const noexcept { return _cpuTimings; }

	protected:
		Profiler();
		~Profiler();

		luisa::compute::StatsExt* _stats;
		luisa::unordered_map<uint64_t, luisa::compute::StreamStats> _res;

		// CPU scopes form a stack; rows book SELF time (elapsed minus the
		// wall time already credited to finished children), so nested scopes
		// do not double-count into cpu_total_ms (ms units).
		struct CpuScope {
			luisa::string name;
			std::chrono::steady_clock::time_point start;
			double child_ms;
		};
		luisa::vector<CpuScope> _cpuStack;
		luisa::unordered_map<luisa::string, double> _cpuTimings;
	};

	// RAII scoped CPU timer â construct at top of a pass block
	class CpuScopedTimer {
	public:
		explicit CpuScopedTimer(luisa::string_view name) {
			Profiler::instance().start_cpu_pass(name);
		}
		~CpuScopedTimer() {
			Profiler::instance().end_cpu_pass();
		}
		CpuScopedTimer(const CpuScopedTimer&) = delete;
		CpuScopedTimer& operator=(const CpuScopedTimer&) = delete;
	};

	// StatsExt records one GPU scope per CommandList commit, named by the
	// last set_pass() before it. Profiling builds give every named pass its
	// own commit (pass() flushes); other builds keep the production
	// batching and only commit at flush().
	class PassBatch {
	public:
		explicit PassBatch(luisa::compute::Stream& s) noexcept
			: _stream(&s) { _cl.emplace(); }
		[[nodiscard]] luisa::compute::CommandList& cl() noexcept { return *_cl; }
		void pass(const char* name) {
			if constexpr (config::kProfiling && config::kEnableValidation) {
				flush();
			}
			Profiler::instance().set_pass(name);
		}
		void flush() {
			if (!_cl->empty()) {
				*_stream << _cl->commit();
			}
			_cl.emplace();
		}
	private:
		luisa::compute::Stream* _stream;
		std::optional<luisa::compute::CommandList> _cl;
	};
}
