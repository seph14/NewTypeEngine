#include "newtype/util/Profiler.h"
#include <algorithm>
#include "cinder/CinderImGui.h"
#include "cinder/app/App.h"

namespace newtype::util {
	using namespace luisa;
	using namespace luisa::compute;
	using namespace newtype::core;

	Profiler& Profiler::instance() {
		static Profiler instance;
		return instance;
	}

	Profiler::Profiler()
		: _stats(nullptr) {
#if NT_PROFILING && NT_ENABLE_VALIDATION
		_stats = Renderer::device().extension<StatsExt>();
#endif
	}

	Profiler::~Profiler() {
#if NT_PROFILING && NT_ENABLE_VALIDATION
		if (_stats) {
		}
#endif
	}

	void Profiler::begin_profiling() {
#if NT_PROFILING 
#if NT_ENABLE_VALIDATION
		_stats->begin_stats();
#endif
		begin_cpu_frame();
#endif
	}

	void Profiler::set_pass(luisa::string_view name) {
#if NT_PROFILING && NT_ENABLE_VALIDATION
		_stats->set_next_dispatch_name(luisa::string(name));
#endif
	}

	void Profiler::end_profiling() {
#if NT_PROFILING
#if NT_ENABLE_VALIDATION
		_res = _stats->end_stats();
		// StatsExt stamps a scope's start at CPU submission time, but a stream
		// executes its commits in order: no commit starts before its
		// predecessor finished. Clamp every scope against its same-stream
		// predecessor so a row is a duration, not a submission-to-completion
		// latency (without this, every row after the first reports a
		// cumulative timeline including queue wait). Cross-stream waits stay
		// unmodelled: the engine does not register its events/streams with
		// StatsExt.
		for (auto& [handle, stream] : _res) {
			(void)handle;
			auto& scopes = stream.stream_scopes;
			for (size_t i = 1u; i < scopes.size(); ++i) {
				scopes[i]->start_time = std::max(scopes[i]->start_time,
					scopes[i - 1u]->finished_time);
			}
		}
#endif
		end_cpu_frame();
#endif
	}

	//==========================================================================
	// CPU profiling
	//==========================================================================

	void Profiler::begin_cpu_frame() {
#if NT_PROFILING
		_cpuTimings.clear();
		_cpuStack.clear();
#endif
	}

	void Profiler::start_cpu_pass(luisa::string_view name) {
#if NT_PROFILING
		_cpuStack.emplace_back(
			luisa::string{name},
			std::chrono::steady_clock::now(),
			0.0);
#endif
	}

	void Profiler::end_cpu_pass() {
#if NT_PROFILING
		if (_cpuStack.empty()) {
			return;
		}
		auto now = std::chrono::steady_clock::now();
		auto& top = _cpuStack.back();
		double ms = std::chrono::duration<double, std::milli>(
						now - top.start)
						.count();
		auto it = _cpuTimings.find(top.name);
		if (it != _cpuTimings.end()) {
			it->second += ms - top.child_ms;
		} else {
			_cpuTimings.emplace(top.name, ms - top.child_ms);
		}
		if (_cpuStack.size() >= 2u) {
			_cpuStack[_cpuStack.size() - 2u].child_ms += ms;
		}
		_cpuStack.pop_back();
#endif
	}

	void Profiler::end_cpu_frame() {
	}

	//==========================================================================
	// UI
	//==========================================================================

	void Profiler::draw_ui() {
		if (ImGui::CollapsingHeader("Profiler")) {
			ImGui::ScopedId scpId("perf");

			float fps = ci::app::getWindow()->getApp()->getAverageFps();
			ImGui::Text("Fps: %.2f", fps);

#if NT_PROFILING
			luisa::unordered_map<luisa::string, luisa::vector<std::pair<luisa::string, float>>> groups;
			float totalTime = 0.f;

			for (auto kv : _res) {
				auto& data = kv.second.stream_scopes;
				for (auto& item : data) {
					// Scope stamps are Clock::toc() milliseconds — no scaling
					// (the /10 that stood here until P19a made the panel
					// disagree with the exporter by 10x).
					float dt = (item->finished_time - item->start_time);
					totalTime += dt;

					std::string_view name(item->name);
					auto slashPos = name.find('/');
					if (slashPos != std::string_view::npos) {
						auto group = luisa::string(name.substr(0, slashPos));
						auto label = luisa::string(name.substr(slashPos + 1));
						groups[group].emplace_back(std::move(label), dt);
					} else {
						groups[""].emplace_back(luisa::string(name), dt);
					}
				}
			}

			if (ImGui::CollapsingHeader("GPU Timings")) {
				ImGui::ScopedId scpId("gpu_timings");
				for (auto& [group, items] : groups) {
					if (!group.empty()) {
						if (ImGui::CollapsingHeader(group.c_str())) {
							for (auto& [label, dt] : items) {
								ImGui::Text("%s : %.2f", label.c_str(), dt);
							}
						}
					} else {
						for (auto& [label, dt] : items) {
							ImGui::Text("%s : %.2f", label.c_str(), dt);
						}
					}
				}
				ImGui::Text("Total GPU : %.2f", totalTime);
			}

			if (ImGui::CollapsingHeader("CPU Timings")) {
				ImGui::ScopedId scpId("cpu_timings");
				luisa::unordered_map<luisa::string, luisa::vector<std::pair<luisa::string, double>>> cpuGroups;
				double cpuTotal = 0.0;

				for (auto& [name, ms] : _cpuTimings) {
					cpuTotal += ms;
					std::string_view sv(name);
					auto slashPos = sv.find('/');
					if (slashPos != std::string_view::npos) {
						auto group = luisa::string(sv.substr(0, slashPos));
						auto label = luisa::string(sv.substr(slashPos + 1));
						cpuGroups[group].emplace_back(std::move(label), ms);
					} else {
						cpuGroups[""].emplace_back(luisa::string(name), ms);
					}
				}

				for (auto& [group, items] : cpuGroups) {
					if (!group.empty()) {
						if (ImGui::CollapsingHeader(group.c_str())) {
							for (auto& [label, ms] : items) {
								ImGui::Text("%s : %.3f", label.c_str(), ms);
							}
						}
					} else {
						for (auto& [label, ms] : items) {
							ImGui::Text("%s : %.3f", label.c_str(), ms);
						}
					}
				}
				ImGui::Text("Total CPU : %.3f", cpuTotal);
			}
#endif
		}
	}
}
