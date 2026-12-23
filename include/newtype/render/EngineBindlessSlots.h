#pragma once
#include <cstdint>
#include <luisa/luisa-compute.h>

namespace newtype::render {

//==========================================================================
// Engine invariant bindless array — fixed slot map (M27)
//==========================================================================
// One pipeline-owned BindlessArray holds the engine's invariant read-only
// buffers at fixed slots, so kernels bind one array argument instead of N
// inline root descriptors (Buffer<T> costs 2 root units each; the array is 2
// for all sixteen — the D3D12 64-DWORD root-signature cap relief this file
// exists for).
//
// Qualification rule: a buffer takes an engine slot if and only if
//   (a) no consumer-kernel writes it — every write flows through a producer
//       kernel that binds the buffer directly (VoxelGrid's voxelize/dilate/
//       buildSummary; Geometry's rebuild paths). The backend's bindless
//       *write* path is not relied upon — writers stay direct;
//   (b) stable slot identity between re-registration points — slot contents
//       change only at the enumerated lifecycle events (scene build, light
//       rebuild, envmap reload, voxel resize, geometry capacity growth),
//       never mid-frame. Pipeline::_syncEngineBindlessSlots re-emplaces a
//       slot at the frame boundary when the source buffer's handle changed
//       (capacity growth retires + recreates via GpuGraveyard — a fixed slot
//       must never point at a retired buffer), and any buffer leaving a slot
//       is graveyard-deferred by its owner;
//   (c) consumed by more than one kernel or one of the fat kernels;
//   (d) NOT an unconditional per-pixel hot read: the three scene-domain hot
//       slots (instance, transform, material) measured −6/−7% frame time in
//       the heap-descriptor indirection and use direct root-descriptor
//       Buffer<T> args instead — the array is for cold, control-flow-sparse,
//       or raster-gated invariants, not the per-pixel scene fetches.
//       SIGNATURE-RETIRED IS NOT A HOLE: the array keeps the retired slots
//       populated. (Historically slot 0 mattered twice over: an unpopulated
//       slot turned every render black, and the retired typed-SRV reads
//       used slot 0's descriptor as the base of EVERY typed index — the
//       typed path is gone, but the slots stay populated: harmless today
//       and the PERF-12 BUFFER_ONLY switch wants the array full.) A buffer
//       leaves the array only when its domain dies. The same principle
//       covers dead array ARGUMENTS: removing a declared-but-unread
//       engine-array arg from a kernel signature is never a population
//       change — array POPULATION and every _syncEngineBindlessSlots
//       ensure() stay untouched.
// Writable per-pass buffers (reservoirs, snapshots) and images stay direct
// (images are 1 unit; UAV writers keep direct bindings).
//
// Slot values are fixed by this table — normative. Future invariant buffers
// append new slots (zero signature cost for kernels already binding the
// array); kEngineSlotCount tracks the census.

// --- Scene geometry (sources: Geometry + MaterialPool) ---------------------
// Slots 0/1/3 are SIGNATURE-RETIRED — the hot per-pixel scene reads
// (instance, transform, material) are DIRECT Buffer<T> root-descriptor
// args (qualification-rule amendment (d)). The array KEEPS them populated
// (no holes — the LC array semantics are slot-population-sensitive); the
// values never re-issue (append-only contract); kEngineSlotCount stays 16.
constexpr uint kSlot_InstanceBuffer          = 0u;  // signature-retired, array-populated
constexpr uint kSlot_InstanceTransform       = 1u;  // signature-retired, array-populated
constexpr uint kSlot_InstanceTransformPrev   = 2u;  // live: 3 temporal kernels
constexpr uint kSlot_MaterialBuffer          = 3u;  // signature-retired, array-populated
constexpr uint kSlot_SimKeyBuffer            = 4u;   // Buffer<float3>
// --- Light sampling (source: LightSampler) ---------------------------------
constexpr uint kSlot_TriangleLights          = 5u;
constexpr uint kSlot_TriangleVertices        = 6u;
constexpr uint kSlot_AliasTable              = 7u;
constexpr uint kSlot_InstanceToLightBase     = 8u;
// --- Env light (source: LightSampler env CDFs) ------------------------------
constexpr uint kSlot_EnvMarginalCDF          = 9u;
constexpr uint kSlot_EnvConditionalCDF       = 10u;
constexpr uint kSlot_EnvMarginalCDFExcl      = 11u;
constexpr uint kSlot_EnvConditionalCDFExcl   = 12u;
// --- Voxel grid (source: VoxelGrid; raster builds only) ---------------------
constexpr uint kSlot_VoxelOccupancy          = 13u;
constexpr uint kSlot_VoxelSummary            = 14u;
constexpr uint kSlot_VoxelOccupiedCount      = 15u;

constexpr uint kEngineSlotCount              = 16u;

//==========================================================================
// Typed read helpers
//==========================================================================
// engine_buffer<T>(engine, slot): the slot's typed view. The slot is a
// compile-time constant, so the view is created with is_uniform_index=true —
// the uniform-index bindless read path (no NonUniformResourceIndex; the
// perf-relevant detail — API confirmed in the shipped resource.h).
// engine_read<T>(engine, slot, i): the one-liner for direct reads.
//
// The element type is the slot's actual buffer element type (the table above
// and BindingGroups.h carry them); passing any other T is a signature drift
// the read type-check will catch.

// ALL slots read through the typed-SRV path (is_typed=true) — P33a (PERF-12
// hygiene). The array is created BUFFER_ONLY (PipelineInit), so a slot's
// descriptor index is GetSubAllocOffset(_buffer_node) + slot: one contiguous
// SubAllocate range, fixed for the array's life (LC BindlessArray.cpp:155).
// The typed lowering is arr[0] + slot (bindless_common.bytes) — structurally
// correct against that layout regardless of re-emplaces (capacity growth,
// light rebuild, envmap reload, voxel resize), which the old MULTIPLE LIFO
// free-list layout could not guarantee. is_uniform_index=true throughout —
// fixed compile-time slots, no NonUniformResourceIndex decoration.

template<typename T>
[[nodiscard]] inline auto engine_buffer(luisa::compute::Expr<luisa::compute::BindlessArray> engine,
                                        uint slot) noexcept {
    return engine.buffer<T>(slot, /*is_typed=*/true, /*is_uniform_index=*/true);
}

template<typename T, typename I>
[[nodiscard]] inline auto engine_read(luisa::compute::Expr<luisa::compute::BindlessArray> engine,
                                      uint slot, I &&index) noexcept {
    return engine_buffer<T>(engine, slot).read(std::forward<I>(index));
}

}
