# Blood GPU implementation plan

**Native Vulkan and Metal • Design proposal • 30 December 2026**

## Decision

Write each kernel once in a restricted subset of Blood. Keep the host program, GPU compiler adapter, resource declarations and dispatch code in Blood. Reuse the existing Blood compiler to resolve types and names. Build a typed shader module in memory and send it to two independent writers.

| Build path | Delivered artifacts | Consumer |
| --- | --- | --- |
| Blood → checked kernel → `bnaga.Module` → SPIR-V writer | `.spv` and binding manifest | Vulkan on Windows and Linux |
| Blood → checked kernel → `bnaga.Module` → Metal writer → Apple tools | `.metallib` and binding manifest | Metal on Apple silicon |
| The same Blood math → ordinary native compiler | CPU reference tests | Development and debugging |

**No WGSL at any point in either shipping path.** No intermediate source string, parsing step, reflection pass, shader cache entry, runtime translator or fallback may depend on WGSL. The Metal path also runs independently of SPIR-V. Generated Metal Shading Language (MSL) is an inspectable compiler output. Apple’s tools turn it into a library containing Metal IR. The driver can still specialize code for the GPU when creating a pipeline.

The first release targets compute. Follow with vertex and fragment stages once compute, layout and synchronization pass on both devices. Browser WebGPU is outside this build. Keep PTX, DXIL and additional APIs out of its dependency graph.

## First decision to test

[bnaga](https://github.com/Joseluk/bgpu/blob/main/pkg/bnaga/README.md) documents a common module, validator and separate SPIR-V and MSL writers. Its documentation demonstrates parsed input. Direct construction from an external Blood package, the exact writer options, and compatibility with the latest compiler need a build test.

**Start with a 65-element addition kernel and a 64-thread workgroup.** Construct its module manually in Blood once, before touching the Blood parser. Build unsigned scalar and buffer types, an invocation index, resource records, an entry point, a guarded branch, two loads, an explicitly wrapping add and one store. Use the proposed binding layout below. No shader text goes in.

1. Call `bnaga.validate` with explicit feature limits. Pass the validated module and corresponding `ModuleInfo` to `bnaga.spv.write` and `bnaga.msl.write` separately. Set all target options explicitly. Keep overrides out of the first kernel.
2. Run each writer alone. A Metal-only build must work with the SPIR-V writer disabled, and vice versa. Verify that validation and both writers still run with WGSL input and output functions replaced by failing test stubs.
3. Validate the binary, compile the Metal library and run one dispatch per native API. The second workgroup has one active lane. Output indices 0 and 64 must contain 4 and 3460 respectively. Every word after index 64 must retain the guard value.
4. Replace the manually constructed module with output from a checked `.blood` function. Keep the original module as an independent backend regression test. Only this second milestone demonstrates source-to-GPU compilation.

| Finding | Action |
| --- | --- |
| Construction API is public and both writers work | Keep a small out-of-tree builder. Pin the tested revision. |
| Constructors or handles are private | Add one narrow builder inside a pinned bnaga fork. Export only the needed operations. Keep a patch and tests for rebasing. |
| A writer cannot guarantee an operation or layout | First extend that writer and add a regression. If that fails, implement a direct writer for the affected target from the same checked kernel representation. Keep the other target working. |
| Neither writer can operate without a WGSL step | Keep the frontend and layout planner. Implement independent SPIR-V and MSL writers. Mark the failed capability unsupported until its native path passes. |

## Source contract

**Proposed build interface.** Implement these as new commands in a Blood tool. They describe the intended user experience. They are not available in the current upstream CLI.

```sh
blood-gpu build kernels.blood --entry add_wrap --target vulkan1.2 --out build/vk
blood-gpu build kernels.blood --entry add_wrap --target metal-macos --out build/mac
blood-gpu test --vectors Blood-GPU-Test-Vectors.json --device vulkan
blood-gpu test --vectors Blood-GPU-Test-Vectors.json --device metal
```

Run the Metal packaging and device tests on a Mac. Each test command should build all the entries named by the vectors from a fixed conformance source directory. Emit one machine-readable result per case, including device and toolchain IDs, pass names, failing index and expected versus observed bits. A missing GPU is a skipped test and cannot satisfy a hardware gate.

The following code illustrates proposed extensions. Stock Blood does not expose these attributes or buffer types. Use the compiler’s actual syntax when implementing the feature.

```rust
@gpu(compute, workgroup: [64, 1, 1])
fn add_wrap(
    @global_x i: u32,
    @binding(0) a: ReadBuffer<u32>,
    @binding(1) b: ReadBuffer<u32>,
    @binding(2) mut sum: WriteBuffer<u32>,
    @binding(3) p: Uniform<Params>
) {
    if i >= p.count { return }
    sum[i] = a[i].wrapping_add(b[i])
}
```

Generate a typed launch function for the host. It accepts the command encoder, buffers, logical count and parameters, fills the parameter block, checks buffer lengths and aliasing, and schedules the correct number of workgroups. The caller should never duplicate binding numbers or byte offsets. The launch returns an error for an unavailable target or feature. CPU reference execution is an explicit test mode.

### Compiler boundary

- Start with [Blood v0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28), commit `c3b7430d145ebedb7248e0b92a86780d14c8c211`, and its matching standard library. Probe the standalone `bnaga-v0.1.4` tag and a pinned main revision as needed. Record the first compatible pair in a lockfile. Their compatibility is an open test.
- Add a small adapter to the [Blood compiler](https://github.com/anomalyco/blood/blob/dev/compiler/README.md). Identify GPU entries before checking so the compiler recognizes buffer types and built-ins. Export reachable functions only after name resolution, type checks, constant evaluation and applicable ownership checks succeed. Preserve structured control flow before host-specific ABI lowering. Verify the exact hook against the pinned source.
- Associate each expression with its resolved symbol ID, type, source span, address space and access mode. Keep structured branches, loops, loads, stores and builtin calls explicit. Use this small typed representation to isolate compiler churn. Let bnaga own the shader instruction graph for the first implementation. Avoid parsing printed Blood, serialized compiler caches or host LLVM output.
- Keep pure math helpers callable through normal CPU compilation. For a CPU reference, provide a wrapper that supplies invocation IDs and checked slices. A sequential loop models independent lanes. Workgroup barriers require a separate phase-aware reference or a dedicated mathematical oracle.
- Use [Venom](https://github.com/JackShort/venom/blob/venom/compiler/pe_ext/wgsl_shader.blood) as a reference for annotations and diagnostics. Its emitter builds WGSL text. Keep that emitter outside the compiler. Report errors at the originating Blood expression, including a call chain when a helper introduces an unsupported operation.

### First supported operations

| Area | Support | Reject until explicitly implemented |
| --- | --- | --- |
| Values | `u32`, `i32`, `f32`, local booleans, 2–4 component vectors, fixed records | Heap containers, closure values, dynamic dispatch, host pointers, `f64` |
| Code | Locals, direct nonrecursive helper calls, conditional branches, early returns without later barriers, bounded loops | Recursion, allocation, host services, exceptions, tasks, silently discarded assertions |
| Resources | Global invocation ID, read or write storage buffers, one constant parameter block | Arbitrary scatter writes, overlapping writable views, unbounded descriptor arrays |
| Later compute features | Workgroup memory, uniform barriers, integer atomics and optional subgroup operations after per-feature validation | Assuming a fixed subgroup width, cross-workgroup barriers in one dispatch, silently emulating unsupported intrinsics |

**Preserve Blood semantics.** An ordinary integer operation needs a proof that it stays in range or a supported checked implementation. Reject an unproved operation in the first version. Only explicit wrapping arithmetic may wrap. For indexing, combine the launch-time range check with a dominating lane guard. Reject an unproved index. A conditional load must stay inside its branch. An eager select can read past the end of a buffer. Handle zero-length normalization explicitly and reject unsupported assertions.

For ordinary `a * b + c`, require two roundings. Emit SPIR-V `NoContraction` on the relevant arithmetic results and verify it in disassembly. In MSL, emit `#pragma METAL fp contract(off)` in the appropriate scope and use safe math settings. Fail the strict build if a writer or compiler cannot honor this. Allow contraction later only through an explicit fused operation or an opt-in relaxed variant. Do not promise bit-identical transcendental functions across devices.

## One buffer layout for both GPUs

Calculate the layout once before target emission. Give each logical resource a stable ID. Generate host packing code, a native binding table and a manifest from the same layout data. Validate the generated artifacts independently against the manifest.

| First kernel | Vulkan | Metal | Data |
| --- | --- | --- | --- |
| `a` | Set 0, binding 0 | Buffer 0 | Read-only storage, 4-byte stride |
| `b` | Set 0, binding 1 | Buffer 1 | Read-only storage, 4-byte stride |
| `sum` | Set 0, binding 2 | Buffer 2 | Output storage, 4-byte stride |
| `params` | Set 0, binding 3 | Buffer 3 | 16-byte uniform or constant block |

Use `u32 count`, `f32 dt` and two zeroed `u32` fields at byte offsets 0, 4, 8 and 12. The first particle record is two aligned `float4` fields. Position and inverse mass occupy bytes 0–15. Velocity and softness occupy bytes 16–31. Stride is 32 bytes and record alignment is 16. Keep three-component vectors local to calculations. Ban raw host booleans and implicit padding in shared records.

Use Vulkan base alignment for storage and extended alignment for uniform blocks. Check device-specific binding offset alignment separately from record stride. Verify Metal member offsets, access qualifiers and actual slots. Record any extra buffer for lengths that a writer requests. Reject absent, duplicate or invented bindings. The manifest must include the actual generated entry name, local size, resource access, byte ranges, strides, required features, math mode and artifact identity. Test round trips with distinct values in every field of at least two adjacent records.

## Native output and execution

### Vulkan on Windows and Linux

Target Vulkan 1.2 and a SPIR-V version no higher than 1.5. Start with a fixed `LocalSize` of 64 × 1 × 1 and the `GLCompute` execution model. Confirm the invocation ID, descriptor set and binding decorations, array strides, member offsets and access protections. Keep advanced features disabled unless the manifest requires them and the selected device supports them.

```sh
spirv-val --target-env vulkan1.2 build/add_wrap.spv
spirv-dis build/add_wrap.spv -o build/add_wrap.spvasm
```

Validate again after any optimization. Create a shader module from the binary, create the compute pipeline, bind resources and dispatch. Enable the Khronos validation layer and synchronization checks on test builds. Use a single queue initially. Insert a compute shader write → compute shader read memory dependency before consuming a previous pass. Include the transfer, host and graphics dependencies actually used. Flush or invalidate noncoherent CPU-visible ranges as required.

### Metal on macOS

Emit MSL directly from the same validated module. Map global position to `thread_position_in_grid`, arrays to `device` pointers and parameters to `constant` data. Use the entry name returned by the writer. Compile offline on a Mac with the selected Xcode Metal toolchain. Record SDK, target OS, language version and math flags.

```sh
xcrun -sdk macosx metal -fno-fast-math -c build/add_wrap.metal -o build/add_wrap.ir
xcrun -sdk macosx metal -o build/add_wrap.metallib build/add_wrap.ir
```

Load the library, find the function, create the compute pipeline and verify its threadgroup limits. Use complete threadgroups with lane guards to match Vulkan. Start with a serial encoder and tracked, directly bound resources on a conventional Metal command queue. Add explicit synchronization for untracked, concurrent or different queue models. Run Metal shader and API validation. Check command completion before CPU inspection.

### Runtime boundary

Keep one small Blood interface for device, buffer, pipeline, dispatch, dependency and readback. Test whether [bgpu](https://github.com/Joseluk/bgpu) can consume the exact artifacts, with its shader translation disabled. If this cannot be demonstrated, call Vulkan and Metal through thin Blood FFI adapters. Prefer direct bindings. If required by the platform ABI, isolate a small Objective-C or C bridge at that boundary. All application and shader logic stays in Blood.

Cache immutable artifacts by transitive source content, compiler and backend revisions, target profile, ABI, device features, specialization values, SDK and math settings. Cache live pipeline objects separately per device. On cache hits, verify the artifact and manifest belong together. Keep pipeline creation out of the hot loop.

For count `N`, skip a zero-sized dispatch. Otherwise calculate `ceil(N / 64)` in a wider host integer, check group and buffer limits, then dispatch. In barrier-free kernels an inactive lane may return immediately. In kernels with workgroup barriers, mask loads and stores for inactive lanes, supply neutral values and keep every lane participating in every required barrier.

### Lower-level controls

Give the compiler a portable profile plus an explicit feature list per kernel. Model thread-local, workgroup, storage and constant memory as distinct address spaces. Carry synchronization scope and memory semantics on barriers and atomics. The compiler must verify the requested operation against what the target writer, API and selected device all support.

For example, keep neighbor gathering as the portable solver. Once there is a measured bottleneck, prototype a separate scatter variant that requires native 32-bit floating-point storage-buffer atomic addition. On Vulkan, check and enable [the exact device feature](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceShaderAtomicFloatFeaturesEXT.html). Check Metal support independently. If the feature is unavailable, select the declared gather variant and log the selection, or report a missing capability. Addition order can vary across lanes, so compare convergence, repeatability and timing before enabling it. If the shader module cannot represent an instruction, extend that operation explicitly and keep a diagnostic for unsupported targets.

## Build order and acceptance criteria

The order reflects dependencies. The backend test and frontend investigation can start in parallel.

| Step | Work to land | Evidence required to advance |
| --- | --- | --- |
| 0 · Pin and probe | Lock toolchains. Build a module entirely in Blood. Run the two writers independently. | Both target artifacts produced without shader text input or any WGSL calls. Matching resource maps. |
| 1 · Execute | Build the smallest Vulkan and Metal runners. Test the hand-built module. | `add_65` correct on the RTX 4090 and an Apple silicon Mac. All inactive output words untouched. |
| 2 · Compile Blood | Connect the checked compiler adapter, type restrictions, source diagnostics and generated launches. | A single `.blood` kernel passes all six addition cases on both devices. Editing the operation changes both outputs. |
| 3 · Match semantics | Add records, vectors, helper functions, safe indexing, precise math and CPU wrappers. | `predict_5` and `separate_rounding_1` pass. Intentional invalid programs fail at the correct source span. |
| 4 · Chain dispatches | Add persistent buffers and synchronization from declared resource use. | `two_pass_129` passes repeatedly without intermediate CPU readback. The fast path does no per-step compilation or allocation. |
| 5 · Integrate Buddy | Port prediction, a neighbor gather, seat contact and velocity update. Keep old and new states separate. | Replay the same recorded motion on CPU, Vulkan and Metal. Report solver error and timing before replacing the current path. |
| 6 · Extend hardware access | Add shared memory, uniform barriers, reductions, then optional subgroup and atomic operations. | Each operation has a reference, a feature check and a negative test. Measure each optimization separately. |
| 7 · Cover rendering | Add vertex and fragment input/output, interpolation, coordinate conventions, textures, samplers, derivatives and stage validation. | Render an offscreen triangle, then textured geometry using the simulation output. Compare orientation, depth, colors and sampled pixels on both APIs. |

### Suggested project layout

| Proposed path | Responsibility |
| --- | --- |
| `compiler/gpu_frontend/` | Thin, version-specific adapter to checked Blood functions |
| `gpu/kernel/` | Portable types, control flow, semantics and source locations |
| `gpu/layout/` | Record rules, binding plan, manifest and typed host code |
| `gpu/bnaga/` | Builder, validation, capability selection and two independent writer adapters |
| `runtime/vulkan/`, `runtime/metal/` | Native pipeline loading, resource lifetime, dispatch, synchronization and timings |
| `tests/conformance/`, `tests/negative/` | Byte fixtures, CPU oracle, compile failures and backend checks |
| `examples/flesh_field/` | Reproducible solver workload and benchmark |

### Prove the WGSL bypass

- Build from clean caches. Instrument or disable all WGSL parsers, lowerers and writers, including indirect paths in the runtime. Record the compiler stages and runtime module loaders. Deliberately invoke a forbidden path in a separate test to prove the tripwire fires.
- Assert that SPIR-V comes from the binary writer and Metal comes from the MSL writer. Check both cold and cached loads. A file-extension scan alone cannot detect an in-memory translation.
- Build each target with the other writer unavailable. Test the native apps with no runtime shader translator. Treat a missing or incompatible artifact as a clear error. Never silently substitute another backend.
- Run frontend and artifact checks on every change. Require hardware results for both APIs before marking a milestone complete. Preserve failed disassembly, generated MSL, manifests, error spans and toolchain versions.

## Reference cases supplied with this plan

`Blood-GPU-Test-Vectors.json` contains nine cases. Decode the Base64 fields as little-endian bytes. The ordered binding list applies separately to each pass. Initialize every writable allocation with repeated `0xDEADBEEF` words, including inactive space. After all passes, compare the active records to the supplied reference bytes, check every guard word, and verify all immutable input bytes.

| Cases | What they catch |
| --- | --- |
| `add_0`, `add_1`, `add_63`, `add_64`, `add_65`, `add_257` | Empty launch, tail handling, group boundaries, unsigned wrapping and indexing. The kernel uses explicit wrapping addition. |
| `predict_5` | Record alignment, preserved fields, pinned particles and `dt = 0.25`. All results are exactly representable. |
| `separate_rounding_1` | Loaded values `1 + 2^-23`, `1 − 2^-23` and `−1` must produce zero under separate rounding. Accept either zero sign. Fusing the multiply and add yields `−2^-46` and fails. |
| `two_pass_129` | First add two buffers, then sum adjacent results around a ring. One dependency crosses a workgroup boundary and another wraps to index zero. Read back only after both passes. |

The fixtures were generated and replayed with independent CPU implementations. They cover 749 active 32-bit output words and 983 guard words. The data validates the test expectations. Blood compilation, GPU execution and device timings remain future work.

**Negative tests.** Include unguarded loads, missing resource slots, short inputs, writable aliasing, recursive helpers, unchecked ordinary integer overflow, divergent barriers, unsupported features and a shader that calls a host service. A test that corrupts the last guard must fail. A stale manifest with a changed stride must prevent dispatch.

## Buddy as the first real workload

Use the same initial body state, fixed timestep, motion, softness map, seat and iteration count for each run. Build a CPU reference from shared helpers. Stage the solver as prediction → per-point neighbor corrections → contact projection → velocity update. Use ping-pong state buffers and an immutable neighbor list. Each lane owns one output point. Keep positions, velocities, material weights and contact state on the GPU across iterations. Bind the output directly for drawing where the renderer shares the same device.

For initial tests, compare finite single-step outputs with `abs(gpu − cpu) ≤ 1e−6 + 1e−5 × abs(cpu)` in solver units. Keep exact fixture checks separate. Over 600 fixed steps, track pinned drift, maximum seat penetration, local volume error, rebound height and settling time. Set pass thresholds from the CPU replay and scene scale before tuning. A compiler change alone cannot fix an incorrect physical model.

Benchmark 1,024, 16,384 and 65,536 points, then the actual avatar. Warm up 100 steps and record at least 1,000 timed steps on each device. Report median and p95 GPU time, CPU submission, transfer, pipeline creation and end-to-end frame time separately. Compare to a handwritten native shader executing the same algorithm on the same device. Investigate any repeatable median GPU gap above 10% as a proposed engineering threshold. Record device, driver, power mode, threadgroup size and compiler flags. Only then tune layouts, fuse safe passes or add specialized instructions.

## Implementation references

- [Blood build targets](https://github.com/anomalyco/blood/blob/dev/docs/targets.md), [compiler map](https://github.com/anomalyco/blood/blob/dev/compiler/README.md), [floating-point rules](https://github.com/anomalyco/blood/blob/dev/docs/guide/language.md) and [integer and indexing rules](https://github.com/anomalyco/blood/blob/dev/skills/blood/references/language.md)
- [bnaga module and writers](https://github.com/Joseluk/bgpu/blob/main/pkg/bnaga/README.md), [bgpu Metal library handling](https://github.com/Joseluk/bgpu/blob/main/pkg/bgpu/metal.md) and [Venom’s shader implementation](https://github.com/JackShort/venom/blob/venom/compiler/pe_ext/wgsl_shader.blood)
- [Vulkan versions](https://docs.vulkan.org/guide/latest/versions.html), [memory layout](https://docs.vulkan.org/guide/latest/shader_memory_layout.html), [synchronization examples](https://docs.vulkan.org/guide/latest/synchronization_examples.html), [SPIR-V specification](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.pdf) and [SPIRV-Tools](https://github.com/KhronosGroup/SPIRV-Tools)
- [Metal language specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf), [offline compilation](https://developer.apple.com/documentation/metal/building-a-shader-library-by-precompiling-source-files), [synchronization](https://developer.apple.com/documentation/metal/resource-synchronization) and [Metal binary archives](https://developer.apple.com/documentation/metal/metal-binary-archives)
