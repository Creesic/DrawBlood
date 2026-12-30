# DrawBlood

DrawBlood compiles restricted Blood compute functions to SPIR-V 1.5 for
Vulkan 1.2 or directly to Metal Shading Language 2.4 for Apple silicon.
Both backends use the same checked kernel definitions and bnaga validation.
The Metal compiler stages only the MSL writer. Neither path uses WGSL.

## Apple silicon · Native Metal

Use Python 3.10 or newer, Git and Xcode with its Metal toolchain installed.
Run from this directory. If needed, set `DEVELOPER_DIR` to the Developer
directory of your preferred Xcode installation. The launcher also checks
Xcode and Xcode-beta locally without changing the system selection.

~~~sh
./mac.sh --smoke
./mac.sh
~~~

The smoke test runs the four WGSL tripwires, builds the fixed-capacity
`add_wrap` probe, compiles it offline with Apple's tools and dispatches two
complete 64-thread groups for 65 values. The checks include immutable inputs,
alignment padding and 67 guard words. Missing hardware fails the run.

The full test also builds a cached Metal-only extension of Blood and runs
all nine source fixtures, including the separate-rounding check and two
dependent passes. Four reduction and atomic kernels run at seven sizes
from zero to 65,537 inputs. Each nonempty case repeats three times. The
tests check invalid source diagnostics, CPU results and full readbacks.
The Metal writer reserves buffer 4 for dynamic array byte counts. The
packager specifies the shared tile index and disables floating point
contraction before compiling each metallib.

[The harness](tools/metal.py) downloads the pinned Blood and bnaga tools on
first use. It verifies the archive, executable, sysroot and source revisions.
The [native bridge](runtime/metal/compute.m) loads the libraries, checks
pipeline reflection and submits serial compute encoders with tracked shared
storage. The test run enables Metal API and GPU validation. Each fresh run
prints a folder with `result.json`, dispatch manifests, hashes, generated
source, libraries, validation logs and readbacks. The default cache root is
`~/Library/Caches/DrawBlood`. Use an absolute `DRAWBLOOD_MAC_DIR` to move it.

### Replay Buddy on Metal

A local four-file capture can be used directly with `--capture`. To generate
one from a sibling Buddy checkout, install NumPy and use a Rust toolchain
that builds Buddy. The helper reads the original avatar and the sit-and-stand
motion. It stages a copy of the exporter to handle sparse blink deltas and
untextured mesh parts, then runs Buddy's tissue fit. Choose a new directory
for the capture. Assets and recordings stay outside both repositories.

~~~sh
capture="$HOME/Library/Caches/DrawBlood/buddy-capture"
RUSTUP_TOOLCHAIN=1.96.1 python3 tools/capture_macos.py ../buddy "$capture"
./mac.sh --capture "$capture"
~~~

This reuses the Phase 5 reference solver and physics checks. It compares
600 steps of prediction, neighbor gathering, seat projection and velocity
recovery against native Blood. A second run with validation off must reproduce
the validated history and final buffers byte for byte. GPU times cover each
four-pass command buffer and exclude animation, host upload, CPU readback and
rendering. They measure this standalone experiment on the original Buddy
avatar. The desktop app and Shark renderer remain separate.

## Phase 6 · Workgroup reductions and atomics

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase6.ps1
~~~

The [workgroup kernels](kernels/workgroup) use 64 lanes. The launcher
combines `ops.blood` with one entry at a time and checks the complete
source with stock Blood. The GPU compiler recognizes the prelude's
resolved functions and checks the order of shared reads, writes and
barriers before lowering them to SPIR-V.

| Entry | Shared bytes | Barriers | Result |
| --- | ---: | ---: | --- |
| `tree` | 256 | 7 | One sum per group from six pairwise folds |
| `local_sum` | 4 | 2 | One sum per group using a shared atomic counter |
| `direct` | 0 | 0 | One device counter updated by each active lane |
| `combined` | 256 | 7 | One device counter updated by each group's leader after the folds |

The supported operations are wrapping `u32` sums, relaxed atomic adds
and workgroup acquire-release barriers. The shared counter also uses an
atomic store and load. Inactive lanes participate in every barrier and
contribute zero. The compiler rejects divergent barriers, missing
synchronization, unsafe indexing and invalid fold widths. The runtime
checks the compute queue, workgroup limits and storage ranges. These
operations use core Vulkan 1.2 features and assume no subgroup width.

The [suite](tools/group_gpu.py) compares all bytes against independent
integer sums for 0, 1, 63, 64, 65, 257 and 65,537 inputs. Zero skips
dispatch. Device counters start at `0xfffffffd` and accumulate across
all replays. Per-group outputs are overwritten each time. The suite
also compares the two implementations of each result byte for byte.

By default `-Replays 111` includes 10 warmups and 101 measured runs.
Vulkan timestamps bracket each dispatch with synchronization validation
enabled. The printed `workgroup` directory contains results, source,
shader bundles and validation logs. The report points to the raw timings
and readbacks in the work directory.

## Phase 5 · Replay Buddy on Vulkan

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase5.ps1 -Benchmark -Preview
~~~

This is a standalone replay of Buddy's original avatar. The desktop app
and its production renderer are unchanged. The experiment needs a local
Buddy motion-contact capture. Use `-Capture <directory>` to select one or
let the launcher find the latest soft capture on G:. The four required
files are `nodes.bin`, `cells.bin`, `links.bin` and `sit_and_stand.pose`.
Assets and recordings stay outside the repository. The script requires
NumPy in addition to the Phase 2 toolchain.

The [solver](kernels/buddy) runs at 60 Hz with one iteration per step.
The host reconstructs the animated targets from Buddy's captured skin
matrices. It supplies the acceleration and the ledge height relative to
each target. One central point per patch is pinned. A fixed radial
softness map sets how strongly motion drives the surrounding tissue.

1. Predict offsets with inertia, gravity, damping and a restoring force.
2. Smooth the offsets along the 29,672 directed links of the tetrahedral
   mesh. Pad each row to 14 neighbors with the point itself.
3. Project the pelvis onto the stage ledge where its target overlaps the seat.
4. Recover velocity from the corrected and previous offsets.

The four dispatches use separate source and destination slices. The last
pass writes next frame's state. No solver state is read back between
passes. The 600-step audit captures every completed step, holding the last
pose after the motion ends. It compares all eight floats per point against
the same kernels compiled for the CPU with tolerance
`1e-6 + 1e-5 * abs(cpu)`. It checks all 9,600 signed tetrahedral volumes,
pin drift, penetration of the modeled seat, rebound and settling. The
reference is this four-pass model. It omits Buddy's full volume projection,
joint feedback, self-contact and garment passes. A close CPU match alone
does not establish production quality.

* `-Benchmark` runs an independent timing pass with 100 warmups and 1,000
  measured steps. Vulkan timestamps measure GPU work. Host timings cover
  the drive upload, submission and wait, excluding preparation, query
  collection and drawing. Only the final state is read back. A handwritten
  GLSL control compiled by glslangValidator uses the same host and data.
  The 3,000-point run uses the avatar. The other sizes repeat or truncate
  patches from the same capture and cycle 64 drive samples.
* `-Preview` uses Rust, FFmpeg, Buddy's sibling checkout and the original
  mesh and texture files in the capture. It renders the saved GPU offsets
  offline on the CPU. The left panel shows linear skinning with tissue
  offsets. The right panel colors the points by displacement up to 20 mm.

The launcher prints the path to the local report and optional video.
The report records the work directory with the shader bundles, frame
history, raw timing samples and validation logs.

## Phase 4 · Chain two dispatches

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase4.ps1 -Replays 16
~~~

The [two-pass test](tools/chain_gpu.py) compiles [add_wrap](kernels/add_wrap.blood)
and [ring_sum](kernels/ring_sum.blood) independently. Each uses three
workgroups of 64 threads for 129 elements. The second kernel adds each
sum to its next neighbor, crossing workgroup boundaries at 63 and 127
and wrapping from 128 to 0. Under the invocation guard, `i + 1` cannot
exceed `count`, so the compiler lowers the modulo to a compare and select.

The host checks the shader bindings against reflection, maps each binding
to an aligned slice and rejects missing inputs, aliases and repeated writers.
When a pass reads a previous output, the [Vulkan runtime](runtime/vulkan/compute.blood)
records a compute write-to-read barrier for that slice. Here the two passes
share 516 bytes of sums.

The runtime uploads once, records one command buffer and reuses it with
the same allocation, pipelines, descriptors and fence. Each replay waits
for the entire pair to finish before resubmission. The inputs stay fixed.
Only the final replay is read back. The test compares both outputs with
native Blood and the fixture, including 67 guard words per output, all
inputs and the alignment gaps. The printed `chain` directory contains
the results, command trace, validation log and both shader bundles.

## Phase 3 · Run floating-point kernels

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase3.ps1
~~~

This uses the same cached compiler as Phase 2. A cold build takes several
minutes. Results, source, SPIR-V, disassembly, reflection and Vulkan logs
are under the printed `float` output directory on G:.

* [predict.blood](kernels/predict.blood) loads a particle, calls two nested
  helpers and advances the position of movable particles. Each record holds
  two 16-byte SIMD vectors at offsets 0 and 16. The inverse mass, velocity
  and softness are preserved. Pinned particles keep their original position.
* [separate_rounding.blood](kernels/separate_rounding.blood) multiplies
  two lanes and adds a third. The fixture requires zero of either sign.
  A fused multiply-add would give −2⁻⁴⁶. The SPIR-V writer attaches
  NoContraction to each arithmetic result and the suite checks the IDs.

Both kernels use two storage buffers followed by a 16-byte parameter block.
The CPU wrapper packs lanes explicitly in little-endian order. The suite
compares all GPU bytes with the CPU and fixture, including guards, input
and padding. It also changes the addition inside advance to subtraction
in a temporary copy and requires the GPU result to change and match Blood.

To test an edit against the native CPU backend, copy a kernel and keep
its entry name, signature and record layout. For example, change the
splat argument from dt to dt * 0.5f32 in a copy of predict.blood.

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase3.ps1 -Kernel .\kernels\predict.blood
scanopy run -- pwsh -NoProfile -File .\phase3.ps1 -Entry separate_rounding -Kernel .\kernels\separate_rounding.blood
~~~

Custom mode uses the selected fixture inputs and checks arithmetic against
the edited CPU source. It writes to a separate float-custom directory.
The supported subset has one final marked entry, a single store guarded by
i < count, direct calls to earlier pure helpers, immutable locals, typed
f32 literals, scalar and four-lane arithmetic, comparisons and pure value
conditionals. Use std.simd.f32x4.lane with a constant u64 index, splat,
or from_array with four explicit values. Helpers are inlined from checked
definitions. The GPU adapter recognizes the Particle layout above.
General record layouts, arbitrary vector widths, recursion, side effects,
and unchecked indexing are outside this subset. Arithmetic validation
requires at least one floating-point operation.

## Phase 2 · Run a Blood kernel

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase2.ps1
~~~

The first run builds a private copy of Blood 0.0.28 with a GPU command.
Allow several minutes. The tool is cached under the phase2 build directory
on G: and reused across kernel edits. The installed compiler and its sources
stay unchanged. The full compiler is needed because the pinned Blood linker
requires all compiler stages when linking its type checker.

Start with [add_wrap.blood](kernels/add_wrap.blood). The command compiles
one shader for counts 0, 1, 63, 64, 65 and 257. The host skips the zero
dispatch and uses ceiling division by 64 otherwise. It binds the active
range of each runtime-sized array, reads back the full allocation and
compares it against native Blood and the supplied vectors. An additional
test reverses the operands and changes addition to subtraction in a temporary
copy. Both the shader and the GPU output must change.

To try a different expression, use the custom mode. The
[second example](kernels/mix.blood) multiplies two words and XORs the
product with the second input.

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase2.ps1 -Kernel .\kernels\mix.blood
~~~

Custom mode compares all six sizes with the native CPU build of that file.
Keep the entry name and argument order. The source contract currently accepts
one kernels.add_wrap function, a global u32 index, two read-only [u32]
slices, one mutable [u32] slice and a u32 count. The count maps to the first
word of the 16-byte uniform. The GPU marker is a documentation comment
recognized by DrawBlood. The overflow annotation is native Blood.
Both inputs must be read. The one guarded assignment can combine indexed
loads using wrapping addition, subtraction, multiplication, AND, OR and XOR.
Calls, locals, scatter, unguarded indexing and other control flow are outside
this subset. The suite limits the host allocation to 257 active words.

The [build harness](tools/compile_gpu.py) checks ownership with stock Blood.
The [adapter](compiler/gpu_frontend) calls the compiler's parser, resolver,
signature builder and type checker on the same bytes. It lowers the checked
definition by parameter ID, preserving source byte offsets. The shared
[bnaga adapter](gpu/bnaga/common.blood) validates the module and invokes
only the SPIR-V writer. No LLVM output or shader text is parsed.

Find the last successful results.json in the printed addition or custom
output folder, alongside the source, disassembly, reflection and per-case
logs. Failed runs keep their own work directory printed at startup.

## Reproduce on the Windows workstation

Run in PowerShell from the DrawBlood directory. The launcher uses the local
G: build-path configuration, four Blood workers, Python 3.12, Git and the
tool binaries pinned in [toolchain.lock.json](toolchain.lock.json). The first
run retrieves the bnaga tag into the checkout-specific work directory and
checks its commit. Blood builds offline. Set BLOOD_EXE to use the same release
installed elsewhere with its matching standard library.

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase0.ps1 -Cold
~~~

Omit -Cold to reuse the compiler cache. Use -Target spv or -Target msl
for just one writer. Use -Target check to exercise the four failing WGSL
stubs with neither native writer present. The full run does all three.
Each invocation stages new source trees and Blood databases under G:\xr\work.
The script prints the verified output folder under G:\xr\out.

## What passed

- Blood 0.0.28 can construct and validate the module through bnaga 0.1.4's
  public API. No compiler or upstream checkout edits are needed.
- [The builder](gpu/bnaga/kernel.blood) creates a 64 × 1 × 1 entry named
  add_wrap. Its only two storage loads and one store are inside the unsigned
  index guard. The validator confirms that sum is only written. bnaga
  requires a read/write storage declaration for this output.
- [The build harness](tools/probe.py) stages one adapter and the matching
  writer implementation per build. Shared keyword tables, diagnostic types
  and IR utilities remain available. WGSL parsing, lowering and emission are
  replaced with [failing stubs](tests/tripwire). The separate check invokes
  each stub and verifies its error.
- [The checks](tools/verify.py) replay the add_65 CPU oracle, validate the
  binary with spirv-val, inspect disassembly and SPIRV-Cross reflection,
  and check the generated MSL against the same four-slot contract. The MSL
  checks are specific to the pinned writer's output. SPIRV-Cross runs only
  for reflection after binary emission. The Metal build never invokes it.
- Cold, cached and standalone builds produced identical shader bytes. The
  harness rejects mutated bindings, addition, guard and manifest stride.

The output includes add_wrap.spv, add_wrap.spvasm, add_wrap.reflect.json,
add_wrap.metal and add_wrap.json. The manifest records the verified
fixture layout and hashes. Its access fields describe actual kernel use.

## Phase 1 on the RTX 4090

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase1.ps1
~~~

This rebuilds the SPIR-V target, checks its manifest and binary, then builds
and runs the [Blood Vulkan host](runtime/vulkan) in a separate workspace.
Pass -Reuse to use the existing Phase 0 spv bundle and checkout. The harness
validates the binary again on both paths. The runtime package depends only
on the pinned bgpu-vk bindings. It passes the words directly to
vkCreateShaderModule. The [Python test harness](tools/vulkan.py) handles
fixture decoding, layout constants, build orchestration and byte comparisons.

The runner requires the desktop RTX 4090 (10de:2684), coherent host-visible
memory and the Khronos validation layer with synchronization validation.
There is no automatic fallback to the integrated GPU. A skipped device
test returns a nonzero exit code. Use the script for conformance testing.
The executable alone performs the dispatch and writes raw readback bytes.

The script prints the location of add_65.json under G:\xr\out. Check its
status for the latest run. Successful runs also save the exact SPIR-V,
executable, input and readback bytes alongside the validation log. Work
directories retain the staged sources and the generated layout.

The Vulkan host uses patterns from the bgpu-vk compute example covered by
the [upstream MIT license](runtime/vulkan/bgpu-LICENSE.txt).

### Hardware result and limits

This probe specializes the arrays to 65 unsigned words to keep buffer slots
0–3 identical on both targets. bnaga would request a separate sizes buffer
for runtime arrays. The 16-byte params block holds count, dt and two padding
words. Never launch this probe with count above 65.

[add_65](tests/conformance/Blood-GPU-Test-Vectors.json) passed on the
RTX 4090 with driver 621.40. Two groups of 64 threads produced 65 correct
words, including 4 at index 0 and 3460 at index 64. All 67 guard words,
536 immutable bytes and alignment padding were unchanged. The validator
reported no errors or warnings. The negative control flips a bit in the
last guard of a readback copy and requires a mismatch at sum index 131.

The sum slice reserves 132 words initialized to 0xDEADBEEF. Only its first
260 bytes are in the descriptor range. The four descriptors reference
disjoint regions of one allocation. A compute-to-host barrier and a fence
precede readback.

For Apple compilation, device execution and source kernels, see the native Metal instructions above.

See the [implementation plan](docs/Blood-GPU-Plan.md) for the remaining stages.
