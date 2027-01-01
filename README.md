# DrawBlood

DrawBlood compiles a restricted subset of Blood compute, vertex and fragment
functions into SPIR-V 1.5 for Vulkan 1.2. The Windows suite checks RTX 4090 results against CPU
references. Metal source generation is covered by the separate hand-built
Phase 0 test. Neither path uses WGSL.

## Phase 14 · Run the desktop renderer and physics entirely on Blood

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase14.ps1 -Verify
scanopy run -- pwsh -NoProfile -File .\phase14.ps1 -LaunchOnly
~~~

This Windows launcher uses the same two checkouts and local assets as
Phase 13. It stages Phalia in a separate profile by default. Add `-Mesh`
to both commands for the VRM profile. With no switches it builds and
opens Buddy. Exit through the tray menu.

The desktop binary is built with `--no-default-features --features drawblood`.
The launcher checks that wgpu accepts SPIR-V and has no application WGSL
feature. The regular build retains the reference shaders. The comparison
tests run in a separate test binary with those references enabled.
The strict desktop uses direct draws and dispatches, avoiding wgpu's
internal indirect-argument validation shaders. The surface build checks
for indirect calls before allowing that configuration. The optional
Caramel GPU voice backend requires the regular build.

The local Buddy adapter loads the Blood scene pipelines even when a
splat character is selected. The full bundle contains 37 entry points
in 27 SPIR-V modules. The active avatar determines which passes run.

| Stage | Entries |
| --- | ---: |
| VRM morphing and skinning | 2 |
| Mesh materials and scene geometry | 4 |
| Gaussian splats | 8 |
| Flesh Field | 12 |
| Adaptive surface, contact and refinement | 11 |

Buddy's `tools/surface_blood` holds the typed Blood source for the
adaptive solver. `tools/buddy_surface.py` builds it with the WGSL
tripwires, checks all 11 workgroup widths and per-entry resource
bindings, and writes one shared module plus `surface.json`. The desktop
checks the digest and layout before creating pipelines. This port uses
the default 0.00727 relative sample spacing, 2,048 workers and eight
skin substeps. Other experimental integrators and schedules require
separate validation.

The full verification run compares two independent simulations and
renderers for the splat tissue and contact frames, checks the mesh
frames, and runs the walk-to-seat regression. The launcher prints the
paths to `splats-report.json`, `tissue.json` and the desktop build.
In Phalia's log check for the Blood-only startup line, the selected
DX12 adapter, all 11 surface passes, 12 field stages with no overrides,
and increasing splat and tissue counters with `soft=true`.

## Phase 13 · Render Gaussian splats in Buddy for Windows

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase13.ps1 -Verify
scanopy run -- pwsh -NoProfile -File .\phase13.ps1 -LaunchOnly
~~~

Use the same local compiler helpers and Buddy checkout as Phase 12,
with the desktop splat adapter in `companion/src/splats.rs` and
`layer.rs`. Buddy looks for `assets/avatar.vrm` to find the asset folder
and prefers `assets/phalia.splats` when both files exist. The launcher
stages both locally and keeps the Phase 13 settings and logs separate.
With no switches it builds and opens Buddy. Use the tray menu to exit.

Eight Blood entry points in `kernels/buddy/splats` run on the app's wgpu
DX12 device alongside the 12 Flesh Field passes.

| Entry | Role |
| --- | --- |
| `place` | Decode packed positions and axes, apply joint and tissue motion, repack the deformed splats, and find the nearest shadow and camera depth per pixel |
| `settle` | Copy both depth maps into the depth attachments |
| `disc` | Project the enclosing triangles for the color pass |
| `deep` | Depth by triangles. Loaded, but not drawn when the bundle has `settle` |
| `share` | Accumulate Gaussian-weighted color, normals, depth and material properties |
| `all`, `light`, `shrink` | Draw fullscreen triangles, resolve lighting and occlusion, and downsample into the desktop surface |

`tools/buddy_splats.py` builds the typed Blood IR with Buddy's builder
and geometry helpers. It validates SPIR-V, checks reflected bindings and
stage interfaces, and writes the module hashes to `splats.json`. The
launcher points `BUDDY_DRAWBLOOD_SPLATS` at the staged modules. Check
the log for the adapter, eight stage names, increasing presentation
counts and `soft=true`. The desktop uses full density and renders at
twice the output resolution on each axis.

`-Verify` renders five 768×768 comparisons against Buddy's WGSL path.
They cover full, half and quarter density, a rotated pose with facial
controls, and a frame after 12 tissue steps. Both renderers read the
same simulation buffers. The verification folder contains the Blood
frames and `splats-report.json`. Each frame must have over 5,000
visible pixels. Fewer than 1% of the visible count may differ by
more than two levels in any channel. Mean absolute error, normalized
by visible pixels and four channels, must be below 0.25 levels.

## Phase 12 · Draw the desktop avatar and scene with Blood

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase12.ps1 -Verify
scanopy run -- pwsh -NoProfile -File .\phase12.ps1 -LaunchOnly
~~~

Use the Phase 11 setup with Buddy's Phase 12 desktop renderer adapter.
The launcher stages an isolated Windows profile with one VRM, the two
mesh passes, all 12 Flesh Field passes and four graphics modules. With
no switches it builds and opens Buddy. Exit through the tray menu.

`kernels/buddy/graphics` builds typed bnaga IR in Blood using Buddy's
`tools/drawblood/{builder,geometry}.blood` and DrawBlood's local
`gpu/bnaga/compute_pass.blood`. The tissue build also requires
`gpu/bnaga/workgroup_cache.blood` and `stage_workgroup_layout` in
`tools/frontend.py`. Those helpers and the companion integration must
be present in the two working trees.

* `body` reads the solved mesh, applies tissue, contact and clothing
  corrections, then projects the vertices using Buddy's camera.
* `skin` samples the material texture, applies cutouts, two-sided lighting,
  rim and screen light, and outputs premultiplied color.
* `block` and `plain` draw the solid scene geometry.

The builder validates SPIR-V and checks stage interfaces and bindings
by reflection. Buddy verifies `graphics.json` hashes and creates the
opaque, blended and block pipelines on its own wgpu DX12 device with
4x MSAA. Look for `DrawBlood graphics ready` and rising presentation
counts in the desktop log. The opt-in switch is
`BUDDY_DRAWBLOOD_GRAPHICS=1`. Splats and multi-person renderers
retain their existing paths.

`-Verify` compares five 768×768 avatar frames and three frames with
active tissue and a ledge against Buddy's WGSL renderer. Each frame
must have fewer than 200 pixels with any channel differing by more
than two levels. The verification directory holds the five mesh PNGs
and the separate Phase 11 tissue comparison report.

## Phase 11 · Run Buddy's soft tissue solver on the desktop

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase11.ps1 -Verify
scanopy run -- pwsh -NoProfile -File .\phase11.ps1 -LaunchOnly
~~~

The launcher builds Buddy's 12 Blood Flesh Field passes and both Phase 10
mesh shaders, then stages them with the Windows app in a separate Phase 11
profile. Without switches it builds and launches. Use the Buddy tray menu
to exit. The launcher needs the local companion integration, the Blood
sources under Buddy's `tools/drawblood`, and the multi-buffer compute
helpers in DrawBlood's `gpu/bnaga`. Assets stay local.

Buddy's live pose drives the solver at 60 Hz with 12 substeps per active
tick. The material model is Flesh Field. Phase 10 uses Buddy's original
explicit force model. The mesh renderer reads the new deformation rows
from the same wgpu DX12 device, alongside the Blood skinning output.
Buddy still handles motion, scheduling, final vertex displacement,
materials and desktop composition.

`-Verify` runs the mesh test and a walk-to-seat comparison using
independent Blood and WGSL Flesh Field histories. A third simulation
removes solid contacts to measure their effect. The printed `tissue.json`
reports displacement error on every mesh vertex with a nonzero tissue
weight. Only tests read back deformation rows. The live log reports
loaded modules, GPU startup timing, physics ticks, substeps and pictures.
Check for 12 loaded stages, an empty WGSL override list, increasing
tissue counters and `soft=true`. Idle bodies may temporarily stop stepping.

## Phase 10 · Run Blood mesh shaders in Buddy for Windows

This integration requires a sibling Buddy checkout with the companion
renderer adapter in `companion/src/render/drawblood.rs`, its `drawblood`
Cargo feature, and the local VRM and motion assets. They are separate
from this repository. The launcher uses this workstation's build paths.

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase10.ps1 -Verify
scanopy run -- pwsh -NoProfile -File .\phase10.ps1 -LaunchOnly
~~~

Run without switches to build and start the app, or use `-BuildOnly` to
stage it without launching. Use `-Buddy <path>` to select a checkout.
The launcher creates a separate profile and stages Buddy's `companion.exe`,
`avatar.vrm`, the motion model and the shader bundle on G:. Exit via the
Buddy tray menu. The installed application and settings stay unchanged.

Buddy generates the current bone palette and facial controls from live
motion. [Morph](kernels/buddy/desktop_morph.blood) adds the expression
offsets when the face changes. [Skin](kernels/buddy/desktop_skin.blood)
transforms the mesh with four weights and restores joint volume around
the elbow and knee pivots. Both run on Buddy's wgpu DirectX 12 device
using validated SPIR-V. The vertex stage reads the positions and normals
directly from the compute output. Buddy retains its own soft tissue,
cloth, lighting, materials and transparent desktop composition.

`BUDDY_DRAWBLOOD_MESH` selects the bundle for a single VRM mesh. The
launcher sets it only in the child environment. Splat characters have
a separate renderer. The legacy `BUDDY_BLOOD_GPU` solver uses the same
buffer slot and cannot be enabled alongside this mesh path.

`-Verify` compares five offscreen renders against Buddy's original mesh
path and checks every skinned position and normal against the CPU.
The verification images are in Buddy's Phase 10 output directory.

## Phase 9 · Animate and skin Buddy on the GPU

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase9.ps1
~~~

This standalone viewer plays Buddy's recorded sit-and-stand motion at
60 Hz on the RTX 4090. Press **S** for half speed with an interpolated pose
between each pair of keys. Press **Space** to pause, **R** to restart and
reset the camera, or **Esc** to quit. Drag to orbit and scroll to zoom.
Use the Phase 8 prerequisites and capture files below, plus NumPy and
the capture's `skeleton.bin`. Supply `-Capture <directory>` to select a capture.

At build time, [the capture converter](tools/buddy_animation.py) derives
parent-relative affine keys from 192 recorded skinning transforms and
prepares camera bounds. The CPU controls playback and the camera. On the
GPU, [keyframe](kernels/buddy/keyframe.blood) blends local matrix rows
and [hierarchy](kernels/buddy/hierarchy.blood) composes the bone transforms
in four passes. [Skin](kernels/buddy/skin.blood) applies the blink shape
and four bone weights per vertex, writing positions and normalized normals
directly into a Vulkan vertex buffer. The [vertex shader](kernels/buddy/skinned_vertex.blood)
combines that mesh with the live tissue simulation. The recorded motion
includes secondary bone movement. The viewer does not run Buddy's motion
controller or change the installed desktop app.

* `-BuildOnly` compiles nine Blood shaders and the player without opening a window.
* `-Verify` presents 1,020 frames at half speed, resizes the window and
  crosses the loop boundary. It checks every bone palette, 510 solver
  steps and 34 complete meshes of 24,951 vertices against CPU references.
  Leave the controls untouched. The printed player directory contains
  snapshots, Vulkan validation logs, GPU timings and `results.json`.

## Phase 8 · Run Buddy in a live window

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase8.ps1
~~~

This standalone Windows viewer loops Buddy's recorded sit-and-stand pose
at a target rate of 60 Hz. Drag to orbit, scroll to zoom, press **Space**
to pause or resume, **R** to reset, and **Esc** to close.

The [Win32 host](runtime/live) uses C++20 and a Vulkan swapchain.
The CPU applies the recorded skeletal transforms and prepares camera
and lighting data. Four Blood compute shaders simulate the 3,000-point
tissue model. A compute-to-vertex barrier makes the resulting state
available to the [Blood vertex shader](kernels/buddy/live_vertex.blood),
which applies four weighted offsets per vertex and projects the mesh.
The [Blood fragment shader](kernels/buddy/live_fragment.blood) samples
the material textures and applies lighting. Interactive playback keeps
simulation output on the GPU. The clip restarts from its first pose
after a short hold. Buddy's installed desktop app stays unchanged.

Use the Phase 5 toolchain plus clang++ targeting MSVC, the Windows SDK
and the Vulkan SDK. The launcher uses the same local capture discovery
as Phase 5. Supply `-Capture <directory>` to override it. Alongside the
Phase 5 inputs, the viewer needs `vertices.bin`, `uv.bin`, `triangles.bin`,
`textures.bin` and the 13 original `texture-*.rgba` files. Keep these
assets local. The viewer reads them from the capture directory at launch.

* `-BuildOnly` compiles all six shaders and the viewer without opening it.
* `-Verify` opens a 510-frame test window with synchronization validation,
  saves three swapchain snapshots, resizes the window and checks each
  simulation step against native Blood. Leave the controls untouched
  during verification. The printed player directory contains the logs,
  snapshots and `results.json`.

## Phase 7 · Render textured geometry on Vulkan

~~~powershell
scanopy run -- pwsh -NoProfile -File .\phase7.ps1
~~~

This offscreen test needs NumPy and the Phase 2 toolchain. The printed
`render` directory contains PNGs from the RTX 4090 color attachment,
the input atlas, shader bundles, validation logs and `results.json`.
Raw color and depth readbacks remain in the reported work directory.

The [graphics compiler](compiler/gpu_frontend/graphics.blood) accepts
`/// @gpu(vertex)` and `/// @gpu(fragment)` on checked Blood functions.
The [vertex shader](kernels/render/mesh.blood) takes two float4 attributes
at locations 0 and 1. It returns clip position and one perspective-correct
float4 at location 0. The fragment stage writes one RGBA color. Its optional
[texture prelude](kernels/render/texture.blood) exposes screen derivatives
and gradient sampling of a single 2D image with a separate sampler at
set 0, bindings 0 and 1. The host uses nearest sampling with clamped
edges and one mip level. A positive Vulkan viewport puts the origin at
the upper left, with depth in [0, 1].

Each frame runs [predict](kernels/predict.blood) and a draw in one command
buffer. A compute-write to vertex-input barrier makes the predicted
32-byte records available directly as vertices. The fixture uses positive
inverse mass as clip w and the second vector as color or UV data.
The host reads back only after the draw and both image copies finish.

* `triangle.png` checks color interpolation and varying depth.
* `before.png` and `cards.png` compare the same starting particles at
  time steps 0 and 0.25. The near card draws first, so overlapping pixels
  test depth rejection of the later card.
* `gradient_check.png` uses [another fragment shader](kernels/render/offset.blood)
  on geometry with one texel per pixel. It uses the two derivatives to
  sample eight texels right and five down.

The [CPU reference](tools/render_gpu.py) snaps projected vertices to the
device's subpixel grid and computes pixel-center coverage, depth and
perspective-correct attributes. It excludes ambiguous edge and texel ties
and requires over 99% coverage of the framebuffer. Textured colors must
match exactly. Interpolated colors allow one UNORM step and depth allows
an absolute error of 1e-6. The suite checks stage diagnostics, shader
reflection, synchronization validation and all untouched buffer bytes.

A [second prelude](kernels/render/texel.blood) exposes the pixel position
and exact texel reads. A fragment entry that uses it takes one fixed array
of uniform float4 rows at binding 0 and names one texture binding in its
`texel` calls. It may sum texels over one u32 range loop, and needs
`@overflow(wrap)`. This is enough for [shrink](kernels/buddy/shrink.blood),
Buddy's downsampling pass. The [test](tools/shrink_test.py) holds the module
to the same interface check as the hand-built one. The desktop launchers
still use the hand-built `shrink`.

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

## Reproduce on this workstation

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

Apple compilation, device execution and Metal lowering for source kernels are deferred.

See the [implementation plan](docs/Blood-GPU-Plan.md) for the remaining stages.
