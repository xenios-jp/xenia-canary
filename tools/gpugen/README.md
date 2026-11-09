# gpugen

Records what the Xenos GPU computes on a console and checks Xenia against it,
the way `tools/xamgen` does for xam exports.

A suite in `suites/` lists tests. `gpugen.py build` turns it into one XEX,
built with `tools/xex`, with a fixed executor that brings up the command
processor through the kernel the way Direct3D does and submits the suite's
PM4 stream one test at a time. A test is a draw whose shaders, written with
the microcode encoder in `xenos.py`, store their results with memory export,
or a draw into EDRAM followed by a Resolve. `run.py` runs that XEX on an RGH
console over XBDM (XeCLI `rgh.exe`), on any console running Aurora through
its FTP, or in the Release build of Xenia, and compares runs. Each build also
writes `gpugen.xtr`, the same stream as a trace, which `run.py replay` plays
through a backend's trace dump with no window or emulated CPU.

```
python3 tools/gpugen/gpugen.py build tools/gpugen/suites/smoke.py OUT \
    --microcode IMAGE
python3 tools/gpugen/run.py console OUT
python3 tools/gpugen/run.py xenia OUT
python3 tools/gpugen/run.py xenia OUT \
    --xenia-arg=--render_target_path=accuracy
python3 tools/gpugen/run.py replay OUT
python3 tools/gpugen/run.py diff OUT/console_results.json \
    OUT/xenia_results.json
python3 tools/gpugen/run.py expect OUT \
    src/xenia/gpu/testing/gpu__gen_smoke.json --source "..."
python3 tools/gpugen/run.py check \
    src/xenia/gpu/testing/gpu__gen_smoke.json OUT
```

The expected results checked in under
`src/xenia/gpu/testing/gpu__gen_<suite>.json` come from a console: the run's
source and the SHA-1 of the `gpugen.xtr` it ran, with its results file beside
it, xz-compressed, as `gpu__gen_<suite>.bin.xz`. Each is a run that three
or more console runs of the same build reproduced exactly. `check` compares
a Xenia run or a replay with them and fails on any word that differs or test
not run; it refuses a build whose stream differs, so a changed suite needs
recording again. Checking a backend is a build, `replay` and `check` per
suite, with no console. `sweep` has none, as its tests depend on the
environment.

For captured game traces, see [Xbox trace replay and comparison](TRACE_REPLAY.md).
It covers `play.py`, console execution, Metal/Vulkan replay, HTML reports and
preserving named runs while iterating on backend changes.

A console run needs the command processor microcode Direct3D passes to
`VdInitializeEngines`: the kernel's own doesn't run these streams. It isn't
distributed; `--microcode` takes the decrypted, decompressed image of an XEX
that links Direct3D and finds it there by SHA-1. Without it the build only
runs in Xenia. Like xamgen's, `run.py xenia` runs the Release build or the one
`XENIA_EXE` names, `run.py console` needs XeCLI's `rgh` on `PATH` or named by
`RGH`, and a console run starts from Aurora.

With `GPUGEN_AURORA=ftp://USER:PASSWORD@HOST/FOLDER` in the environment,
`run.py console` needs no XBDM: it puts the XEX in `FOLDER` over Aurora's
FTP, has Aurora launch it and fetches the results once Aurora is back. Given
several OUTDIRs it runs them as one chain from a single launch, each built
with `--results NAME` and the next one's name as `--next`, the last usually
with `--reboot`:

```
python3 tools/gpugen/gpugen.py build tools/gpugen/suites/smoke.py OUT/smoke \
    --microcode IMAGE --results smoke --next alpha
python3 tools/gpugen/gpugen.py build tools/gpugen/suites/alpha.py OUT/alpha \
    --microcode IMAGE --results alpha --reboot
python3 tools/gpugen/run.py console OUT/smoke OUT/alpha
```

A run that stopped short rebooted the console, so a chain ends there.

Each test is one segment ending in a fence, so a hang names its test. A GPU
left busy keeps the title from exiting, so a title whose fences stop landing
writes its results and reboots the console (HalReturnToFirmware), as does a
watchdog thread if the run overruns; `--reboot` reboots at the end of any
run. Things the console needs that Xenia doesn't:

- Float constants go out in whole groups of four aligned registers, never
  across the vertex and pixel banks; fetch constants as whole 6-dword slots.
- A fetch reading the result of an earlier fetch in the same clause needs the
  serialize bit, and a mini vertex fetch must stay within the 8 dwords the
  preceding full fetch prefetches (`fetch_inputs`).
- Vertex shader memory export runs in multipass export mode and ends like
  Direct3D's memexport shaders (`memexport_shader`).
- PsParamGen.xy is the pixel position only with
  SQ_CONTEXT_MISC.sc_output_screen_xy (without it, see PsParamGen below),
  and multisampling takes PA_SC_AA_CONFIG as well as
  RB_SURFACE_INFO.msaa_samples.
- These wedge the GPU: texture fetches of formats 0, 1, 13, 21, 57, 62 and
  63 (`tfetch_formats` stops at its test of format 1); a VGT_DMA_SIZE shorter
  than the indices (it counts 16-bit words); a Resolve rectangle off the
  8-pixel grid, or its vertices off the half-pixel one; a VIZ_QUERY with
  PA_SC_VIZ_QUERY 0. No other suite has them.
- An EVENT_WRITE_ZPD report whose RB_SAMPLE_COUNT_CTL doesn't copy (bit 1)
  makes every report after it lag a draw, and the dashboard couldn't launch
  titles after a run with them: gpugen refuses them.

Suites:

- `cp`, `smoke`: bring-up checks.
- `alu`, `specials`, `ops2`, `dot`, `dotprobe`, `transcendental`: shader ALU
  results, specials and rounding. `a0`: the address register. `sweep`: every
  mantissa of one op over a binade, or sin/cos over a linear range, chosen
  with `GPUGEN_SWEEP` (`GPUGEN_VERTICES` shortens it); its results are raw
  `.bin` files.
- `vfetch`, `edges`, `mexport`: vertex fetch conversions and indexing, memory
  export formats and addressing.
- `tfetch`, `tfetch_formats`, `tfilter`, `tfilter_probes`: texture fetch
  conversions, block formats, endianness, filtering and addressing.
- `getbcf`: getBCF in each clamp mode, filter, format and dimension, next to
  a tfetch of the border at the same coordinates.
- `pixel`, `pixel_probes`, `snap`, `snap2`, `msaa`: pixel shader inputs
  (interpolation, PsParamGen), vertex snapping and multisample coverage.
  `centroid`: where smooth interpolators are evaluated by sc_sample_cntl and
  sampling_pattern. `ijprobe`: PsParamGen.zw and attributes over random and
  right triangles of every small size. `ijdiv`: PsParamGen.zw over 512 right
  triangles with random 1/16 legs and offsets, to bound the divider.
  `ijexact`: PsParamGen.zw over right triangles with legs 12 to 60, whole,
  shifted a pixel and a sixteenth, so each 2A's R is bounded by many lanes.
  `noxy`: PsParamGen.xy without sc_output_screen_xy over triangles,
  rectangles and points.
- `primitives`, `indices`: strips, fans, quads and line strips; indexed draws,
  index offsets, the vertex index clamp and primitive reset.
- `flow`: shader control flow, predication, loops, calls and jumps.
- `psflow1`: pixel shader control flow in the forms titles use, with
  predicates differing inside a vector (`psflow`, which also has the
  triangle and point vector shapes that change from run to run).
- `tmips`, `impulse`, `normpoint`, `texdecode`, `bc`: mip levels, layouts,
  LOD and filtering, point sampling and BC alpha and red decoding. `texps`:
  texdecode's linear 8_8_8_8 cases with the pixel shader's interpolated
  coordinates exported beside each fetch. `texgam`: gamma before or after
  the filter, and 16_16_16_16 gamma over every 16-bit value.
- `rb`, `blend`, `depth`, `zdepth`, `alpha`, `msaarb`: render target formats,
  blending, depth formats and polygon offset, alpha test and alpha to mask,
  MSAA samples and resolves.
- `blend_products`: blending on the fixed point formats one product at a time,
  each operand swept or held.
- `stencil`, `depthstate`, `depthstencil`, `depthbias`, `depthbias2x`,
  `depthslope`, `depthgeometry`, `msaadepth`: D24S8 and D24FS8 conversion
  and compares, stencil, bias and slopes (`depthcases`).
- `depthround`, `depthround1x`, `depthround4x`: pinned D24S8/D24FS8
  representation boundaries, halfway cases and shader depth special values,
  through vertex and shader depth paths, reading every sample.
- `depthbiasprobe`, `depthbiasprobe1x`, `depthbiasprobe4x`: signed constant
  and slope bias, with positive and negative depth planes, at every sample.
- `stencil2x`, `stencil4x`: every stencil operation at stencil-fail,
  depth-fail and pass; wrap/saturation endpoints, write masks, every compare
  below/at/above its reference, read masks, and two-sided front/back state.
  The matrix covers these axes with selected combinations, not their full
  Cartesian product. Readbacks retain both depth and stencil bits.
- `pointcoord`: raw point coordinates and asymmetric texture sampling, with
  integer/fractional sizes, subpixel positions, both viewport Y directions
  and scissor clipping. `pointprecision` isolates raw point-coordinate
  precision around size boundaries without texture filtering. `pointphase`,
  `pointrect` and `pointarea` vary subpixel phase, translation and the other
  point dimension to isolate raster setup precision.
- `hizbases`: additional hierarchical depth buffer configurations from
  traces, with hidden/shown geometry, stale contents, edge coverage and
  disabled depth writes. Reuses the initialized-buffer scenarios in `hiz`.
- `depthnan`: separates texture fetch, shader arithmetic and depth export for
  signed quiet/signaling NaNs, infinities and finite controls. `depthbiasorder`
  separates bias-before-conversion from conversion-before-bias.
- `mexportmask`, `mexportlanes`, `mexportendian`, `mexportedge`: initialized
  component masks, scalar/vector writes, format-specific channel selection,
  byte permutations and conversion boundaries, including signed NaNs.
- `mexportaddr`, `mexportaddrmap`, `mexportalloc`, `mexportorder`: bounded
  single-invocation address, stream-count, allocation and predication probes.
  Undersized-allocation cases are recorded separately from properly allocated
  exports; all potential writes remain within owned test memory.
- `tessellation`: raw adaptive quad inputs at several factors.
  `tessellation_domain`: clockwise folded-domain reconstruction and
  nonadaptive quad inputs. These suites do not cover triangle or
  control-point-indexed tessellation.
- `merger1`-`merger3`, `gammablend`, `gammamsaa`, `color7e3`, `msaablend`,
  `samplecov`, `unormresolve`: render targets and exports, gamma, 7e3, MSAA
  blending, sample coverage and resolves (`merger`).
- `gammaavg`: averaging resolves of 2x and 4x samples written one draw a
  sample (PA_SC_AA_MASK), read as 8_8_8_8, 8_8_8_8_GAMMA and 2_10_10_10 into
  k_8_8_8_8 and k_2_10_10_10.
- `targets1`-`targets4`: the render targets and resolves games use
  (`targets`). `resolverect`: Resolve rectangles, destinations, window
  offsets, scissors, endianness and clears.
- `queries`: occlusion query sample counts and VIZ query predication.
  `scratch`: scratch register writeback.
- `hiz1`-`hiz7`: the hierarchical depth and stencil tests, for every
  RB_HIZCONTROL value titles draw with (`hiz`).
- `hiz9a`-`hiz9e`: the blocks a hierarchical depth draw writes, clears and
  compares, block addresses and Metro 2033's VIZ predicated shadow cascades,
  each test writing every block first (`hiz9`). `hiz8a`-`hiz8d` read what
  the chain left, because their depth copying clears never write the buffer.
- `reinterp1`-`reinterp3`: EDRAM written as one format or sample count
  and read through a view of another, for every pair titles reinterpret,
  and where each sample of each pixel sits (`reinterp`).
- `tuples1`-`tuples3`: the per-draw output merger states titles combine
  (sample count, targets' formats, blending and masks, depth, stencil, alpha
  test and to mask, polygon offset), each as the commonest draw with it in
  the game traces sets its registers (`tuples`).
- `extreme`, `sweeprcp`, `sweeplogh`: products and sums at the edges of the
  float range, rcp over [1, 2) and log over [0.5, 1), every mantissa.
- `cwround`, `blendk`, `alpharef`, `gmexp`, `sprite10`: colour write
  rounding at each format's boundaries, blend constants per format, more
  alpha test references, 8_8_8_8_GAMMA at 2x and 4x through every resolve
  and Metro: Last Light's sprite blend.
- `blend7e3`: the 2_10_10_10_FLOAT blender's factors under every op, for
  in-range codes at every exponent and exact 2-bit alphas.
- `blend32f`, `blend1616`: 32_FLOAT's, 16_16's and 16_16_FLOAT's alpha,
  colour and constant factors on each side, over values small enough not to
  saturate.
- `blendedge`: the blenders' rounding where `targets`' random states found
  it: 16-bit subtraction and MIN/MAX of fractional products, 7e3 under a
  SRC_ALPHA_SATURATE destination factor, format 12 MIN/MAX of nearly equal
  terms, 16_16_16_16_FLOAT over NaN and infinite destinations and 32_FLOAT
  subtraction of large products.
- `blend7e3b`, `blendfloatlimits`: the 7e3 blender's destination term under
  constant and alpha factors, every exponent against every constant; both
  float10 formats' nine `blend` modes over special float32 sources,
  destinations and constants.
- `zplane1`-`zplane3`, `zvertex1`, `zvertex2`, `zoffset1`, `zoffset2`,
  `zresolve1`: depth interpolated over triangles, from a vertex's Z, W and
  viewport, with constant polygon offsets, and depth resolved to other
  formats (`zplane`). `zfine`: planes between 2^-11 and 2^-9 into D24FS8,
  which shows them to 2^-31. `zscan`: four planes between 2^-10 and 2^-9
  under 64 polygon offsets of 2^-36 apart, which pins each pixel's value
  to 2^-36.
- `destbase`, `destpitch`, `surfpitch`: Resolve destination bases off 4
  KiB, destination pitches off 32 texels and surface pitches off 80-pixel
  tiles, which titles never program (`cpmem`).
- `texcube`, `texstack`, `texlod`, `texgrad`, `texaniso`, `texdet`: vertex
  shader cube map, stacked and 3D fetches, fine LOD, gradient LOD and
  anisotropy, `texdet` for random and nearly rotated gradients.
- `vizdet1`, `vizdet2`, `vizstatusdet`: VIZ predication and the query status
  registers with the sample counters reset first (`vizdet`); `vizpred1`,
  `vizpred2` and `vizstatus` read them as earlier work left them.
- `edramraw`: the converting Resolve that reads every EDRAM word back
  unchanged, for a dump of the whole EDRAM.
- `aamask`: which samples of which pixels each PA_SC_AA_MASK bit enables,
  at 1x, 2x and 4x, read back through `edramraw`'s view.

What the console does, beyond what the expected results show:

- Arithmetic (`smoke`, `alu`, `specials`, `ops2`): products and sums,
  vector and scalar, round toward zero, an overflow to the largest finite
  value and anything below 2^-126 to zero. mad rounds its product, then the
  sum, the product keeping its exponent unbounded.
- Dot products (`dot`, `dotprobe`): dp4, dp3 and dp2add round each product
  toward zero, exponent unbounded, then add the terms from the last (dp2add
  its addend, then y, then x) into a two's complement fixed point
  accumulator. Before each addition its unit becomes 2^(e - 24), e the
  largest exponent of the terms so far and of the accumulator as two's
  complement (-2^n counts as 2^(n-1)), and the accumulator and the term are
  floored to it. The sum rounds toward zero, as above.
- At the edges of the range (`extreme`): a denormal operand reads as a
  zero of its sign. mul (and muls, muls_prev) with a zero operand is +0
  whatever the other, NaN and Inf too; otherwise the first NaN operand
  comes out unchanged. add passes the first NaN, gives FFC00000 for
  opposite Infs and +0 for an exact zero sum unless both addends are -0.
  mad's product keeps an unbounded exponent into the sum, and an Inf
  product against an opposite Inf addend is FFC00000. In dp4, dp3 and
  dp2add any NaN term, or Infs of both signs, give FFC00000; the
  accumulator's exponent never goes below -127, and a result under 2^-126
  is a zero with the accumulator's sign, so a positive sum of tiny terms
  can be -0.
- max4 (`extreme`, `max4probe`): r = w, then r = v >= r ? v : r for z, y
  and x in turn, so a NaN in w comes out, NaNs elsewhere are skipped and a
  tie keeps the lower lane's bits. cube's doubled major axis is a mul
  (overflow to the largest finite value, zero to +0). muls_prev2 is
  -FLT_MAX unless src0.b > 0 and ps > -FLT_MAX.
- Transcendentals (`sweeprcp`, `sweeplogh`, `sweep`, `transcendental`):
  rcp, rsq, sqrt, log and exp are tables repeating per exponent, with no
  closed form found. rcp is within -2..+3 units of floor(2^24 / m) (equal for
  71%). rsq and sqrt take one table for even exponents and one for odd. log's
  fraction is a 25 bit fixed point value, and a negative sum (x < 1) is held
  as its one's complement before rounding toward zero. exp truncates its
  input to 23 fraction bits, a negative fraction taken as the one's
  complement. Input 16g + l of a table, l = 1..15, is floor(Z_g + a_s l),
  with one offset Z_g per 16 inputs and one slope a_s per 2^18:
  `transcendental_tables.py` packs the sweeps into Xenia's
  xenos_transcendentals table this way. Denormal inputs
  read as zero, results under 2^-126 are +0, and NaN comes back as is.
- Indices (`indices`): an index is clamped to VGT_MIN_VTX_INDX and
  VGT_MAX_VTX_INDX after VGT_INDX_OFFSET is added; the offset wraps at 24
  bits and 32-bit indices keep bits 0-23. Primitive reset compares the raw
  index, before the offset, in point and triangle lists too.
- Control flow (`flow`): a vertex vector is 64 vertices. Control flow sees a
  setp only from an exec marked predicate-dirty (CF bit 41 clear), ALU
  predication either way. A predicated exec or call runs for the whole vector
  if any vertex passes; a predicated jmp or loop break is taken only if every
  vertex does.
- Pixel shader control flow (`psflow`, `psflow1`, `psflow2`): a pixel vector is 64
  pixels, 16 2x2 quads: a rectangle's are its window-aligned 8x8 tiles, a
  triangle's 16 of its quads (partly covered ones too) in rows of 4, packed
  differently each run, a point list's 16 consecutive points. A predicated
  cond_exec or call runs the whole vector if any pixel passes, killed ones
  included; a predicated jmp or loop break is taken only if all do, so a
  loop runs the vector's largest count. Predicated ALU, fetches, setps and
  kills act per pixel. Control flow takes the predicate at its first
  predicated instruction after a dirty exec, as it is then, and keeps it
  until the next dirty exec; a cond_exec on a bool constant (ops 3 and 4)
  is dirty, ops 13 and 14 aren't, and the predicate starts clear. A dirty
  exec counts only where it runs: one skipped on its bool constant or on the
  predicate, or jumped over, leaves control flow's copy as it was. A killed
  pixel keeps running and voting but exports nothing after the kill. Loop
  N reads loop constant N, aL and a0 relative reads are per pixel, and an
  export's dest_rel bits don't add aL.
- Mips (`tmips`): at an LOD fraction of exactly .5 mip point picks the
  next, smaller level. A texture wholly in its packed tail reads it from the
  base address. tri_clamp n = 1, 2
  or 3 leaves dead zones of 1/6, 1/4 or 3/8 at each end of a level: the
  blend weight in 1/64 is clamp(floor((f - 64 d) / (1 - 2 d)), 0, 64).
  The mag filter applies at LOD <= 0 (LOD 0 included), the min filter
  above. Trilinear filters each level as fixed bilinear describes (channel
  precision, 1/16 in X), lerps the two levels by the 1/64 weight, floors
  the blend to 1/256 and converts it with the 8-bit rule. Levels sit at
  pitch 64 (a 32-wide level too); a packed 64x64 texture's tail puts levels
  2 to 6 at mip address dwords 2064, 2056, 2052, 2560, 2304. A vertex
  shader's anisotropic fetch takes one trilinear tap at the anisotropic LOD
  (aniso 1 to 5, the fetch's aniso_filter overriding the constant's,
  aniso_bias as Anisotropy describes); grad_exp_adjust (h = 1) leaves
  register gradients alone. Every word of all 49 tests.
- LOD (`texlod`, `texgrad`): the register LOD truncates toward zero to 1/64
  before the fetch constant's lod_bias (1/32) and the instruction's (1/16)
  are added, and the blend weight is the 1/64 fraction of the sum.
  exp_adjust scales by exactly 2^n. A vertex shader's 4 consecutive
  vertices share the first one's gradient LOD. log2 is a table, 64 e +
  floor(64 log2(1 + m / 64)) for the top 6 mantissa bits m; a gradient's
  length is that of its larger component, plus (128 - j) / 2^(k + 2) for
  (k, j) = divmod(difference of the two logs, 64) when neither is 0, and
  the isotropic LOD is floor(max(len H, len V)) / 64.
- Anisotropy (`texaniso`, `texgrad`, `texdet`): at N:1 the LOD is
  floor(max(major - 64 log2 N, min(major, minor + 8 B))), major the larger
  gradient length (not floored), minor = ceil(lut(det) - major) and B
  aniso_bias as an unsigned 4-bit field in 1/8 octaves. det is |hx vy -
  hy vx| of the components in texels truncated to 11-bit significands, each
  product truncated to 11 bits as well; a det of 0 gives major - 64 log2 N.
  Exact for axis aligned, rotated and random gradients. A vertex shader's
  fetch takes a single tap at that LOD, with no spread along the major
  axis.
- Cube maps (`texcube`): the face is floor(z), 6 to 7.99 reading face 0,
  addressed by clamp(s - 1, 0, 1) and clamp(t - 1, 0, 1) as a 2D layer
  under the fetch constant's clamp modes (at exactly 1 the mode decides).
  Filtering never crosses a face edge: each face is a clamped 8x8 layer,
  face f at 4 KiB f, filtered as fixed bilinear describes. exp_adjust
  scales those results exactly (`texholecube` is texcube's words times 2^n
  for n = 2, 3, -1, and the signed point and linear rules times 4).
- Stacked and 3D textures (`texstack`): the slice is addressed like u and
  v, clamp_z (wrap too) applying to each slice after the half slice offset.
  Linear z filtering blends two slices by a 5-bit weight on stacked
  textures, t = floor(32 w D) - 16 giving slice t >> 5 and weight
  (t & 31) / 32, and by a 6-bit one on 3D textures.
- Packed mip tails (`tailmips`, `tailmips2`, `tailmips3`): the level
  `p = max(ceil(log2(min(w, h))) - 4, 0)` is the first of the packed tail;
  level 0 is at the base address and levels 1 up at the mip address, in
  4 KiB aligned slices of the power of two level sizes (linear rows to 256
  bytes, tiled to 32x32 blocks). The tail sits in the slice of level `p`,
  level `p + q` at (x, y) in texels (blocks for DXT1 and DXN, divided by 4):
  for q < 3 (0, 16 >> q) when the texture is wider than tall and
  (16 >> q, 0) otherwise, and from q = 3 on (2^(log2 long side - p) >> (q - 2))
  along the long side. The LOD clamps to the fetch constant's levels. A
  texture wholly in its tail (a side of 16 or less) reads all of it from the
  base address, and a texture without a mip address does as well. With the
  same address for base and mips only the mip address is read. `levels 0-N`
  and `1-N` give the same tail. Tiled and linear agree, as do 1, 2, 4, 8
  and 16 byte blocks.
- Vertex fetch conversion (`vfetch`): a k-bit unsigned field n converts
  as RTZ(n / (2^k - 1)) for every width up to 32, integers as RTZ(n) (the
  32-bit ones round toward zero, 0xFFFFFFFF giving 0x4F7FFFFF). Signed
  normalized fields convert as RTZ(max(n / (2^(k-1) - 1), -1)), -2^(k-1)
  and -(2^(k-1) - 1) both -1, in both signed_rf_mode values: the no-zero
  mode reads 0 as 0. 16-bit floats have no infinity or NaN, exponent 31
  being 2^16 (0xFFFF is -131008), and keep -0 and denormals; 32-bit floats
  pass their bits through. exp_adjust scales by exactly 2^n. Components the
  format lacks are not written: the console returns whatever the register
  held, which in this suite is another vertex's register from an earlier
  draw, so those lanes are environment and not checked by the model.
- Fill of the components a format lacks (`texholeswz`): 1-component formats
  (8, 8_A, 8_B, 16, 16_FLOAT, 32_FLOAT, 24_8, DXT5A) read RRRR, 2-component
  ones (8_8, 16_16, 16_16_FLOAT, 16_16_EXPAND, 32_32_FLOAT, DXN, CTX1) RGRG,
  3-component ones (5_6_5, 6_5_5, 10_11_11, 11_11_10) RGBR. 4-component
  formats are untouched (1_5_5_5, 4_4_4_4 and 2_10_10_10 have their alpha).
- Unorm conversion (`texholeswz`, `texholefmt`, `texholedepth`,
  `texholebil`): an n-bit field n converts as RTZ((n r + (n >> (k - 1))) /
  2^F) in float, with k bits, rep r and shift F: 4 bits r 4369 F 16, 5 bits
  33 F 10, 6 bits 65 F 12, 8 bits 257 F 16, 16 bits 65537 F 32 (n / 65535
  is one ulp low for 13 of 5873 values, 0x9DFF to 0xEEFF); the AS_16
  formats' 10-bit fields r 1025 F 20, 11-bit fields 2049 F 22 and 2-bit
  alpha r 0x55555 F 20. The other widths (2_10_10_10's 10 bits and 2-bit
  alpha, 10_11_11's and 11_11_10's 10 and 11 bits) are n / (2^k - 1)
  rounded toward zero. Point sampled (`texholeswz`, all 13 uncompressed
  formats exact); 6_5_5 stores its fields 5, 5, 6 from the low bit,
  10_11_11 11, 11, 10 and 11_11_10 10, 11, 11.
- Signed fields (`texholebil`, every point test exact): a k-bit field v
  converts as its sign and the magnitude m = min(|v|, 2^b - 1), b = k - 1,
  so -2^b reads -1. 10 and 11 bits (not AS_16) give RTZ(m / (2^b - 1)); 5,
  6, 8 and 16 bits and every AS_16 width give RTZ((m (2^b + 1) + (m >>
  (b - 1))) / 2^2b) (5 bits r 17 F 8, 6 bits 33 F 10, AS_16 10 bits 513
  F 18 and 11 bits 1025 F 20); 4 bits replicate m to 7 bits (m << 4 |
  m << 1 | m >> 2) and convert with the 8-bit rule; 2 bits read 1 as 1 and
  -1 and -2 as -1; 1_5_5_5's 1-bit alpha reads -1 as -129 / 2^14.
- Fixed bilinear (`texholefmt`, `texholebil`, `texps`, `texacc`): each
  field is left-justified in 8-bit filter channels (16-bit ones for 16-bit
  fields and every AS_16 format: a high and a low byte channel), each
  channel lerps its bytes with 6-bit weights in one stage, S = sum t wx wy
  in 1/4096, and floors S to the channel's precision. Channel 0 of each
  32-bit pass keeps 1/16, the others 1/256; a 16-bit field in X or Z keeps
  its low byte to 1/16 and its high byte to 1/256, in Y or W its low byte to
  1/256 and its high byte to 1/2048. The swizzle moves channel 0 with its
  component: X of 8, 8_8, 8_8_8_8, 4_4_4_4, 5_6_5, 6_5_5 and 1_5_5_5, X and
  its RGRG copy (lane 2) of 16, 16_16 and the AS_16 formats, X and Z of
  16_16_16_16 (8_8_8_8 ZWXY has it in lane 2, XXXX in all four, YYYY in
  none); fills that copy a component into another lane (8's lanes 1 to 3,
  8_8's lane 2, RGBR's W) happen before the filter and keep 1/256. Unsigned,
  the blend X of a b-bit field is then floored to L in 1/2^(b + 1) of the
  field (8-bit fields keep their channel's 1/256 or 1/16) and converts like
  a point n with round half up and the point's top-bit term: (L r + h + h
  [L >= 2^(b - 1 + p)]) >> p over 2^F, p the fraction bits of L, h =
  2^(p - 1), with the point's r and F, so 15 + 33/64 in 5 bits reads 512 /
  1024 and 16 reads 529 / 1024. Signed fields lerp offset binary (each
  field's sign bit flipped, flipped back after), and the magnitude m of the
  blend is truncated to 1/2^b of the field (8-bit: -128 weighs -128) and
  converts over its magnitude's r and F: (min(m, (2^(b-1) - 1) 2^p) r + h +
  h [m >= 2^(b - 2 + p)]) >> p, negative for a negative blend, -0 when a
  negative blend truncates to 0. 4_4_4_4 expands its fields to bytes first
  (unsigned 17 n; signed as its point, -8 as -128); 1_5_5_5's alpha is the
  byte 0xFF n (signed: -1 is the byte -1, reading -129 / 2^14 or less);
  2_10_10_10_AS_16's 2-bit alpha is a 10-bit field, 341 n unsigned and 511,
  -511, -512 for 1, -1, -2 signed, and filters as one. Every word of
  `texacc` (14 formats, signed and unsigned, 2D at every 1/64 weight and 1D
  across each field's midpoint), `texps` and `texholebil`.
  2_10_10_10, 10_11_11 and 11_11_10 (not AS_16) do not lerp their fields:
  unsigned, each byte of the texel lerps as an 8-bit channel, as
  24_8_FLOAT's do ((sum b w) >> 12), and the blended word decodes as a
  point, so fields that cross a byte blend into garbage (2_10_10_10's red
  256 and 257 at 1/4 give 0). Exact, 1D and 2D. Signed, each field's sign
  bit is flipped (offset binary) before the byte lerp and flipped back
  after it, and the word decodes as a signed point. Exact, 1D and 2D.
  EXPAND bilinear (num_format 0) lerps exactly (x in 1/4096) and rounds
  like the point's expansion. Unsigned lerps R = I mod 2^32, I clamped to
  [-2^31, 2^31 - 1], without the point's + 1; below 2^31 L = floor(x +
  1/2), from 2^31 L = floor(x), then U = L + (L >= 2^31) as for a point
  and RTZ(U / 2^32). Signed clamps I to [-2^31, 2^31 - 1] (so +inf and NaN
  lerp as 2^31 - 1); for m = |x|, from 2^30 M = floor(m) + 1, below it
  floor(m + 1/2) for x positive and floor(m + 17/32) for x negative (as if
  a negative x carried a 1/32 one's complement offset; any constant from
  17/32 to just under 9/16 fits), and the result is sign RTZ(min(M, 2^31) /
  2^31), -0 for a negative x that rounds to 0. Exact over all 12 EXPAND
  bilinear tests. The point rules are these with x an integer.
  Signed 8-bit is sign and magnitude m (7 bits):
  (129 m + (m >> 6)) / 2^14, -128 and -127 give -1. Signed 16-bit is sign
  and magnitude m = min(|v|, 32767): RTZ((32769 m + (m >> 14)) / 2^30).
  DXT1 colours expand to 8 bits first and convert with the 8-bit rule
  (134 gives 0x3F068700).
- 24_8 (`texholedepth`): num_format 0 reads d / 2^24 exactly for d below
  2^15; above, one ulp higher when k = d >> 15 has k & (k + 1) == 0 (d from
  2^b - 2^15 up, b the bit length of d: 0xFFFFFF is 1.0, 0xFFFFFE
  0x3F7FFFFF): d expands to the 32-bit unorm T = (d (2^24 + 1) + 2^15) >>
  16 and reads RTZ(T / 2^32). num_format 1 reads the integer d as a float.
  Bilinear lerps d in one stage, floored to L in 1/64 (1/32 or finer fits
  too), and expands it the same way, T = (L (2^24 + 1) + 2^21) >> 22:
  exact in 1D and 2D (`texholefmt`). 24_8_FLOAT is the 20e4 decode
  ((1 + m / 2^20) 2^(e - 15), denormal m 2^-34) for both num_formats;
  bilinear lerps each of the three depth bytes as an 8-bit channel with
  6-bit weights ((a (64 - w) + b w) >> 6, 2D one stage
  (a (64-x)(64-y) + b x (64-y) + c (64-x) y + d x y) >> 12) and then decodes.
- EXPAND formats (`texholeexp`, `texholeexp2`): a half h converts to the
  integer I = trunc(65536 h), infinities and NaN counting as huge.
  num_format 0 (fraction): signed gives sign RTZ(|I|) / 2^31 with I clamped
  to +-2^31 (+inf and NaN 1.0, -inf -1.0, -0 +0); unsigned RTZ((I mod 2^32 +
  (I < 0)) / 2^32). num_format 1, which games set (signed for
  16_16_16_16_EXPAND): signed RTZ(I) / 2^16 sign and magnitude, I clamped to
  [-2^31, 2^31 - 1] (+32767.998, 0x46FFFFFF, and -32768 for inf or NaN);
  unsigned RTZ(I mod 2^32) / 2^16. So |h| below 2^-7 truncates to multiples of
  2^-16. Exact over all 65536 values of 16_EXPAND, 16_16_EXPAND and
  16_16_16_16_EXPAND.
- 16-bit float textures (`texhalf`, `texhalffilt`, `texholeswz`, `tfetch`):
  16_FLOAT, 16_16_FLOAT and 16_16_16_16_FLOAT have no infinity or NaN.
  Exponent 31 is a normal number, (1 + m / 1024) 2^16 up to 131008 (0x7C00
  is 65536, 0xFFFF -131008), as in vertex fetch. -0 and denormals are exact,
  the sign and num_format fields change nothing, and exp_adjust scales the
  value. This is exact over all 65536 values. Bilinear does not lerp the
  floats: it lerps each byte of the half's bits as an 8-bit channel, as
  24_8_FLOAT does, with 6-bit weights ((a (64 - w) + b w) >> 6, 2D in one
  stage >> 12), and then decodes the half. So a blend of two values can be
  far from both (0x7A6C and 0xFE93 at 1/4 give 0x9B75, -0.0036).
- exp_adjust (`texholefmt`, `texholecube`): a power of two scale 2^n of the
  converted result for n = -32 .. 31, point, bilinear, signed and cube
  faces. On 32_FLOAT it adds n to the exponent field and leaves exponents
  0 and 255 alone: denormals, zeros, infinities and NaNs are unscaled, and
  253 + 2 gives an exponent of 255 over the mantissa (0x7EB84B01 reads
  0x7FB84B01); only n = 2 is tested. 32_FLOAT bilinear lerps the four bytes
  as 8-bit channels ((a (64 - w) + b w) >> 6) and then adjusts the
  exponent the same way.
- Filters (`texholefilt`): the combinations games use all behave as
  tmips and texlod describe at an explicit LOD: basemap with linear filters
  blends the base level bilinearly whatever the LOD; mixed mag and min
  filters, lod_bias from -128 to 74 (1/32 level) and the fetch instruction's
  filters over the constant's (mip point, basemap, point mag or min) pick the
  same level and blend as the constant's would; the blend weights are 1/64. A vertex shader's fetch with
  a basemap or mip point filter and aniso 2:1 or more takes a single tap
  (no anisotropic spread).
- Coordinates (`tfilter`, `tfilter_probes`, `normpoint`, `texps`): a
  normalized u truncates toward zero to 24 fraction bits, is multiplied by
  the size and truncates toward zero to 1/64 texel S, so float(1/3) * 3
  reads texel 0 and -7.0039 reads like -7. Point takes floor(S); linear
  takes t = S - 1/2, texels floor(t) and floor(t) + 1 and the weight
  floor(64 frac(t)). Pixel shader interpolation of texdecode's quads is
  exact. Clamp modes act on each texel index: 0 wrap, 1 mirror, 2 clamp, 3
  mirror once then clamp, 6 border, 7 mirror once then border; 4 clamps S
  to [0, W] and reads texels outside as the border, so the edges blend half
  with it; 5 clamps S to [-W, W], mirrors negative texels (-i - 1) and
  reads texels from W up as the border.
- Border colours (`tfilter`, `tfilter_probes`): 0 transparent black, 1
  white, 2 (128, 16, 128, 0) and 3 (16, 128, 128, 0) in 8-bit xyzw; 16-bit
  formats read them as the byte << 8, 8_8_8_8 GAMMA reads them without
  degamma, and the signed formats, 32_FLOAT and 16_16_16_16_FLOAT read 0.
- 8in32 (`tfilter_probes`, `tfetch`): the dword is swapped and the 8 and
  16-bit texels in it are little-endian, texel 0 in the low bits, as the
  suites describe them.
- BC blocks (`bc`, `texdecode`, every point word): DXT1 colours expand 565
  to 8 bits and v = w c0 + (32 - w) c1 with w in 1/32 of 32, 0, 21, 11, or
  32, 0, 16 and transparent black when c0 <= c1; the colour is v >> 5 under
  the 8-bit rule. DXT2_3 and DXT4_5 colours are always 4-colour. DXT3 alpha
  is 17 n. DXT5 alpha weights in 1/32 are 32, 0, 27, 23, 18, 14, 9, 5 for
  a > z, else 32, 0, 26, 19, 13, 6, then 0 and 255; DXT5 alpha is v >> 5
  under the 8-bit rule, DXT5A, DXN and CTX1 the 8-bit fixed rule on L = 2v,
  (514 v + 32 + 32 [v >= 4096]) >> 6 over 65536. CTX1's endpoints hold G in
  the low byte and R in the high one, weights 32, 0, 21, 11, read RGRG.
  Signed DXT5A, DXN, DXT3A and CTX1 interpolate the unsigned bytes, read v
  from 4096 as v - 8192 and convert L = 2v with the signed 8-bit fixed rule,
  clamping only the negative side (positives reach 16509/16384). Linear DXT1
  and DXT4_5 filter the 8-bit texels as 8_8_8_8 does (`texps`'s coordinates
  on texdecode). Linear DXT5A and DXN (`texbc4`, and texdecode's pixel
  shader cases at `texps`'s coordinates) filter each entry as the 8.8 value
  8v, a 16-bit field in two byte channels as fixed bilinear describes
  (high byte 1/256 in X, 1/2048 in Y, DXT5A's RRRR fill taking each lane's
  own channel and an XXXX swizzle copying X's), floor the blend to L in
  1/512 and convert it (257 L + 256 + 256 [L >= 2^16]) >> 9 over 65536:
  every word, endpoints and interpolated entries, 6- and 8-value blocks.
- Gamma (`texgam`, `tfetch`, `texdecode`): an 8-bit field b degammas to
  G8(b) = floor(PWL(b) + 1/2), PWL(b) = b / 4 below 64, (b - 64) / 2 + 16
  below 96, b - 64 below 192, else 2 b - 255, then converts with the 8-bit
  rule, alpha too when its sign is gamma. 4, 5 and 6-bit fields replicate to
  8 bits first. 2_10_10_10, 10_11_11 and 11_11_10 degamma each byte of the
  texel and field c reads G8(byte c) << (k - 8) (the 2-bit alpha G8(byte 3)
  >> 6). 16 and 16_16: V = G8(high byte) 256 + G8(low byte), q = min((257 V
  + 128 + 128 (V >> 15)) >> 8, 65536) / 65536. 16_16_16_16 takes the top 10
  bits m = n >> 6, V = 16 m, 32 m - 4080, 64 m - 16320 or 128 m - 65280 from
  m = 0, 256, 384 and 768, mod 2^16 (m = 1022 reads 0), then the same q;
  exact over all 65536 values. Bilinear degammas each texel and filters the
  G8 values with the 8-bit rule.
- Fetch modes (`tfetch`): biased reads the signed rule on n - 2^(k - 1)
  (a 1-bit alpha +-1); uint and sint read the integer as a float; 32-bit
  floats pass their bits through, NaN payloads and denormals included.
- Resolves (`resolverect`): the destination texel is the rectangle's pixel
  after PA_SC_WINDOW_OFFSET, even with vtx_window_offset_enable clear.
  For a 32bpp tiled destination at RB_COPY_DEST_BASE B, the texel at tiled
  offset p goes to the swizzle of ((p + ((B >> 3) & ~0x1F)) & ~0x3F) | (p &
  0x3F): bits 0-7 of B do nothing and bits 8-11 move texels within their
  tile, even below B (`destbase`). A destination row has floor(pitch / 32)
  macro tiles, the later row winning a tile two land on (`destpitch`). A
  surface row has floor(pitch / 80) EDRAM tiles (2 pitch / 80 at 4x),
  pixels past them wrapping into the next row and the later one winning;
  the pitch clamps neither the draw nor the Resolve (`surfpitch`). Titles
  program none of these.
- Shader constants and loads (`cpload`, `cpload2`, `cpalign`):
  LOAD_ALU_CONSTANT copies its dwords into the constants from its index (4
  per constant, the pixel shader's from 1024: 2032 and 2016 load its
  c252-c255 and c248-c255), as type 0 writes do, and the later of the two
  wins. IM_LOAD replaces the bound vertex or pixel shader, from the ring or
  an indirect buffer at depth 1 or 2, also after INVALIDATE_STATE 0x7FFF. An
  indirect buffer runs its packets (constants, loads, draws) as the ring
  would, at depth 2 too. Data in a NOP is skipped. All of these run the same
  from 16, 32 or 64 bytes past a 128-byte line (LOAD_ALU_CONSTANT), 32 or 64
  past (IM_LOAD, indirect buffers, nested ones), and from an indirect buffer
  ending where its packets do; so does CONTEXT_UPDATE 0.
  SET_SHADER_CONSTANTS 0x43F0 writes c252-c255 as Xenia does. SET_CONSTANT2
  writes a context register by its index (0x2102, VGT_INDX_OFFSET), as
  Xenia does; 0x43F0 writes nothing a shader reads, predicated or not, and
  0x4102 stalls the console. MEM_WRITE writes its first dword, swapped by
  the address's endian bits (0-3 as Xenia), and the command processor then
  reads the packet's remaining dwords as packets: a type 0 write there sets
  its registers, a type 2 is filler, and a dword that reads as some other
  header loses the stream (`cpload`'s 0x55667788, a type 1 header, stalled
  it).
- Bin predication (`cpbins`): a predicated packet (bit 0 of the type 3
  header) runs when bin select & bin mask, as 64-bit values, is not 0, for
  DRAW_INDX, DRAW_INDX_2, INDIRECT_BUFFER (its contents skipped as a whole),
  SET_CONSTANT (ALU and registers) and SET_CONSTANT2. SET_BIN_MASK and
  SET_BIN_SELECT take the low dword first, then the high. An indirect
  buffer's SET_BIN_MASK_LO holds after it returns.
- Screen extents (`cpext`, `cpext2`): EVENT_WRITE_EXT SCREEN_EXT_RPT writes
  12 bytes: min x, max x, min y, max y, min z, max z, little-endian 16-bit
  each, swapped by the address's endian bits (8in16 makes them big-endian
  halfwords). x and y are the union, since the last SCREEN_EXT_INIT, of the
  boxes of the primitives drawn, >> 3 (8-pixel units). A primitive's box
  comes from its vertices, in pixel coordinates with centers on integers: x
  from ceil(min x) to ceil(max x) - 1, likewise y, whether it covers a pixel
  or not (a rectangle at x 7.6-7.9 gives min 1, max 0: pixels 8 to 7);
  points by PA_SU_POINT_SIZE, lines likewise. It is after the window offset,
  not cut by the window scissor, the low end clamped at 0. Culled
  primitives don't count; RB_COLOR_MASK 0 doesn't matter. SCREEN_EXT_INIT
  sets 03FF 0000 03FF 0000 07FF 0000, which a report with no draw since
  writes; a report doesn't reset them, so a second report gives the union.
  z stays 07FF 0000 with the depth test off or on (ALWAYS, with or without
  depth writes, no HiZ). A predicated report that's skipped writes nothing.
- Culling, user clip planes, VTE 0x400 (`cullclip`): coverage as Xenia for
  cull none, front and back with face ccw and cw, in screen space and through
  Direct3D's viewport; for PA_CL_CLIP_CNTL 0x80001 and 0x80003 (kept where
  the plane's dot product with the clip-space position is >= 0), 0x90000 and
  0x90003 (planes ignored when clipping is disabled); and for
  PA_CL_VTE_CNTL 0x400 with W 1, 2 and 0.5. The word differences are the
  pixel probe's known ones (`primitives`): -0 where an attribute is 0,
  PsParamGen.zw, and attributes of clipped polygons a few units off
  (9.99696 for 10).
- Vertex snapping (`snap`, `snap2`): PA_SU_VTX_CNTL quant_mode 5, 6 and 7
  rasterize nothing, at every round_mode. Modes 0 to 4 move the edges of
  `snap2`'s wide rows as Xenia doesn't, which snaps no vertices. Modes 0 to
  4 snap screen positions to 1/16, 1/8, 1/4, 1/2 and 1 pixel; round_mode 0
  truncates, 1 rounds half up, 2 half to even, 3 half to odd (coverage of
  every test of both suites; at 1 pixel, half-pixel row edges move whole
  rows). Coverage, PsParamGen.zw and the attribute weights come
  from the snapped positions, the attributes themselves are the vertices'.
- Barycentrics (`ijprobe`, `pixel_probes`, `snap`): PsParamGen.zw is (I, J),
  the weights of the two vertices that follow the origin vertex in draw
  order (cyclically). The origin is the vertex of least x, of least y on a
  tie, whatever the order and winding, except in right triangles with axis
  aligned legs, where it is the right angle's vertex. I = T20(floor(E / 2A
  2^25) / 2^25), E the edge function at the pixel centre, 2A the doubled
  area and T20 a truncation to 20 fraction bits: 96% of `ijprobe`'s values.
  The rest are 2^-25 low or high, as if the divider's reciprocal had a
  relative error of up to 1.2 2^-24 that depends on more than 2A (exact
  halves read 0x3EFFFFF8 except at 2A 25 and 49; open). The exact form is
  I = T20(floor(RNE24(E R) 2^25) / 2^25), RNE24 a float product rounded to
  nearest: RTZ24(1/2A) as R gives 2A 25, 49, 135 and 143 their exact halves
  (their truncation error is under half an ulp) but not 2A 66, 88, 132 and
  176. In `ijdiv` each lane takes its own gradient: I and J bound R to
  disjoint intervals in 11 of 512 triangles, the errors run from -4 to +1.3
  2^-24 and depend on more than 2A, and the gradient other leg x
  RTZ24(1/2A) fits 77% of the lanes (open). In `ijexact` one R per 2A
  serves every pixel, whatever the triangle's position or sub-pixel
  offset, and R - 1/2A lies in [-1.5, +0.8] 2^-24 relative: RTZ24(1/2A)
  fits 32 of its 37 values of 2A, a 14-bit seed with one Newton step 33;
  2A 715/4, 264, 300 and 352 need R below both (open; settled by 2A chosen
  where these models differ by more than the lanes' bound, legs long
  enough that E spans many 2^-25 floors). Attributes are A0 +
  I (A1 - A0) + J (A2 - A0) within an ulp or two (93% inside the I and J
  rounding envelope); the order and rounding of those steps are open.
  Sprites write their (s, t) and rectangles the right triangle's weights.
- Queries (`queries`): a report is 8 little-endian dwords, total, Z fail, Z
  pass and stencil fail samples, each in two halves that each count half the
  pixels, from counters that run on across reports and titles.
  RB_SAMPLE_COUNT_CTL bit 1 copies them, bit 0 resets them after the copy.
  The alpha test's kills aren't counted; RB_COLOR_MASK 0 draws are, and
  RB_MODECONTROL 5 ignores oDepth. kill_pix_post_early_z keeps a VIZ query's
  draw out of the counts. A draw predicated on a VIZ query was never
  skipped here (see VIZ predication below); vizdet's reports, counters
  reset, each count the predicated draw's 0x400 samples a half. A VIZ query
  clears its id's bit of PA_SC_VIZ_QUERY_STATUS_0 and _1 (ids 32-63 in _1),
  and the bit is set once its draws are through the pipeline: a read right
  after the query sees it clear, one after a 3D idle wait set, unless
  nothing was drawn (`vizstatusdet`). The bit stays until a query of the
  same id runs.
- Interpolation (`pixel`, `centroid`): a set SQ_INTERPOLATOR_CNTL.param_shade
  bit interpolates, a clear one is flat. sc_sample_cntl 0 evaluates smooth
  interpolators at the centroid, 1 at the center, 2 by sampling_pattern
  (bit set center, clear centroid). The centroid is a covered sample, the
  center only at 2x with both covered. PsParamGen is always the center. The
  sample offsets are (1/4, -1/4) and (-1/4, 1/4) at 2x, and (3/8, -3/8),
  (-1/8, -1/8), (1/8, 1/8) and (-3/8, 3/8) at 4x, y down.
- PsParamGen without sc_output_screen_xy (`noxy`, every pixel): xy is
  the pixel's place in its quad, (x & 1, y & 1) as 0.0 or 1.0, for
  triangles of either winding and rectangles, with or without a window
  offset; points also set y's sign bit (-0.0 and -1.0). `pixel_probes`'
  point grids, drawn after its sprite tests, read 32 to 63 instead (open).
- Multisample coverage (`msaa`, every slot): a pixel is drawn when the
  triangle covers one of its samples by the top-left rule, at the offsets
  above. With PA_SC_AA_CONFIG.MAX_SAMPLE_DIST 0 a triangle is also dropped
  from a 2x2 quad when one of its edges has all four of the quad's pixel
  centres outside (the top-left rule deciding centres on the edge), so
  triangles covering only samples toward the quad's outside go missing.
  MSAA_NUM_SAMPLES 2 at 4x samples the centre and (-3/8, 3/8). Without
  PA_SC_AA_CONFIG only the centre is sampled.
- Colour writes (`cwround`, `cwulp`): after the exponent bias (a float32
  scale by 2^bias), unorm channels (8_8_8_8, 2_10_10_10, AS_10_10_10_10's
  colour and GAMMA's 10-bit linear value) clamp to [0, 1], truncate the
  float to 23 fraction bits and store (Q23 (2^n - 1) + 2^22) >> 23; NaN goes
  by its sign, + to 1 and - to 0. GAMMA stores the truncating piecewise
  linear encode of that, and AS_10_10_10_10's 2-bit alpha is the 10-bit
  alpha >> 8. 16_16 and 16_16_16_16 store v 1024 rounded half up and
  clamped, NaN as infinity of its sign. The 16-bit floats round half away
  from zero with no specials (exponent 31 is normal, NaN 0x7FFF or 0xFFFF
  by sign). 7e3 rounds half up, and its AS_16_16_16_16 view truncates the
  16_16_16_16 value into 7e3, alpha the fixed value >> 8.
- Blend constants (`blendk`): 8_8_8_8 and 2_10_10_10 take q = the constant
  written as a 10-bit unorm, and the factor q + (q >> 9) out of 1024 (INV
  1024 minus that); 7e3 the same, shifted left 6 out of 65536.
  16_16_16_16 takes the constant's fixed point value, unclamped, and
  16_16_16_16_FLOAT reads 0.
- Blending (`sprite10`, `blend`): the fixed point formats' blender works on
  10-bit operands. The source is first converted to what the target would
  store (as Colour writes above), and both it and the destination are then
  expanded to 10 bits: 8-bit channels by replication (v << 2 | v >> 6),
  GAMMA's through its decode (g below 64 is g; below 96, 2 g - 64; below
  192, 4 g - 256; else 8 g - 1024; plus that times 2^k >> 10, k the
  segment 0 to 3), 2_10_10_10's 2-bit alpha times 341. AS_10_10_10_10
  blends its source alpha at 10 bits but its destination as the stored 2
  bits times 341. A 10-bit q gives the factor q + (q >> 9) out of 1024
  and its INV 1024 minus that; ONE is 1024, a constant's q its 10-bit
  unorm, SRC_ALPHA_SATURATE's q min(source alpha, 1023 - destination
  alpha), in the alpha channel too. MIN and MAX compare the two products,
  factors applied, unlike Direct3D (`targets1`-`targets3`). The result
  is clamp(sum >> 10, 0, 1023), floored, and is stored truncated: 8 bits
  >> 2, GAMMA by the truncating encode (l below 64 is l; below 128,
  l / 2 + 32; below 512, l / 4 + 64; else l / 8 + 128), 2-bit alpha >> 8.
  Exact on every mode of 8_8_8_8, 8_8_8_8_GAMMA, 2_10_10_10 and
  2_10_10_10_AS_10_10_10_10, and `sprite10`; a host that rounds lands one
  high in most pixels. A GAMMA target resolved into 8_8_8_8 reads
  round(decode(g) 255 / 1023).
- 16-bit blending (`blend`, `blendedge`, `targets1`-`targets4`): 16_16_16_16 blends Q10
  values, the source as fx16 (v 1024 rounded half up, clamped) and the
  destination as stored. The factors are those Q10 values themselves (ONE
  1024, INV 1024 - f, SRC_ALPHA_SATURATE min(source alpha, 1024 -
  destination alpha), constants their fx16, unclamped). ADD and the two
  subtractions floor each product to Q11 ((v f) >> 9), a subtracted product
  negated first, add them and give (r + 1) >> 1; MIN and MAX compare the
  products and floor the chosen one to Q10 ((v f) >> 10). The result clamps
  to 16 bits. 16_16_16_16_FLOAT runs the same blender on the
  halves' bit patterns as int16 (constant factors read 0). 16_16 and
  16_16_FLOAT (`blend1616`) blend red under the colour control and green as
  the alpha lane under the alpha control, the alpha factors reading green
  (the shader's alpha isn't used), red's constant factor RB_BLEND_BLUE and
  green's RB_BLEND_ALPHA. 32_FLOAT
  (`blend32f`) runs it on the word's two 16-bit halves as int16 lanes, the
  low half under the colour control and the high half (its alpha) under the
  alpha control. A colour or alpha factor reads a lane value v (1024 - v for
  INV, min(source alpha, 1024 - destination alpha) for SRC_ALPHA_SATURATE)
  as sign(v) ((|v| & 255) + (|v| >> 8)) << 8, constants as 0, and each
  product wraps to 32 bits before the >> 9. Its subtractions floor the
  difference of the two Q11 floors (((x >> 9) - (y >> 9)) >> 1) instead; 8
  of `blendedge`'s 8,192 subtracted lanes and 2 of `targets4`'s words, all
  exact halves, round up instead (unknown). Its colour mask's red bit writes
  the whole word.
  2_10_10_10_FLOAT_AS_16_16_16_16 uses it too, with the source fx16
  clamped to 32767, the destination's 7e3 value times 1024 and its 2-bit
  alpha a 341 + (a >> 1); colour stores the 7e3 truncation of r / 1024,
  alpha r >> 8 in 0..3. Exact on every `blend` mode and all but 9
  `blendedge` and 2 `targets3` format 12 pixels, MAX of a source with factor
  ONE against a destination term less than 0.5 below it, where the console
  takes the destination term (unknown); `targets2` leaves one
  16_16_16_16_FLOAT pixel.
- 7e3 blending (`blend7e3`, `blend7e3b`, `blendfloatlimits`, `blendedge`,
  `blend`, `blendoverlap`, `targets1`): 2_10_10_10_FLOAT doesn't normalise. An operand is
  exponent b and significand 128 | m (m alone at b 0, counted as b 1). Each
  operand keeps 2 guard bits (truncated) when shifted, is multiplied by its
  factor, and the two combine (+, -, min, max) and floor. The factors are q
  + (q >> 9) out of 1024 for a 10-bit q: 2-bit alphas times 341, constants
  their 10-bit unorm, and SRC_COLOR / DST_COLOR the operand's significand
  shifted left 2, its exponent dropped (INV 1 minus these). The shared
  exponent E depends on the destination factor. Under ZERO, ONE and the INV
  factors, E is the larger of the source's exponent and the destination's
  (the destination's counting only when its factor isn't ZERO, the source's
  even under ZERO) and both operands shift down to E. Under SRC_COLOR,
  SRC_ALPHA, DST_COLOR, DST_ALPHA, CONSTANT_COLOR, CONSTANT_ALPHA and
  SRC_ALPHA_SATURATE, E is
  the source's exponent (0 for a zero source), the source doesn't shift, and
  the destination shifts down by (E - its exponent) mod 8 in red and green
  and not at all in blue. The result wraps modulo 512 at E, shifts down a
  bit per exponent while 256 or more, and stores E << 7 | (r & 127),
  saturating to 0x3FF past exponent 7 and staying r below 128 at exponents
  0 and 1. Alpha blends its 2-bit values a 341 + (a >> 1) with the
  16_16_16_16 blender, constants their 10-bit unorm q + (q >> 9), stored r
  >> 8. Exact on all seven suites.
- Resolve conversions (`rb`): the source is decoded as the target stores it
  and converted to the destination: unorm destinations round half up,
  16_16_16_16 takes round(n 65535 / 1024) of a fixed point n, 16-bit float
  destinations convert as colour writes do (a half to half copy keeps the
  bits, -0 included) and 8_8_8_8 read as uint (number 2) rounds and clamps
  to 0..255.
- Gamma MSAA resolves (`gmexp`): the colour is the encode of the truncated
  mean of the samples' 10-bit linear decodes, decoded again, over 1023; the
  alpha the truncated mean of the 10-bit expansions, cut to 8 bits ((a10 >>
  2) / 255) even into 16-bit formats. Then the exponent bias, then the
  destination's conversion, which into 8 bits truncates the float to 16-19
  fraction bits before rounding half up.
- Alpha test (`alpharef`, `arulp`): oC0.a against RB_ALPHA_REF as exact
  float32, denormals kept, +0 equal to -0, and NaN on either side passing
  only NOTEQUAL and ALWAYS. When both have the sign bit set (-0 too) and
  differ, the alpha counts as the smaller. Alpha to mask's offset index is
  (x & 1) + 2 (y & 1).
- Depth planes (`zplane1`, `zplane2`, `zoffset2`, `zfine`), in units of
  2^-28: each 2x2 quad takes the exact plane value at its centre, held to 26
  significant bits and taken strictly below (one step down when exact), and
  its pixels add or subtract the half slopes A / 2 and B / 2 (plus at odd x
  and odd y). Both halves round half away from zero to 15 significant bits
  of the larger one; the centre uses the exact slopes. Every pixel of
  `zplane1`, 99.93% of `zplane2`, 98.2% of `zfine` and 93.0% of `zoffset2`.
  A fixed quarter unit instead of 26 bits fits `zfine` 45%. The misses are
  whole quads one output step off, with centres up to 2 steps of 2^-25
  relative below this; rounding the products to 27 bits halves `zfine`'s
  misses but adds to `zoffset2`'s (open). `zscan` reads the centres to
  2^-36 at z in [2^-10, 2^-9) (where 26 bits is 2^-35): they lie in
  [-2, +1) 2^-36 of the exact centre, are exact when it falls on 2^-36, and
  are no monotone function of it. The 26-bit floor fits 12% of its pixels,
  a floor to 2^-36 54%, and the best fit, 74%, a value per 4x4-quad tile
  floored to 2^-35 at the tile's corner plus the step to the quad rounded
  to 2^-36; the misses repeat every 4 quads in x (open; settled by planes
  sloped in x or y alone, placed at each quad offset of a tile and scanned
  at 2^-37, which separate a tile reference from stepping across quads).
- Sample depth (`zplane3`, every sample of a plane sloped 32769 and 4097
  units a pixel): at 2x and 4x each sample stores floor(z + A ox + B oy),
  z the pixel's value by the rule above and (ox, oy) the sample's offset.
  The Resolve's sample_select s reads offsets (-1/4, 1/4) and (1/4, -1/4)
  at 2x, (-1/8, -1/8), (1/8, 1/8), (-3/8, 3/8) and (3/8, -3/8) at 4x: the
  Interpolation samples in the order 1, 0 and 1, 2, 3, 0. How A ox + B oy
  rounds on other slopes is open.
- Depth conversion (`depthstencil`, every case): D24S8 from interpolated Z
  takes Z = floor(z 2^28) and stores (Z - (Z >> 24) + 8) >> 4, clamped to
  [0, 2^24 - 1]; from oDepth, round(z (2^24 - 1)) with z clamped to [0, 1].
  D24FS8 stores 20e4 (exponent bias 15, 20 mantissa bits, denormals in units
  of 2^-34) rounded half up from the float's bits, clamped to [0, 2) and
  negatives to 0.
- Polygon offset (`depthstencil`, `depthbias`, `depthslope`, `zdepth`,
  `zoffset2`): the front offset applies to front faces only, the back offset
  to back faces. The constant O reduces mod 16, a positive one into [-8, 8),
  a negative one into [-16, 0) (16 acts as 0, 8 as -8, -32 as -16); z + O
  is floored to 27 significant bits, wraps mod 16 into [-8, 8), clamps to
  [0, 1] and converts as above (all but one of 1686 cases: z 0.5 with O
  -(1 + 2^-23) 2^-24 stores 0x7FFFFE, the rule 0x7FFFFF). The scale S adds
  S / 16 max(|A|, |B|), A and B the depth slopes per pixel, a negative S
  subtracting it (every plane and scale of `zoffset2`, to the plane rule's
  rounding). oDepth takes no offset.
- NaN depth (`depthnan`): an oDepth NaN goes by its sign, quiet or
  signaling, from a constant or a fetch, through a select or MAX: + stores
  1.0 (0xFFFFFF in D24S8, 0xF00000 in D24FS8), - stores 0. A 32_FLOAT
  fetch keeps the NaN's payload (0x7FC00001 stays 0x7FC00001).
- Depth resolves (`zresolve2`, every word): a Resolve of D24S8 or D24FS8
  copies the stored words (depth << 8 | stencil) unconverted, raw or
  converting, into every 32bpp destination format and number format, and
  raw into 64bpp ones as 32bpp tiles. A converting Resolve to 16_16_16_16
  or 16_16_16_16_FLOAT reads source pixels 2k and 2k + 1 of a row as one
  64bpp pixel k (dwords 0 and 1) and writes it, still unconverted, to
  destination x = (k & 1) | ((k & ~1) << 1) of the 64bpp tiled layout;
  the destination pixels with x & 2 set are left as they were.
- Hierarchical depth (`hiz1`-`hiz5`): RB_HIZCONTROL bit 0 writes the
  buffer, bit 1 tests it, bit 4 makes the test greater-than; bits above 17
  move it. The test ignores the depth compare, so it rejects ALWAYS draws,
  and a pixel it rejects skips its stencil ops; a buffer left stale by
  draws with 0 rejects pixels the depth test would pass. Its blocks are 4x4
  samples, written only where a draw covers a whole block, and indexed by
  RB_SURFACE_INFO's hiz_pitch: 0 rejects nothing, less than the width
  aliases blocks. Which blocks a draw leaves written depends on its shape
  and order: at 1x a draw within rows 0-15 leaves none, the same draw in
  rows 16-31 all, and x < 20 over every row only rows 0-15.
- Hierarchical depth clears and compares (`hiz9b`, `hiz9e`): a clearing
  Resolve with RB_HIZCONTROL bit 0 sets every block to RB_HIZ_CLEAR's bits
  0-10 when it copies a colour target (copy source 0-3, raw or converting);
  one copying depth (source 4) leaves the buffer as it was. A draw with bit
  0 sets each block it touches to the top 11 bits of the farthest depth the
  block holds after it. The less-than test rejects a 2x2 quad whose nearest
  depth is at least (S + 1) / 2048, S the block's 11 bits, so 0x7FF never
  rejects; greater-than rejects one whose farthest depth is below the 20e4
  value of S - 1. The buffer keeps its blocks across Resolves, tests and
  titles; only a reboot sets them far.
- Hierarchical depth addresses (`hiz9c`): blocks are 4x4 samples in 16x16
  sample tiles, and tile (tx, ty) is stored at (ty floor(P / 16) + tx) xor
  (ty & 1), P hiz_pitch, doubled at 4x. A hiz_pitch below 16 folds every
  tile row onto the first; one below the width wraps rows into the next.
- Hierarchical depth writes (`hiz9a`): 0x3 draws starting in tile row 0 at
  x 0 leave the top 8 rows of tiles 0-3 as they were, unless a test-only
  draw over two or more tiles, or another 0x3 draw over the tile row below,
  follows. 0x1 draws write every block they touch.
- VIZ predication (`hiz9d`): a draw predicated on a VIZ query is skipped
  when the hierarchical test rejected every quad of the query's draws (the
  per-pixel depth test doesn't count), once the result is back: 21 draws
  after the query it was, 4 after it wasn't. `queries` occludes by depth
  NEVER, so it never saw a skip.
- Hierarchical stencil (`hiz6`, `hiz7`): bit 2 writes it, bit 3 tests it.
  A draw with bit 2 records per 4x4-sample block whether the stencil it
  leaves (after write masks and failed tests, or untouched) equals bits
  8-15; with bit 5 clear the test then culls the blocks that did, set the
  ones that didn't. Bits 6 and 7 change nothing, nor does the testing
  draw's own compare or reference. A clearing Resolve with bit 2 makes
  every block pass; one without leaves them. Titles pair them, as Halo 3's
  0x4035 marking pass then 0x4038 and 0x403d at stencil EQUAL 0x40.
- EDRAM reinterpretation (`reinterp1`-`reinterp3`): a raw Resolve copies
  the bits whatever the view's format; every 32bpp color view, and D24S8
  and D24FS8, copy the same words. A tile is 80 x 16 32bpp sample slots, in
  which pixel (x, y) sample s sits at (x, y) at 1x, at (4 (x >> 2) + (x & 1)
  + 2 s, 4 (y >> 1) + (y & 1) + 2 ((x >> 1) & 1)) at 2x and at (4 (x >> 1)
  + (x & 1) + 2 (s & 1), 4 (y >> 1) + (y & 1) + 2 (s >> 1)) at 4x; tiles go
  row-major, pitch / 80 of them a row, twice that at 4x. A 64bpp pixel takes
  its slot in a pair of tiles: dword 1 in the first, dword 0 16 slots on
  (mod 80) in the second. A depth view swaps the halves of each tile row,
  slot x for x +- 40. Its depth test takes the word as depth << 8 |
  stencil, unorm24 for D24S8 and 20e4 for D24FS8, and compares them as
  integers (0.5 is 0x800000 and 0xE00000). A converting read decodes
  whatever bits are there as the view's format. PA_SC_AA_MASK is a sample
  mask for each pixel of a 2x2 quad: bit 4 ((x & 1) + 2 (y & 1)) + s
  enables sample s, so at 1x only bits 0, 4, 8 and 12 count (`aamask`).
- Per-draw state (`tuples1`-`tuples3`): a draw repeated with the same
  vertices passes a depth EQUAL test on every sample it repeats and nowhere
  else, as titles' depth prepasses rely on (D24FS8, 2x).
