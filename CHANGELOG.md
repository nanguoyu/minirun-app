# Changelog

## 0.8.10 (2027010201), 2027-01-02

- **Qwen4 MTP decode regression fix**: Reverts the 1-layer GPU hit-chain in `Qwen4NativeMTP` introduced in `0.8.9` after physical iPad mini (`A20 Pro`) and iPhone 16 Pro traces showed slower `mtpDraft` timings on held slab pools due to unconditional miss retries, serialized `eval(nextCache.arrays)`, and indirect `lm_head` dispatch. Restores the faster 2-CB direct-dispatch path with overlapped `eval(nextCache.arrays)` while keeping `0.8.9`'s `held = 97` iPad dial-residency fix, leaky-bucket `AdaptiveWindow`, and single-read `K = 3, 4` dense verify kernels intact.
- **Prefix-map safe test suite and Xcode compilation caching**: Replaces hardcoded `#filePath` assumptions across tests with `TestSourceLocation` and enables compilation caching in public CI workflows for faster clean builds.

## 0.8.9 (2027010102), 2027-01-01

- **Single-read `K = 3, 4` Qwen4 verify kernels and leaky-bucket hit-chain window**: Widens 5/6/8-bit `q4n_rows_t` loads to `limit = 4` and adds threadgroup-staged `*_1r` kernels for 3/4-bit `T >= 3` (`0` bit diffs, eliminating the `1.627 GB` `layerDense` DRAM double-read on `K = 3, 4` verify passes; MacBook `oQ3e-5/6b` `T = 3, 4` `-13.0%` to `-16.3%`, M1 Max `4r` active GPU `-3.7%`, `MTP d = 3` `48.54-49.02 tok/s`). Replaces `AdaptiveWindow`'s 80-layer single-probe lockout with a leaky-bucket miss score and stepped coprime cooldowns so high-hit iPad and Mac bursts never false-lock while low-hit iPhone workloads stay >95% bypassed.
- **Single-CB `Qwen4NativeMTP` hit-chain and `mtpChoice` residency accounting**: Runs all-hit `Qwen4NativeMTP` `run` and `runMultiRow` steps in a single command buffer without mid-layer CPU waits (`0` bit diffs, M1 Max warm `mtpDraft` `-8.5%` to `-10.8%`), and fixes `Qwen4DialLadder.mtpChoice` `onGPU` residency double-counting of CPU-only reserves (recovering `held = 97` on 12 GB iPad mini under the `8.59 GB` GPU ceiling while keeping 8 GB iPhones `mlock`-safe).
- **DeepSeek V4 Flash 0731 catalog update and `6.38 MB` in-place update**: Updates bundled `deepseek-v4-flash` to `44467e2442de` (`630` files with `config.json` and `tokenizer.json`), stops single-model resolution from caching unresolved bundled entries as live, and retains `37bfd0311d68` (`628` files) so existing verified copies immediately offer a `6.38 MB` (4-file) incremental update carrying forward all `577` payload files (`166.89 GB`).
- **Verification error surfacing, APFS preflight, and multi-hundred-GB iPadOS resilience**: Fixes `ModelPagePresentation.resolvedNotice` shadowing check-failure banners, `Copy Details`, and `Download Again` on `.needsCheck` while preventing stacked notices during active transfers; refuses volumes without persistent file IDs (exFAT/FAT32) upfront before downloading and reports APFS requirements clearly; separates symlinks, hard links, and mid-pass drive disconnects from damaged-download errors; keeps screens awake during foreground verification with `GraceWindowVerificationWork` fallback and wake-remount resume fixes; persists `DownloadVerificationProof` for App Sandbox relaunch replay with Darwin root-symlink canonicalization; and preserves checkpoints across partial re-hashes and `.DS_Store` directory touches.

## 0.8.8 (2027010101), 2027-01-01

- **Mobile `EXPB` reader concurrency and QoS**: Restores mobile v2 `EXPB` default concurrent readers from `8` to `4` with `.userInitiated` reader QoS (`Qwen4ExpertStore.defaultReaderQoS`), preventing 6-core mobile CPU/NAND oversubscription and scheduler starvation while preserving macOS `8-16` `.userInteractive` readers and explicit `queueDepth` overrides. Eliminates `568-1,198 ms` background scheduler stalls on iPad mini and iPhone 16 Pro and restores iPhone prefill (`3.70-3.71 s`) and decode per-miss read latency (`2.77 ms/miss`).
- **Safe iOS `mlock` wired ceiling on 8 GB iPhones**: Bounds `mlock`-wired clean-mapped residency (`entry + dirty + mapped`) under `deviceBytes * 3/4` in `Qwen4HeldExpertRule`, restoring `held = 36` (`mlock 4.13 GB`, zero `EAGAIN`, `79.5-81.2 MB` peak compressed) on 8 GB iPhone 16 Pro while leaving 12 GB iPad mini (`held = 94`) and Macs unchanged.
- **Adaptive low-hit-rate GPU hit-chain bypass**: Adds a lossless low-hit-rate bypass cooldown and rotating periodic single-layer probe (`defaultBypassMissThreshold = 20`, `defaultBypassCooldownLayers = 80`) to `Qwen4NativeHitChain.AdaptiveWindow`, `Qwen4NativePassVerify`, and `Qwen4NativePass` (`0` bit diffs, `walkGaps` telemetry preserved). Cuts iPhone 16 Pro steady-state `launchSeconds` (`40.1-77.0 -> 16.9-20.1 ms`), beats `0.8.4` on steady-state pass time (`346.2 vs 368.1 ms`), `nativeLayerGPU` (`138.1 vs 147.7 ms`), and end-to-end turn time (`9.41 vs 10.56 s`), and keeps iPad mini at `21.4-21.8 tok/s` (`+30%` to `+32.5%` vs `0.8.6`) and M1 Max hit-chain counts unchanged.

## 0.8.7 (2026123101), 2026-12-31

- **Cross-platform 3-bit Qwen4 (`oQ3e-mtp` and `IQ3_XXS`) speedups and Apple9/Apple10 FP16 kernels**:
  - **Automatic Apple9/Apple10 FP16 expert kernels**: Enables dual-issue FP32+FP16 (`Apple9`: A18 Pro, M4) and pure FP16 `half2` (`Apple10`: A20 Pro, M5) 3-bit, 4-bit, and 8-bit expert kernels with exact power-of-two activation scaling and float64 rounding parity while keeping Apple7/Apple8 on FP32.
  - **GPU hit-chain execution**: Mirrors the SLRU expert slab slot table into a shared Metal buffer and chains consecutive 100%-hit layers in a single command buffer without host `waitUntilCompleted()` drains (M1 Max `oQ3e-mtp` `d=0` command buffers `-53.7%`, sync bubble `-39.6%`, `+7.7%` to `+8.1%` throughput; `ov=1 + F_NOCACHE` `MTP d=3` host waits `-46%`, exact 0-bit-diff parity).
  - **Compact MTP draft head, fused greedy output head, and PLE caches**: Adds an indirect-indexed adaptive compact draft vocabulary (`<= 36,864` IDs, `144 KiB`, zero weight copies, full `248,320`-row `lm_head` retained for verification with 100% greedy token parity), greedy-only `FC_WRITE_LOGITS = false` + 6-bit wide `uint16_t` `lm_head`, bounded `4 MiB` n-gram and `1 MiB` embedding LRU caches, and multi-row PLE weight hoisting (M1 Max `oQ3e-mtp` `MTP d=3` draft time `-21.8%` to `-36.1%`, throughput `+3.0%` to `+5.4%` gated / `+10.9%` to `+14.3%` ungated).
  - **Deduplicated multi-row verify experts, 5/6-bit dense wide loads, and zero-alloc hot path**: Splits verify routed gate/up into zero-barrier overlapping singleton and compacted 2-token pair pipelines with compacted multi-row down projection, alignment-guarded (`FC_ALIGNED`) pure 32-bit `uint16_t` 5/6-bit dense loads, `sharedAct` hoisting in `Is == 512` verify combine, and zero-allocation `setEntries` / RoPE updates (M1 Max `oQ3e-mtp` `nativeLayerGPU` median `-10.1%`, `d=0` `+5.7%`, `64/64` exact parity).
  - **3-bit GGML (`IQ3_XXS`) threadgroup LUT, predictive iOS poll, and multi-turn KV growth**: Moves `ggml_matvec_dedup_iq3_xxs` LUTs to threadgroup memory (`-20.0%` / `1.25x` microbench, `0` bit diffs), replaces per-layer iOS router-wait semaphores with 6-bucket predictive sleep-then-poll, reuses grown QSA/MTP KV buffers across multi-turn chats without re-prefill, and scopes iOS slab `mlock` to foreground sessions (immediate unwiring on background or memory pressure).
- **Native Qwen4 decode default-on and cross-device memory/I/O tuning**:
  - Defaults `Decode with native kernels (Qwen4)` to on for fresh installs.
  - Prices full unheld model footprint (`routedExpertBytes + nonExpertModelBytes > physicalMemory * 3/4`) so 16 GB Macs running `oQ3e-mtp` enable `F_NOCACHE`, `UBCVictimCache`, and `ov=1`.
  - Separates Jetsam dirty headroom from physical RAM `3/4` headroom, raising 8 GB iPhone `5.80 GB` `oQ3e-mtp` held experts from `36` to `47` per layer without exceeding Jetsam or physical limits.
  - Scales un-overridden v2 `EXPB` expert I/O readers to `8` on iOS/iPadOS and `min(16, max(8, activeProcessorCount))` on macOS.
- **macOS 26 inspector fit and Memory Dial `Minimum` alignment fixes**:
  - Adds `MacFlexibleColumnWidthLayout` to `ConversationView` so opening the macOS 26 inspector at standard window widths (`960 pt`) keeps all columns and controls inside the frame without overflowing.
  - Stops adding unused `floorStreamBytes` to clean-mapped Qwen4 containers (`oQ3e-mtp`, `oQ4e-mtp`) that already run `.layerDenseAndHead` at `minimum`, and clamps the Memory Dial slider's left stop to the reachable `Minimum` preset so the thumb cannot travel left of the `Minimum` tick.

## 0.8.6 (2026123004), 2026-12-30

- Faster native 3-bit **Qwen4 35B-A3B (`oQ3e-mtp`)** Metal kernels: upgrades
  3-bit single-row decode and multi-row verify kernels (`Qwen4NativeLayerKernels`
  and `Qwen4NativeLayerRowsKernels`) to `PACKS = 2` (`block_size = 512`) wide
  `uint16_t` loads with exact power-of-two pre-scaling and branchless aligned
  `uint32_t` MMA tile loads, making 3-bit expert kernels `19.8%-23.8%` faster
  (now faster than 4-bit on Apple GPU) and speeding up M1 Max `MTP d=3` GPU
  active time by `-7.34%` (`+6.34%` median `tok/s`, `58.32 -> 62.02 tok/s`)
  with float64 rounding parity (`1.300e-6` vs `1.351e-6`) and `0` fallback steps.
- Model picker precision subtitles, Live Activity progress ring, and download
  ETA fixes: Chat Settings, Default Model, and New Chat menus now render two-line
  model + precision rows across iOS, iPadOS, and macOS so same-model precision
  variants stay distinct; iOS Live Activity download progress tracks the active
  phase (`fetched / total`, `checked / total`) scaled to `10,000` units instead
  of halving the ring; model detail headers keep the published total size during
  active downloads; `DownloadManager` ETA excludes already-downloaded `inFlight`
  bytes.
- macOS window resize and iOS accessibility notice layout fixes: replaces
  `MRNotice`'s zero-width vertical text explosion with `NoticeWrappingTextLayout`
  and `MRNoticeRowLayout` (wrapping long action titles cleanly at iOS
  Accessibility Dynamic Type sizes too), and configures `Minirun`'s main macOS
  `Window` with `.windowResizability(.contentMinSize)` and flexible tiling layout
  so resizing never pushes sidebar rows over the traffic lights or clips the
  `Settings` footer and `Message` composer.

## 0.8.5 (2026123003), 2026-12-30

- Native 3-bit **Qwen4 35B-A3B (`oQ3e-mtp`, 30.0 GB)** support: adds native
  3/5/6-bit and mixed-projection Metal kernels, mixed-bit expert slab staging
  (`4-bit` `mtp00` draft head alongside `3-bit` decoder layers), exact
  speculative rejection sampling for `temperature > 0` MTP generation, and
  first-class catalog/runtime integration. Measured on iPhone 16 Pro (8 GB,
  `3.48 GB` Balanced): `6.65-7.38 tok/s`, `88.9%` MTP draft acceptance
  (`2.64 tok/main-pass`), `2.38 GB` peak footprint, `74-82 MB` compressed pages.
- Option A model naming and catalog upgrade fixes: model rows and detail pages
  display clean base names with precision tags beside file size; upgrading over
  an earlier catalog cache automatically promotes newly recognized Hugging Face
  repositories and filters retired `1017` descriptors from fresh download offers.
- iOS GGML working-set `1/4` process-limit margin and reply-scoped `mlock`:
  caps `Qwen4GGMLMemoryPlan` and `DeepSeekV41GGMLMemoryPlan` total working set
  at `min(processLimit, physicalMemory) * 3/4 - entryFootprint` under OS
  process limits and wires streamed expert slabs only during active replies
  (unwiring immediately on completion, cancellation, error, or memory pressure).
- Storage, deletion, and continuation fixes: supports removing directly-registered
  artifact roots with bookmark retirement, resuming custom-named and
  Finder-deduplicated incomplete copies in place, preserving true release names
  on retained DeepSeek V4.1 `1017` / original copies while keeping `1214`
  downloadable, and tapping iOS `MRNotice` for `Copy Details`.
- OpenAI Local Server L2 disk prefix cache alignment fix: decouples `.q4prefix`
  alignment (`256`-token fixed grid) from single-pass and budget-chunked
  `passTokens`, adds zero-GPU-allocation pre-ladder snapshot validation and
  self-healing, and adds monotonic pre-model convergence on rung/headroom shifts.
- DeepSeek V4.1 held-session reuse fix and `Apps/Minirun/DESIGN.md`
  consolidation (`247 <= 400` lines, preserving §12 verbatim).

## 0.8.0 (2026122901), 2026-12-29

- Ultra-low-bit GSQ-RCO models (native Metal GGML superblock runtime): adds
  **Qwen4 35B-A3B (3-bit)** (`IQ3_XXS` + `Q8_0` n-gram table + `mtp00`, 37.5 GB)
  and **DeepSeek V4.1 Flash (2-bit)** (`IQ1_M` + Engram `IQ4_NL`, 233 GB) as
  verbatim GGUF-in-container models with zero re-quantization. Includes custom Metal superblock kernels,
  hit-before-miss SLRU expert overlap, concurrent command encoding, pre-attention
  speculative expert staging, CED prefill acceleration, GPU gap filler on macOS,
  and reply-scoped expert slab wiring at large budgets (`0 B` idle, automatic
  release on memory pressure). On M1 Max: Qwen4 3-bit reaches up to `~23.9 tok/s`
  at `4 GB` streaming and `~69+ tok/s` full-residency; DeepSeek V4.1 Flash 2-bit
  holds `~8.0 tok/s` steady from the very first reply at `32 GB` and
  `~4.2-4.9 tok/s` at `14.5 GB`.
- DeepSeek V4.1 Flash (4-bit) updated to 1214, plus bit-width model names:
  the bundled 4-bit DeepSeek V4.1 Flash catalogue entry moves to DeepSeek's
  `1214` release (`3b745e9f`), while retaining verified `1017` and `original`
  copies so existing drives keep chatting and incomplete earlier downloads
  finish from their own release. Every model name now explicitly states its
  bit width (`(4-bit)`, `(3-bit)`, `(2-bit)`, `(8-bit)`).
- OpenAI Local Server `tool_calls` streaming and non-streaming support:
  `MinirunServer` and `minirun-serve` now accept `tools`, `tool_choice`, and
  `role: "tool"` messages for Qwen4 (`<tool_call>` XML) and DeepSeek V4.1
  (DSML), streaming incremental `delta.tool_calls` chunks and
  `finish_reason: "tool_calls"` over `/v1/chat/completions`.
- Damaged-file download recovery fix: adopted folders now digest metadata as
  well as payload files during closing verification, and Download Again /
  repair fetches only the exact corrupted files instead of looping on
  size-adopted files.

## 0.7.5 (2026122601), 2026-12-26

- Local OpenAI-compatible API server on macOS: Settings -> General -> Local
  Server starts a loopback-only HTTP server (`/v1/models`,
  `/v1/chat/completions` with streaming SSE and non-streaming responses),
  backed by the new `MinirunServer` library and `minirun-serve` CLI. Includes
  prefix KV cache reuse across turns, a Keychain-stored Bearer API key,
  single-run arbitration with the chat UI, and App Nap / memory-pressure
  guards (macOS only; zero iOS footprint).
- DeepSeek V4.1 Flash streamed decode speedups (0 bit differences, 0 B budget
  overshoot): slab `queueDepth = 16`, hit-before-miss expert overlap with
  prefill SLRU seeding, native GPU `lm_head` + argmax, `.reuse` compressed
  gather skip, GPU radix Top-512 indexer, pre-attention speculative expert
  staging (`-43.3 ms/tok`), head-tiled matrix-unit decode MLA (`-48.9 ms/pass`),
  stepped KV cache tiers (`8K -> 1M`, `-931.7 MB` initial KV at 1M) with
  on-demand slab shedding, capability-scaled UBC victim ghost ring
  (`32 -> 96`), vectorized MXFP4 and Block-FP8 `wo_a` kernels (`4.6x-4.9x`
  `wo_a`), incremental streaming miss dispatch with coalesced command buffers,
  CED prefill layer skip with Engram deduplication, and explicit MLX array
  finalizer refcount release (`15 GB` M1 Max steady `~0.382-0.395 s/tok`,
  `32-36 GB` `~0.356-0.358 s/tok`).
- DeepSeek V4.1 Flash full-residency fast paths (triggered automatically by
  runtime capacity `perLayerSlab == totalExperts`, `0 B` overhead on streamed
  budgets): single-CB GPU-indirect MoE (`1` CB and `1` host wait per decode
  pass), `K = 2..6` single-CB multi-row verify with shared `SAMDrafter` and
  exact 5-state partial-rejection rollback, and surplus-gated (`>= 10 GB`)
  single-CB `DSpark` (`mtp00..02`) speculative drafting with hybrid
  `SAM -> DSpark -> verify` (`0` token ID differences vs `K = 1` greedy).
- Markdown tables and O(N) streaming replies: added GitHub-Flavored Markdown
  table rendering and rich reply blocks, replaced per-chunk full-reply
  re-parsing with incremental `O(N)` streaming Markdown (`64.8x` faster over
  1,500 tokens, `~520x` lower streaming Markdown footprint delta), and bounded
  run-trace and telemetry buffering for long replies on iPhone and iPad.
- Qwen4 opt-in quantized KV cache and polish: added a Chat Settings KV cache
  precision picker (`BF16` default unchanged, opt-in `Q8` / `Q4` QSA KV cache),
  `.userInteractive` QoS on the Metal walk thread, and post-prefill SLRU
  held-slab seeding.

## 0.7.4 (2026121701), 2026-12-17

- DeepSeek V4.1 Flash native Metal layer chain enabled by default: decode now
  runs the full 40-block native Metal layer chain by default with clean-mapped
  Block-FP8 `attn.wo_a` on both pinned and streamed blocks (eliminating the
  `2.68 GB` dirty BF16 copy and expanding the per-layer expert cache from 9 to
  11 slots at 15 GB Balanced), alongside calibrated transient execution memory
  and UBC victim-cache thresholds.
- Native packed DeepSeek V4.1 KV caches and full 1M context on 8 GB iPhone:
  sliding window (`528 B/row`), compressed KV (`288 B/row`), and blocked index
  keys (`68 B/row`) now stay in their native packed FP8/FP4 layouts with
  bit-exact direct-read Metal kernels and zero bit differences. Long-context KV
  memory drops `3.45x-3.59x` (`32K: 110.1 -> 31.9 MB`, `128K: 424.7 -> 119.4 MB`,
  `1M: 3.36 GB -> 936 MB`), lifting floor context ceilings `3x` and enabling the
  full `1,048,576`-position checkpoint on 5.0 GB and 8 GB iPhone budgets.
- Append-only incremental DeepSeek V4.1 session checkpoints: multi-turn and
  per-pass (iOS/iPadOS) session snapshots now append self-verifying `MRV41SD`
  delta frames inside the same `.v41session` file with sparse window-slot
  updates, automatic compaction, and crash-safe recovery. Single-token
  `.everyPass` writes drop from `43.7 MB / 166.7 MB` to `54-68 KB`
  (`783x-2,507x` less SSD write, `26x-75x` faster), and 512-token multi-turn
  appends write `~3.2 MB` regardless of context length.
- O(1) long-context Qwen4 QSA prefill, decode, and verify: chunked indexer
  scoring (`16,384`-group chunks) and union-gathered sparse K/V tiling eliminate
  the `1.61 GB` 256K / `10.94 GB` 1M QSA prefill transient spike (`<= 58.7 MB`
  at all lengths up to 1M) and bound MLX decode/verify transient memory
  (`12.9x-130x` smaller at 262K), expanding 12 GB iPad mini context past 256K
  and reaching full 1M on 32 GiB Macs.
- Long-prefill reliability fix: fixed a Metal kernel library invalidation race
  on long DeepSeek V4.1 prefills by padding tile argument arrays to a constant
  minimum width.

## 0.7.3 (2026121601), 2026-12-16

- Native Metal Qwen4 decode, verify, and drafting: Qwen4 now runs its full
  decoding loop on Minirun's native Metal kernels, including single-row routed
  experts, read-once multi-row verification (expanded up to 8 rows with opt-in
  Apple10 Metal 4 NAX dense projections), fused native final mixer with
  `lm_head` and GPU `argMax`, native Metal MTP drafting, native GDN ping-pong
  GPU state, native embedding and per-layer embeddings (PLE), and native Metal
  QSA indexer scoring with top-512 sparse attention past 2,051 tokens without
  falling back to MLX.
- Metal driver and cold-open efficiency: untracked buffers with explicit
  barriers and events, concurrent compute encoders, queue-only static
  `MTLResidencySet`, persistent `MTLBinaryArchive` pipeline cache, load-time
  native kernel precompilation, and parallel `F_RDADVISE` cold `mlock`.
- Lossless suffix drafting (`SAM-Decoding`): added a zero-parameter Suffix
  Automaton drafter to Qwen4 speculative decoding, cutting draft overhead on
  repetitive editing, code, and configuration turns with zero extra GPU memory
  and identical output tokens.
- Higher held-expert capacity and faster I/O on iPhone and iPad: clean
  file-backed `mmap` for dense, head, and MTP weights frees budget for more
  held experts; Balanced share is unlocked for the held pool on iPad; native
  decode reservation is trimmed on iPhone; GPU residency headroom accounting
  prevents working-set crashes on 12 GB iPads; Dual-FD selective UBC victim
  caching accelerates warm expert misses on v2 bundles (`EXPB`); and
  hit-while-miss expert overlap defaults on for iOS and iPadOS while removing
  the superseded Qwen4 prefetch switch.
- Platform reliability and telemetry: iOS background download continuation,
  macOS App Nap activity guard during generation, iOS idle-timer and background
  GPU drain handling, raised `RLIMIT_NOFILE` with an LRU file-descriptor cap,
  fixed multi-turn held-pool resize accounting, and richer run-record telemetry
  (native pass GPU timings, UBC victim cache hits, walk gaps, and Metal GPU
  family capabilities).

## 0.7.2 (2026121105), 2026-12-11

- Interface: the chat page fits the screen at every accessibility text size,
  with the status line wrapping and Send, Stop and the thinking control growing
  with the text; Instruments on a reply that kept no figures says so; a chat
  restored at launch reads as loading until its model is known, never as
  unusable; Settings pages opened directly on an iPad have one title; the
  Instruments button breathes while a reply is written; on the Mac the
  inspector runs the window's full height with Share and its tabs in its own
  title bar; and an update's progress moves steadily, with two decimals, and a
  paused update continues where it stopped.

- Qwen4 35B-A3B now publishes container v2 (`EXPB` co-located expert bundles,
  pinned at `6426c575` on `nanguoyu/Qwen4-35B-A3B-oQ4e-mtp-minirun`), cutting
  per-expert storage reads from 3 separate tiles to 1 contiguous read while
  keeping full backward compatibility with earlier v1 copies.
- Faster Qwen4 decode and prefill with lower physical memory use: zero-copy
  stacked expert operands, merged QKV and gate-up projections, custom Metal
  kernels for register-resident Gated DeltaNet recurrence, grouped RMSNorm, and
  partial RoPE with SDPA, scan-resistant Segmented LRU (SLRU) held-expert
  caching, inter-layer `asyncEval` pipelining, GPU `argMax` with deferred host
  logits, `F_NOCACHE` expert reads on iOS, clean file-backed `mmap` for pinned
  dense weights on internal storage, and memory-locked held pools sized to leave
  a quarter of device memory on iPhone and iPad.
- Draft ahead (Qwen4 MTP) is now a per-chat switch in Chat Settings, on by
  default for new chats, and in-app development switches live in
  Settings -> Development.
- Unified Chats interface: Chats is the single home screen with Models in
  Settings, a thinking-level slider (Off, Low, High, Extra High) in the composer
  with collapsed reasoning above replies, an iPad swipe-anywhere sidebar on
  compact widths, dark-mode composer contrast and calm stop-ring animation,
  responsive Stop handling when Instruments is open, and automatic Instruments
  presentation when a reply finishes or stops (configurable in General) with
  Share Run Record in its bar.
- Download and update reliability: existing earlier Qwen4 copies can chat as-is
  or update in place, interrupted updates resume cleanly, and a fresh download
  can be started even when a previous saved download cannot resume.

## 0.7.1 (2026120603), 2026-12-06

- Qwen4 Floor now issues up to four concurrent stream reads inside the stated
  read-ahead bound (`0.45 s` a token vs `0.63 s` on M1 Max with the file cache
  dropped).
- Qwen4 adds an elastic held-expert pool sized from remaining budget after
  fixed context and pass terms without reducing maximum conversation length. It
  is off by default on Mac and on by default on iOS and iPadOS with a switch in
  Settings -> Minirun -> Development; on a 12 GB iPad mini at `11.60 GB` it cuts
  expert reads from `566 MB` to `69 MB` a token and brings steady-state decode
  from `0.18 s` to `0.125 s` a token.
- Instruments fixes: every slice of *Where the time went* is named on Qwen4 and
  DeepSeek V4.1 Flash, Qwen4 live layer progress and data flow update during
  runs, and the keyboard dismisses when a sheet opens.

## 0.7 (2026120508), 2026-12-06

- DeepSeek V4.1 Flash is now DeepSeek's 1017 release, a minor update with new
  weights. Downloading it gets the 1017 container
  (`nanguoyu/DeepSeek-V4.1-Flash-1017-minirun`, 517 GB). A container of the
  original release you already have stays verified and keeps chatting, and
  nothing is downloaded again. On a MacBook Pro (M1 Pro, 32 GB), 1017 answers
  at the 3.41 GB floor with the same tokens DeepSeek's own code gives, at
  about 6.3 seconds a token. From an external NVMe drive it answers at about
  22 seconds a token on an iPhone 16 Pro at its default 3.40 GB, and at about
  17 seconds a token on an iPad mini (A20 Pro) at Balanced, 6.73 GB.
- Qwen4 35B-A3B is a new chat model on Mac, iPhone and iPad
  (`nanguoyu/Qwen4-35B-A3B-oQ4e-mtp-minirun`, 34.4 GB), small enough to keep
  on an iPhone's or iPad's own storage. On a MacBook Pro (M1 Pro, 32 GB) a new
  chat starts at Balanced, 4.40 GB, and answers at about 0.3 seconds a token
  with the same tokens the publisher's own code gives. On an iPhone 16 Pro,
  from the phone's own storage, it answers at about 0.55 seconds a token at
  3.48 GB. A later message carries on from the conversation instead of
  reading it again. Thinking is a switch in Chat settings, off by default.
- DeepSeek V4.1 Flash and Qwen4 read their next weights while the current
  ones compute. On an M1 Max a V4.1 pass at the floor takes about 2.1 seconds
  where it took 3.2, and a Qwen4 token at Floor 0.40 seconds where it took
  0.88.
- How long a reply and a conversation can run now follows from the chat's
  memory budget for DeepSeek V4.1 Flash, Kimi K3 and DeepSeek V4 Flash, up to
  the model's own position limit, instead of fixed counts. A long first
  message to V4.1 reads each block's experts once: a 759-token message read
  177 GB where it read 2.92 TB. A later message is read in as one block and
  reaches its first reply token about three times sooner; the chat says
  *Reading your message* while it is read in.
- Minirun runs on iPad. At a wide window the chat and its inspector sit side
  by side, the app rotates and resizes with its window, and on an iPad that
  offers background GPU time a reply keeps going when you switch to another
  app.
- On iPhone and iPad, every limit comes from the memory the system gives
  Minirun on that device, instead of the iPhone 16 Pro's or the iPad mini's
  numbers: a device with more memory gets larger budgets, and Kimi K3 answers
  more than two tokens where the budget holds them. A new chat starts at
  Balanced where it fits: for V4.1, 3.40 GB with three blocks held on an
  8 GB iPhone and 6.73 GB on the iPad mini. A reply the device cannot give its
  whole budget runs at the largest step that fits. On a Mac with room to
  spare, V4.1 can keep routed experts in memory, shown as an Experts tier in
  the budget bar.
- Downloads on iPhone and iPad count the free space the system can make room
  for and keep 2 GB of the device free. A download paused when you leave
  Minirun goes on when you come back, a copy kept on the device stays out of
  its backups, and a destination without room says how much is needed and
  how much is free.
- *Share run record* at the foot of Instruments shares a run's record as a
  file: the build, the device, the model, the budget, the time of every token,
  the bytes read and the footprint, with no prompt or reply text. Deleting a
  chat deletes its records.
- *New chat* uses a model that can run on this device when the default model
  cannot, a wide Chats window shows one empty state, Settings in a wide window
  opens on General, and the transcript footer's bytes a token is the figure
  Instruments shows.

## 0.6 (2026111101) — 2026-11-11

- On a Mac, a DeepSeek V4.1 Flash reply can now run to 256 tokens and a
  conversation to 768, where both stopped at 64 and 512. A new chat asks for
  up to 256 tokens and the model still stops when its answer is done; a chat
  you set to a shorter limit keeps it. On iPhone the limits stay 64 and 512.
- A second question in a DeepSeek V4.1 Flash chat reads only its own words
  from the drive. Each chat keeps what the model has already worked through,
  beside the conversation, and the next question carries on from there instead
  of reading the whole conversation again: asked *and of hungary?* after *what
  is the capital of austria*, the reply read 41 GB of experts, where reading
  the conversation from the start read 141 GB. On an iPhone this is saved after
  every token, so a reply the system cuts off keeps everything up to its last
  word. A chat whose saved state is gone rebuilds it token by token, says
  *Restoring the conversation* while it does, and gives the same answer it
  would have given carrying on.
- DeepSeek V4.1 Flash follows DeepSeek's October fix to its inference code.
  DeepSeek changed how two steps of the model are computed without changing a
  single weight, so the 517 GB container you already have stays as it is and
  Minirun now computes those two steps the new way. Asked the same question, it
  gives the same answer as before: the same eighteen tokens, at the 3.4 GB floor
  and at 15 GB.
- Every line in the app that joined two facts with a middle dot now reads as a
  sentence or as separate figures: *Downloading, 47.6 GB of 517 GB*, *Mounted,
  assessed 3 days ago*, *517 GB in 624 files*. The Instruments footprint row,
  expert reuse and the reply footer set each figure on its own.
- In Instruments, a stage sentence that does not fit beside the stage title on a
  phone takes its own row under it instead of wrapping to three lines.

## 0.5 (2026091101) — 2026-09-11

- DeepSeek V4.1 Flash chats on Mac and iPhone. The 517 GB container answers on
  both devices now. On a MacBook Pro (M1 Pro, 32 GB) over a USB4 enclosure it
  runs at about 5 seconds a token at the 14.9 GB Balanced budget, where it holds
  all forty blocks and the output head and a token reads only the 4.5 GB of
  experts it routes to; the first reply starts after about half a minute. On an
  iPhone 16 Pro over a powered dock it runs at about 21 seconds a token at the
  1.9 GB floor, where it can hold nothing and re-reads 11.7 GB a token, and the
  first reply takes about a minute. The same question produced the same eighteen
  tokens at every budget it has been asked at and on both devices, which is the
  property the dial is built on: a budget changes what a run costs, not what it
  says. Whether those are the tokens the published checkpoint computes is a
  different question, and the reference run that answers it has not finished.
- The memory dial reaches DeepSeek V4.1 Flash. Its three presets were one
  number — Floor, Balanced and Generous all read 3.40 GB — because the dial had
  never read what the model is made of, so dragging the slider bought nothing
  and every chat streamed all forty blocks from the drive on every token. It now
  reads the container's own manifests, and the presets are positions on a real
  ladder: Floor still runs in 3.40 GB and holds nothing, and Balanced holds all
  forty blocks and the output head in 14.9 GB, which drops what a token reads
  from 11.7 GB to 4.5 GB and roughly halves the time a word takes. On a Mac with
  the room for it, a new chat starts at Balanced; on a phone it starts at Floor,
  and the dial says by how much Balanced is out of reach rather than pretending
  the phone can hold it.
- A finished download is verified. Minirun already checks every file against the
  digest the repository publishes as it lands, and checks the whole folder again
  before it calls the transfer done — and then threw that away, so a 517 GB
  download ended with the copy reading *Not verified* and the model page asking
  you to read the whole drive a third time. It now records what the transfer
  proved, file by file, and the copy reads *fully verified* the moment the
  download finishes. Nothing is assumed: if the transfer cannot account for
  every published file — because it adopted files that were already on the drive,
  say — the copy stays unverified, the row says why, and *Verify all files* is
  still there.
- One copy is one row. A download used to register the folder it created as a
  storage location of its own, inside the drive you had already added, so the
  same model appeared twice under *Copies on this device* and *Verify all files*
  started two passes over the same drive at once. A folder inside a folder
  Minirun already watches is not a second place; where two of your folders do
  cover the same model, it is listed once.
- The model page puts the copies on your drive above the facts about the model.
  *Readiness* is no longer a column of sentences taking a third of the width: it
  is two lines at the top of *About*, *Chat* with *supported here* and *Files*
  with *fully verified*, and where a copy is, whether it has been checked, and the controls
  that check or remove it come straight after the transfer.
- Settings, Storage and About have been redesigned to match the model page.
  Sections are headings and hairlines instead of bordered cards under
  ALL-CAPS labels; a preference is its name, the sentence that says what it
  does, and its control on the same line. Storage now reads a folder the way
  the rest of the app reads a model: a drive glyph, the folder's name, its
  path, and one coloured dot with one sentence — *Mounted, assessed 3 days
  ago*, or *Not connected. Plug the drive in, or remove the folder.* What a
  drive measured is a list with the figures and their units lined up, and
  *Assess again* and *Forget this measurement* sit under it as links rather
  than as buttons crammed into a heading. Adding a folder is the one filled
  button on the page, and the first-run panel no longer wears the amber
  border the app uses for real problems. About states its version and its
  build as two figures, its three links as links, and credits the publisher
  artwork it ships.
- The models list, Downloads and Download details now read like the model page.
  A model is a row: the publisher's mark, its name, one line saying what it is,
  and on the right a coloured dot with one sentence — *Ready on K3NVME*,
  *Downloading, 47.6 GB of 517 GB*, *ARCHIVE is not connected*, *Not on this
  device* — over its size. The rounded badges are gone; so is the guesswork
  they invited, because a row now says the same thing the model page says, in
  fewer words. Downloads gives each transfer the same block the model page
  does — how much has landed out of how much, the rate, the file, where it is
  going — and a stopped one can be forgotten from there too, which until now
  only the model page and Download details offered. Download details states
  whether the index and the repository tree agree as a sentence with a green
  dot, and explains the digest trap in plain type instead of in code type.
- The model page has been redesigned. It reads like a product page now: the
  publisher's mark, the model's name, one line saying what it is, and one
  sentence with a coloured dot saying exactly where it stands — downloading to
  a named drive with the time left, ready with every file matching its
  published digest, or waiting for a drive you have unplugged. A running
  transfer is the one thing with weight on the screen: how much has landed out
  of how much, the rate, the file, the time left, and where it is going. The
  rest are facts in a quiet list. Warnings appear only when there is something
  to do about them, and say what to do. A model whose copy is on a drive in a
  drawer no longer offers to download it again.
- A transfer that stopped can be forgotten. A cancelled or failed attempt used
  to stay in the transfer list forever, even after you deleted what it left
  yourself — now *Forget* removes the record, from the row in *Download
  details* or from the card on the model page. It deletes nothing: the
  confirmation names the destination and says the files on the drive are not
  touched. A transfer that is still running, paused or verifying cannot be
  forgotten, and does not offer to be.
- Download details has a back button on the Mac; the transfer badge says
  "downloading" like the transfer list does; the per-file line says how far
  the current file has come instead of "resuming at offset"; and the "start
  another copy" note no longer appears under a running transfer.
- A download no longer empties a repository into the folder you picked. The
  folder you choose is the parent, and Minirun makes one folder inside it named
  after the model — `Kimi-K3-minirun`, `DeepSeek-V4.1-Flash-minirun` — so
  choosing a whole drive puts the model in its own folder instead of scattering
  `index.json`, `LICENSE` and `layer00/` across the drive's root. The sheet
  shows the resulting path before you start, an existing folder from the same
  model is picked up and continued, and a folder that holds anything else is
  refused by name rather than written into.
- A cancelled or interrupted transfer says what is on the drive now, not what
  it remembered: the files it left are counted again when the model screen
  opens, so deleting them yourself turns *Continue with kept files…* into
  *Download again…* instead of an offer to resume from bytes that are gone. A
  drive that is unplugged says so rather than reading as empty, and a stopped
  transfer no longer shows a speed or an ETA.
- A transfer's own details are reached from the transfer itself instead of from
  a lone button floating beneath it.
- DeepSeek V4.1 Flash is in the model list: 517 GB, downloadable and
  verifiable, with no chat support yet — the app says so rather than
  offering a run it cannot do.

## 0.4 (2026081801) — 2026-08-18

- DeepSeek V4 Flash decodes about a third faster on Mac; the sparse-attention
  heads are computed in one batch. Summing 64 heads together rounds
  differently from summing them one at a time, so wording can differ very
  slightly from 0.3 — the answer is still byte-identical at every memory
  budget, which is the guarantee the memory dial rests on.
- iPhone: *Verify all files* no longer ends the app on iOS 27, where the
  system rejected the background-continuation handler the app registered by
  wildcard; each continuation is now registered by name, and a refusal is
  shown instead of raised.
- The streaming caret follows the text instead of sitting at the end of the
  first line.
- The iOS app targets iPhone only, which is what the product claims; the
  first TestFlight builds come from this release.

## 0.3 (2026081701) — 2026-08-17

- DeepSeek V4 Flash decodes about twice as fast on a Mac: expert reads for
  all three projections start the moment the router names them, the expert
  gather is one dispatch per token instead of one per tile, projections are
  no longer forced one matrix at a time, the FP8 activation rounding uses
  half the operations, and graph-bounding evaluations no longer block. Logits
  are byte-identical to 0.2 at every budget.
- Verification evidence carries forward across published revisions: when a
  model repository gains a commit that only touches its documentation, a
  verified copy stays verified after re-reading only the files that changed,
  and the app says how many it read and how many it carried.
- The memory-budget presets keep their names on one line.
- Diagnostics: an opt-in census of host synchronisations per decode pass
  (`MINIRUN_V4_EVAL_CENSUS=1`) and per-phase attribution in the run record.

## 0.2 (2026081601) — 2026-08-16

- First Developer ID release: signed, notarized DMG at
  downloads.minirun.dev, with Sparkle self-updates.
- DeepSeek V4 Flash: memory dial with device-relative presets, resident layer
  cache and stated-scale execution; per-token phase attribution in Instruments;
  tile digests trusted under held verification authority.
- Kimi K3: sub-layer residency and layer-boundary reclaim, lowering the peak
  on iPhone.
- Verification continues in the background on iOS and finishes with a
  notification; interrupted verifications resume from a checkpoint.
- The memory-budget presets keep their names on one line.

## 0.1 (2026081402) — 2026-08-14

- Initial public developer-preview source distribution.
