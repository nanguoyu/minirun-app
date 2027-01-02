<p align="center">
  <img src="docs/media/logo.png" width="96" height="96" alt="Minirun">
</p>

<h1 align="center">Minirun</h1>

<p align="center"><strong>Run models larger than memory.</strong><br>
Weights stream from your SSD through a memory budget you set. Free, local, on Mac, iPhone and iPad.</p>

<p align="center">English | <a href="README.zh-CN.md">简体中文</a></p>

<p align="center">
  <a href="https://downloads.minirun.dev/Minirun.dmg"><img alt="Download for Mac" src="https://img.shields.io/badge/Download-Mac%20DMG-111111?logo=apple&logoColor=white"></a>
  <a href="https://testflight.apple.com/join/QuYTybjV"><img alt="iPhone and iPad on TestFlight" src="https://img.shields.io/badge/iPhone%20and%20iPad-TestFlight-0d84ff?logo=apple&logoColor=white"></a>
  <a href="https://github.com/nanguoyu/minirun-app/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/nanguoyu/minirun-app/actions/workflows/ci.yml/badge.svg"></a>
  <a href="CHANGELOG.md"><img alt="Version 0.8.10" src="https://img.shields.io/badge/version-0.8.10-3b8cf5"></a>
  <img alt="macOS 26+ and iOS 26+" src="https://img.shields.io/badge/platform-macOS%2026%2B%20and%20iOS%2026%2B-555555?logo=apple&logoColor=white">
  <img alt="Apple silicon" src="https://img.shields.io/badge/silicon-M1%20and%20later-555555">
  <img alt="Swift" src="https://img.shields.io/badge/Swift-SwiftUI%20and%20MLX-F05138?logo=swift&logoColor=white">
  <a href="LICENSE"><img alt="License Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-2f8f5b"></a>
  <a href="https://minirun.dev"><img alt="Website" src="https://img.shields.io/badge/minirun.dev-website-e0452f"></a>
</p>

<p align="center">
  <img src="docs/media/hero.png" width="920" alt="Minirun on a Mac and an iPhone, both chatting with DeepSeek V4 Flash">
</p>

Minirun is a native macOS and iOS app that runs open models whose weights are
far larger than the device's memory. Instead of loading a model, it reads each
layer — and only the experts the router picks — from an external NVMe SSD into a
small, fixed set of buffers, hands them to [MLX](https://github.com/ml-explore/mlx)
without copying, and releases them. The amount of memory in use is a number you
choose before the run, and the runtime refuses a budget it cannot honor rather
than exceeding it later.

- **Bigger than memory.** Kimi K3 (2.8 T parameters, 1.56 TB on disk) runs on
  an iPhone 16 Pro. DeepSeek V4 Flash (167 GB) holds a conversation on a Mac and
  on that phone.
- **A memory budget you set.** Floor, Balanced, Generous, or a number of your
  own. Minirun keeps resident what the budget pays for and streams the rest,
  and the budget sets how long a reply and a conversation can run.
- **Runs from your SSD.** Add a folder on an external drive; Minirun finds the
  Minirun containers in it and streams their weights straight off it. Nothing
  is copied to the internal disk.
- **Verified before it runs.** Every file is digested against the published
  Hugging Face tree once; the runtime opens files only through descriptors
  from that verified set. Prompts, answers and telemetry never leave the device.
- **Instruments.** Decode rate, bytes read per token, footprint against the
  budget and the flow from storage, live while the model answers.

## Models

Containers are byte-preserving repacks of the published checkpoints (no
requantization), published at [huggingface.co/nanguoyu](https://huggingface.co/nanguoyu)
and listed at [minirun.dev/models](https://minirun.dev/models). Speeds below
are what the app shows on the reference devices — a MacBook Pro (M1 Pro, 32 GB)
over a USB4 (40 Gb/s) enclosure, and an iPhone 16 Pro over its USB 3 port with a
powered dock — and change with the drive, cable and budget. A model is listed
as chat ready on a device only where a run on that device has been timed.

| Model | On disk | Mac (M1 Pro, 32 GB) | iPhone 16 Pro | Status |
| --- | ---: | --- | --- | --- |
| [DeepSeek V4 Flash](https://minirun.dev/models/deepseek-v4-flash-0731) — 284 B MoE | 167 GB | ≈ 1.7 s / token, 10.7 GB budget; runs at 2 GB | ≈ 15 s / token, 3.8 GB budget; runs at 2 GB | Chat ready |
| [Kimi K3](https://minirun.dev/models/kimi-k3) — 2.8 T MoE | 1.56 TB | ≈ 70 s / token, 8 GB budget | ≈ 220 s / token, 5.8 GB budget, 2-token replies | Chat ready |
| [DeepSeek V4.1 Flash (4-bit)](https://minirun.dev/models/deepseek-v4.1-flash) — 552 B multimodal MoE (1214) | 517 GB | ≈ 6.3 s / token, 3.41 GB budget (≈ 0.38 s / token on M1 Max at 15 GB) | ≈ 22 s / token, 3.40 GB budget | Chat ready |
| [DeepSeek V4.1 Flash (2-bit)](https://minirun.dev/models/deepseek-v4.1-flash-2bit) — 552 B MoE GSQ-RCO | 233 GB | ≈ 8.0 tok/s at 32 GB, ≈ 4.2–4.9 tok/s at 14.5 GB (M1 Max) | testing on 0.8.0 | Chat ready |
| [Qwen4 35B-A3B (4-bit)](https://minirun.dev/models/qwen4-35b-a3b), 35 B MoE (`oQ4e-mtp`) | 34.4 GB | ≈ 0.3 s / token, 4.40 GB budget | ≈ 0.55 s / token, 3.48 GB budget, on the phone's own storage | Chat ready |
| [Qwen4 35B-A3B (3-bit, oQ3e-mtp)](https://minirun.dev/models/qwen4-35b-a3b), 35 B MoE native 3-bit | 30.0 GB | native 3-bit Metal + MTP depth 3 | ≈ 6.65–7.38 tok/s, 3.48 GB budget, on the phone's own storage | Chat ready |
| [Qwen4 35B-A3B (3-bit, IQ3_XXS)](https://minirun.dev/models/qwen4-35b-a3b-3bit), 35 B MoE GSQ-RCO | 37.5 GB | ≈ 23.9 tok/s at 4 GB, 69+ tok/s full-residency (M1 Max) | runs on 0.8.5 (3/4 margin + reply-scoped mlock) | Chat ready |
| [MiniMax H3 (8-bit)](https://minirun.dev/models/minimax-h3) — audio & video generation | 64 GB | download, verify and store | download, verify and store | Container ready |

<p align="center">
  <img src="docs/media/mac-memory-budget.png" width="300" alt="Chat settings: the memory budget with Floor, Balanced and Generous presets">
  &nbsp;&nbsp;
  <img src="docs/media/mac-instruments.png" width="300" alt="Instruments: decode rate, bytes per token, footprint and storage flow">
  &nbsp;&nbsp;
  <img src="docs/media/iphone-v4-instruments.png" width="230" alt="DeepSeek V4 Flash on an iPhone 16 Pro: 15 s per token, and where the time went">
  &nbsp;&nbsp;
  <img src="docs/media/iphone-k3-instruments.png" width="230" alt="Kimi K3 decoding on an iPhone 16 Pro">
</p>

## What you need

- **Mac:** Apple silicon, macOS 26 or later.
- **iPhone:** iPhone 15 Pro or later (a USB 3 port), iOS 26 or later.
- **iPad:** an iPad with a USB-C port, iPadOS 26 or later.
- **An external NVMe SSD** with room for the model — 2 TB for Kimi K3, 256 GB
  for DeepSeek V4 Flash. The enclosure and cable decide your speed more than
  the SSD does: use a USB4/Thunderbolt-rated cable, plug straight into the Mac,
  and on the iPhone hang the enclosure off a powered dock (the phone's port
  cannot power an NVMe enclosure by itself).

<p align="center">
  <img src="docs/media/desk-iphone-nvme.jpg" width="720" alt="The setup: an iPhone 16 Pro and a USB4 NVMe enclosure, both on a powered dock"><br>
  <sub>The whole setup: the phone, a USB4 NVMe enclosure and a powered dock. Kimi K3 lives on that drive.</sub>
</p>

## Get Minirun

**Mac.** Download [Minirun.dmg](https://downloads.minirun.dev/Minirun.dmg),
drag Minirun to Applications, open it. The app is signed and notarized, and
checks for updates itself (Sparkle).

**iPhone and iPad.** Install [TestFlight](https://apps.apple.com/app/testflight/id899247664)
from the App Store, then open the public link on the device:
[testflight.apple.com/join/QuYTybjV](https://testflight.apple.com/join/QuYTybjV).
iPhone 15 Pro or later with iOS 26 or later, or an iPad with a USB-C port and
iPadOS 26 or later. Builds expire after 90 days; TestFlight updates them.

<details>
<summary>Or build the iPhone app yourself with Xcode</summary>

1. Open `Apps/Minirun/Minirun.xcodeproj`, select the `Minirun-iOS` scheme and
   your iPhone.
2. In *Signing & Capabilities* pick your Apple Developer team and change the
   bundle identifier to one of your own (a free personal team works; the app
   then re-signs every seven days).
3. On the phone, enable *Settings → Privacy & Security → Developer Mode*, then
   press Run. Or from a terminal:

   ```sh
   xcodebuild build -project Apps/Minirun/Minirun.xcodeproj \
     -scheme Minirun-iOS -destination 'generic/platform=iOS' \
     DEVELOPMENT_TEAM=YOUR_TEAM_ID \
     PRODUCT_BUNDLE_IDENTIFIER=com.example.minirun \
     -allowProvisioningUpdates
   ```

</details>

## Quick start

1. **Add storage.** *Settings → Storage → Add a folder…* and pick a folder on
   the external drive (on iPhone, through the Files app). Minirun assesses the
   drive and lists the containers it finds.
2. **Get a model.** *Settings → Models → Download Models* shows the published
   containers; download one, or point at a copy you already have. Pick the
   folder — or the whole drive — you want it kept in: Minirun creates a folder
   named after the model inside it and shows you that path before it starts.
3. **Verify.** *Verify all files* digests the container against its published
   tree. On iPhone this continues in the background and finishes with a
   notification.
4. **Chat.** New chat, pick the model, pick a budget, send.

The full guide is at [minirun.dev/docs](https://minirun.dev/docs).

## Build and test from source

Requirements: an Apple-silicon Mac, macOS 26 or later, Xcode 26 or newer.

```sh
# Mac app, no signing team needed
xcodebuild build -project Apps/Minirun/Minirun.xcodeproj \
  -scheme Minirun-macOS -destination 'platform=macOS' CODE_SIGNING_ALLOWED=NO

# iOS app for the Simulator (needs an iOS platform installed in Xcode)
xcodebuild build -project Apps/Minirun/Minirun.xcodeproj \
  -scheme Minirun-iOS -destination 'generic/platform=iOS Simulator' CODE_SIGNING_ALLOWED=NO

# Tests: the app suite, then the package suites (use xcodebuild, not swift test)
xcodebuild test -project Apps/Minirun/Minirun.xcodeproj \
  -scheme Minirun-macOS -destination 'platform=macOS' CODE_SIGNING_ALLOWED=NO
xcodebuild test -scheme minirun-Package -destination 'platform=macOS' \
  -only-testing:MinirunKitTests -only-testing:MinirunRunnersTests
```

The Xcode project is generated from `Apps/Minirun/project.yml`; after editing
it, run `xcodegen generate` in `Apps/Minirun`
([XcodeGen](https://github.com/yonaskolb/XcodeGen)).

## Repository layout

| Path | What it is |
| --- | --- |
| `Apps/Minirun/` | The SwiftUI app — one source tree for macOS and iOS |
| `Sources/MinirunKit/` | Catalog, download, verification, storage lifecycle, memory planning, the runner protocol (no MLX) |
| `Sources/MinirunRunners/` | Binds verified containers to the K3, V4, V4.1 and Qwen4 runtimes |
| `Sources/ModelAdapters/` | Model layouts, streaming caches and operators on MLX |
| `Sources/MLXBridge/` | The thin boundary between storage and MLX |
| `Sources/StorageCore/` | Bounded reads, containers, scheduling — Foundation and Darwin only |
| `Sources/BenchScenarios/` | Reproducible decode scenarios used by the tests |
| `Tests/` | Package tests; `Apps/Minirun/Tests/` holds the app suite |
| `docs/ARCHITECTURE.md` | Dependency direction and the rules behind it |

Model weights are external artifacts governed by their own licenses; this
repository grants no rights to any weights.

## More from the author

Two other Mac apps by the same author, made the same way: on-device, private,
yours.

<table>
<tr>
<td width="50%" valign="top">

<a href="https://otterpix.app/"><img src="https://minirun.dev/more/otterpix.png" width="56" height="56" alt="OtterPix"></a>

**[OtterPix](https://otterpix.app/)**

On-device image AI toolkit for Mac. Convert, compress, crop, and watermark —
plus AI generate, upscale, cut out, erase, anonymize, and face-restore, all
running locally with no cloud uploads.

`macOS 14 or later, Apple silicon`

</td>
<td width="50%" valign="top">

<a href="https://dudureminder.app/"><img src="https://minirun.dev/more/dudu_dance.svg" width="56" height="56" alt="DuDuReminder"></a>

**[DuDuReminder](https://dudureminder.app/)**

An elegant menu-bar reminder app for macOS with iCloud sync, quick actions,
and a privacy-first design — your reminders stay in your own Apple account.

`macOS 13 or later`

</td>
</tr>
</table>

## Contributing

Contributions are welcome under Apache-2.0. Every commit is signed off under
the [Developer Certificate of Origin 1.1](DCO); see
[CONTRIBUTING.md](CONTRIBUTING.md). Report security issues privately as
described in [SECURITY.md](SECURITY.md).

## License and marks

Copyright (c) 2026 Dong Wang. Source code is licensed under the
[Apache License 2.0](LICENSE); see [NOTICE](NOTICE) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The license does not grant
rights to the Minirun name and logo; see [TRADEMARKS.md](TRADEMARKS.md).

Website: [minirun.dev](https://minirun.dev), docs: [minirun.dev/docs](https://minirun.dev/docs), contact: [minirun.dev/contact](https://minirun.dev/contact)
