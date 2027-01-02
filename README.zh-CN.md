<p align="center">
  <img src="docs/media/logo.png" width="96" height="96" alt="Minirun">
</p>

<h1 align="center">Minirun</h1>

<p align="center"><strong>运行比内存更大的模型。</strong><br>
权重从你的 SSD 按需流入，内存预算由你决定。免费、本地，Mac、iPhone 和 iPad 都能用。</p>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

<p align="center">
  <a href="https://downloads.minirun.dev/Minirun.dmg"><img alt="下载 Mac 版" src="https://img.shields.io/badge/Download-Mac%20DMG-111111?logo=apple&logoColor=white"></a>
  <a href="https://testflight.apple.com/join/QuYTybjV"><img alt="iPhone 和 iPad 版 TestFlight" src="https://img.shields.io/badge/iPhone%20and%20iPad-TestFlight-0d84ff?logo=apple&logoColor=white"></a>
  <a href="https://github.com/nanguoyu/minirun-app/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/nanguoyu/minirun-app/actions/workflows/ci.yml/badge.svg"></a>
  <a href="CHANGELOG.md"><img alt="版本 0.8.10" src="https://img.shields.io/badge/version-0.8.10-3b8cf5"></a>
  <img alt="macOS 26+ 和 iOS 26+" src="https://img.shields.io/badge/platform-macOS%2026%2B%20%E5%92%8C%20iOS%2026%2B-555555?logo=apple&logoColor=white">
  <img alt="Apple silicon" src="https://img.shields.io/badge/silicon-M1%20and%20later-555555">
  <img alt="Swift" src="https://img.shields.io/badge/Swift-SwiftUI%20%E5%92%8C%20MLX-F05138?logo=swift&logoColor=white">
  <a href="LICENSE"><img alt="Apache-2.0 许可" src="https://img.shields.io/badge/license-Apache--2.0-2f8f5b"></a>
  <a href="https://minirun.dev"><img alt="官网" src="https://img.shields.io/badge/minirun.dev-website-e0452f"></a>
</p>

<p align="center">
  <img src="docs/media/hero.png" width="920" alt="Minirun 在 Mac 和 iPhone 上同时与 DeepSeek V4 Flash 对话">
</p>

Minirun 是一个原生的 macOS 与 iOS 应用，用来运行权重远大于设备内存的开源模型。它不"加载"模型：每一层（以及路由器选中的那几个专家）在需要时才从外接 NVMe SSD 读进一小池固定的缓冲区，零拷贝交给 [MLX](https://github.com/ml-explore/mlx) 计算，用完释放。占用多少内存是你在运行前定下的一个数；预算不够跑一层时，运行时直接拒绝启动，而不是先答应再超出。

- **比内存大。** Kimi K3（2.8 万亿参数，磁盘上 1.56 TB）能在 iPhone 16 Pro 上运行。DeepSeek V4 Flash（167 GB）在 Mac 和这部手机上都能完整对话。
- **内存预算你说了算。** Floor、Balanced、Generous 三档预设，或者自己填一个数。预算付得起的部分常驻，其余流式读取；一次回复和整段对话能有多长，也由预算决定。
- **直接从 SSD 运行。** 在外接盘上加一个文件夹，Minirun 会找到里面的 Minirun 容器并直接从盘上流式读取权重。不会往内置磁盘复制任何东西。
- **先验证，再运行。** 每个文件都会与 Hugging Face 上发布的文件树核对摘要，且只做一次；运行时只通过这组已验证文件的描述符读取。提示词、回答和遥测数据都不会离开设备。
- **Instruments 面板。** 解码速度、每 token 读取字节数、相对预算的内存占用、来自存储的数据流，在模型作答时实时可见。

## 模型

容器是对已发布 checkpoint 的逐字节重新打包（不重新量化），发布在 [huggingface.co/nanguoyu](https://huggingface.co/nanguoyu)，列表见 [minirun.dev/models](https://minirun.dev/models)。下表速度是 app 在两台参考设备上显示的数值：MacBook Pro（M1 Pro，32 GB）经 USB4（40 Gb/s）硬盘盒，以及 iPhone 16 Pro 经其 USB 3 接口加供电底座；换硬盘、线材或预算，数字都会变。只有在某台设备上真正跑过并计过时的模型，才会标成在那台设备上可对话。

| 模型 | 磁盘占用 | Mac（M1 Pro，32 GB） | iPhone 16 Pro | 状态 |
| --- | ---: | --- | --- | --- |
| [DeepSeek V4 Flash](https://minirun.dev/models/deepseek-v4-flash-0731)，284B MoE | 167 GB | 约 1.7 秒/token，预算 10.7 GB；2 GB 也能跑 | 约 15 秒/token，预算 3.8 GB；2 GB 也能跑 | 可对话 |
| [Kimi K3](https://minirun.dev/models/kimi-k3)，2.8T MoE | 1.56 TB | 约 70 秒/token，预算 8 GB | 约 220 秒/token，预算 5.8 GB，每轮 2 个 token | 可对话 |
| [DeepSeek V4.1 Flash (4-bit)](https://minirun.dev/models/deepseek-v4.1-flash)，552B 多模态 MoE（1214） | 517 GB | 约 6.3 秒/token，预算 3.41 GB（M1 Max 15 GB 约 0.38 秒/token） | 约 22 秒/token，预算 3.40 GB | 可对话 |
| [DeepSeek V4.1 Flash (2-bit)](https://minirun.dev/models/deepseek-v4.1-flash-2bit)，552B MoE GSQ-RCO | 233 GB | M1 Max 32 GB 约 8.0 tok/s，14.5 GB 约 4.2-4.9 tok/s | 0.8.0 真机待测 | 可对话 |
| [Qwen4 35B-A3B (4-bit)](https://minirun.dev/models/qwen4-35b-a3b)，35B MoE（`oQ4e-mtp`） | 34.4 GB | 约 0.3 秒/token，预算 4.40 GB | 约 0.55 秒/token，预算 3.48 GB，从手机本机存储读取 | 可对话 |
| [Qwen4 35B-A3B (3-bit, oQ3e-mtp)](https://minirun.dev/models/qwen4-35b-a3b)，35B MoE 原生 3-bit | 30.0 GB | 原生 3-bit Metal + MTP 深度 3 | 约 6.65–7.38 tok/s，预算 3.48 GB，从手机本机存储读取 | 可对话 |
| [Qwen4 35B-A3B (3-bit, IQ3_XXS)](https://minirun.dev/models/qwen4-35b-a3b-3bit)，35B MoE GSQ-RCO | 37.5 GB | M1 Max 4 GB 流式约 23.9 tok/s，全常驻 69+ tok/s | 0.8.5 已加 3/4 余量与回复期 mlock | 可对话 |
| [MiniMax H3 (8-bit)](https://minirun.dev/models/minimax-h3)，音频与视频生成 | 64 GB | 下载、验证、存储 | 下载、验证、存储 | 容器就绪 |

<p align="center">
  <img src="docs/media/mac-memory-budget.png" width="300" alt="Chat settings：带 Floor、Balanced、Generous 预设的内存预算">
  &nbsp;&nbsp;
  <img src="docs/media/mac-instruments.png" width="300" alt="Instruments：解码速度、每 token 字节数、内存占用与存储数据流">
  &nbsp;&nbsp;
  <img src="docs/media/iphone-v4-instruments.png" width="230" alt="DeepSeek V4 Flash 在 iPhone 16 Pro 上：每 token 15 秒，以及时间花在哪里">
  &nbsp;&nbsp;
  <img src="docs/media/iphone-k3-instruments.png" width="230" alt="Kimi K3 在 iPhone 16 Pro 上解码">
</p>

## 你需要什么

- **Mac：** Apple silicon，macOS 26 或更新。
- **iPhone：** iPhone 15 Pro 或更新（需要 USB 3 接口），iOS 26 或更新。
- **iPad：** 带 USB-C 接口的 iPad，iPadOS 26 或更新。
- **一块外接 NVMe SSD**，容量放得下模型：Kimi K3 需要 2 TB，DeepSeek V4 Flash 需要 256 GB。硬盘盒和线比 SSD 本身更决定速度：用 USB4 / 雷电规格的线，直插 Mac，不经 hub；iPhone 上要把硬盘盒接在带供电的底座上（手机接口带不动 NVMe 硬盘盒）。

<p align="center">
  <img src="docs/media/desk-iphone-nvme.jpg" width="720" alt="整套设备：iPhone 16 Pro 和 USB4 NVMe 硬盘盒，都接在供电底座上"><br>
  <sub>全部装备：手机、一个 USB4 NVMe 硬盘盒、一个供电底座。Kimi K3 就在那块盘上。</sub>
</p>

## 获取 Minirun

**Mac。** 下载 [Minirun.dmg](https://downloads.minirun.dev/Minirun.dmg)，把 Minirun 拖进"应用程序"，打开即可。应用已签名并经 Apple 公证，通过 Sparkle 自动检查更新。

**iPhone 和 iPad。** 先从 App Store 安装 [TestFlight](https://apps.apple.com/app/testflight/id899247664)，然后在设备上打开公开链接：[testflight.apple.com/join/QuYTybjV](https://testflight.apple.com/join/QuYTybjV)。需要 iPhone 15 Pro 或更新、iOS 26 或更新，或带 USB-C 接口、iPadOS 26 或更新的 iPad。TestFlight 构建 90 天过期，由 TestFlight 自动更新。

<details>
<summary>或者自己用 Xcode 构建 iPhone 版</summary>

1. 打开 `Apps/Minirun/Minirun.xcodeproj`，选择 `Minirun-iOS` scheme 和你的 iPhone。
2. 在 *Signing & Capabilities* 里选择你的 Apple 开发者团队，并把 bundle identifier 改成你自己的（免费的个人团队也可以，只是应用每七天需要重新签名一次）。
3. 在手机上打开 *设置 → 隐私与安全性 → 开发者模式*，然后点 Run。也可以在终端里：

   ```sh
   xcodebuild build -project Apps/Minirun/Minirun.xcodeproj \
     -scheme Minirun-iOS -destination 'generic/platform=iOS' \
     DEVELOPMENT_TEAM=YOUR_TEAM_ID \
     PRODUCT_BUNDLE_IDENTIFIER=com.example.minirun \
     -allowProvisioningUpdates
   ```

</details>

## 快速开始

1. **添加存储。** *Settings → Storage → Add a folder…*，选外接盘上的一个文件夹（iPhone 上通过"文件"app 选择）。Minirun 会评估这块盘并列出其中找到的容器。
2. **获取模型。** *Settings → Models → Download Models* 会显示已发布的容器；下载一个，或者指向你已有的副本。选一个文件夹——或者整块盘——作为存放位置：Minirun 会在你选的位置里新建一个以模型命名的文件夹，并在开始前把这个路径显示给你。
3. **验证。** *Verify all files* 会把容器与其发布的文件树逐一核对摘要。iPhone 上验证会在后台继续，完成后发通知。
4. **对话。** 新建对话，选模型，选预算，发送。（应用界面目前为英文。）

完整指南见 [minirun.dev/docs](https://minirun.dev/docs)。

## 从源码构建与测试

要求：Apple silicon 的 Mac，macOS 26 或更新，Xcode 26 或更新。

```sh
# Mac 应用，不需要签名团队
xcodebuild build -project Apps/Minirun/Minirun.xcodeproj \
  -scheme Minirun-macOS -destination 'platform=macOS' CODE_SIGNING_ALLOWED=NO

# iOS 应用（模拟器；需要在 Xcode 中安装 iOS 平台）
xcodebuild build -project Apps/Minirun/Minirun.xcodeproj \
  -scheme Minirun-iOS -destination 'generic/platform=iOS Simulator' CODE_SIGNING_ALLOWED=NO

# 测试：先跑应用套件，再跑包套件（用 xcodebuild，不要用 swift test）
xcodebuild test -project Apps/Minirun/Minirun.xcodeproj \
  -scheme Minirun-macOS -destination 'platform=macOS' CODE_SIGNING_ALLOWED=NO
xcodebuild test -scheme minirun-Package -destination 'platform=macOS' \
  -only-testing:MinirunKitTests -only-testing:MinirunRunnersTests
```

Xcode 工程由 `Apps/Minirun/project.yml` 生成；改动后在 `Apps/Minirun` 目录运行 `xcodegen generate`（[XcodeGen](https://github.com/yonaskolb/XcodeGen)）。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| `Apps/Minirun/` | SwiftUI 应用，macOS 与 iOS 共用一套源码 |
| `Sources/MinirunKit/` | 目录、下载、验证、存储生命周期、内存规划、runner 协议（不含 MLX） |
| `Sources/MinirunRunners/` | 把已验证的容器接到 K3、V4、V4.1 与 Qwen4 运行时 |
| `Sources/ModelAdapters/` | 基于 MLX 的模型布局、流式缓存与算子 |
| `Sources/MLXBridge/` | 存储与 MLX 之间的薄边界 |
| `Sources/StorageCore/` | 有界读取、容器、调度；只依赖 Foundation 和 Darwin |
| `Sources/BenchScenarios/` | 测试使用的可复现解码场景 |
| `Tests/` | 包测试；`Apps/Minirun/Tests/` 是应用测试套件 |
| `docs/ARCHITECTURE.md` | 依赖方向及其背后的规则 |

模型权重是外部产物，受各自许可证约束；本仓库不授予任何权重的使用权。

## 作者的其他应用

同一作者的另外两款 Mac 应用，做法一样：都在本机运行，数据留在你自己手里。（下面的介绍沿用作者本人发布的英文原文。）

<table>
<tr>
<td width="50%" valign="top">

<a href="https://otterpix.app/"><img src="https://minirun.dev/more/otterpix.png" width="56" height="56" alt="OtterPix"></a>

**[OtterPix](https://otterpix.app/)**

On-device image AI toolkit for Mac. Convert, compress, crop, and watermark —
plus AI generate, upscale, cut out, erase, anonymize, and face-restore, all
running locally with no cloud uploads.

`macOS 14 或更高版本，Apple 芯片`

</td>
<td width="50%" valign="top">

<a href="https://dudureminder.app/"><img src="https://minirun.dev/more/dudu_dance.svg" width="56" height="56" alt="DuDuReminder"></a>

**[DuDuReminder](https://dudureminder.app/)**

An elegant menu-bar reminder app for macOS with iCloud sync, quick actions,
and a privacy-first design — your reminders stay in your own Apple account.

`macOS 13 或更高版本`

</td>
</tr>
</table>

## 参与贡献

欢迎在 Apache-2.0 下贡献。每个提交都需按 [Developer Certificate of Origin 1.1](DCO) 署名（`git commit -s`），详见 [CONTRIBUTING.md](CONTRIBUTING.md)。安全问题请按 [SECURITY.md](SECURITY.md) 的方式私下报告。

## 许可与商标

Copyright (c) 2026 Dong Wang。源码采用 [Apache License 2.0](LICENSE)，另见 [NOTICE](NOTICE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。该许可不授予 Minirun 名称与标志的使用权，见 [TRADEMARKS.md](TRADEMARKS.md)。

官网：[minirun.dev](https://minirun.dev)，文档：[minirun.dev/docs](https://minirun.dev/docs)，联系：[minirun.dev/contact](https://minirun.dev/contact)
