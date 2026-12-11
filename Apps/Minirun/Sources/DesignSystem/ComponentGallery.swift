#if DEBUG
    import SwiftUI

    /// Every token and component of the interface on one page, at the metrics
    /// of the platform it runs on. `ComponentGalleryRenderTests` draws it in
    /// both appearances; the preview below shows it in Xcode.
    ///
    /// The sample values are the brief's own examples.
    struct ComponentGallery: View {
        /// Which sections to show. The iPhone render draws the page in two
        /// parts, because one window of the whole page is taller than a
        /// snapshot can be.
        enum Part { case all, first, second }

        var part: Part = .all

        var body: some View {
            NavigationStack {
                Form {
                    if part != .second {
                        typeSection
                        colourSection
                        buttonSection
                        rowSection
                        statusSection
                    }
                    if part != .first {
                        noticeSection
                        progressSection
                        figureSection
                        gaugeSection
                        headerSection
                    }
                }
                .mrGroupedForm()
                .navigationTitle(part == .second ? "" : "Components")
                #if os(iOS)
                    .toolbar(part == .second ? .hidden : .automatic, for: .navigationBar)
                #endif
            }
        }

        // MARK: Type

        private var typeSection: some View {
            MRSection("Type") {
                Text("47.6 GB").mrTextStyle(.display)
                Text("Qwen4 35B-A3B").mrTextStyle(.title)
                Text("Speed").mrTextStyle(.headline)
                Text("Sunlight is scattered by the air.").mrTextStyle(.body)
                Text("About 4 hours left").mrTextStyle(.secondary)
                Text("Today, 17:46").mrTextStyle(.footnote)
                Text("1.7 tok/s").mrTextStyle(.gauge)
            }
        }

        // MARK: Colour

        private var colourSection: some View {
            MRSection("Colour") {
                FlowRow(spacing: MRSpace.s4, lineSpacing: MRSpace.s3) {
                    swatch(Color.accentColor, "Accent")
                    swatch(MRColor.success, "Success")
                    swatch(MRColor.attention, "Attention")
                    swatch(MRColor.failure, "Failure")
                }
                FlowRow(spacing: MRSpace.s4, lineSpacing: MRSpace.s3) {
                    swatch(MRColor.seriesLayers, "Layers")
                    swatch(MRColor.seriesExperts, "Experts")
                    swatch(MRColor.seriesWaitingOnDisk, "Waiting on disk")
                    swatch(MRColor.seriesGPU, "GPU")
                }
                FlowRow(spacing: MRSpace.s4, lineSpacing: MRSpace.s3) {
                    swatch(MRColor.background, "Background", outlined: true)
                    swatch(MRColor.groupedBackground, "Grouped", outlined: true)
                    swatch(MRColor.tile, "Tile", outlined: true)
                    swatch(MRColor.bubble, "Bubble", outlined: true)
                    swatch(MRColor.track, "Track", outlined: true)
                }
            }
        }

        private func swatch(_ color: Color, _ name: String, outlined: Bool = false) -> some View {
            VStack(spacing: MRSpace.s1) {
                Circle()
                    .fill(color)
                    .overlay {
                        if outlined { Circle().strokeBorder(MRColor.separator) }
                    }
                    .frame(width: 32, height: 32)
                Text(name).mrTextStyle(.footnote)
            }
        }

        // MARK: Buttons

        private var buttonSection: some View {
            MRSection("Buttons") {
                MRActionButton("New Chat") {}
                MRActionButton("Download", prominence: .secondary) {}
                MRActionButton("Download", systemImage: "arrow.down.circle", placement: .overContent)
                {}
                MRActionButton("Show Files", prominence: .secondary, placement: .overContent) {}
                HStack(spacing: MRSpace.s2) {
                    MRSymbolButton("Copy", systemImage: "doc.on.doc") {}
                    MRSymbolButton("Regenerate", systemImage: "arrow.clockwise") {}
                    Spacer()
                    Menu {
                        Button("Check Files", systemImage: "checkmark.seal") {}
                        Button("Show in Finder", systemImage: "folder") {}
                        Button("Remove Download…", systemImage: "trash", role: .destructive) {}
                    } label: {
                        Label("More", systemImage: "ellipsis")
                            .labelStyle(.iconOnly)
                    }
                    .menuIndicator(.hidden)
                    .buttonStyle(.bordered)
                    .buttonBorderShape(.circle)
                    .fixedSize()
                }
            }
        }

        // MARK: Rows

        @State private var thinking = true

        private var rowSection: some View {
            MRSection("Rows") {
                NavigationLink {
                    Text("Memory")
                } label: {
                    MRValueRow("Memory for new chats", value: "3.48 GB", spokenValue: "3.48 gigabytes")
                }
                MRValueRow("Location", value: "K3NVME")
                MRValueRow("License", value: "Apache 2.0")
                MRValueRow(
                    "Last checked",
                    value: MRFormat.relativeDate(
                        Date().addingTimeInterval(-3600), now: Date()))
                Toggle("Thinking", isOn: $thinking)
            }
        }

        // MARK: Status words

        private var statusSection: some View {
            MRSection("Status words") {
                LabeledContent("DeepSeek V4.1 Flash") { MRStatusWord("Ready", state: .success) }
                LabeledContent("Qwen4 35B-A3B") { MRStatusWord("Downloading") }
                LabeledContent("Kimi K3") { MRStatusWord("Paused") }
                // copy-scan: allow all-caps (a drive keeps the name its owner gave it)
                LabeledContent("ARCHIVE") { MRStatusWord("Not connected") }
                // copy-scan: allow all-caps (a drive keeps the name its owner gave it)
                LabeledContent("K3NVME") {
                    MRStatusWord("Needs a file check", state: .attention)
                }
                LabeledContent("MiniMax H3") { MRStatusWord("Failed", state: .failure) }
            }
        }

        // MARK: Notices

        private var noticeSection: some View {
            MRSection("Notices") {
                MRNotice(
                    "Qwen4 35B-A3B needs a file check.",
                    action: .init("Check Files") {},
                    // copy-scan: allow engineering-term (sample Copy Details text, a diagnostic)
                    details: "verificationIncomplete(pathsToRefetch: 0)")
                MRNotice(
                    "K3NVME was disconnected. Reconnect it and try again.", kind: .failure,
                    action: .init("Try Again", isEnabled: false) {},
                    details: "ENXIO at layer 17")
                MRNotice("This chat needs at least 3.41 GB of memory.", action: .init("Use 3.41 GB") {})
                MRNotice("Stopped", kind: .plain)
            }
        }

        // MARK: Progress

        private var progressSection: some View {
            MRSection("Progress") {
                HStack(spacing: MRSpace.s5) {
                    replyRing("Stop", .reading(0.35))
                    replyRing("Stop", .reading(0.7), stalled: true)
                    replyRing("Stop", .writing)
                    replyRing("Stop", .writing, stalled: true)
                    replyRing("Stopping", .stopping)
                    ring("Pause", fraction: 0.62, symbol: "stop.fill", diameter: 28)
                    Image(systemName: "checkmark.circle.fill")
                        .font(.title2)
                        .foregroundStyle(MRColor.success)
                        .accessibilityLabel("Downloaded")
                }
                VStack(alignment: .leading, spacing: MRSpace.s2) {
                    MRLinearProgress("Download", fraction: 47.6 / 517)
                    Text(MRFormat.timeLeft(3.7 * 3600)).mrTextStyle(.secondary)
                }
            }
        }

        /// The ring around Stop: reading, writing (stalled, and not), and
        /// Stopping, as the composer draws it.
        private func replyRing(
            _ label: String, _ stage: ReplyRingStage, stalled: Bool = false
        ) -> some View {
            ZStack {
                MRReplyRing(stage: stage, isStalled: stalled)
                if stage != .stopping {
                    Image(systemName: "stop.fill")
                        .font(.system(size: 11, weight: .bold))
                        .foregroundStyle(.tint)
                }
            }
            .accessibilityElement(children: .combine)
            .accessibilityLabel(label)
        }

        private func ring(
            _ label: String, fraction: Double?, stalled: Bool = false, symbol: String?,
            diameter: CGFloat = MRLayout.sendButtonSize
        ) -> some View {
            MRProgressRing(fraction: fraction, isStalled: stalled, diameter: diameter) {
                if let symbol {
                    Image(systemName: symbol)
                        .font(.system(size: diameter * 0.32, weight: .bold))
                        .foregroundStyle(.tint)
                }
            }
            .accessibilityElement(children: .combine)
            .accessibilityLabel(label)
        }

        // MARK: Figures

        private var figureSection: some View {
            MRSection("Figures") {
                MRDisplayFigure(
                    label: "Downloaded", value: "47.60 GB", numericValue: 47.6,
                    detail: "of 517 GB", spokenValue: "47.60 gigabytes of 517 gigabytes")
                MRDisplayFigure(
                    label: "Memory", value: "3.48 GB", numericValue: 3.48, detail: "of 5.80 GB")
                MRDisplayFigure(
                    label: "Memory", value: "3.10 GB", numericValue: 3.10, detail: "of 5.80 GB",
                    isOutOfRange: true)
            }
        }

        // MARK: Gauges

        private var gaugeSection: some View {
            MRSection("Gauges", prominent: true) {
                let memory = InstrumentMemory(
                    usedBytes: 2_670_000_000, peakBytes: 2_700_000_000, limitBytes: 3_480_000_000)
                let over = InstrumentMemory(
                    usedBytes: 3_610_000_000, peakBytes: 3_610_000_000, limitBytes: 3_480_000_000,
                    isTerminalSample: true)
                InstrumentGauges(tiles: [
                    InstrumentTile(
                        kind: .speed, value: MRFormat.statusRate(1.7) ?? "", caption: MRFormat.tokens(37),
                        samples: [0.8, 1.1, 1.4, 1.7, 1.6, 1.8, 1.7, 1.7]),
                    InstrumentTile(
                        kind: .memory, value: memory.tileValue, caption: memory.tileCaption, memory: memory),
                    InstrumentTile(
                        kind: .disk, value: MRFormat.bytesPerSecond(1.04e9) ?? "",
                        caption: InstrumentTile.perToken(566_000_000),
                        samples: [0.3, 0.4, 0.9, 1.0, 1.04, 0.98, 1.02, 1.04]),
                    InstrumentTile(kind: .temperature, value: "Normal"),
                ])
                .padding(.vertical, MRSpace.s1)
                InstrumentGauges(tiles: [
                    .pending(.speed),
                    InstrumentTile(
                        kind: .memory, value: over.tileValue, caption: over.tileCaption, memory: over,
                        tone: .failure),
                    .pending(.disk),
                    InstrumentTile(kind: .temperature, value: "Hot", tone: .attention),
                ])
                .padding(.vertical, MRSpace.s1)
            }
        }

        // MARK: Headers

        private var headerSection: some View {
            MRSection("Headers") {
                MRIdentityHeader("Qwen4 35B-A3B", subtitle: "Qwen, 34.4 GB") {
                    ModelPublisherMark(
                        identity: .qwen, fallbackSystemName: "cpu",
                        fallbackColor: .secondary, size: MRLayout.pageMarkSize)
                }
                .padding(.vertical, MRSpace.s3)
                MRIdentityHeader(
                    "DeepSeek V4.1 Flash", subtitle: "3.48 GB of memory",
                    markSize: MRLayout.newChatMarkSize
                ) {
                    ModelPublisherMark(
                        identity: .deepSeek, fallbackSystemName: "cpu",
                        fallbackColor: .secondary, size: MRLayout.newChatMarkSize)
                }
                .padding(.vertical, MRSpace.s3)
            }
        }
    }

    #Preview("Components") {
        ComponentGallery()
    }
#endif
