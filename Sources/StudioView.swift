import AppKit
import SwiftUI
import UniformTypeIdentifiers

// StudioView.swift — the image workspace: generation settings on the left,
// the canvas in the middle, references and history on the right. Native
// SwiftUI only; it talks to the app's local API through StudioModel.

struct StudioView: View {
    @ObservedObject var studio: StudioModel
    @ObservedObject var panel: PanelModel
    @ObservedObject var navigation: AppNavigation
    /// Shown while work is queued or a history exists, unless the user hid it.
    private var historyVisible: Bool {
        studio.historyPanelShown ?? (studio.hasWork || !studio.history.isEmpty)
    }

    var body: some View {
        ZStack {
            VisualEffectBackground()
            C.backdrop
            VStack(spacing: 0) {
                StudioHeader(studio: studio, navigation: navigation,
                             historyVisible: historyVisible,
                             toggleHistory: { studio.historyPanelShown = !historyVisible })
                if !studio.everConnected {
                    VStack {
                        Spacer()
                        OfflineCard(model: panel, navigation: navigation, screen: "Studio")
                        Spacer()
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    if let runtime = studio.runtime, !runtime.ready {
                        RuntimeBanner(runtime: runtime, studio: studio)
                    }
                    if let error = studio.error {
                        ErrorBanner(message: error) { studio.error = nil }
                    }
                    HSplitView {
                        SettingsPanel(studio: studio)
                            .frame(minWidth: 270, idealWidth: 300, maxWidth: 360)
                        CanvasPanel(studio: studio)
                            .frame(minWidth: 320)
                        if historyVisible {
                            HistoryPanel(studio: studio)
                                .frame(minWidth: 230, idealWidth: 280, maxWidth: 380)
                        }
                    }
                    .padding(12)
                }
            }
        }
        .task(id: studio.port) { studio.start() }
        .sheet(item: Binding(
            get: { studio.maskEditorFor },
            set: { studio.maskEditorFor = $0 })) { base in
            MaskEditorSheet(base: base.path, existing: studio.mask?.path) { data in
                Task { await studio.uploadMask(data) }
            }
        }
        .alert(item: $studio.pendingDelete) { entry in
            Alert(title: Text("Delete this image?"),
                  message: Text("The file is removed from the history folder. This cannot be undone."),
                  primaryButton: .destructive(Text("Delete")) {
                      Task { await studio.delete(entry) }
                  },
                  secondaryButton: .cancel())
        }
        .alert("Delete every generated image?", isPresented: $studio.confirmClear) {
            Button("Cancel", role: .cancel) { }
            Button("Delete \(studio.history.count) image\(studio.history.count == 1 ? "" : "s")", role: .destructive) {
                Task { await studio.clearHistory() }
            }
        } message: {
            Text("The history folder is emptied. This cannot be undone.")
        }
    }
}

// MARK: - header

private struct StudioHeader: View {
    @ObservedObject var studio: StudioModel
    @ObservedObject var navigation: AppNavigation
    let historyVisible: Bool
    let toggleHistory: () -> Void

    var body: some View {
        PageHeader(navigation: navigation, title: "Studio") {
            if let runtime = studio.runtime, runtime.ready {
                Label("mflux \(runtime.version ?? "")", systemImage: "sparkles")
                    .font(mono(11)).foregroundStyle(C.green)
            }
            if studio.everConnected {
                Picker("Model", selection: Binding(get: { studio.selectedModelID ?? "" },
                                                   set: { studio.select($0) })) {
                    // the selected model is always listed, downloaded or not, so
                    // a first-time visitor sees which model the Studio means
                    ForEach(studio.models.filter {
                        $0.downloaded || $0.loaded || $0.id == studio.selectedModelID
                    }) { model in
                        Text(model.downloaded ? model.name : "\(model.name) (not downloaded)").tag(model.id)
                    }
                }
                .labelsHidden()
                .frame(width: 300)
                .help("Downloaded image models; download more in Models")
                Button(action: toggleHistory) {
                    Image(systemName: "sidebar.trailing")
                }
                .help(historyVisible ? "Hide queue and history" : "Show queue and history")
                .accessibilityLabel(historyVisible ? "Hide queue and history" : "Show queue and history")
            }
            Button("Models…") { navigation.show(.models) }
                .help("Download and manage image models")
        }
    }
}

private struct RuntimeBanner: View {
    let runtime: ImageRuntimeStatus
    @ObservedObject var studio: StudioModel

    private var status: String {
        switch runtime.status {
        case "installing":
            if let total = runtime.downloadTotal, total > 0, let done = runtime.downloadBytes {
                return "Installing the image runtime · \(humanBytes(done))/\(humanBytes(total))"
            }
            return "Installing the image runtime · \(runtime.stage ?? "preparing")"
        case "error": return runtime.error ?? "The image runtime could not be installed"
        default: return "Image generation needs the MFLUX runtime (mflux \(runtime.pinned ?? ""), about 210 MB)."
        }
    }

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: runtime.status == "error" ? "exclamationmark.triangle.fill" : "shippingbox")
                .foregroundStyle(runtime.status == "error" ? C.red : C.cyan)
            Text(status).font(.callout).foregroundStyle(C.fg).lineLimit(2)
            if runtime.status == "installing", let total = runtime.downloadTotal, total > 0,
               let done = runtime.downloadBytes {
                ProgressView(value: Double(done), total: Double(total)).frame(width: 160)
            }
            Spacer()
            if runtime.status == "error" {
                Button("Retry") { Task { await studio.repairRuntime() } }
            } else if runtime.status != "installing" {
                Button("Install") { Task { await studio.installRuntime(); await studio.refresh() } }
                    .buttonStyle(.borderedProminent)
                    .controlSize(.small)
            }
        }
        .padding(10)
        .background(C.fill(0.04), in: RoundedRectangle(cornerRadius: 8))
        .padding(.horizontal, 16)
        .padding(.bottom, 8)
    }
}

// MARK: - settings

private struct SettingsPanel: View {
    @ObservedObject var studio: StudioModel

    var body: some View {
        // the settings scroll; the memory line and Generate stay in view
        VStack(spacing: 0) {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                if let model = studio.selected {
                    modelBlock(model)
                }
                modePicker
                promptBlock
                if let model = studio.selected, model.negativePrompt {
                    negativeBlock
                }
                if studio.mode != .upscaling {
                    sizeBlock
                } else {
                    scaleBlock
                }
                stepsBlock
                if let model = studio.selected, model.guidance != nil || model.variants.contains("fill") {
                    guidanceBlock
                }
                seedBlock
                quantizeBlock
                referenceBlock
                DisclosureGroup("Advanced", isExpanded: $studio.showAdvanced) {
                    advancedBlock
                    historyToggle
                    policyPicker
                }
                .font(.callout)
            }
            .padding(12)
        }
        Divider().opacity(0.3)
        VStack(spacing: 8) {
            memoryBlock
            generateBlock
        }
        .padding(12)
        }
        .background(C.fill(0.03), in: RoundedRectangle(cornerRadius: 10))
    }

    private func modelBlock(_ model: ImageModelInfo) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                Text(model.name).font(.callout.weight(.semibold)).foregroundStyle(C.fg)
                if model.loaded { modelBadge("loaded", color: C.green) }
                if model.source == "community" || model.source == "local" { modelBadge(model.source!) }
                if !model.downloaded, model.download?.active != true { modelBadge("not downloaded", color: C.yellow) }
            }
            if let summary = model.summary {
                Text(summary).font(.system(size: 11)).foregroundStyle(C.dim).fixedSize(horizontal: false, vertical: true)
            }
            HStack(spacing: 8) {
                if let license = model.licenseName ?? model.license {
                    Text(license).font(mono(10)).foregroundStyle(C.dim)
                }
                if let url = model.hfURL {
                    Link(destination: url) { Image(systemName: "globe").font(.system(size: 10)) }
                        .buttonStyle(.plain).foregroundStyle(C.dim)
                        .help("Open \(model.repo ?? "") on Hugging Face")
                }
            }
            if model.download?.active == true {
                HStack(spacing: 8) {
                    ProgressView().controlSize(.small)
                    Text("\(humanBytes(model.download?.bytes ?? 0)) of \(humanBytes(model.download?.total ?? model.sizeBytes))")
                        .font(mono(10)).foregroundStyle(C.dim)
                    Button("Cancel") { Task { await studio.cancelDownload(model) } }.controlSize(.small)
                }
            } else if !model.downloaded {
                // a first-time visitor lands here: say what is missing and offer the way
                HStack(spacing: 8) {
                    Button("Download · \(humanBytes(model.sizeBytes))") { Task { await studio.download(model) } }
                        .controlSize(.small)
                        .help("Download the checkpoint from Hugging Face; generation waits for it")
                    if let failure = model.download?.error, !failure.isEmpty {
                        Text(failure).font(.system(size: 11)).foregroundStyle(C.red).lineLimit(2)
                    }
                }
                Text("Generation needs the checkpoint on disk first.")
                    .font(.system(size: 11)).foregroundStyle(C.dim)
            } else if !model.loaded {
                HStack(spacing: 8) {
                    Button("Load \(model.name)") { Task { await studio.loadModel() } }
                        .controlSize(.small)
                        .disabled(studio.busy)
                        .help("Load the model now; the first job otherwise loads it")
                    if model.download?.error != nil {
                        Button("Retry download") { Task { await studio.download(model) } }.controlSize(.small)
                    }
                    Spacer()
                    if let q = model.storedQuantize { Text("saved \(q)-bit").font(mono(10)).foregroundStyle(C.dim) }
                }
            }
        }
    }

    private var modePicker: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Mode").font(.callout).foregroundStyle(C.dim)
            Picker("Mode", selection: $studio.mode) {
                ForEach(studio.availableModes) { mode in
                    Text(mode.title).tag(mode)
                }
            }
            .pickerStyle(.menu)
            .labelsHidden()
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private var promptBlock: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Prompt").font(.callout).foregroundStyle(C.dim)
            TextEditor(text: $studio.prompt)
                .font(.system(size: 13))
                .frame(minHeight: 84)
                .scrollContentBackground(.hidden)
                .padding(6)
                .background(C.fill(0.05), in: RoundedRectangle(cornerRadius: 7))
                .accessibilityLabel("Prompt")
        }
    }

    private var negativeBlock: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Negative prompt").font(.callout).foregroundStyle(C.dim)
            TextField("What to avoid (used when guidance is above 1)", text: $studio.draft.negativePrompt)
                .textFieldStyle(.roundedBorder).font(.system(size: 12))
                .onChange(of: studio.draft.negativePrompt) { studio.settingsChanged() }
        }
    }

    private var sizeBlock: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Size").font(.callout).foregroundStyle(C.dim)
            Picker("Size", selection: Binding(
                get: { ResolutionPreset(width: studio.draft.width, height: studio.draft.height) },
                set: { preset in
                    studio.draft.width = preset.width
                    studio.draft.height = preset.height
                    studio.settingsChanged()
                })) {
                ForEach(resolutionPresets) { preset in
                    Text(preset.label).tag(preset)
                }
            }
            .pickerStyle(.menu).labelsHidden()
            HStack(spacing: 8) {
                numberField("Width", Binding(get: { studio.draft.width },
                                             set: { studio.draft.width = $0 / 16 * 16; studio.settingsChanged() }))
                numberField("Height", Binding(get: { studio.draft.height },
                                              set: { studio.draft.height = $0 / 16 * 16; studio.settingsChanged() }))
            }
            Text("Multiples of 16; larger images use more memory and take longer.")
                .font(.system(size: 10)).foregroundStyle(C.dim)
        }
    }

    /// A plain integer field: no digit grouping ("1024", never "1 024").
    private func numberField(_ title: String, _ value: Binding<Int>) -> some View {
        HStack(spacing: 4) {
            Text(title).font(.system(size: 11)).foregroundStyle(C.dim)
            TextField(title, text: Binding(
                get: { String(value.wrappedValue) },
                set: { text in
                    if let n = Int(text.trimmingCharacters(in: .whitespaces)), (16...8192).contains(n) {
                        value.wrappedValue = n
                    }
                }))
                .textFieldStyle(.roundedBorder).font(mono(11)).frame(width: 64)
                .accessibilityLabel(title)
        }
    }

    private var scaleBlock: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("Upscale").font(.callout).foregroundStyle(C.dim)
            Picker("Scale", selection: Binding(
                get: { Int(studio.draft.imageStrength) },
                set: { studio.draft.imageStrength = Double($0); studio.settingsChanged() })) {
                Text("2×").tag(2)
                Text("3×").tag(3)
                Text("4×").tag(4)
            }
            .pickerStyle(.segmented).labelsHidden()
            Text("The output keeps the input's aspect ratio; 4× of a 1024 px image is 4096 px.")
                .font(.system(size: 10)).foregroundStyle(C.dim)
        }
    }

    private var stepsBlock: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Steps").font(.callout).foregroundStyle(C.dim)
                Spacer()
                Text("\(studio.draft.steps)").font(mono(11)).foregroundStyle(C.fg)
            }
            Slider(value: Binding(get: { Double(studio.draft.steps) },
                                  set: { studio.draft.steps = max(1, Int($0.rounded())); studio.settingsChanged() }),
                   in: 1...60, step: 1)
                .accessibilityLabel("Inference steps")
        }
    }

    private var guidanceBlock: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Guidance").font(.callout).foregroundStyle(C.dim)
                Spacer()
                Text(studio.draft.guidance.map { String(format: "%.1f", $0) } ?? "—")
                    .font(mono(11)).foregroundStyle(C.fg)
            }
            Slider(value: Binding(get: { studio.draft.guidance ?? 1 },
                                  set: { studio.draft.guidance = ($0 * 10).rounded() / 10; studio.settingsChanged() }),
                   in: 1...20, step: 0.1)
                .accessibilityLabel("Guidance scale")
        }
    }

    private var seedBlock: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Seed").font(.callout).foregroundStyle(C.dim)
                Spacer()
                Toggle("Random", isOn: $studio.randomSeed).font(.system(size: 11)).fixedSize()
            }
            HStack(spacing: 6) {
                TextField("Seed", value: Binding(get: { studio.seed ?? 0 },
                                                 set: { studio.seed = Int($0); studio.randomSeed = false }),
                          format: .number)
                    .textFieldStyle(.roundedBorder).font(mono(11))
                    .disabled(studio.randomSeed)
                Button("New") { studio.seed = Int.random(in: 0..<Int(Int32.max)); studio.randomSeed = false }
                    .controlSize(.small)
                    .fixedSize()
            }
        }
    }

    private var quantizeBlock: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Quantization").font(.callout).foregroundStyle(C.dim)
                Spacer()
                Text(studio.selected?.quantizeLevels.isEmpty == true ? "stored" : "")
                    .font(mono(10)).foregroundStyle(C.dim)
            }
            Picker("Quantization", selection: Binding(
                get: { studio.draft.quantize ?? 0 },
                set: { studio.draft.quantize = $0 == 0 ? nil : $0; studio.settingsChanged() })) {
                Text("BF16").tag(0)
                Text("8-bit").tag(8)
                Text("4-bit").tag(4)
                if studio.showAdvanced {
                    Text("6-bit").tag(6)
                    Text("5-bit").tag(5)
                    Text("3-bit").tag(3)
                }
            }
            .pickerStyle(.segmented).labelsHidden()
            .disabled(studio.selected?.quantizeLevels.isEmpty == true)
        }
    }

    private var referenceBlock: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(studio.mode == .inpainting ? "Image and mask" : "Reference images")
                    .font(.callout).foregroundStyle(C.dim)
                Spacer()
                if studio.maxReferences > 0 {
                    Text("\(studio.references.count)/\(studio.maxReferences)").font(mono(10)).foregroundStyle(C.dim)
                }
            }
            ReferenceStrip(studio: studio)
            if studio.mode == .inpainting {
                HStack(spacing: 8) {
                    if studio.mask != nil {
                        Label("Mask ready", systemImage: "checkmark.circle").font(.system(size: 11)).foregroundStyle(C.green)
                        Button("Edit mask") { studio.maskEditorFor = studio.references.first.map { MaskTarget(path: $0.path) } }
                            .controlSize(.small)
                            .disabled(studio.references.isEmpty)
                        Button("Clear") { studio.clearMask() }.controlSize(.small)
                    } else {
                        Button("Paint mask…") { studio.maskEditorFor = studio.references.first.map { MaskTarget(path: $0.path) } }
                            .controlSize(.small)
                            .disabled(studio.references.isEmpty)
                    }
                    Spacer()
                }
            }
            if studio.mode == .imageToImage || (studio.mode == .editing && studio.references.count == 1) {
                HStack {
                    Text("Strength").font(.callout).foregroundStyle(C.dim)
                    Slider(value: Binding(get: { studio.draft.imageStrength },
                                          set: { studio.draft.imageStrength = ($0 * 20).rounded() / 20; studio.settingsChanged() }),
                           in: 0.05...1, step: 0.05)
                    Text(String(format: "%.2f", studio.draft.imageStrength)).font(mono(11)).frame(width: 34)
                }
                .accessibilityLabel("Image strength: how much of the input to keep")
            }
        }
    }

    @ViewBuilder private var advancedBlock: some View {
        VStack(alignment: .leading, spacing: 8) {
            Toggle("Step previews", isOn: $studio.previewEnabled)
                .help("Decode a small preview during generation (costs a little time)")
            if studio.selected?.lora == true {
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("LoRA adapters").font(.callout).foregroundStyle(C.dim)
                        Spacer()
                        Button("Add…") { studio.addLora() }.controlSize(.small)
                            .help("Local .safetensors adapters; MFLUX bakes them into the weights at load")
                    }
                    ForEach(studio.loras) { item in
                        HStack(spacing: 6) {
                            Text(item.name).font(mono(10)).lineLimit(1).truncationMode(.middle)
                            Slider(value: Binding(get: { item.scale }, set: { item.scale = ($0 * 20).rounded() / 20 }),
                                   in: 0.05...2, step: 0.05).frame(width: 90)
                            Text(String(format: "%.2f", item.scale)).font(mono(10)).frame(width: 32)
                            Button { studio.loras.removeAll { $0.id == item.id } } label: {
                                Image(systemName: "xmark.circle.fill")
                            }
                            .buttonStyle(.plain).foregroundStyle(C.dim)
                            .accessibilityLabel("Remove \(item.name)")
                        }
                    }
                }
            }
            if studio.selected?.fp16 == true {
                Toggle("Float16 compute", isOn: Binding(get: { studio.draft.fp16 },
                                                        set: { studio.draft.fp16 = $0; studio.settingsChanged() }))
                    .help("Faster on M1-family GPUs; changes the image slightly")
            }
            Picker("Format", selection: Binding(get: { studio.draft.format },
                                                set: { studio.draft.format = $0; studio.settingsChanged() })) {
                Text("PNG").tag("png")
                Text("JPEG").tag("jpeg")
            }
            .pickerStyle(.segmented).labelsHidden()
            if studio.draft.format == "jpeg" {
                HStack {
                    Text("Quality").font(.system(size: 11)).foregroundStyle(C.dim)
                    Slider(value: Binding(get: { Double(studio.draft.jpegQuality) },
                                          set: { studio.draft.jpegQuality = Int($0); studio.settingsChanged() }),
                           in: 30...100, step: 1)
                    Text("\(studio.draft.jpegQuality)").font(mono(11)).frame(width: 26)
                }
            }
        }
        .padding(.top, 6)
    }

    private var memoryBlock: some View {
        VStack(alignment: .leading, spacing: 4) {
            if let estimate = studio.estimate {
                let allowed = estimate.decision.allowed
                let need = estimate.loaded ? estimate.estimate.generationPeakBytes
                    : max(estimate.estimate.loadPeakBytes, estimate.estimate.generationPeakBytes)
                let summary = "Needs ~" + humanBytes(need) + " · " + humanBytes(estimate.availableBytes)
                    + " free" + (estimate.loaded ? " · model loaded" : "")
                if !allowed, let reason = estimate.decision.reason {
                    // One message only: the reason already names the need and
                    // the budget's available bytes. A second "Needs ~X · Y
                    // free" line used a different "free" and contradicted it.
                    HStack(spacing: 6) {
                        Image(systemName: "exclamationmark.triangle")
                            .foregroundStyle(C.red)
                            .accessibilityHidden(true)
                        Text(reason).font(.system(size: 11)).foregroundStyle(C.yellow)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    if estimate.decision.needsUnload {
                        Toggle("Unload the text model first", isOn: $studio.needsUnloadApproval)
                            .font(.system(size: 11))
                    }
                    if estimate.decision.forceRequired {
                        Toggle("Load anyway (may push the Mac into swap)", isOn: $studio.needsForceApproval)
                            .font(.system(size: 11))
                    }
                } else {
                    HStack(spacing: 6) {
                        Image(systemName: allowed ? "checkmark.circle" : "exclamationmark.triangle")
                            .foregroundStyle(allowed ? C.green : C.red)
                            .accessibilityHidden(true)
                        Text(summary)
                            .font(mono(10)).foregroundStyle(allowed ? C.dim : C.red)
                            .lineLimit(2)
                    }
                    if estimate.decision.warn {
                        // the budget's "free" is what remains after its margins; name the number
                        let left = max(0, (estimate.decision.freeBytes ?? 0) - need)
                        Text("Fits, but only ~\(humanBytes(left)) would stay free after loading; expect some swapping.")
                            .font(.system(size: 11)).foregroundStyle(C.yellow)
                    }
                }
            }
        }
    }

    private var historyToggle: some View {
        Toggle("Keep a history of generated images", isOn: Binding(
            get: { studio.catalog?.settings.history ?? true },
            set: { value in Task { await studio.setHistory(value) } }))
            .help("Off: only the newest result is kept. On: pruning follows the size limit and retention window in image-settings.json")
    }

    private var policyPicker: some View {
        Picker("Policy", selection: Binding(get: { studio.policy },
                                            set: { newValue in
            studio.policy = newValue
            Task { await studio.setPolicy(newValue) }
        })) {
            Text("Concurrent").tag("concurrent")
            Text("Exclusive").tag("exclusive")
            Text("Manual").tag("manual")
        }
        .pickerStyle(.menu)
        .help("Concurrent keeps the text model loaded; exclusive unloads it (with approval); manual leaves it to you")
    }

    private var generateBlock: some View {
        HStack {
            if let running = studio.running {
                Button(role: .destructive) { Task { await studio.cancel(running) } } label: {
                    Label("Cancel", systemImage: "stop.circle")
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.cancelAction)
            } else {
                Button { Task { await studio.generate() } } label: {
                    Label(studio.queued.isEmpty ? "Generate" : "Add to queue", systemImage: "wand.and.stars")
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
                .disabled(studio.busy || studio.prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                          || studio.selectedModelID == nil || studio.selected?.downloaded != true)
            }
            Spacer()
            if !studio.queued.isEmpty {
                Text("\(studio.queued.count) queued").font(mono(10)).foregroundStyle(C.dim)
            }
        }
    }
}

private struct ReferenceStrip: View {
    @ObservedObject var studio: StudioModel

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if studio.references.isEmpty {
                Text("Drop images here, paste, or use Add.")
                    .font(.system(size: 11)).foregroundStyle(C.dim)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(8)
                    .background(
                        RoundedRectangle(cornerRadius: 7)
                            .strokeBorder(style: StrokeStyle(lineWidth: 1, dash: [4]))
                            .foregroundColor(C.dim.opacity(0.6)))
            } else {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 8) {
                        ForEach(studio.references.sorted { $0.order < $1.order }) { item in
                            ReferenceThumb(item: item,
                                           onRemove: { studio.removeReference(item) },
                                           onMove: { path, index in studio.moveReference(path: path, toIndex: index) })
                        }
                    }
                }
            }
            HStack(spacing: 8) {
                Button("Add…") { openPanel() }.controlSize(.small)
                Button("Paste") { Task { await studio.paste() } }
                    .controlSize(.small)
                    .keyboardShortcut("v", modifiers: [.command, .shift])
                    .help("Paste an image from the clipboard; ⌘V does this outside the prompt field")
                Spacer()
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            Task { for url in urls { await studio.addReference(url: url) } }
            return !urls.isEmpty
        }
    }

    private func openPanel() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.png, .jpeg, .tiff, .image]
        panel.allowsMultipleSelection = true
        guard panel.runModal() == .OK else { return }
        Task { for url in panel.urls { await studio.addReference(url: url) } }
    }
}

private struct ReferenceThumb: View {
    @ObservedObject var item: ReferenceItem
    let onRemove: () -> Void
    /// Move the reference at `path` to `index`; dropping one thumb on another reorders.
    let onMove: (_ path: String, _ index: Int) -> Void

    var body: some View {
        ZStack(alignment: .topTrailing) {
            Group {
                if let image = item.image {
                    Image(nsImage: image).resizable().scaledToFill()
                } else {
                    RoundedRectangle(cornerRadius: 6).fill(C.barBg)
                }
            }
            .frame(width: 64, height: 64)
            .clipShape(RoundedRectangle(cornerRadius: 6))
            .accessibilityHidden(true)
            Button(action: onRemove) { Image(systemName: "xmark.circle.fill").foregroundStyle(C.fg) }
                .buttonStyle(.plain).padding(2)
                .accessibilityLabel("Remove reference image")
        }
        .overlay(alignment: .bottomLeading) {
            // explicit colors: the badge sits on a photo, whatever the appearance
            Text("\(item.order + 1)").font(mono(9, .semibold)).foregroundStyle(Color.white)
                .padding(2).background(Color.black.opacity(0.5), in: RoundedRectangle(cornerRadius: 3))
                .padding(3)
        }
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Reference \(item.order + 1): \((item.path as NSString).lastPathComponent)")
        .accessibilityAction(named: "Move earlier") { onMove(item.path, max(0, item.order - 1)) }
        .accessibilityAction(named: "Move later") { onMove(item.path, item.order + 1) }
        .draggable(item.path) { Color.black.opacity(0.001).frame(width: 64, height: 64) }
        .dropDestination(for: String.self) { paths, _ in
            guard let path = paths.first else { return false }
            onMove(path, item.order)
            return true
        }
    }
}

// MARK: - canvas

private struct CanvasPanel: View {
    @ObservedObject var studio: StudioModel

    var body: some View {
        VStack(spacing: 10) {
            ZStack {
                RoundedRectangle(cornerRadius: 10).fill(C.canvas)
                if let image = studio.compareOriginal ? original : (studio.preview ?? studio.result) {
                    Image(nsImage: image)
                        .resizable()
                        .scaledToFit()
                        .padding(8)
                        .transition(.opacity)
                        .id(image === studio.result ? "result" : "preview")
                        .accessibilityLabel(imageAccessibilityLabel)
                } else if let job = studio.resultJob, job.state != "completed" {
                    failurePanel(job)
                } else {
                    VStack(spacing: 8) {
                        Image(systemName: "photo.artframe").font(.system(size: 36)).foregroundStyle(C.dim)
                            .accessibilityHidden(true)
                        Text(studio.selected?.downloaded == false
                             ? "The model downloads first; generation starts from here."
                             : "Describe an image and press Generate")
                            .font(.callout).foregroundStyle(C.dim)
                    }
                }
                if let running = studio.running, !running.isTerminal {
                    progressOverlay(running)
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .clipShape(RoundedRectangle(cornerRadius: 10))
            .dropDestination(for: URL.self) { urls, _ in
                Task { for url in urls { await studio.addReference(url: url) } }
                return !urls.isEmpty
            }
            .contextMenu {
                if studio.result != nil {
                    Button("Save As…") { studio.exportSaveAs() }
                    Button("Copy Image") { studio.exportCopy() }
                    Button("Show in Finder") { studio.reveal() }
                }
            }
            if let job = studio.resultJob, job.state == "completed" {
                HStack(spacing: 10) {
                    Text(verbatim: "\(job.width ?? 0) × \(job.height ?? 0)").font(mono(10)).foregroundStyle(C.dim)
                        .lineLimit(1).fixedSize(horizontal: true, vertical: false)
                    if let timing = job.timing, let seconds = timing.generationSeconds {
                        Text(String(format: "%.1fs · %d steps", seconds, timing.steps ?? 0))
                            .font(mono(10)).foregroundStyle(C.dim)
                            .lineLimit(1).fixedSize(horizontal: true, vertical: false)
                    }
                    if let peak = job.memory?.peakBytes, peak > 0 {
                        Text("peak \(humanBytes(peak))").font(mono(10)).foregroundStyle(C.dim)
                            .lineLimit(1).fixedSize(horizontal: true, vertical: false)
                    }
                    Text(job.modelName ?? job.model).font(mono(10)).foregroundStyle(C.dim).lineLimit(1).truncationMode(.middle)
                    Spacer()
                }
            }
            canvasToolbar
        }
    }

    private var imageAccessibilityLabel: String {
        if let job = studio.resultJob, let width = job.width, let height = job.height {
            return "Result image, \(width) by \(height)"
        }
        return "Result image"
    }

    /// A job that produced nothing still says why, and offers to try again.
    private func failurePanel(_ job: ImageJob) -> some View {
        VStack(spacing: 8) {
            Image(systemName: job.state == "failed" ? "exclamationmark.triangle" : "nosign")
                .font(.system(size: 32))
                .foregroundStyle(job.state == "failed" ? C.red : C.dim)
                .accessibilityHidden(true)
            Text(job.state == "failed" ? "Generation failed" : job.state == "cancelled" ? "Cancelled" : "Interrupted")
                .font(.headline).foregroundStyle(C.fg)
            Text(job.error ?? job.title)
                .font(.callout).foregroundStyle(C.dim)
                .multilineTextAlignment(.center)
                .lineLimit(4)
                .frame(maxWidth: 360)
            Button("Retry") { Task { await studio.retry(job) } }
                .disabled(studio.busy)
        }
        .padding(20)
    }

    private var original: NSImage? {
        studio.references.sorted { $0.order < $1.order }.first?.image
    }

    private func progressOverlay(_ job: ImageJob) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                if studio.progress.stage == "loading_model" || studio.progress.stage == "loading" {
                    ProgressView().progressViewStyle(.linear).frame(width: 120)
                } else if let steps = studio.progress.steps, steps > 0, let step = studio.progress.step {
                    ProgressView(value: Double(step), total: Double(steps)).frame(width: 160)
                    Text("step \(step)/\(steps)").font(mono(11)).foregroundStyle(Color.white)
                } else {
                    ProgressView().controlSize(.small)
                }
                Text(stageLabel).font(mono(11)).foregroundStyle(Color.white)
            }
            HStack(spacing: 12) {
                if let elapsed = studio.progress.elapsed, elapsed > 0 {
                    Text(String(format: "elapsed %.0fs", elapsed)).font(mono(10)).foregroundStyle(Color.white.opacity(0.7))
                }
                if let eta = studio.progress.eta, eta > 0, (studio.progress.step ?? 0) >= 2 {
                    Text(String(format: "about %.0fs left", eta)).font(mono(10)).foregroundStyle(Color.white.opacity(0.7))
                }
                if let sps = studio.progress.secondsPerStep, sps > 0 {
                    Text(String(format: "%.2f s/step", sps)).font(mono(10)).foregroundStyle(Color.white.opacity(0.7))
                }
            }
            Text(job.title).font(.system(size: 11)).foregroundStyle(Color.white.opacity(0.7)).lineLimit(1)
        }
        .padding(10)
        .background(Color.black.opacity(0.65), in: RoundedRectangle(cornerRadius: 8))
        .padding(10)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .bottom)
    }

    private var stageLabel: String {
        switch studio.progress.stage ?? "" {
        case "queued": return "Queued"
        case "loading_model": return "Loading model"
        case "unloading_text_model": return "Unloading text model"
        case "encoding_prompt": return "Encoding prompt"
        case "processing_references": return "Processing references"
        case "generating": return "Generating"
        case "decoding": return "Decoding"
        case "saving": return "Saving"
        default: return "Working"
        }
    }

    /// The result's actions: nothing to act on, nothing to show. Labels where
    /// the canvas has room; tooltips everywhere.
    @ViewBuilder private var canvasToolbar: some View {
        if studio.result != nil || studio.resultJob != nil {
            HStack(spacing: 6) {
                toolbarButton("arrow.counterclockwise", "Regenerate with the same seed",
                              disabled: studio.resultJob == nil || studio.running != nil) { studio.regenerate() }
                toolbarButton("square.on.square", "Variations: same settings, new seeds",
                              disabled: studio.resultJob == nil || studio.running != nil) { studio.variations() }
                toolbarButton("photo.on.rectangle", "Edit result: use it as the next reference",
                              disabled: studio.resultJob?.path == nil || studio.selected?.img2img != true) { studio.editResult() }
                Spacer()
                if studio.references.first?.image != nil {
                    Button { studio.compareOriginal.toggle() } label: {
                        Label(studio.compareOriginal ? "Original" : "Compare", systemImage: "eye")
                    }
                    .help("Show the reference image instead of the result")
                }
                toolbarButton("doc.on.doc", "Copy the image to the clipboard",
                              label: "Copy", disabled: studio.result == nil) { studio.exportCopy() }
                toolbarButton("square.and.arrow.down", "Save the image as PNG",
                              label: "Save", disabled: studio.result == nil) { studio.exportSaveAs() }
                toolbarButton("folder", "Show the image in Finder",
                              disabled: studio.resultJob?.path == nil) { studio.reveal() }
            }
            .controlSize(.small)
            .font(.system(size: 11))
            .lineLimit(1)
        }
    }

    private func toolbarButton(_ icon: String, _ help: String, label: String? = nil,
                               disabled: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            if let label {
                Label(label, systemImage: icon)
            } else {
                Image(systemName: icon).frame(width: 16)
            }
        }
        .disabled(disabled)
        .help(help)
        .accessibilityLabel(help)
    }
}

// MARK: - history

private struct HistoryPanel: View {
    @ObservedObject var studio: StudioModel

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Queue").font(.headline)
                Spacer()
                if !studio.history.isEmpty {
                    Button("Clear") { studio.confirmClear = true }.controlSize(.small)
                        .help("Delete every stored generation; asks first")
                }
            }
            if studio.queued.isEmpty && studio.running == nil {
                Text("Nothing queued").font(.system(size: 11)).foregroundStyle(C.dim)
            } else {
                ScrollView {
                    VStack(spacing: 4) {
                        if let running = studio.running {
                            QueueRow(job: running, active: true, studio: studio)
                        }
                        ForEach(studio.queued) { job in
                            QueueRow(job: job, active: false, studio: studio)
                        }
                    }
                }
                .frame(maxHeight: 160)
            }
            Text("History").font(.headline)
            if studio.history.isEmpty {
                Text("Generated images appear here.").font(.system(size: 11)).foregroundStyle(C.dim)
                Spacer()
            } else {
                ScrollView {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 84, maximum: 120), spacing: 6)],
                              spacing: 6) {
                        ForEach(studio.history) { entry in
                            HistoryCell(entry: entry, selected: entry.id == studio.selectedHistory) {
                                studio.show(entry.job)
                            }
                            .contextMenu {
                                Button("Use as reference") { studio.useAsReference(entry.job) }
                                    .disabled(entry.job.path == nil)
                                Button("Show in Finder") {
                                    if let path = entry.job.path {
                                        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
                                    }
                                }
                                Button("Delete", role: .destructive) { studio.pendingDelete = entry }
                            }
                        }
                    }
                }
            }
        }
        .padding(12)
        .background(C.fill(0.03), in: RoundedRectangle(cornerRadius: 10))
    }
}

private struct QueueRow: View {
    let job: ImageJob
    let active: Bool
    @ObservedObject var studio: StudioModel

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: active ? "gearshape.2" : "clock")
                .foregroundStyle(active ? C.cyan : C.dim).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 2) {
                Text(job.title).font(.system(size: 11)).foregroundStyle(C.fg).lineLimit(1)
                Text(active ? (studio.progress.stage ?? job.state).replacingOccurrences(of: "_", with: " ")
                            : "Queued · position \((job.queuePosition ?? 0) + 1)")
                    .font(mono(10)).foregroundStyle(C.dim)
            }
            Spacer()
            if !active {
                Button("↑") { Task { await studio.reorder(job, "up") } }.buttonStyle(.plain)
                    .accessibilityLabel("Move up")
                Button("↓") { Task { await studio.reorder(job, "down") } }.buttonStyle(.plain)
                    .accessibilityLabel("Move down")
            }
            Button(role: .destructive) { Task { await studio.cancel(job) } } label: {
                Image(systemName: "xmark.circle.fill")
            }
            .buttonStyle(.plain).foregroundStyle(C.red)
            .accessibilityLabel("Cancel job")
        }
        .padding(6)
        .background(C.fill(active ? 0.08 : 0.04), in: RoundedRectangle(cornerRadius: 6))
    }
}

private struct HistoryCell: View {
    @ObservedObject var entry: HistoryEntry
    let selected: Bool
    let onSelect: () -> Void

    private var job: ImageJob { entry.job }

    private var label: String {
        if job.state == "completed" {
            if let width = job.width, let height = job.height {
                return "Generated image, \(width) by \(height)"
            }
            return "Generated image"
        }
        return "\(job.stateLabel): \(job.title)"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 3) {
            ZStack {
                RoundedRectangle(cornerRadius: 6).fill(C.barBg)
                if let image = entry.image {
                    Image(nsImage: image).resizable().scaledToFill()
                        .frame(minWidth: 60, minHeight: 60)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                } else if job.state != "completed" {
                    Image(systemName: job.state == "failed" ? "exclamationmark.triangle" : "nosign")
                        .foregroundStyle(job.state == "failed" ? C.red : C.dim).font(.system(size: 20))
                }
            }
            .frame(height: 84)
            .frame(maxWidth: .infinity)
            .overlay(RoundedRectangle(cornerRadius: 6)
                .strokeBorder(selected ? C.cyan : Color.clear, lineWidth: 2))
            .onAppear { entry.load() }
            Group {
                if job.state == "completed" {
                    Text(verbatim: "\(job.width ?? 0)×\(job.height ?? 0)")
                        .help("\(job.timing?.steps ?? 0) steps in \(job.timing?.generationSeconds ?? 0)s · \(job.modelName ?? job.model)")
                } else {
                    Text(verbatim: "\(job.stateLabel)")
                }
            }
            .font(mono(10)).foregroundStyle(job.state == "failed" ? C.red : C.dim)
            .lineLimit(1).truncationMode(.middle)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(label)
        .selectableRow("Show this image", action: onSelect)
    }
}

// MARK: - model import

/// The registration form; a class because @State needs the SwiftUI macro
/// plugin, which a plain swiftc build cannot load.
@MainActor
final class ImportForm: ObservableObject {
    @Published var base = ""
    @Published var modelID = ""
    @Published var name = ""
    @Published var source = "hf"
    @Published var repo = ""
    @Published var path = ""
    @Published var storedQuantize: Int?
    @Published var error: String?
    @Published var submitting = false

    var valid: Bool {
        !base.isEmpty && !modelID.trimmingCharacters(in: .whitespaces).isEmpty
            && (source == "hf" ? repo.contains("/") : !path.isEmpty)
    }
}

struct ImportModelSheet: View {
    @ObservedObject var studio: StudioModel
    @StateObject private var form = ImportForm()
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Register a checkpoint").font(.title3.weight(.semibold))
            Text("Community fine-tunes, mflux-save outputs and local directories that load with one of the MFLUX base models.")
                .font(.callout).foregroundStyle(C.dim)
            Picker("Base model", selection: $form.base) {
                Text("Choose…").tag("")
                ForEach(studio.models.filter { $0.source == "upstream" }) { model in
                    Text(model.name).tag(model.id)
                }
            }
            Picker("Source", selection: $form.source) {
                Text("Hugging Face repository").tag("hf")
                Text("Local folder").tag("local")
            }
            .pickerStyle(.segmented)
            if form.source == "hf" {
                TextField("org/model", text: $form.repo).textFieldStyle(.roundedBorder).font(mono(12))
            } else {
                HStack {
                    TextField("/path/to/checkpoint", text: $form.path).textFieldStyle(.roundedBorder).font(mono(12))
                    Button("Choose…") {
                        let panel = NSOpenPanel()
                        panel.canChooseDirectories = true
                        panel.canChooseFiles = false
                        panel.allowsMultipleSelection = false
                        if panel.runModal() == .OK { form.path = panel.url?.path ?? "" }
                    }
                }
            }
            TextField("ID (lowercase, dashes)", text: $form.modelID).textFieldStyle(.roundedBorder).font(mono(12))
            TextField("Name (optional)", text: $form.name).textFieldStyle(.roundedBorder)
            Picker("Already quantized", selection: Binding(get: { form.storedQuantize ?? 0 },
                                                           set: { form.storedQuantize = $0 == 0 ? nil : $0 })) {
                Text("No").tag(0)
                ForEach([3, 4, 5, 6, 8], id: \.self) { Text("\($0)-bit").tag($0) }
            }
            Text("The base model decides what the checkpoint can do. Registration checks for an MFLUX layout (model_index.json) and refuses language or vision-language checkpoints; nothing is downloaded or executed.")
                .font(.system(size: 10)).foregroundStyle(C.dim).fixedSize(horizontal: false, vertical: true)
            if let error = form.error { Text(error).foregroundStyle(C.red).font(.callout) }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Register") { Task { await submit() } }
                    .buttonStyle(.borderedProminent)
                    .keyboardShortcut(.defaultAction)
                    .disabled(!form.valid || form.submitting)
            }
        }
        .padding(20)
        .frame(width: 480)
        .background(C.surface)
    }

    private func submit() async {
        form.submitting = true
        defer { form.submitting = false }
        var body: [String: Any] = ["base_model": form.base, "model_id": form.modelID.lowercased()]
        if !form.name.isEmpty { body["name"] = form.name }
        if form.source == "hf" { body["repo"] = form.repo } else { body["path"] = form.path }
        if let stored = form.storedQuantize { body["stored_quantize"] = stored }
        var request = URLRequest(url: studio.baseURL.appendingPathComponent("images/models/import"))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        do {
            let (data, response) = try await URLSession.shared.data(for: request)
            let decoder = JSONDecoder()
            if (response as? HTTPURLResponse)?.statusCode == 201 {
                dismiss()
                await studio.refresh()
            } else {
                form.error = (try? decoder.decode(RuntimeErrorPayload.self, from: data))?.error
                    ?? "Registration failed"
            }
        } catch { form.error = error.localizedDescription }
    }
}

// MARK: - mask editor

struct MaskTarget: Identifiable {
    let id = UUID()
    let path: String
}

private struct MaskEditorSheet: View {
    let base: String
    let existing: String?
    let onDone: (Data) -> Void
    @StateObject private var painter = MaskPainter()
    @Environment(\.dismiss) private var dismiss

    var body: some View {
        VStack(spacing: 12) {
            HStack {
                Text("Paint the area to regenerate").font(.title3.weight(.semibold))
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Use mask") {
                    if let data = painter.png() { onDone(data) }
                    dismiss()
                }
                .buttonStyle(.borderedProminent)
                .keyboardShortcut(.defaultAction)
                .disabled(!painter.hasRegion)
            }
            HStack(spacing: 12) {
                Picker("Tool", selection: $painter.erasing) {
                    Image(systemName: "paintbrush.pointed").tag(false)
                    Image(systemName: "eraser").tag(true)
                }
                .pickerStyle(.segmented).frame(width: 90)
                Text("Brush").font(.callout).foregroundStyle(C.dim)
                Slider(value: $painter.brush, in: 4...120, step: 2).frame(width: 160)
                Text("\(Int(painter.brush))").font(mono(11)).frame(width: 30)
                Button("Undo") { painter.undo() }.keyboardShortcut("z")
                Button("Clear") { painter.reset() }
                Button("Import…") { painter.importMask(base: base) }
                Button("Export…") { painter.export() }
                Spacer()
            }
            .controlSize(.small)
            .font(.system(size: 11))
            if let image = painter.display {
                GeometryReader { geo in
                    let fitted = fittedFrame(image.size, in: geo.size)
                    ZStack(alignment: .topLeading) {
                        Color.black.opacity(0.3)
                        Image(nsImage: image)
                            .interpolation(.high)
                            .resizable()
                            .frame(width: fitted.width, height: fitted.height)
                            .position(x: fitted.midX, y: fitted.midY)
                            .gesture(
                                DragGesture(minimumDistance: 0)
                                    .onChanged { painter.stroke(at: $0.location, in: fitted) }
                                    .onEnded { _ in painter.endStroke() })
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 8))
            } else {
                Text("The reference image could not be read.").foregroundStyle(C.red)
            }
        }
        .padding(16)
        .frame(minWidth: 760, minHeight: 620)
        .background(C.surface)
        .onAppear { painter.load(base: base, existing: existing) }
    }

    private func fittedFrame(_ imageSize: NSSize, in container: NSSize) -> CGRect {
        guard imageSize.width > 0, imageSize.height > 0 else { return .zero }
        let scale = min(container.width / imageSize.width, container.height / imageSize.height)
        let size = NSSize(width: imageSize.width * scale, height: imageSize.height * scale)
        return CGRect(x: (container.width - size.width) / 2, y: (container.height - size.height) / 2,
                      width: size.width, height: size.height)
    }
}

/// Paints a white-on-black mask at the image's own resolution.
@MainActor
final class MaskPainter: ObservableObject {
    @Published var brush: Double = 48
    @Published var erasing = false
    @Published var display: NSImage?
    @Published var hasRegion = false
    private var width = 0
    private var height = 0
    private var mask: [UInt8] = []
    private var base: NSImage?
    private var undoStack: [[UInt8]] = []
    private var last: CGPoint?

    func load(base path: String, existing: String?) {
        base = NSImage(contentsOfFile: path)
        guard let cg = base?.cgImage(forProposedRect: nil, context: nil, hints: nil) else { return }
        width = cg.width
        height = cg.height
        mask = [UInt8](repeating: 0, count: width * height)
        if let existing, let image = NSImage(contentsOfFile: existing),
           let existingCG = image.cgImage(forProposedRect: nil, context: nil, hints: nil) {
            // the service stores masks white-on-black at the upload's size
            let scaled = NSImage(size: NSSize(width: width, height: height), flipped: false) { rect in
                image.draw(in: rect)
                return true
            }
            if let data = scaled.cgImage(forProposedRect: nil, context: nil, hints: nil)?.dataProvider?.data,
               let ptr = CFDataGetBytePtr(data) {
                let bytesPerRow = CFDataGetLength(data) / max(1, height)
                for y in 0..<height where y < existingCG.height {
                    for x in 0..<width where x < existingCG.width {
                        let offset = y * bytesPerRow + x * 4
                        mask[y * width + x] = ptr[offset] > 127 ? 255 : 0
                    }
                }
            }
        }
        render()
    }

    func stroke(at point: CGPoint, in frame: CGRect) {
        guard frame.width > 0, width > 0 else { return }
        let x = (point.x - frame.minX) / frame.width * CGFloat(width)
        let y = (point.y - frame.minY) / frame.height * CGFloat(height)
        let radius = brush / 2 * CGFloat(width) / frame.width
        if last == nil { undoStack.append(mask); if undoStack.count > 25 { undoStack.removeFirst() } }
        paint(x: x, y: y, radius: radius)
        if let last { line(from: last, to: CGPoint(x: x, y: y), radius: radius) }
        last = CGPoint(x: x, y: y)
        render()
    }

    func endStroke() { last = nil }

    private func line(from: CGPoint, to: CGPoint, radius: CGFloat) {
        let steps = max(1, Int(hypot(to.x - from.x, to.y - from.y) / max(1, radius / 4)))
        for i in 0...steps {
            let t = CGFloat(i) / CGFloat(steps)
            paint(x: from.x + (to.x - from.x) * t, y: from.y + (to.y - from.y) * t, radius: radius)
        }
    }

    private func paint(x: CGFloat, y: CGFloat, radius: CGFloat) {
        let value: UInt8 = erasing ? 0 : 255
        let r = Int(radius.rounded(.up))
        let cx = Int(x.rounded()), cy = Int(y.rounded())
        for dy in -r...r {
            let yy = cy + dy
            guard yy >= 0, yy < height else { continue }
            for dx in -r...r {
                let xx = cx + dx
                guard xx >= 0, xx < width else { continue }
                if dx * dx + dy * dy <= r * r { mask[yy * width + xx] = value }
            }
        }
    }

    func undo() {
        if let previous = undoStack.popLast() { mask = previous; render() }
    }

    func reset() {
        undoStack.append(mask)
        mask = [UInt8](repeating: 0, count: width * height)
        render()
    }

    func png() -> Data? {
        guard width > 0 else { return nil }
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        for i in 0..<(width * height) {
            rgba[i * 4] = mask[i]; rgba[i * 4 + 1] = mask[i]; rgba[i * 4 + 2] = mask[i]; rgba[i * 4 + 3] = 255
        }
        let data = Data(rgba)
        guard let provider = CGDataProvider(data: data as CFData),
              let cg = CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                               bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                               bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                               provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
        else { return nil }
        let rep = NSBitmapImageRep(cgImage: cg)
        return rep.representation(using: .png, properties: [:])
    }

    func importMask(base path: String) {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.png, .jpeg, .image]
        guard panel.runModal() == .OK, let url = panel.url, let image = NSImage(contentsOf: url) else { return }
        let scaled = NSImage(size: NSSize(width: width, height: height), flipped: false) { rect in
            image.draw(in: rect)
            return true
        }
        guard let cg = scaled.cgImage(forProposedRect: nil, context: nil, hints: nil),
              let data = cg.dataProvider?.data, let ptr = CFDataGetBytePtr(data) else { return }
        let bytesPerRow = CFDataGetLength(data) / max(1, height)
        undoStack.append(mask)
        for y in 0..<height {
            for x in 0..<width {
                let offset = y * bytesPerRow + x * (cg.bitsPerPixel / 8)
                mask[y * width + x] = ptr[offset] > 127 ? 255 : 0
            }
        }
        render()
    }

    func export() {
        guard let data = png() else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = "mask.png"
        if panel.runModal() == .OK { try? data.write(to: panel.url!) }
    }

    private func render() {
        guard let cg = base?.cgImage(forProposedRect: nil, context: nil, hints: nil), width > 0 else { return }
        let scale = min(1, 1024.0 / CGFloat(max(width, height)))
        let w = Int(CGFloat(width) * scale), h = Int(CGFloat(height) * scale)
        let colorSpace = CGColorSpaceCreateDeviceRGB()
        guard let context = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8,
                                      bytesPerRow: w * 4, space: colorSpace,
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return }
        context.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        guard let buffer = context.data else { return }
        let pixels = buffer.bindMemory(to: UInt8.self, capacity: w * h * 4)
        for y in 0..<h {
            for x in 0..<w {
                let sx = min(width - 1, Int(CGFloat(x) / scale)), sy = min(height - 1, Int(CGFloat(y) / scale))
                let on = mask[sy * width + sx] > 127
                let offset = (y * w + x) * 4
                if on {
                    pixels[offset] = UInt8(min(255, Int(pixels[offset]) / 3 + 170))
                    pixels[offset + 1] = UInt8(Int(pixels[offset + 1]) / 3)
                    pixels[offset + 2] = UInt8(Int(pixels[offset + 2]) / 3)
                } else {
                    pixels[offset] = UInt8(Double(pixels[offset]) * 0.55)
                    pixels[offset + 1] = UInt8(Double(pixels[offset + 1]) * 0.55)
                    pixels[offset + 2] = UInt8(Double(pixels[offset + 2]) * 0.55)
                }
            }
        }
        if let image = context.makeImage() {
            display = NSImage(cgImage: image, size: NSSize(width: w, height: h))
        }
        hasRegion = mask.contains(255)
    }
}
