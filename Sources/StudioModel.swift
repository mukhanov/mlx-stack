import AppKit
import Foundation
import SwiftUI
import UniformTypeIdentifiers

// StudioModel.swift — the state behind the Studio workspace: the image
// catalog, the MFLUX runtime, per-model generation settings, reference
// images, the job queue and history. Talks to the app's local API
// (/images/…) with the same URLSession rules as PanelModel; progress and
// step previews of the running job arrive as server-sent events.

// MARK: - payload

struct ImageDownload: Decodable {
    let active: Bool
    let error: String?
    let bytes: Int64
    let total: Int64
    let rate: Double
}

struct ImageGenerationSettings: Decodable {
    var width = 1024
    var height = 1024
    var steps = 4
    var guidance: Double?
    var negativePrompt = ""
    var imageStrength = 0.6
    var quantize: Int?
    var fp16 = false
    var format = "png"
    var jpegQuality = 92
}

struct ImageModelInfo: Decodable, Identifiable {
    let id: String
    let name: String
    let family: String?
    let repo: String?
    let revision: String?
    let path: String?
    let source: String?
    let variants: [String]
    let capabilities: [String]
    let steps: Int?
    let guidance: Double?
    let negativePrompt: Bool
    let fp16: Bool
    let lora: Bool
    let img2img: Bool
    let references: Int
    let referencesNote: String?
    let mask: Bool
    let quantizeLevels: [Int]
    let storedQuantize: Int?
    let license: String?
    let licenseName: String?
    let licenseUrl: String?
    let gated: Bool
    let summary: String?
    let sizeBytes: Int64
    let downloaded: Bool
    let loaded: Bool
    let download: ImageDownload?
    let minRamBytes: Int64
    let fits: Bool
    let settings: ImageGenerationSettings

    var hfURL: URL? {
        repo.map { URL(string: "https://huggingface.co/\($0)")! }
    }
    /// A checkpoint the Studio can run now: downloaded, on a machine that fits it.
    var runnable: Bool { downloaded && fits }
    var isUpscaler: Bool { variants == ["upscale"] }
    var maxReferences: Int { isUpscaler ? 1 : references }
}

struct ImageRuntimeStatus: Decodable {
    let status: String
    let ready: Bool
    let version: String?
    let pinned: String?
    let stage: String?
    let error: String?
    let downloadBytes: Int64?
    let downloadTotal: Int64?
    let logTail: [String]?
}

struct ImageServiceSettings: Decodable {
    var policy = "concurrent"
    var history = true
    var preview = false
    var idleUnloadSeconds = 1800
    var historyLimitMb = 2048
    var historyRetentionDays = 30
}

struct ImageMcpInfo: Decodable {
    let command: [String]
    let base: String
}

struct ImageCatalog: Decodable {
    let models: [ImageModelInfo]
    let runtime: ImageRuntimeStatus
    var settings: ImageServiceSettings
    let ramBytes: Int64
    let mcp: ImageMcpInfo?
}

struct ImageProgress: Decodable {
    var stage: String?
    var step: Int?
    var steps: Int?
    var elapsed: Double?
    var secondsPerStep: Double?
    var eta: Double?
}

struct ImageJobParams: Decodable {
    let width: Int?
    let height: Int?
    let prompt: String
    let negativePrompt: String?
    let seed: Int?
    let steps: Int?
    let quantize: Int?
    let fp16: Bool?
    let format: String?
    let imageIds: [String]?
    let maskId: String?
    let variant: String?
    let scale: Double?
}

struct ImageJobTiming: Decodable {
    let loadSeconds: Double?
    let generationSeconds: Double?
    let loopSeconds: Double?
    let steps: Int?
    let stepsPerSecond: Double?
    let secondsPerStep: Double?
}

struct ImageJobMemory: Decodable {
    let peakBytes: Int64?
    let mlxPeakBytes: Int64?
    let estimatedPeakBytes: Int64?
    let estimated: Bool?
}

struct ImageJob: Decodable, Identifiable {
    let id: String
    let created: Double
    let updated: Double
    let state: String
    let source: String?
    let model: String
    let modelName: String?
    let repo: String?
    let variant: String
    let params: ImageJobParams
    let output: String?
    let thumbnail: String?
    let path: String?
    let width: Int?
    let height: Int?
    let progress: ImageProgress?
    let timing: ImageJobTiming?
    let memory: ImageJobMemory?
    let error: String?
    let errorKind: String?
    let queuePosition: Int?
    let url: String?
    let thumbnailUrl: String?

    var isTerminal: Bool { ["completed", "cancelled", "failed", "interrupted"].contains(state) }
    var isActive: Bool { !isTerminal && state != "queued" }
    var title: String {
        params.prompt.split(separator: "\n").first.map(String.init) ?? params.prompt
    }
}

struct ImageJobList: Decodable {
    let jobs: [ImageJob]
    let total: Int
    let active: Int
    let queued: Int
    let historyBytes: Int64?
}

struct ImageEstimate: Decodable {
    let loadPeakBytes: Int64
    let generationPeakBytes: Int64
    let residentBytes: Int64
    let estimated: Bool
}

struct ImageDecision: Decodable {
    let allowed: Bool
    let needsUnload: Bool
    let forceRequired: Bool
    let warn: Bool
    let reason: String?
    let needBytes: Int64?
    let freeBytes: Int64?
    let shortfallBytes: Int64?
}

struct ImageEstimateReply: Decodable {
    let estimate: ImageEstimate
    let decision: ImageDecision
    let availableBytes: Int64
    let loaded: Bool
    let policy: String
}

struct ImageUpload: Decodable {
    let id: String
    let path: String
    let width: Int?
    let height: Int?
}

struct RuntimeErrorPayload: Decodable { let error: String }

// MARK: - reference images

@MainActor
final class ReferenceItem: ObservableObject, Identifiable, @unchecked Sendable {
    let id: String                 // the service's upload id, or "job:<id>"
    let path: String               // the service's stored copy, absolute
    /// The file it came from, when dropped or added from disk: the same file twice is one reference.
    let sourcePath: String?
    @Published var image: NSImage?
    @Published var order: Int
    let width: Int
    let height: Int

    init(id: String, path: String, order: Int, width: Int = 0, height: Int = 0, image: NSImage? = nil,
         sourcePath: String? = nil) {
        self.id = id
        self.path = path
        self.sourcePath = sourcePath
        self.order = order
        self.width = width
        self.height = height
        self.image = image ?? NSImage(contentsOfFile: path)
    }
}

/// A LoRA adapter the user picked: a local .safetensors file and its scale.
@MainActor
final class LoraItem: ObservableObject, Identifiable {
    let id: String
    let path: String
    @Published var scale: Double
    init(id: String = UUID().uuidString, path: String, scale: Double = 1.0) {
        self.id = id
        self.path = path
        self.scale = scale
    }
    var name: String { (path as NSString).lastPathComponent }
}

/// One image in the history: the job record plus its thumbnail, loaded lazily.
@MainActor
final class HistoryEntry: ObservableObject, Identifiable, @unchecked Sendable {
    nonisolated var id: String { job.id }
    let job: ImageJob
    @Published var image: NSImage?
    private var loading = false

    init(job: ImageJob, image: NSImage? = nil) {
        self.job = job
        self.image = image
    }

    func load() {
        guard image == nil, !loading, let path = job.path else { return }
        loading = true
        Task { [weak self] in
            // decode off the main thread; 256 px is all the grid shows
            let thumb = await Task.detached(priority: .utility) { () -> NSImage? in
                guard let loaded = NSImage(contentsOfFile: path) else { return nil }
                return NSImage(size: NSSize(width: 256, height: 256), flipped: false) { rect in
                    loaded.draw(in: rect, from: .zero, operation: .copy, fraction: 1)
                    return true
                }
            }.value
            guard let self else { return }
            if let thumb { StudioModel.imageCache.setObject(thumb, forKey: path as NSString) }
            self.image = thumb
            self.loading = false
        }
    }
}

// MARK: - generation modes

enum StudioMode: String, CaseIterable, Identifiable {
    case textToImage = "txt2img"
    case imageToImage = "img2img"
    case editing = "edit"
    case multiReference = "multi"
    case inpainting = "inpaint"
    case upscaling = "upscale"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .textToImage: return "Text to Image"
        case .imageToImage: return "Image to Image"
        case .editing: return "Image Editing"
        case .multiReference: return "Multi-reference Editing"
        case .inpainting: return "Inpainting"
        case .upscaling: return "Upscaling"
        }
    }

    /// Does `model` offer this mode at all?
    func supported(by model: ImageModelInfo) -> Bool {
        switch self {
        case .textToImage: return model.variants.contains("txt2img")
        case .imageToImage: return model.img2img
        case .editing: return model.variants.contains("edit") || model.img2img
        case .multiReference: return model.references > 1
        case .inpainting: return model.mask
        case .upscaling: return model.variants.contains("upscale")
        }
    }
}

struct ResolutionPreset: Identifiable, Hashable {
    let width: Int
    let height: Int
    var id: String { "\(width)x\(height)" }
    var label: String { "\(width) × \(height)" }
}

let resolutionPresets: [ResolutionPreset] = [
    ResolutionPreset(width: 512, height: 512),
    ResolutionPreset(width: 768, height: 768),
    ResolutionPreset(width: 1024, height: 1024),
    ResolutionPreset(width: 1536, height: 1536),
    ResolutionPreset(width: 2048, height: 2048),
    ResolutionPreset(width: 1024, height: 768),
    ResolutionPreset(width: 1536, height: 1024),
    ResolutionPreset(width: 768, height: 1024),
    ResolutionPreset(width: 1024, height: 1536),
]

// MARK: - the model

@MainActor
final class StudioModel: ObservableObject {
    let port: Int
    static let imageCache = NSCache<NSString, NSImage>()

    @Published private(set) var catalog: ImageCatalog?
    @Published private(set) var jobs: [ImageJob] = []
    @Published private(set) var history: [HistoryEntry] = []
    @Published private(set) var active: ImageJob?
    @Published private(set) var loadingCatalog = false
    @Published var selectedModelID: String?
    @Published var mode: StudioMode = .textToImage
    @Published var draft = ImageGenerationSettings()
    @Published var prompt = ""
    @Published var seed: Int?
    @Published var randomSeed = true
    @Published var showAdvanced = false
    @Published var previewEnabled = false
    @Published var references: [ReferenceItem] = []
    @Published var mask: ReferenceItem?
    @Published var loras: [LoraItem] = []
    @Published var result: NSImage?           // the image on the canvas
    @Published var resultJob: ImageJob?
    @Published var preview: NSImage?           // the latest step preview
    @Published var progress = ImageProgress()
    @Published var compareOriginal = false     // hold to see the input image
    @Published var queueExpanded = true
    @Published var error: String?
    @Published var notice: String?
    /// The catalog has answered once; until then the view shows the offline card.
    @Published private(set) var everConnected = false
    @Published var pendingDelete: HistoryEntry?   // history image awaiting confirmation
    @Published var confirmClear = false            // "delete every generation" awaiting confirmation
    /// nil until the user decides; until then the queue and history follow the work.
    @Published var historyPanelShown: Bool?
    @Published var busy = false                 // a request is in flight
    @Published var estimate: ImageEstimateReply?
    @Published var needsUnloadApproval = false  // the last attempt wanted the text model gone
    @Published var needsForceApproval = false   // manual policy: load anyway?
    @Published var policy: String = "concurrent"
    @Published var showImport = false
    @Published var selectedHistory: String?
    @Published var maskEditorFor: MaskTarget?   // the image the mask editor paints on

    private let session: URLSession
    private var pollTask: Task<Void, Never>?
    private var eventsTask: Task<Void, Never>?
    private var loadedOnce = false

    init(port: Int) {
        self.port = port
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 60
        cfg.timeoutIntervalForResource = 3600
        cfg.requestCachePolicy = .reloadIgnoringLocalCacheData
        session = URLSession(configuration: cfg)
        StudioModel.imageCache.countLimit = 200
    }

    var baseURL: URL { URL(string: "http://127.0.0.1:\(port)")! }

    var models: [ImageModelInfo] { catalog?.models ?? [] }
    var runtime: ImageRuntimeStatus? { catalog?.runtime }
    var runtimeReady: Bool { runtime?.ready ?? false }
    var selected: ImageModelInfo? { models.first { $0.id == selectedModelID } }
    var queued: [ImageJob] { jobs.filter { $0.state == "queued" } }
    var running: ImageJob? { jobs.first { $0.isActive } }
    var hasWork: Bool { !queued.isEmpty || running != nil }

    var availableModes: [StudioMode] {
        guard let model = selected else { return [] }
        return StudioMode.allCases.filter { $0.supported(by: model) }
    }

    var maxReferences: Int { selected?.maxReferences ?? 0 }
    var needsReferences: Bool {
        switch mode {
        case .textToImage: return false
        case .imageToImage, .editing: return false       // optional: without one it generates
        case .multiReference, .inpainting, .upscaling: return true
        }
    }

    /// The request the Generate button sends.
    var payload: [String: Any] {
        var body: [String: Any] = ["model": selectedModelID ?? "", "prompt": prompt]
        if mode == .upscaling {
            body["scale"] = Double(max(2, min(4, Int(draft.imageStrength))))
        } else {
            body["width"] = draft.width
            body["height"] = draft.height
        }
        body["steps"] = draft.steps
        if let guidance = draft.guidance { body["guidance"] = guidance }
        if !draft.negativePrompt.isEmpty { body["negative_prompt"] = draft.negativePrompt }
        if mode == .imageToImage, !references.isEmpty { body["image_strength"] = draft.imageStrength }
        if mode == .inpainting, let mask { body["mask"] = mask.id }
        if mode == .textToImage || mode == .upscaling {
            // no images
        } else if !references.isEmpty {
            body["images"] = references.sorted { $0.order < $1.order }.map(\.id)
        }
        if mode == .textToImage || mode == .imageToImage { body["variant"] = "txt2img" }
        if mode == .editing || mode == .multiReference || mode == .inpainting {
            body["variant"] = selected?.variants.contains("edit") == true ? "edit" : "txt2img"
        }
        if !loras.isEmpty {
            body["lora"] = loras.map { ["path": $0.path, "scale": $0.scale] }
        }
        if let seed { body["seed"] = seed }
        if let q = draft.quantize, selected?.quantizeLevels.isEmpty == false { body["quantize"] = q }
        if draft.fp16 { body["fp16"] = true }
        body["format"] = draft.format
        body["jpeg_quality"] = draft.jpegQuality
        body["preview"] = previewEnabled
        if needsUnloadApproval { body["unload_llm"] = true }
        if needsForceApproval { body["force"] = true }
        return body
    }

    // MARK: loading

    func start() {
        guard pollTask == nil else { return }
        pollTask = Task { [weak self] in
            await self?.refresh()
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                guard let self else { return }
                if !self.everConnected || self.isDownloading {
                    await self.refresh()
                } else if self.hasWork || !self.loadedOnce {
                    await self.refreshJobs()
                    self.loadedOnce = true
                }
            }
        }
    }

    var isDownloading: Bool { models.contains { $0.download?.active == true } }

    func refresh() async {
        loadingCatalog = true
        defer { loadingCatalog = false }
        if let catalog: ImageCatalog = await get("/images/catalog") {
            if !everConnected { error = nil }
            everConnected = true
            self.catalog = catalog
            policy = catalog.settings.policy
            if selectedModelID == nil || !catalog.models.contains(where: { $0.id == selectedModelID }) {
                selectedModelID = catalog.models.first(where: { $0.runnable })?.id
                    ?? catalog.models.first(where: { $0.downloaded })?.id
                    ?? catalog.models.first?.id
            }
            adoptSettings()
            await checkEstimate()
        }
        await refreshJobs()
    }

    private func refreshJobs() async {
        if let list: ImageJobList = await get("/images/jobs?limit=100", quiet: true) {
            let previous = Dictionary(uniqueKeysWithValues: jobs.map { ($0.id, $0) })
            jobs = list.jobs
            let runningNow = list.jobs.first { $0.isActive }
            if runningNow?.id != active?.id {
                active = runningNow
                if let runningNow { follow(runningNow) }
            } else {
                active = runningNow
            }
            // a job that just finished: show it
            for job in list.jobs where job.state == "completed" && previous[job.id]?.state != "completed" {
                show(job)
            }
            let byID = Dictionary(uniqueKeysWithValues: history.map { ($0.id, $0) })
            history = list.jobs.filter { $0.isTerminal }.map { byID[$0.id] ?? HistoryEntry(job: $0) }
            for entry in history where entry.job.state == "completed" {
                entry.load()
            }
        }
    }

    /// Take the model's saved generation settings unless the user changed the draft.
    private func adoptSettings() {
        guard let model = selected else { return }
        if !availableModes.contains(mode) { mode = availableModes.first ?? .textToImage }
        draft = model.settings
    }

    func select(_ id: String) {
        selectedModelID = id
        estimate = nil
        needsUnloadApproval = false
        needsForceApproval = false
        adoptSettings()
        Task { await checkEstimate() }
    }

    private var estimateTask: Task<Void, Never>?
    private var saveTask: Task<Void, Never>?

    /// A slider sends dozens of changes a second; one estimate and one save
    /// after a pause instead of two requests per tick.
    func settingsChanged() {
        estimateTask?.cancel()
        estimateTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(250))
            guard !Task.isCancelled else { return }
            await self?.checkEstimate()
        }
        saveTask?.cancel()
        saveTask = Task { [weak self] in
            try? await Task.sleep(for: .milliseconds(400))
            guard !Task.isCancelled else { return }
            await self?.saveSettings()
        }
    }

    // MARK: actions

    func installRuntime() async { await post("/images/runtime/install", [:]) }
    func repairRuntime() async { await post("/images/runtime/repair", [:]) }

    func download(_ model: ImageModelInfo) async {
        await post("/images/models/\(model.id)/download", [:])
        await refresh()
    }

    func cancelDownload(_ model: ImageModelInfo) async {
        await post("/images/models/\(model.id)/cancel-download", [:])
        await refresh()
    }

    func loadModel() async {
        guard let model = selected else { return }
        var body: [String: Any] = [:]
        if let q = draft.quantize { body["quantize"] = q }
        if draft.fp16 { body["fp16"] = true }
        if needsUnloadApproval { body["unload_llm"] = true }
        if needsForceApproval { body["force"] = true }
        busy = true
        defer { busy = false }
        if await post("/images/models/\(model.id)/load", body) != nil {
            notice = "Loading \(model.name)…"
            Task { await refresh() }
        }
    }

    func unload() async {
        await post("/images/models/unload", [:])
        await refresh()
    }

    /// Generate, or explain what stands in the way (memory budget).
    func generate() async {
        guard let model = selected, !prompt.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            error = "Describe the image first."
            return
        }
        guard model.downloaded else {
            error = "\(model.name) is not downloaded yet."
            return
        }
        guard runtimeReady else {
            error = "Install the image runtime first."
            return
        }
        if needsReferences && references.isEmpty {
            error = "This mode needs at least one reference image."
            return
        }
        if mode == .inpainting && mask == nil {
            error = "Paint a mask over the area to regenerate."
            return
        }
        busy = true
        defer { busy = false }
        let body = payload
        if await post("/images/jobs", body, decoding: ImageJob.self) != nil {
            error = nil
            if randomSeed { seed = nil }
            await refreshJobs()
        } else if let message = error {
            if message.contains("approve unloading") {
                needsUnloadApproval = true
            } else if message.contains("manual confirmation") {
                needsForceApproval = true
            } else {
                needsUnloadApproval = false
                needsForceApproval = false
            }
        }
    }

    func cancel(_ job: ImageJob) async {
        await post("/images/jobs/\(job.id)/cancel", [:])
        await refreshJobs()
    }

    func reorder(_ job: ImageJob, _ direction: String) async {
        await post("/images/jobs/\(job.id)/reorder", ["direction": direction])
        await refreshJobs()
    }

    func delete(_ entry: HistoryEntry) async {
        await request("DELETE", "/images/jobs/\(entry.id)")
        history.removeAll { $0.id == entry.id }
        if resultJob?.id == entry.id { result = nil; resultJob = nil }
    }

    func clearHistory() async {
        await post("/images/jobs/clear-history", [:])
        history = []
        if resultJob?.isTerminal == true { result = nil; resultJob = nil }
    }

    func retry(_ job: ImageJob) async {
        var body: [String: Any] = ["model": job.model, "prompt": job.params.prompt]
        body["width"] = job.params.width ?? draft.width
        body["height"] = job.params.height ?? draft.height
        body["steps"] = job.params.steps ?? draft.steps
        if let q = job.params.quantize { body["quantize"] = q }
        if let f = job.params.format { body["format"] = f }
        if let v = job.params.variant { body["variant"] = v }
        if let ids = job.params.imageIds, !ids.isEmpty { body["images"] = ids }
        if let m = job.params.maskId { body["mask"] = m }
        if randomSeed { seed = nil } else if let s = job.params.seed { body["seed"] = s }
        busy = true
        defer { busy = false }
        _ = await post("/images/jobs", body, decoding: ImageJob.self)
        await refreshJobs()
    }

    /// Regenerate with the same seed: identical pixels for deterministic settings.
    func regenerate() {
        guard let job = resultJob ?? history.first?.job else { return }
        seed = job.params.seed
        randomSeed = false
        Task {
            await retry(job)
            await MainActor.run { randomSeed = true }
        }
    }

    /// New seeds from the current result's settings.
    func variations() {
        guard let job = resultJob ?? history.first?.job else { return }
        seed = Int.random(in: 0..<Int(Int32.max))
        randomSeed = true
        Task { await retry(job) }
    }

    /// Use the current result as the reference for the next edit.
    func editResult() {
        guard let job = resultJob else { return }
        useAsReference(job)
        if selected?.variants.contains("edit") == true { mode = .editing }
        else if selected?.img2img == true { mode = .imageToImage }
    }

    func useAsReference(_ job: ImageJob) {
        guard let path = job.path else { return }
        if let existing = references.first(where: { $0.id == "job:\(job.id)" }) { return }
        let item = ReferenceItem(id: "job:\(job.id)", path: path, order: (references.map(\.order).max() ?? -1) + 1)
        references.append(item)
    }

    func addReference(data: Data, sourcePath: String? = nil) async {
        guard references.count < maxReferences || mode == .textToImage || mode == .editing else {
            error = "\(selected?.name ?? "This model") takes at most \(maxReferences) reference image\(maxReferences == 1 ? "" : "s")."
            return
        }
        if let uploaded: ImageUpload = await upload("/images/references", data) {
            references.append(ReferenceItem(id: uploaded.id, path: uploaded.path,
                                            order: (references.map(\.order).max() ?? -1) + 1,
                                            width: uploaded.width ?? 0, height: uploaded.height ?? 0,
                                            sourcePath: sourcePath))
            error = nil
            if mode == .textToImage && selected?.variants.contains("edit") == true { mode = .editing }
        }
    }

    func addReference(url: URL) async {
        // the stored copy gets its own path, so the source file is what identifies a repeat
        guard !references.contains(where: { $0.sourcePath == url.path }) else { return }
        if let data = try? Data(contentsOf: url) { await addReference(data: data, sourcePath: url.path) }
    }

    func removeReference(_ item: ReferenceItem) {
        references.removeAll { $0.id == item.id }
    }

    /// Put the reference with `path` at position `index`; the others shift.
    func moveReference(path: String, toIndex index: Int) {
        references.sort { $0.order < $1.order }
        guard let source = references.firstIndex(where: { $0.path == path }) else { return }
        let target = min(max(0, index), references.count - 1)
        guard source != target else { return }
        references.move(fromOffsets: IndexSet(integer: source), toOffset: source < target ? target + 1 : target)
        for (position, item) in references.enumerated() { item.order = position }
    }

    func uploadMask(_ data: Data) async {
        if let uploaded: ImageUpload = await upload("/images/masks", data) {
            mask = ReferenceItem(id: uploaded.id, path: uploaded.path, order: 0)
            error = nil
        }
    }

    func clearMask() { mask = nil }

    func addLora() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [UTType(filenameExtension: "safetensors") ?? .data]
        panel.allowsMultipleSelection = true
        panel.directoryURL = URL(fileURLWithPath: NSString(string: "~").expandingTildeInPath)
        guard panel.runModal() == .OK else { return }
        for url in panel.urls where !loras.contains(where: { $0.path == url.path }) {
            loras.append(LoraItem(path: url.path))
        }
    }

    func paste() async {
        let board = NSPasteboard.general
        if let data = board.data(forType: .png) ?? board.data(forType: .tiff) {
            await addReference(data: data)
        } else if let url = board.readObjects(forClasses: [NSURL.self], options: nil)?.first as? URL {
            await addReference(url: url)
        }
    }

    func show(_ job: ImageJob) {
        // A failed or cancelled job has no image; its record still opens, so
        // the canvas can say what went wrong and offer a retry.
        guard let path = job.path else {
            result = nil
            resultJob = job
            selectedHistory = job.id
            preview = nil
            return
        }
        if let cached = StudioModel.imageCache.object(forKey: path as NSString) {
            result = cached
        } else if let image = NSImage(contentsOfFile: path) {
            StudioModel.imageCache.setObject(image, forKey: path as NSString)
            result = image
        }
        resultJob = job
        selectedHistory = job.id
        preview = nil
    }

    // MARK: export

    func exportCopy() {
        guard let result, let tiff = result.tiffRepresentation,
              let rep = NSBitmapImageRep(data: tiff), let png = rep.representation(using: .png, properties: [:]) else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setData(png, forType: .png)
        notice = "Copied to the clipboard"
    }

    func exportSaveAs() {
        guard let result else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = "mlx-stack-\(resultJob?.id.prefix(8) ?? "image").png"
        guard panel.runModal() == .OK, let url = panel.url, let tiff = result.tiffRepresentation,
              let rep = NSBitmapImageRep(data: tiff),
              let png = rep.representation(using: .png, properties: [:]) else { return }
        do { try png.write(to: url) } catch { self.error = "Couldn't save the image: \(error.localizedDescription)" }
    }

    func reveal() {
        if let path = resultJob?.path { NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)]) }
    }

    // MARK: memory

    func setPolicy(_ value: String) async {
        _ = await post("/images/settings", ["policy": value])
    }

    func setHistory(_ keep: Bool) async {
        catalog?.settings.history = keep
        _ = await post("/images/settings", ["history": keep])
        if !keep { await refreshJobs() }
    }

    func checkEstimate() async {
        guard let model = selected else { return }
        var query = "model=\(model.id)&width=\(draft.width)&height=\(draft.height)"
        if let q = draft.quantize { query += "&quantize=\(q)" }
        if let reply: ImageEstimateReply = await get("/images/estimate?\(query)") {
            estimate = reply
        }
    }

    // MARK: events (SSE)

    /// Follow the running job: progress and step previews as they happen.
    private func follow(_ job: ImageJob) {
        eventsTask?.cancel()
        progress = ImageProgress()
        preview = nil
        eventsTask = Task { [weak self] in
            guard let self else { return }
            let url = self.baseURL.appendingPathComponent("images/jobs/\(job.id)/events")
            do {
                let (bytes, response) = try await session.bytes(for: URLRequest(url: url))
                guard (response as? HTTPURLResponse)?.statusCode == 200 else { return }
                var event = ""
                for try await line in bytes.lines {
                    if Task.isCancelled { break }
                    if line.hasPrefix("event:") {
                        event = line.dropFirst(6).trimmingCharacters(in: .whitespaces)
                    } else if line.hasPrefix("data:") {
                        let json = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
                        await self.handle(event: event, json: String(json))
                        if event == "done" { break }
                    }
                }
            } catch {
                if ProcessInfo.processInfo.environment["STUDIO_DEBUG"] == "1" {
                    FileHandle.standardError.write("studio sse: \(error.localizedDescription)\n".data(using: .utf8)!)
                }
            }
        }
    }

    private func handle(event: String, json: String) async {
        guard let data = json.data(using: .utf8) else { return }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        if event == "progress", let p = try? decoder.decode(ImageProgress.self, from: data) {
            progress = p
        } else if event == "preview",
                  let payload = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let b64 = payload["image"] as? String, let raw = Data(base64Encoded: b64),
                  let image = NSImage(data: raw) {
            preview = image
        } else if event == "state",
                  let payload = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let state = payload["state"] as? String {
            progress.stage = state
        }
    }

    // MARK: http

    private func fail(_ message: String) {
        error = message
    }

    /// A lost connection (-1005) is routine against the local API: it closes
    /// each HTTP/1.0 connection after a reply, and a reused connection can
    /// be gone just as the next request goes out. Retry once, then report.
    private func transient(_ error: Error) -> Bool {
        let code = (error as? URLError)?.code
        return code == .networkConnectionLost || code == .cannotConnectToHost
    }

    /// quiet: a background poll — a failure is not shown to the user.
    private func get<T: Decodable>(_ path: String, quiet: Bool = false) async -> T? {
        var request = URLRequest(url: baseURL.appendingPathComponent(path))
        if let range = path.range(of: "?") {
            // appendingPathComponent would escape the query string
            let base = String(path[..<range.lowerBound])
            let query = String(path[range.upperBound...])
            var components = URLComponents(url: baseURL.appendingPathComponent(base), resolvingAgainstBaseURL: false)!
            components.percentEncodedQuery = query
            request.url = components.url
        }
        for attempt in 0...1 {
            do {
                let (data, response) = try await session.data(for: request)
                let status = (response as? HTTPURLResponse)?.statusCode ?? 0
                let decoder = JSONDecoder()
                decoder.keyDecodingStrategy = .convertFromSnakeCase
                if !(200..<300).contains(status) {
                    let message = (try? decoder.decode(RuntimeErrorPayload.self, from: data))?.error
                        ?? "Request failed with status \(status)"
                    if !quiet { fail(message) }
                    return nil
                }
                return try decoder.decode(T.self, from: data)
            } catch {
                if transient(error) && attempt == 0 {
                    try? await Task.sleep(for: .milliseconds(150))
                    continue
                }
                if !quiet { fail(error.localizedDescription) }
                return nil
            }
        }
        return nil
    }

    private func post<T: Decodable>(_ path: String, _ body: [String: Any], decoding type: T.Type = EmptyReply.self) async -> T? {
        var request = URLRequest(url: baseURL.appendingPathComponent(path))
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try? JSONSerialization.data(withJSONObject: body)
        return await send(request, decoding: type)
    }

    private func request(_ method: String, _ path: String) async {
        var request = URLRequest(url: baseURL.appendingPathComponent(path))
        request.httpMethod = method
        _ = await send(request, decoding: EmptyReply.self)
    }

    private func upload(_ path: String, _ data: Data) async -> ImageUpload? {
        var request = URLRequest(url: baseURL.appendingPathComponent(path))
        request.httpMethod = "POST"
        request.setValue("image/png", forHTTPHeaderField: "Content-Type")
        request.httpBody = data
        return await send(request, decoding: ImageUpload.self)
    }

    private func send<T: Decodable>(_ request: URLRequest, decoding type: T.Type) async -> T? {
        do {
            let (data, response) = try await session.data(for: request)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            let decoder = JSONDecoder()
            decoder.keyDecodingStrategy = .convertFromSnakeCase
            if !(200..<300).contains(status) {
                let message = (try? decoder.decode(RuntimeErrorPayload.self, from: data))?.error
                    ?? "Request failed with status \(status)"
                fail(message)
                return nil
            }
            return try decoder.decode(T.self, from: data)
        } catch {
            fail(error.localizedDescription)
            return nil
        }
    }

    private func saveSettings() async {
        guard let model = selected else { return }
        let body: [String: Any] = [
            "width": draft.width, "height": draft.height, "steps": draft.steps,
            "guidance": draft.guidance as Any, "negative_prompt": draft.negativePrompt,
            "image_strength": draft.imageStrength, "quantize": draft.quantize as Any,
            "fp16": draft.fp16, "format": draft.format, "jpeg_quality": draft.jpegQuality,
        ]
        _ = await post("/images/models/\(model.id)/settings", body)
    }
}

struct EmptyReply: Decodable {}

extension ImageJob {
    /// One line for the queue: state and progress.
    var stateLabel: String {
        switch state {
        case "queued": return "Queued"
        case "loading_model": return "Loading model"
        case "encoding_prompt": return "Encoding prompt"
        case "processing_references": return "Processing references"
        case "generating": return "Generating"
        case "decoding": return "Decoding"
        case "saving": return "Saving"
        case "completed": return "Completed"
        case "cancelled": return "Cancelled"
        case "failed": return "Failed"
        case "interrupted": return "Interrupted"
        default: return state
        }
    }
}
