import AppKit
import SwiftUI

struct ModelRating: Decodable {
    let score: Double
    let quality: Double
    let speed: Double
    let fit: Double
    let context: Double
    let tps: Double
    let mem: Double
    let params: Double
    let useCase: String
}

struct ModelInfo: Decodable, Identifiable {
    let id: String
    let installed: Bool
    let size: String
    let sizeBytes: Int64
    var downloading: Bool
    var downloadError: String?
    var downloadBytes: Int64
    var downloadTotal: Int64
    var downloadRate: Double
    var downloadPaused: Bool
    let downloads: Int
    let likes: Int
    let score: Double
    let rating: ModelRating?
    let ramGb: Double?
    let parametersB: Double?
    let activeParametersB: Double?
    let context: String?
    let tools: Bool
    let gguf: Bool
    let recommended: Bool
    let helper: Bool
    let fits: Bool?
    let deletedBefore: Bool
    /// HF like state (nil = no token / unknown) and the local favorite star.
    var liked: Bool?
    var favorite: Bool?
    /// Fastest real decode on this Mac (speeds.jsonl), beside the estimate.
    let measuredTps: Double?
    /// HF createdAt ("2025-11-04") and the day the model landed on disk.
    let releasedAt: String?
    let downloadedAt: String?
    // image checkpoints (MFLUX) carry their own facts; nil on text models
    let modality: String?
    let runtime: String?
    let capabilities: [String]?
    let displayName: String?
    /// Image checkpoints: the catalog's own name ("FLUX.2 klein 4B").
    let name: String?
    let license: String?
    let licenseName: String?
    let licenseUrl: String?
    let gated: Bool?
    let summary: String?
    let imageLoaded: Bool?
    let variants: [String]?
    let mask: Bool?
    let references: Int?
    let referencesNote: String?
    let minRamBytes: Int64?
    let modelSource: String?
    let steps: Int?
    let imageSettings: ImageGenerationSettings?
    let repo: String?
    let imageRating: ImageRating?
    /// A model whose weights exceed memory: Phollama streams its experts
    /// from disk. nil for a model that has to fit as a whole.
    let disk: DiskInfo?

    var isImage: Bool { modality == "image" }
    /// What a row is called: the catalog's display name, else its repo id.
    var title: String { displayName ?? name ?? id }
    /// "~7 s" per 1024×1024 image, from the rating; nil for upscalers
    var timePerImage: String? {
        guard let rating = imageRating, let seconds = rating.estSeconds else { return nil }
        return seconds < 100 ? String(format: "≈%.0f s", seconds) : String(format: "≈%.0f m", seconds / 60)
    }
    var ratingHelp: String {
        guard let r = imageRating else { return "" }
        var text = String(format: "Image fit %.0f · quality %.0f · speed %.0f · fit %.0f · needs %.0f GB of %d GB",
                          r.score, r.quality, r.speed, r.fit, r.mem, r.ramGb)
        if let seconds = r.estSeconds {
            text += String(format: " · about %.0f s per 1024×1024 image at %d steps (%@)", seconds, r.steps,
                           r.measured ? "measured on this Mac" : "estimated from this chip's memory bandwidth")
        }
        text += " · " + r.useCase
        return text
    }
    var hfURL: URL { URL(string: "https://huggingface.co/\(repo ?? id)")! }
    var minRamGB: Int? { minRamBytes.map { Int(($0 + 1024 * 1024 * 1024 - 1) / (1024 * 1024 * 1024)) } }
    var licenseLabel: String { licenseName ?? license ?? "" }
    /// "image generation · editing (up to 10 references)" for image rows
    var capabilityLabel: String {
        guard let capabilities else { return "" }
        return capabilities.map { capability in
            switch capability {
            case "image_generation": return "generation"
            case "image_editing": return "editing"
            case "multi_image_editing": return "multi-reference editing"
            case "inpainting": return "inpainting"
            case "upscaling": return "upscaling"
            case "lora": return "LoRA"
            case "controlnet": return "ControlNet"
            case "text_generation": return "text"
            case "vision_understanding": return "vision"
            default: return capability.replacingOccurrences(of: "_", with: " ")
            }
        }.joined(separator: " · ")
    }


    mutating func apply(_ progress: DownloadProgress) {
        downloading = progress.active
        downloadError = progress.error
        downloadBytes = progress.bytes
        downloadTotal = progress.total
        downloadRate = progress.rate
        downloadPaused = progress.paused
    }
}

struct ModelCatalogResponse: Decodable {
    let hasHfToken: Bool?
    let ramGb: Int
    let gpu: String
    let recommended: String
    let smallModel: String
    let downloaded: [ModelInfo]
    let models: [ModelInfo]
    /// Models that run from disk, offered apart from the search
    let diskModels: [ModelInfo]?
    let images: [ModelInfo]?
    let imageRuntime: ImageRuntimeStatus?
    let imageMcp: ImageMcpInfo?
    let hasMore: Bool
    let total: Int
    let error: String?
}

enum CatalogModality: String, CaseIterable, Identifiable {
    case all, llm, image
    var id: String { rawValue }
    var title: String {
        switch self {
        case .all: return "All"
        case .llm: return "LLM"
        case .image: return "Image"
        }
    }
    /// Which catalogs a type shows
    var showsText: Bool { self == .all || self == .llm }
    var showsImage: Bool { self == .all || self == .image }
}

/// The rating of an image checkpoint on this Mac: the same shape as
/// llmfit's rating for text models, computed by the backend from the
/// checkpoint's parameters, steps and the memory it needs.
struct ImageRating: Decodable {
    let score: Double
    let quality: Double
    let speed: Double
    let fit: Double
    let steps: Int
    let params: Double
    let mem: Double
    let estSeconds: Double?
    let measured: Bool
    let distilled: Bool
    let useCase: String
    let ramGb: Int
}

struct DownloadProgress: Decodable {
    let active: Bool
    let error: String?
    let bytes: Int64
    let total: Int64
    let rate: Double
    let paused: Bool
}

struct LaunchParameters: Decodable {
    var maxCtx = 110_000
    var promptCacheBytes = 16 * 1024 * 1024 * 1024
    var kvBits = 0
    var kvGroupSize = 64
    var loadTimeout = 900
    var clientTimeout = 1800
    var temperature = 0.0
    var topP = 1.0
    var topK = 0
    var minP = 0.0
    var maxTokens = 32768
    /// The server for GGUF weights: "llama.cpp" or "phollama"
    var ggufEngine = "llama.cpp"
}

struct ConfigPreview: Decodable {
    let files: [String]
    let backupRoot: String
}

/// Whether Phollama, the alternative GGUF engine, may serve a model here.
/// `reason` says why not when it may not, with the way around it.
struct EngineOption: Decodable {
    let available: Bool
    let reason: String?
    let version: String
}

/// A model that runs from disk: its weights are larger than any Mac's
/// memory, and Phollama streams its experts from the file.
struct DiskInfo: Decodable {
    /// The quantization the app fetches and serves
    let quant: String
    /// Whether Phollama may serve the model here; `reason` says why not
    let available: Bool?
    let reason: String?
    /// The quantization's bytes on disk
    let weightsBytes: Int64?
    /// What a load keeps in memory: everything but the experts, plus
    /// Phollama's expert cache of `cacheMib` MiB (the launch form's)
    let residentBytes: Int64?
    let cacheMib: Int?
}

struct LaunchSettings: Decodable {
    let settings: LaunchParameters
    let defaults: LaunchParameters
    let kvBytesPerToken: Double?
    let effectiveCtx: Int?
    let modelCtx: Int?
    let availableBytes: Int64
    let reclaimableBytes: Int64
    let isLoaded: Bool
    let budgetAvailableBytes: Int64
    let weightsBytes: Int64
    let cacheLimitBytes: Int64
    let configPreview: ConfigPreview
    /// nil for a model without GGUF weights
    let phollama: EngineOption?
    /// nil for a model that has to fit in memory as a whole
    let disk: DiskInfo?
}

enum CatalogSort: String, CaseIterable, Identifiable {
    case fit, dl
    var id: String { rawValue }
    var title: String { self == .fit ? "By score" : "By downloads" }
}

enum CatalogScope: String, CaseIterable, Identifiable {
    case community, all
    var id: String { rawValue }
    var title: String { self == .community ? "mlx-community" : "All authors" }
}

enum CatalogFormat: String, CaseIterable, Identifiable {
    case mlx, gguf
    var id: String { rawValue }
    var title: String { rawValue.uppercased() }
}

@MainActor
final class ModelManagerModel: ObservableObject {
    @Published private(set) var downloaded: [ModelInfo] = []
    @Published private(set) var models: [ModelInfo] = []
    /// Models that run from disk and are not downloaded yet
    @Published private(set) var diskModels: [ModelInfo] = []
    @Published private(set) var ramGb = 0
    @Published private(set) var gpu = "Apple Silicon"
    @Published private(set) var loading = false
    @Published private(set) var loadingMore = false
    @Published private(set) var deleting: String?
    @Published private(set) var startingDownloads: Set<String> = []
    @Published private(set) var hasMore = false
    @Published private(set) var total = 0
    @Published private(set) var error: String?
    /// The banner's close button. A stale message also clears on the next
    /// successful catalog load (`payload.error` is nil then).
    func dismissError() { error = nil }
    @Published var sortMode = CatalogSort.fit
    @Published var scope = CatalogScope.community
    @Published var format = CatalogFormat.mlx
    @Published var modality = CatalogModality.all
    @Published private(set) var imageModels: [ModelInfo] = []
    @Published private(set) var imageRuntime: ImageRuntimeStatus?
    @Published private(set) var hasHfToken = false
    @Published private(set) var imageMcp: ImageMcpInfo?
    @Published var hoveredModelID: String?
    @Published var query = ""
    @Published var selected: String?
    @Published var pendingDelete: ModelInfo?
    @Published var pendingLaunch: ModelInfo?
    @Published var pendingCancel: ModelInfo?
    @Published var launchDraft = LaunchParameters()
    @Published private(set) var loadingLaunch = false
    @Published private(set) var launchSettingsLoaded = false
    @Published private(set) var launchDefaults = LaunchParameters()
    @Published private(set) var launchPhollama: EngineOption?
    @Published private(set) var launchDisk: DiskInfo?
    @Published private(set) var launchKVBytesPerToken: Double?
    @Published private(set) var launchModelContext: Int?
    @Published private(set) var launchAvailableBytes: Int64 = 0
    @Published private(set) var launchCurrentAvailableBytes: Int64 = 0
    @Published private(set) var launchReclaimableBytes: Int64 = 0
    @Published private(set) var launchIsLoaded = false
    @Published private(set) var launchWeightsBytes: Int64 = 0
    @Published private(set) var launchCacheLimitBytes: Int64 = 0
    @Published private(set) var launchConfigPreview = ConfigPreview(files: [], backupRoot: "")
    @Published var approveConfigWrites = false
    @Published private(set) var savingLaunch = false
    @Published var launchError: String?
    @Published var downloadedHeight = 218.0
    private var splitDragStart: CGFloat?
    private var splitUserSet = false
    private var resettingFilters = false

    /// Size the Downloaded list to its rows until the user moves the divider,
    /// never past half of the room both lists share: a long Downloaded list
    /// must not starve the catalog below it. Whole rows only — a half-clipped
    /// row at the bottom reads as a rendering bug, not as a scroll hint.
    func fitDownloaded(rows: Int, totalHeight: CGFloat) {
        guard !splitUserSet, rows > 0 else { return }
        let half = max(2 * downloadedRowPitch, (totalHeight - 330) / 2)
        let wanted = min(CGFloat(rows) * downloadedRowPitch, half)
        downloadedHeight = max(downloadedRowPitch,
                               (wanted / downloadedRowPitch).rounded(.down) * downloadedRowPitch)
    }

    func resizeSplit(_ translation: CGFloat, totalHeight: CGFloat) {
        splitUserSet = true
        if splitDragStart == nil { splitDragStart = downloadedHeight }
        let upper = max(100, totalHeight - 360)
        downloadedHeight = min(upper, max(100, (splitDragStart ?? 218) + translation))
    }

    func clampDownloadedHeight(totalHeight: CGFloat) {
        downloadedHeight = max(downloadedRowPitch,
                               min(downloadedHeight, max(100, totalHeight - 360)))
    }

    func endSplitDrag() {
        splitDragStart = nil
        downloadedHeight = max(downloadedRowPitch,
                               (downloadedHeight / downloadedRowPitch).rounded(.down) * downloadedRowPitch)
    }

    func filtersChanged() {
        guard !resettingFilters else { return }
        Task { await reload() }
    }

    func nudgeSplit(_ delta: CGFloat, totalHeight: CGFloat) {
        splitDragStart = downloadedHeight
        resizeSplit(delta, totalHeight: totalHeight)
        endSplitDrag()
    }

    private let port: Int
    private let session: URLSession
    private var generation = 0
    private var downloadPollTask: Task<Void, Never>?

    init(port: Int) {
        self.port = port
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 180
        cfg.timeoutIntervalForResource = 180
        session = URLSession(configuration: cfg)
    }

    func search(_ text: String) async {
        query = text.trimmingCharacters(in: .whitespacesAndNewlines)
        await reload()
    }

    func resetFilters() async {
        resettingFilters = true
        query = ""
        scope = .community
        format = .mlx
        sortMode = .fit
        modality = .all
        resettingFilters = false
        await reload()
    }

    @Published private(set) var hasLoadedCatalog = false

    func loadInitialIfNeeded() async {
        guard !hasLoadedCatalog, !loading else { return }
        await reload()
    }

    func reload(refresh: Bool = false, background: Bool = false) async {
        generation += 1
        let request = generation
        await fetch(offset: 0, append: false, refresh: false,
                    request: request, localOnly: true, background: background)
        guard request == generation else { return }
        await fetch(offset: 0, append: false, refresh: refresh,
                    request: request, background: background)
    }

    func loadMore() async {
        guard hasMore, !loading, !loadingMore else { return }
        generation += 1
        await fetch(offset: models.count, append: true, refresh: false,
                    request: generation)
    }

    func delete(_ model: String) async {
        guard deleting == nil else { return }
        deleting = model
        defer { deleting = nil }
        do {
            if imageModels.contains(where: { $0.id == model }) {
                try await request("DELETE", "/images/models/\(model)")
            } else {
                try await post("/delete", model: model)
            }
            await reload()
        } catch {
            self.error = error.localizedDescription
        }
    }

    func installImageRuntime() async {
        do {
            try await postRaw("/images/runtime/install", [:])
            startRuntimePolling()
        } catch {
            self.error = error.localizedDescription
        }
    }

    func loadImage(_ item: ModelInfo) async {
        do {
            var body: [String: Any] = [:]
            if let quantize = item.imageSettings?.quantize { body["quantize"] = quantize }
            if item.imageSettings?.fp16 == true { body["fp16"] = true }
            try await postRaw("/images/models/\(item.id)/load", body)
            startRuntimePolling()
        } catch {
            self.error = error.localizedDescription
        }
    }

    func unloadImage() async {
        do {
            try await postRaw("/images/models/unload", [:])
            await reload(background: true)
        } catch {
            self.error = error.localizedDescription
        }
    }

    private var runtimePollTask: Task<Void, Never>?

    /// Poll the catalog while the runtime installs or a model loads.
    private func startRuntimePolling() {
        guard runtimePollTask == nil else { return }
        runtimePollTask = Task {
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(2))
                await reload(background: true)
                let installing = imageRuntime?.ready == false
                let loading = imageModels.contains { $0.installed && $0.imageLoaded == false }
                if !installing && !loading { break }
            }
            runtimePollTask = nil
        }
    }

    func download(_ item: ModelInfo) async {
        let model = item.id
        guard !startingDownloads.contains(model) else { return }
        startingDownloads.insert(model)
        defer { startingDownloads.remove(model) }
        do {
            try await post(item.isImage ? "/images/models/\(model)/download" : "/download",
                           model: model)
            // the row leaves its list and shows its download under Downloaded
            var local: ModelInfo?
            if let index = models.firstIndex(where: { $0.id == model }) {
                local = models.remove(at: index)
            } else if let index = diskModels.firstIndex(where: { $0.id == model }) {
                local = diskModels.remove(at: index)
            }
            if var local {
                local.downloading = true
                if !downloaded.contains(where: { $0.id == model }) {
                    downloaded.insert(local, at: 0)
                }
            }
            _ = await refreshDownloadProgress()
            startDownloadPolling()
            await reload(background: true)
        } catch {
            self.error = error.localizedDescription
        }
    }

    func pauseDownload(_ model: String, resume: Bool) async {
        do {
            try await post(resume ? "/resume" : "/pause", model: model)
            _ = await refreshDownloadProgress()
        } catch {
            self.error = error.localizedDescription
        }
    }

    func cancelDownload(_ item: ModelInfo) {
        pendingCancel = item
    }

    func confirmCancelDownload(_ model: String) async {
        do {
            if imageModels.contains(where: { $0.id == model }) {
                try await post("/images/models/\(model)/cancel-download", model: model)
            } else {
                try await post("/cancel", model: model)
            }
            _ = await refreshDownloadProgress()
            await reload(background: true)
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func startDownloadPolling() {
        guard downloadPollTask == nil else { return }
        downloadPollTask = Task {
            var ticks = 0
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                if Task.isCancelled { break }
                ticks += 1
                if await refreshDownloadProgress() { continue }
                if imageModels.contains(where: { $0.downloading }) {
                    // image downloads report through the catalog
                    if ticks % 3 == 0 { await reload(background: true) }
                    continue
                }
                await reload(background: true)
                break
            }
            downloadPollTask = nil
        }
    }

    private func refreshDownloadProgress() async -> Bool {
        guard let url = URL(string: "http://127.0.0.1:\(port)/downloads") else { return false }
        do {
            let (data, _) = try await session.data(from: url)
            let decoder = JSONDecoder()
            decoder.keyDecodingStrategy = .convertFromSnakeCase
            let jobs = try decoder.decode([String: DownloadProgress].self, from: data)
            for (id, job) in jobs {
                if let index = downloaded.firstIndex(where: { $0.id == id }) {
                    downloaded[index].apply(job)
                }
                if let index = models.firstIndex(where: { $0.id == id }) {
                    models[index].apply(job)
                }
                if let index = diskModels.firstIndex(where: { $0.id == id }) {
                    diskModels[index].apply(job)
                }
            }
            return jobs.values.contains(where: { $0.active })
        } catch {
            return true  // transient backend restart: retry without dropping rows
        }
    }

    private func fetch(offset: Int, append: Bool, refresh: Bool,
                       request: Int, localOnly: Bool = false,
                       background: Bool = false) async {
        loading = !append && !background
        loadingMore = append
        if !append { error = nil }
        defer {
            if request == generation {
                loading = false
                loadingMore = false
            }
        }
        var components = URLComponents(string: "http://127.0.0.1:\(port)/models")
        components?.queryItems = [
            URLQueryItem(name: "scope", value: scope.rawValue),
            URLQueryItem(name: "format", value: format.rawValue),
            URLQueryItem(name: "sort", value: sortMode.rawValue),
            URLQueryItem(name: "query", value: query),
            URLQueryItem(name: "offset", value: String(offset)),
            URLQueryItem(name: "limit", value: "50"),
            URLQueryItem(name: "refresh", value: refresh ? "1" : "0"),
            URLQueryItem(name: "local_only", value: localOnly ? "1" : "0"),
        ]
        guard let url = components?.url else { return }
        do {
            let (data, response) = try await session.data(from: url)
            try Self.requireSuccess(response, data: data)
            let decoder = JSONDecoder()
            decoder.keyDecodingStrategy = .convertFromSnakeCase
            let payload = try decoder.decode(ModelCatalogResponse.self, from: data)
            guard request == generation else { return }
            downloaded = payload.downloaded
            imageModels = payload.images ?? []
            imageRuntime = payload.imageRuntime
            imageMcp = payload.imageMcp
            hasHfToken = payload.hasHfToken ?? false
            if !background || !localOnly {
                models = append ? models + payload.models : payload.models
                diskModels = payload.diskModels ?? []
                hasMore = payload.hasMore
                total = payload.total
            }
            ramGb = payload.ramGb
            gpu = payload.gpu
            error = payload.error
            if !localOnly { hasLoadedCatalog = true }
            if downloaded.contains(where: { $0.downloading })
                || models.contains(where: { $0.downloading }) {
                startDownloadPolling()
            }
        } catch {
            guard request == generation else { return }
            self.error = error.localizedDescription
            if !append && (!background || !localOnly) {
                models = []
                diskModels = []
            }
        }
    }

    func beginLaunch(_ item: ModelInfo) {
        launchError = nil
        launchSettingsLoaded = false
        approveConfigWrites = false
        pendingLaunch = item
    }

    func loadLaunchSettings(_ item: ModelInfo) async {
        loadingLaunch = true
        launchSettingsLoaded = false
        launchError = nil
        defer { loadingLaunch = false }
        var components = URLComponents(string: "http://127.0.0.1:\(port)/settings")
        components?.queryItems = [URLQueryItem(name: "model", value: item.id)]
        guard let url = components?.url else { return }
        do {
            let (data, response) = try await session.data(from: url)
            try Self.requireSuccess(response, data: data)
            let decoder = JSONDecoder()
            decoder.keyDecodingStrategy = .convertFromSnakeCase
            let settings = try decoder.decode(LaunchSettings.self, from: data)
            launchDraft = settings.settings
            launchDefaults = settings.defaults
            launchPhollama = settings.phollama
            launchDisk = settings.disk
            launchKVBytesPerToken = settings.kvBytesPerToken
            launchModelContext = settings.modelCtx
            launchAvailableBytes = settings.budgetAvailableBytes
            launchCurrentAvailableBytes = settings.availableBytes
            launchReclaimableBytes = settings.reclaimableBytes
            launchIsLoaded = settings.isLoaded
            launchWeightsBytes = settings.weightsBytes
            launchCacheLimitBytes = settings.cacheLimitBytes
            launchConfigPreview = settings.configPreview
            clampLaunchDraft()
            launchSettingsLoaded = true
        } catch {
            launchError = "Couldn't load saved settings: \(error.localizedDescription)"
        }
    }

    func resetLaunchSettings() {
        launchDraft = launchDefaults
        clampLaunchDraft()
    }

    func clampLaunchDraft() {
        launchDraft.maxCtx = max(4096, min(launchDraft.maxCtx, maxLaunchContext))
        launchDraft.promptCacheBytes = Int(launchMemoryBudget.clampCache(
            Int64(launchDraft.promptCacheBytes), contextTokens: launchDraft.maxCtx,
            bits: launchDraft.kvBits))
        launchDraft.maxTokens = max(256, min(launchDraft.maxTokens, effectiveLaunchContext))
        launchDraft.temperature = min(1, launchDraft.temperature)
        // saved where Phollama could run (another Mac, a binary that is gone):
        // llama.cpp is the engine that is always there
        if launchDraft.ggufEngine == "phollama", launchPhollama?.available != true {
            launchDraft.ggufEngine = "llama.cpp"
        }
        // a model that runs from disk has Phollama alone: it gets it by default
        if launchDisk != nil, launchPhollama?.available == true {
            launchDraft.ggufEngine = "phollama"
        }
    }

    func saveAndLoad(_ item: ModelInfo, panel: PanelModel) async {
        guard !savingLaunch, !loadingLaunch, launchSettingsLoaded,
              approveConfigWrites,
              let url = URL(string: "http://127.0.0.1:\(port)/settings") else { return }
        // effectiveLaunchContext is 0 when the weights plus this prompt cache
        // leave no room for even a 4K context; posting max_tokens = 0 only
        // earns a validation error, so say what stands in the way instead.
        guard effectiveLaunchContext >= 256 else {
            launchError = "This model does not fit a usable context with the current prompt "
                + "cache on this Mac. Lower Prompt cache, choose KV cache bits, or free memory."
            return
        }
        savingLaunch = true
        defer { savingLaunch = false }
        do {
            var request = URLRequest(url: url)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = try JSONSerialization.data(withJSONObject: [
                "model": item.id,
                "max_ctx": launchDraft.maxCtx,
                "prompt_cache_bytes": launchDraft.promptCacheBytes,
                "kv_bits": launchDraft.kvBits,
                "kv_group_size": launchDraft.kvGroupSize,
                "load_timeout": launchDraft.loadTimeout,
                "client_timeout": launchDraft.clientTimeout,
                "temperature": launchDraft.temperature,
                "top_p": launchDraft.topP,
                "top_k": launchDraft.topK,
                "min_p": launchDraft.minP,
                "max_tokens": min(launchDraft.maxTokens, effectiveLaunchContext),
                "gguf_engine": launchDraft.ggufEngine,
            ])
            let (data, response) = try await session.data(for: request)
            try Self.requireSuccess(response, data: data)
            pendingLaunch = nil
            panel.runModel(item.id, configWriteConsent: true)
        } catch {
            launchError = "Couldn't save the launch settings: \(error.localizedDescription)"
        }
    }

    var launchMemoryBudget: MemoryBudget {
        MemoryBudget(totalBytes: Int64(Double(ramGb) * 1024 * 1024 * 1024),
                     budgetBytes: launchAvailableBytes,
                     weightsBytes: launchWeightsBytes,
                     cacheLimitBytes: launchCacheLimitBytes,
                     isLoaded: launchIsLoaded,
                     kvBytesPerToken: launchKVBytesPerToken ?? 0,
                     modelContext: launchModelContext)
    }

    var launchRAMContextLimit: Int? {
        guard launchKVBytesPerToken ?? 0 > 0 else { return nil }
        return launchMemoryBudget.contextLimit(cacheBytes: Int64(launchDraft.promptCacheBytes),
                                               bits: launchDraft.kvBits)
    }

    var maxLaunchContext: Int {
        launchMemoryBudget.maxContext(cacheBytes: 0, bits: launchDraft.kvBits)
    }

    var maxCacheGB: Double {
        Double(launchMemoryBudget.maxCacheBytes(contextTokens: launchDraft.maxCtx,
                                                bits: launchDraft.kvBits)) / 1024 / 1024 / 1024
    }

    var effectiveLaunchContext: Int {
        launchMemoryBudget.effectiveContext(requested: launchDraft.maxCtx,
                                            cacheBytes: Int64(launchDraft.promptCacheBytes),
                                            bits: launchDraft.kvBits)
    }

    private func post(_ path: String, model: String) async throws {
        try await postRaw(path, ["model": model])
    }

    private func request(_ method: String, _ path: String) async throws {
        guard let url = URL(string: "http://127.0.0.1:\(port)\(path)") else { return }
        var request = URLRequest(url: url)
        request.httpMethod = method
        let (data, response) = try await session.data(for: request)
        try Self.requireSuccess(response, data: data)
    }

    @Published var confirmExternalStop = false

    /// The user confirmed stopping a stack started outside the app. Never
    /// adopts it: the processes are terminated, not managed.
    func stopExternalStack() async {
        do {
            try await postRaw("/stop-external", [:])
        } catch {
            self.error = error.localizedDescription
        }
        await reload()
    }

    /// HF accepts likes only in the browser (anti-spam), so the heart opens
    /// the repo page — then refreshes our liked mirror once the user had
    /// time to click there, instead of staying stale until a manual Refresh.
    func openLikePage(_ item: ModelInfo) {
        NSWorkspace.shared.open(item.hfURL)
        Task {
            try? await Task.sleep(for: .seconds(6))
            try? await postRaw("/account/likes/refresh", [:])
            await reload()
        }
    }

    func toggleFavorite(_ item: ModelInfo) async {
        let target = !(item.favorite ?? false)
        do {
            try await postRaw("/favorite", ["model": item.id, "favorite": target])
            updateRow(item.id) { $0.favorite = target }
        } catch {
            self.error = error.localizedDescription
        }
    }

    private func updateRow(_ id: String, _ mutate: (inout ModelInfo) -> Void) {
        if let i = downloaded.firstIndex(where: { $0.id == id }) { mutate(&downloaded[i]) }
        if let i = models.firstIndex(where: { $0.id == id }) { mutate(&models[i]) }
        if let i = imageModels.firstIndex(where: { $0.id == id }) { mutate(&imageModels[i]) }
    }

    private func postRaw(_ path: String, _ body: [String: Any]) async throws {
        guard let url = URL(string: "http://127.0.0.1:\(port)\(path)") else { return }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await session.data(for: request)
        try Self.requireSuccess(response, data: data)
    }

    private static func requireSuccess(_ response: URLResponse, data: Data) throws {
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard !(200..<300).contains(status) else { return }
        struct ErrorPayload: Decodable { let error: String }
        let message = (try? JSONDecoder().decode(ErrorPayload.self, from: data).error)
            ?? "Request failed with status \(status)"
        throw NSError(domain: "MLXStack", code: status,
                      userInfo: [NSLocalizedDescriptionKey: message])
    }
}

struct ModelManagerView: View {
    @ObservedObject var model: ModelManagerModel
    @ObservedObject var panel: PanelModel
    @ObservedObject var studio: StudioModel
    @ObservedObject var navigation: AppNavigation
    /// The bottom details panel remembers whether the user collapsed it.
    @AppStorage("modelsDetailsExpanded") private var detailsExpanded = true
    /// Column-header sorting, shared by the Downloaded and catalog tables.
    @AppStorage("modelsSortColumn") private var sortColumn = ModelSortColumn.score
    @AppStorage("modelsSortAscending") private var sortAscending = false

    private var selectedModel: ModelInfo? {
        (model.downloaded + model.models + model.imageModels).first { $0.id == model.selected }
    }

    /// The screen's one confirmation dialog: a model deletion or a download
    /// cancellation, so the two never compete for the same alert modifier.
    private var confirmation: Binding<ModelConfirmation?> {
        Binding(get: {
            if let item = model.pendingDelete { return .delete(item) }
            if let item = model.pendingCancel { return .cancelDownload(item) }
            if model.confirmExternalStop { return .externalStop }
            return nil
        }, set: { _ in
            model.pendingDelete = nil
            model.pendingCancel = nil
            model.confirmExternalStop = false
        })
    }

    /// Gated rows are listed but their Download waits for a token; one hint
    /// for the whole list instead of the same sentence under every row.
    private var needsTokenHint: Bool {
        !model.hasHfToken && visibleCatalog.contains { $0.gated == true && !$0.installed }
    }

    private var query: String { model.query.trimmingCharacters(in: .whitespacesAndNewlines) }

    private func matches(_ item: ModelInfo) -> Bool {
        query.isEmpty || item.id.localizedCaseInsensitiveContains(query)
            || item.title.localizedCaseInsensitiveContains(query)
    }

    private var imageDownloaded: [ModelInfo] {
        guard model.modality.showsImage else { return [] }
        return model.imageModels.filter { $0.installed && matches($0) }
            .sorted { ($0.imageLoaded == true ? 0 : 1, $0.title)
                < ($1.imageLoaded == true ? 0 : 1, $1.title) }
    }

    private var imageCatalog: [ModelInfo] {
        guard model.modality.showsImage else { return [] }
        return model.imageModels.filter { !$0.installed && matches($0) && $0.fits != false }
            .sorted { ($0.fits == true ? 0 : 1, -(($0.imageRating?.score ?? 0) * 1000).rounded(), $0.minRamBytes ?? 0)
                < ($1.fits == true ? 0 : 1, -(($1.imageRating?.score ?? 0) * 1000).rounded(), $1.minRamBytes ?? 0) }
    }

    private func sortValue(_ item: ModelInfo) -> Double? {
        switch sortColumn {
        case .score: return item.score
        case .speed: return item.measuredTps ?? item.rating?.tps
        case .size: return item.sizeBytes > 0 ? Double(item.sizeBytes) : nil
        case .ram: return item.ramGb
        case .downloads: return Double(item.downloads)
        case .model: return nil
        }
    }

    /// One comparator for both tables. Missing values sink to the end in
    /// both directions; on Downloaded a model being downloaded is the first
    /// row — for hours it is what the user is watching — and the favorites
    /// stay pinned under it.
    private func ordered(_ rows: [ModelInfo], pinFavorites: Bool) -> [ModelInfo] {
        rows.sorted { a, b in
            if pinFavorites {
                if a.downloading != b.downloading { return a.downloading }
                let af = a.favorite ?? false, bf = b.favorite ?? false
                if af != bf { return af }
            }
            if sortColumn == .model {
                let order = a.title.localizedCaseInsensitiveCompare(b.title)
                if order != .orderedSame {
                    return sortAscending ? order == .orderedAscending : order == .orderedDescending
                }
            } else {
                let av = sortValue(a), bv = sortValue(b)
                if av != nil || bv != nil {
                    guard let av else { return false }
                    guard let bv else { return true }
                    if av != bv { return sortAscending ? av < bv : av > bv }
                }
            }
            return a.id < b.id
        }
    }

    private var visibleDownloaded: [ModelInfo] {
        guard model.modality.showsText else { return imageDownloaded }
        return ordered(model.downloaded.filter { matches($0) } + imageDownloaded,
                       pinFavorites: true)
    }

    private var visibleCatalog: [ModelInfo] {
        guard model.modality.showsText else { return imageCatalog }
        // fits == false means the recommended RAM exceeds this Mac: such
        // models are never offered, there is nothing to do with them here
        return ordered((model.models + imageCatalog).filter { $0.fits != false },
                       pinFavorites: false)
    }

    var body: some View {
        GeometryReader { geometry in
            ZStack {
            VisualEffectBackground()
            C.backdrop
            VStack(alignment: .leading, spacing: 0) {
                header
                VStack(alignment: .leading, spacing: 12) {
                    if !panel.everConnected {
                        // the same card every screen shows; filters and lists wait
                        VStack {
                            Spacer()
                            OfflineCard(model: panel, navigation: navigation, screen: "Models")
                            Spacer()
                        }
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                    } else {
                        if let error = panel.actionError {
                            ErrorBanner(message: error) { panel.actionError = nil }
                        }
                        if let error = model.error {
                            ErrorBanner(message: error) { model.dismissError() }
                        }
                        if panel.everConnected && !panel.canSwitch {
                            MonitorNotice(text: "Load and Unload are disabled: a stack started outside MLX Stack is using the model port. Stop it to manage models here; monitoring works either way.",
                                          actionTitle: "Stop stack…") {
                                model.confirmExternalStop = true
                            }
                        }
                        if model.modality.showsImage, let runtime = model.imageRuntime, !runtime.ready {
                            ImageRuntimeBanner(runtime: runtime, model: model)
                        }
                        if !model.hasLoadedCatalog, model.error == nil,
                           model.downloaded.isEmpty, model.imageModels.isEmpty, model.models.isEmpty {
                            // the catalog's first load: say so, instead of empty
                            // tables and a "no models match" that nothing can fix
                            VStack(spacing: 10) {
                                ProgressView()
                                Text("Loading the model catalog…")
                                    .font(.callout).foregroundStyle(C.dim)
                            }
                            .frame(maxWidth: .infinity, maxHeight: .infinity)
                        } else {
                            controls
                            downloadedBlock
                            listSplitter(totalHeight: geometry.size.height)
                            catalogBlock
                            ratingBreakdown
                        }
                    }
                }
                .padding(16)
            }
        }
        .frame(width: geometry.size.width, height: geometry.size.height)
        .onAppear {
            model.clampDownloadedHeight(totalHeight: geometry.size.height)
            model.fitDownloaded(rows: visibleDownloaded.count, totalHeight: geometry.size.height)
        }
        .onChange(of: geometry.size.height) { _, height in
            model.clampDownloadedHeight(totalHeight: height)
        }
        .onChange(of: visibleDownloaded.count) { _, rows in
            model.fitDownloaded(rows: rows, totalHeight: geometry.size.height)
        }
        .task(id: panel.everConnected) {
            if panel.everConnected { await model.loadInitialIfNeeded() }
        }
        // one presentation: two `.alert(item:)` on the same view shadow each
        // other, and the delete confirmation never appeared
        .alert(item: confirmation) { choice in
            switch choice {
            case .delete(let item):
                return Alert(title: Text("Delete downloaded model?"),
                             message: Text("\(item.id)\n\(humanBytes(item.sizeBytes)) will be removed from disk."
                                 + (item.downloading ? "\nAnother process is still downloading it." : "")),
                             primaryButton: .destructive(Text("Delete")) {
                                 Task { await model.delete(item.id) }
                             }, secondaryButton: .cancel())
            case .cancelDownload(let item):
                return Alert(title: Text("Cancel this download?"),
                             message: Text("The partially downloaded \(item.id) files may be removed. You can start again later from Hugging Face."),
                             primaryButton: .destructive(Text("Cancel Download")) {
                                 Task { await model.confirmCancelDownload(item.id) }
                             }, secondaryButton: .cancel(Text("Keep Downloading")))
            case .externalStop:
                return Alert(title: Text("Stop the external stack?"),
                             message: Text("Model servers started outside MLX Stack (ports 19797 and 8081) will be terminated. No models are deleted. The app can then load and unload models."),
                             primaryButton: .destructive(Text("Stop stack")) {
                                 Task { await model.stopExternalStack() }
                             }, secondaryButton: .cancel())
            }
        }
        .sheet(item: $model.pendingLaunch) { item in
            LaunchParametersView(item: item, model: model, panel: panel)
        }
    }
}

    private var header: some View {
        PageHeader(navigation: navigation) {
            if model.ramGb > 0 {
                Text("\(model.gpu) · \(model.ramGb) GB RAM")
                    .font(mono(12))
                    .foregroundStyle(C.dim)
            }
            Button {
                Task { await model.reload(refresh: true) }
            } label: {
                if model.loading {
                    ProgressView().controlSize(.small)
                } else {
                    Label("Refresh", systemImage: "arrow.clockwise")
                }
            }
            .disabled(model.loading || model.loadingMore)
            .help("Refresh downloaded models and Hugging Face rankings")
            .accessibilityLabel("Refresh model catalog")
        }
    }

    private var controls: some View {
        // Two rows that never change shape: switching the type disables the
        // language-model filters instead of removing them, so nothing jumps,
        // and the type picker no longer collides with the Format label at
        // the window's minimum width.
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 10) {
                ZStack(alignment: .trailing) {
                    TextField("Search Hugging Face models", text: $model.query)
                        .textFieldStyle(.roundedBorder)
                        .font(.system(size: 13))
                        .onSubmit { Task { await model.search(model.query) } }
                        .accessibilityLabel("Search Hugging Face models")
                    if !model.query.isEmpty {
                        Button {
                            model.query = ""
                            Task { await model.search("") }
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundStyle(C.dim)
                        }
                        .buttonStyle(.plain)
                        .padding(.trailing, 6)
                        .help("Clear search")
                        .accessibilityLabel("Clear model search")
                    }
                }
                .frame(minWidth: 200, maxWidth: .infinity)
                Button("Search") { Task { await model.search(model.query) } }
                    .disabled(model.loading)
            }
            HStack(spacing: 10) {
                Text("Type").font(.callout).foregroundStyle(C.dim)
                Picker("Type", selection: $model.modality) {
                    ForEach(CatalogModality.allCases) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .fixedSize()
                .accessibilityLabel("Model type")
                Spacer(minLength: 24)
                // language-model filters: they stay in place and are inert
                // while a type without language models is selected
                let textFilters = model.modality.showsText
                Text("Format").font(.callout).foregroundStyle(C.dim)
                Picker("Format", selection: $model.format) {
                    ForEach(CatalogFormat.allCases) { Text($0.title).tag($0) }
                }
                .labelsHidden()
                .frame(width: 72)
                .disabled(!textFilters)
                .help(textFilters ? "Filter by model format" : "Language models only; image models come from a fixed catalog")
                .onChange(of: model.format) { model.filtersChanged() }
                Text("Scope").font(.callout).foregroundStyle(C.dim)
                Picker("Scope", selection: $model.scope) {
                    ForEach(CatalogScope.allCases) { Text($0.title).tag($0) }
                }
                .labelsHidden()
                .frame(width: 138)
                .disabled(!textFilters || model.format == .gguf)
                .help(textFilters ? "Filter by model publisher" : "Language models only; image models come from a fixed catalog")
                .onChange(of: model.scope) { model.filtersChanged() }
                Text("Sort").font(.callout).foregroundStyle(C.dim)
                Picker("Sort", selection: Binding(
                    get: { model.sortMode },
                    set: { mode in
                        model.sortMode = mode
                        sortColumn = mode == .dl ? .downloads : .score
                        sortAscending = false
                    })) {
                    ForEach(CatalogSort.allCases) { Text($0.title).tag($0) }
                }
                .labelsHidden()
                .frame(width: 140)
                .disabled(!textFilters || (sortColumn != .score && sortColumn != .downloads))
                .help(!textFilters
                      ? "Language models only; image models are ranked by score"
                      : (sortColumn != .score && sortColumn != .downloads)
                      ? "Sorted by a column header; pick Score or Downloads to use this again"
                      : "Change the order of the list")
                .onChange(of: model.sortMode) { model.filtersChanged() }
            }
        }
    }

    private var downloadedBlock: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline) {
                Text("Downloaded")
                    .font(.headline)
                Text(model.query.isEmpty
                     ? plural(visibleDownloaded.count, "model") + " · " + humanBytes(visibleDownloaded.reduce(0) { $0 + $1.sizeBytes })
                     : "\(visibleDownloaded.count) of \(model.downloaded.count + model.imageModels.filter { $0.installed }.count) models")
                    .font(mono(11))
                    .foregroundStyle(C.dim)
            }
            ModelTableHeader(showActions: true, column: $sortColumn, ascending: $sortAscending)
            ScrollView {
                LazyVStack(spacing: 0) {
                    ForEach(visibleDownloaded) { item in
                        if item.isImage {
                            ImageModelRow(item: item, model: model, panel: panel,
                                          selected: item.id == model.selected,
                                          onSelect: { model.selected = item.id },
                                          onStudio: {
                                              studio.select(item.id)
                                              navigation.show(.studio)
                                          },
                                          onDelete: { model.pendingDelete = item })
                        } else {
                            DownloadedModelRow(item: item, model: model, panel: panel,
                                               selected: item.id == model.selected,
                                               onSelect: { model.selected = item.id },
                                               onDelete: { model.pendingDelete = item })
                        }
                        Divider().opacity(0.25)
                    }
                    if visibleDownloaded.isEmpty {
                        VStack(alignment: .leading, spacing: 6) {
                            Text(model.query.isEmpty ? "No downloaded models" : "No downloaded models match the search")
                                .font(.callout)
                                .foregroundStyle(C.fg)
                            Text(model.query.isEmpty
                                 ? "Choose a model below and download it to get started."
                                 : "Try a different search or clear it to see all downloaded models.")
                                .font(.callout)
                                .foregroundStyle(C.dim)
                            if !model.query.isEmpty {
                                Button("Clear search") {
                                    model.query = ""
                                    Task { await model.search("") }
                                }
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(.vertical, 14)
                    }
                }
            }
            .frame(height: visibleDownloaded.isEmpty ? 104 : model.downloadedHeight)
        }
    }

    private func listSplitter(totalHeight: CGFloat) -> some View {
        ZStack {
            Rectangle().fill(C.fill(0.05))
            Image(systemName: "line.3.horizontal")
                .font(.system(size: 11))
                .foregroundStyle(C.dim)
        }
        .frame(height: 14)
        .contentShape(Rectangle())
        .onHover { hovering in
            if hovering { NSCursor.resizeUpDown.push() } else { NSCursor.pop() }
        }
        .gesture(DragGesture(minimumDistance: 1)
            .onChanged { value in
                model.resizeSplit(value.translation.height, totalHeight: totalHeight)
            }
            .onEnded { _ in model.endSplitDrag() })
        .accessibilityLabel("Resize model lists")
        .accessibilityHint("Drag vertically or use Up and Down to resize Downloaded and Hugging Face")
        .accessibilityValue("Downloaded height \(Int(model.downloadedHeight)) points")
        .accessibilityAdjustableAction { direction in
            let delta: CGFloat = direction == .increment ? 24 : -24
            model.nudgeSplit(delta, totalHeight: totalHeight)
        }
        .allowsHitTesting(!visibleDownloaded.isEmpty)
    }

    /// Models larger than memory, offered apart from the search: a score
    /// that assumes the weights fit ranks them nowhere. They are text models
    /// whatever the format filter says — Phollama runs them.
    private var diskRows: [ModelInfo] {
        guard model.modality.showsText else { return [] }
        return model.diskModels.filter { matches($0) }
    }

    private var diskHeader: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text("Runs from disk")
                    .font(.headline)
                Text("larger than memory · Phollama streams the experts from the SSD")
                    .font(mono(11))
                    .foregroundStyle(C.dim)
                    .lineLimit(1)
                Spacer()
            }
            if diskRows.allSatisfy({ $0.disk?.available == false }),
               let reason = diskRows.first?.disk?.reason {
                Text(reason)
                    .font(.system(size: 11))
                    .foregroundStyle(C.dim)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
        .padding(.vertical, 4)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var catalogBlock: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text("Hugging Face")
                    .font(.headline)
                Text(model.hasMore ? "\(visibleCatalog.count) loaded" : plural(visibleCatalog.count, "model"))
                    .font(mono(11))
                    .foregroundStyle(C.dim)
                if model.loading && model.modality.showsText {
                    // the list stays readable while llmfit works; scores arrive in place
                    ProgressView().controlSize(.small)
                    Text("ranking for this Mac…").font(mono(11)).foregroundStyle(C.dim)
                }
                Spacer()
                if model.modality.showsImage {
                    Button("Import model…") { studio.showImport = true }
                        .controlSize(.small)
                        .help("Register a community fine-tune, an mflux-save output or a local MFLUX checkpoint folder")
                }
            }
            if needsTokenHint {
                HStack(spacing: 8) {
                    Image(systemName: "lock").accessibilityHidden(true)
                    Text("Gated models: accept the license on Hugging Face, then save your token in Tools.")
                    Button("Add token…") { navigation.show(.tools, toolsAnchor: .token) }
                        .controlSize(.small)
                }
                .font(.system(size: 11))
                .foregroundStyle(C.yellow)
            }
            ModelTableHeader(showActions: true, column: $sortColumn, ascending: $sortAscending)
            ScrollView {
                LazyVStack(spacing: 0) {
                    if !diskRows.isEmpty {
                        // first in the list, above whatever the search ranked
                        diskHeader
                        ForEach(diskRows) { item in
                            CatalogModelRow(item: item, model: model, selected: item.id == model.selected)
                                .selectableRow("Show model details") { model.selected = item.id }
                            Divider().opacity(0.25)
                        }
                    }
                    ForEach(visibleCatalog) { item in
                        if item.isImage {
                            ImageCatalogRow(item: item, model: model, selected: item.id == model.selected)
                                .selectableRow("Show model details") { model.selected = item.id }
                        } else {
                            CatalogModelRow(item: item, model: model, selected: item.id == model.selected)
                                .selectableRow("Show model details") { model.selected = item.id }
                        }
                        Divider().opacity(0.25)
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .overlay {
                if visibleCatalog.isEmpty && diskRows.isEmpty {
                    VStack(spacing: 8) {
                        Text("No models match these filters")
                            .font(.callout)
                            .foregroundStyle(C.fg)
                        Text("Try another search or reset the filters.")
                            .font(.callout)
                            .foregroundStyle(C.dim)
                        Button("Reset filters") { Task { await model.resetFilters() } }
                    }
                }
            }
            if model.hasMore {
                Button(model.loadingMore ? "Loading…" : "Load more") {
                    Task { await model.loadMore() }
                }
                .disabled(model.loadingMore)
                .frame(maxWidth: .infinity)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var ratingBreakdown: some View {
        MonitorDisclosure(title: "Model details", isExpanded: $detailsExpanded) {
        Group {
            if let item = selectedModel, item.isImage {
                ScrollView {
                VStack(alignment: .leading, spacing: 4) {
                    HStack(spacing: 8) {
                        Text(item.title).font(mono(11, .semibold))
                        if !item.licenseLabel.isEmpty { modelBadge(item.licenseLabel) }
                        if item.gated == true { modelBadge("license acceptance required", color: C.yellow) }
                        if item.modelSource == "community" || item.modelSource == "local" { modelBadge(item.modelSource!) }
                        if let min = item.minRamGB {
                            Text(item.fits == true ? "needs \(min) GB RAM or more" : "needs \(min) GB RAM — this Mac has \(model.ramGb) GB")
                                .font(mono(11)).foregroundStyle(item.fits == true ? C.dim : C.red)
                        }
                    }
                    if let rating = item.imageRating {
                        HStack(spacing: 10) {
                            Text(String(format: "image fit %.0f", rating.score))
                                .foregroundStyle(C.cyan)
                            Text(String(format: "quality %.0f · speed %.0f · fit %.0f", rating.quality, rating.speed, rating.fit))
                            if let seconds = rating.estSeconds {
                                Text(String(format: "· %.0f s per 1024² image (%@)", seconds,
                                            rating.measured ? "measured" : "estimated"))
                            }
                            Text(String(format: "· %.0f%% of %d GB · %@", rating.mem, rating.ramGb, rating.useCase))
                                .foregroundStyle(rating.fit < 1 ? C.red : C.dim)
                        }
                        .font(mono(11))
                        .foregroundStyle(C.dim)
                        .help("A heuristic from the checkpoint's parameters, steps and the memory it needs; a measured generation replaces the time estimate")
                    }
                    if let summary = item.summary {
                        Text(summary).font(mono(11)).foregroundStyle(C.dim).fixedSize(horizontal: false, vertical: true)
                    }
                    Text(item.capabilityLabel + (item.mask == true ? " · masks" : ""))
                        .font(mono(11)).foregroundStyle(C.dim)
                    if let references = item.references, references > 0 {
                        Text("Up to \(references) reference image\(references == 1 ? "" : "s") · \(item.referencesNote ?? "")")
                            .font(mono(11)).foregroundStyle(C.dim)
                    }
                    if let url = URL(string: item.licenseUrl ?? ""), !item.licenseLabel.isEmpty {
                        Link("License terms", destination: url).font(mono(11))
                    }
                }
                }
            } else if let item = selectedModel {
                if let rating = item.rating {
                    VStack(alignment: .leading, spacing: 4) {
                        Text(item.id)
                            .font(mono(11, .semibold))
                            .lineLimit(1)
                        Text(String(format: "llmfit %.1f · quality %.0f · speed %.0f (%.0f tok/s) · fit %.0f · context %.0f · %.1f GB of %d GB · %@",
                                    rating.score, rating.quality, rating.speed, rating.tps,
                                    rating.fit, rating.context, rating.mem, model.ramGb,
                                    rating.useCase.replacingOccurrences(of: "_", with: " ")))
                            .font(mono(11))
                            .foregroundStyle(C.dim)
                        if let active = item.activeParametersB {
                            Text(String(format: "Parameters %.1fB total · %.1fB active%@",
                                        item.parametersB ?? rating.params, active,
                                        item.tools ? " · tool use" : ""))
                                .font(mono(11))
                                .foregroundStyle(C.dim)
                        }
                    }
                } else {
                    Text("\(item.id) — no llmfit rating; local hardware-fit score \(String(format: "%.1f", item.score))")
                        .font(mono(11))
                        .foregroundStyle(C.dim)
                        .lineLimit(2)
                }
                let facts = [item.releasedAt.map { "Released \($0)" },
                             item.downloadedAt.map { "Downloaded \($0)" },
                             item.measuredTps.map { String(format: "Measured max %.1f tok/s on this Mac", $0) }
                ].compactMap { $0 }
                if !facts.isEmpty {
                    Text(facts.joined(separator: " · "))
                        .font(mono(11))
                        .foregroundStyle(C.dim)
                }
            } else {
                Text("Select a model to see its rating and settings")
                    .font(mono(11))
                    .foregroundStyle(C.dim)
            }
        }
        .frame(maxWidth: .infinity, minHeight: 42, alignment: .leading)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

struct ErrorBanner: View {
    let message: String
    var onDismiss: (() -> Void)? = nil

    var body: some View {
        HStack(alignment: .top, spacing: 9) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(C.red)
                .accessibilityHidden(true)
            Text(message)
                .font(.callout)
                .foregroundStyle(C.fg)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
            if let onDismiss {
                Button(action: onDismiss) {
                    Image(systemName: "xmark")
                }
                .buttonStyle(.plain)
                .foregroundStyle(C.dim)
                .accessibilityLabel("Dismiss error")
            }
        }
        .padding(10)
        .background(C.red.opacity(0.10), in: RoundedRectangle(cornerRadius: 7))
    }
}

private struct LaunchHelpIcon: View {
    let text: String

    var body: some View {
        Image(systemName: "questionmark.circle")
            .font(.system(size: 12))
            .foregroundStyle(C.dim)
            .help(text)
            .accessibilityLabel(text)
    }
}

private struct MemoryMapView: View {
    let totalGB: Double
    let weightsGB: Double
    let cacheGB: Double
    let contextGB: Double
    let usedGB: Double

    var body: some View {
        VStack(alignment: .leading, spacing: 5) {
            GeometryReader { geometry in
                let widths = MemoryMapLayout(totalGB: totalGB, weightsGB: weightsGB,
                                             cacheGB: cacheGB, contextGB: contextGB,
                                             nonLLMGB: usedGB).widths(totalWidth: geometry.size.width)
                HStack(spacing: 0) {
                    Rectangle().fill(C.green).frame(width: widths.weights)
                    Rectangle().fill(C.cyan).frame(width: widths.cache)
                    Rectangle().fill(C.yellow).frame(width: widths.context)
                    Rectangle().fill(C.barBg).frame(width: widths.free)
                    Rectangle().fill(C.red).frame(width: widths.nonLLM)
                }
                .frame(height: 14)
                .clipShape(RoundedRectangle(cornerRadius: 4))
            }
            .frame(height: 14)
            HStack(spacing: 10) {
                HStack(spacing: 4) { Circle().fill(C.green).frame(width: 6, height: 6); Text("Weights") }
                HStack(spacing: 4) { Circle().fill(C.cyan).frame(width: 6, height: 6); Text("Cache") }
                HStack(spacing: 4) { Circle().fill(C.yellow).frame(width: 6, height: 6); Text("Context") }
                HStack(spacing: 4) { Circle().fill(C.dim).frame(width: 6, height: 6); Text("Free / other") }
                HStack(spacing: 4) { Circle().fill(C.red).frame(width: 6, height: 6); Text("Non-LLM") }
            }
            .font(.system(size: 10))
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Memory budget")
        .accessibilityValue(String(format: "Weights %.1f GB, cache %.1f GB, context %.1f GB, other apps %.1f GB", weightsGB, cacheGB, contextGB, usedGB))
    }
}

private struct LaunchGroupBoxStyle: GroupBoxStyle {
    func makeBody(configuration: Configuration) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            configuration.label.font(.headline)
            configuration.content
        }
        .padding(12)
        .background(C.fill(0.04), in: RoundedRectangle(cornerRadius: 8))
    }
}

private struct LaunchParametersView: View {
    let item: ModelInfo
    @ObservedObject var model: ModelManagerModel
    @ObservedObject var panel: PanelModel

    private func label(_ title: String, _ help: String) -> some View {
        HStack(spacing: 4) {
            Text(title)
            LaunchHelpIcon(text: help)
        }
        .frame(width: 105, alignment: .leading)
    }

    private func number(_ keyPath: WritableKeyPath<LaunchParameters, Int>) -> Binding<Double> {
        Binding(get: { Double(model.launchDraft[keyPath: keyPath]) },
                set: { model.launchDraft[keyPath: keyPath] = Int($0) })
    }

    private var contextTokens: Binding<Double> {
        Binding(get: { Double(model.launchDraft.maxCtx) },
                set: {
                    let context = model.launchMemoryBudget.clampRequestedContext(
                        Int($0), bits: model.launchDraft.kvBits)
                    model.launchDraft.maxCtx = context
                    model.launchDraft.promptCacheBytes = Int(model.launchMemoryBudget.clampCache(
                        Int64(model.launchDraft.promptCacheBytes), contextTokens: context,
                        bits: model.launchDraft.kvBits))
                })
    }

    private func decimal(_ keyPath: WritableKeyPath<LaunchParameters, Double>) -> Binding<Double> {
        Binding(get: { model.launchDraft[keyPath: keyPath] },
                set: { model.launchDraft[keyPath: keyPath] = $0 })
    }

    private var cacheGB: Binding<Double> {
        Binding(get: {
            min(Double(model.launchDraft.promptCacheBytes) / 1024 / 1024 / 1024,
                model.maxCacheGB)
        },
                set: { model.launchDraft.promptCacheBytes = Int(model.launchMemoryBudget.clampCache(
            Int64($0 * 1024 * 1024 * 1024), contextTokens: model.launchDraft.maxCtx,
            bits: model.launchDraft.kvBits)) })
    }

    private var kvGB: Double {
        model.launchMemoryBudget.contextBytes(tokens: model.launchDraft.maxCtx,
                                              bits: model.launchDraft.kvBits) / 1024 / 1024 / 1024
    }

    private var remainingGB: Double { cacheRemainingGB }
    private var activeTotalGB: Double {
        Double(model.launchWeightsBytes) / 1024 / 1024 / 1024 + kvGB
    }
    private var cachePeakGB: Double {
        let allocatedWeights = model.launchIsLoaded ? 0 : model.launchWeightsBytes
        return (Double(allocatedWeights) + Double(model.launchDraft.promptCacheBytes)) / 1024 / 1024 / 1024 + kvGB
    }
    private var cacheRemainingGB: Double {
        let allocatedWeights = model.launchIsLoaded ? 0 : model.launchWeightsBytes
        return (Double(model.launchAvailableBytes) - Double(allocatedWeights)
                - Double(model.launchMemoryBudget.safetyReserveBytes)
                - Double(model.launchDraft.promptCacheBytes)) / 1024 / 1024 / 1024 - kvGB
    }
    private var currentRemainingGB: Double { cacheRemainingGB }
    /// The server for GGUF weights. Phollama is offered only where the
    /// backend says it may run; otherwise its reason stands here, with the
    /// way around it.
    private var engineBox: some View {
        GroupBox("Engine") {
            VStack(alignment: .leading, spacing: 6) {
                if model.launchDisk != nil {
                    // a model that runs from disk has Phollama alone: nothing to choose
                    Text("Phollama \(model.launchPhollama?.version ?? "") runs it from disk")
                        .font(mono(11, .semibold))
                    Text("The weights (\(humanBytes(model.launchDisk?.weightsBytes ?? 0))) stay on the SSD and Phollama streams the experts from there. About \(humanBytes(model.launchDisk?.residentBytes ?? 0)) sit in memory — everything but the experts, plus a \(String((model.launchDisk?.cacheMib ?? 0) / 1024)) GiB expert cache — and that is what the forecast below counts.")
                        .font(.system(size: 11))
                        .foregroundStyle(C.dim)
                        .fixedSize(horizontal: false, vertical: true)
                } else {
                    HStack {
                        Picker("Engine", selection: $model.launchDraft.ggufEngine) {
                            Text("llama.cpp").tag("llama.cpp")
                            if model.launchPhollama?.available == true {
                                Text("Phollama \(model.launchPhollama?.version ?? "")").tag("phollama")
                            }
                        }
                        .labelsHidden()     // the group's title is the label
                        .accessibilityLabel("Engine")
                        .accessibilityHint("The server that runs this model's GGUF weights")
                        LaunchHelpIcon(text: "The server that runs GGUF weights. llama.cpp is the default. Phollama is an alternative with its own chat templates; it reports no loading progress, so the bar animates until the model is ready.")
                    }
                }
                if let reason = model.launchPhollama?.reason, model.launchPhollama?.available == false {
                    Text(reason)
                        .font(.system(size: 11))
                        .foregroundStyle(C.dim)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.vertical, 6)
        }
    }

    private var sheetWidth: CGFloat { min(640, (NSScreen.main?.visibleFrame.width ?? 800) - 60) }
    private var sheetHeight: CGFloat { min(700, (NSScreen.main?.visibleFrame.height ?? 760) - 80) }
    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                Text("Launch settings").font(.title2.weight(.semibold))
                Text("Review memory and generation settings for \(item.id).")
                    .font(.callout)
                    .foregroundStyle(C.dim)
                    .textSelection(.enabled)
            if item.gguf || model.launchPhollama != nil {
                engineBox
            }
            GroupBox("Memory") {
                VStack(spacing: 10) {
                    HStack(spacing: 10) {
                        label("Context", "Maximum tokens allowed for the prompt plus generated response. Larger values use more KV memory.")
                        Slider(value: contextTokens,
                               in: 4096...Double(max(8192, model.maxLaunchContext)), step: 4096)
                        .disabled(model.maxLaunchContext <= 4096)
                        .accessibilityLabel("Context window")
                        .accessibilityValue(tokens(model.launchDraft.maxCtx))
                        .accessibilityHint("Maximum tokens for the prompt and response")
                        Text(tokens(model.launchDraft.maxCtx))
                            .font(mono(11)).frame(width: 50, alignment: .trailing)
                    }
                    HStack(spacing: 10) {
                        label("Prompt cache", "Maximum memory reserved for cached prompts. More cache avoids repeated prefill work but leaves less RAM for context.")
                        Slider(value: cacheGB,
                               in: 0...max(0.01, model.maxCacheGB),
                               step: min(1, max(0.01, model.maxCacheGB)))
                        .disabled(model.maxCacheGB <= 0)
                        .accessibilityLabel("Prompt cache")
                        .accessibilityValue(String(format: "%.0f gigabytes", cacheGB.wrappedValue))
                        Text(String(format: "%.0f GB", cacheGB.wrappedValue))
                            .font(mono(11)).frame(width: 58, alignment: .trailing)
                    }
                    Text(String(format: "Active now: %.1f GB · Full-cache peak: %.1f GB",
                                activeTotalGB, cachePeakGB))
                        .font(mono(11, .semibold))
                        .foregroundStyle(C.fg)
                    Text(String(format: "Remaining after full cache: %.1f GB", cacheRemainingGB))
                        .font(mono(11))
                        .foregroundStyle(cacheRemainingGB < 0 ? C.red : C.cyan)
                    if model.maxCacheGB < 0.05 {
                        Text("No room for a prompt cache at this context: the KV cache already uses the RAM left after weights and the 10% safety reserve. Lower Context or set KV cache bits below to free space for cached prompts.")
                            .font(.system(size: 11))
                            .foregroundStyle(C.dim)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    if currentRemainingGB < 0 {
                        Text(String(format: "Over RAM budget by %.1f GB", -currentRemainingGB))
                            .font(mono(11, .semibold))
                            .foregroundStyle(C.red)
                    }
                    MemoryMapView(
                        totalGB: Double(model.ramGb),
                        weightsGB: Double(model.launchWeightsBytes) / 1024 / 1024 / 1024,
                        cacheGB: cacheGB.wrappedValue,
                        contextGB: kvGB,
                        usedGB: Double(panel.derived?.othersBytes ?? 0) / 1024 / 1024 / 1024)
                    Text("Effective context: \(tokens(model.effectiveLaunchContext))"
                         + (model.launchKVBytesPerToken.map {
                             " · \(humanBytes(Int64($0)))/token"
                         } ?? ""))
                        .font(mono(11))
                        .foregroundStyle(model.effectiveLaunchContext < 4096 ? C.yellow : C.cyan)
                    if model.launchSettingsLoaded, model.effectiveLaunchContext < 4096 {
                        Text("Not enough memory for the minimum 4K-token context. Lower Prompt cache, choose KV cache bits, or free RAM; the model cannot be loaded as it stands.")
                            .font(.system(size: 11))
                            .foregroundStyle(C.yellow)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    Text("Budget \(humanBytes(model.launchAvailableBytes))"
                         + " · Reclaimable \(humanBytes(model.launchReclaimableBytes))"
                         + (model.launchDisk == nil
                            ? " · Weights \(humanBytes(model.launchWeightsBytes))"
                            : " · In memory \(humanBytes(model.launchWeightsBytes))")
                         + String(format: " · KV %.1f GB", kvGB)
                         + String(format: " · Remaining %.1f GB", remainingGB))
                        .font(mono(10))
                        .foregroundStyle(remainingGB < 0 ? C.red : C.dim)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(.vertical, 6)
            }
            GroupBox("KV cache") {
                HStack(spacing: 18) {
                    HStack {
                        Picker("Bits", selection: $model.launchDraft.kvBits) {
                            Text("Off").tag(0)
                            Text("4").tag(4)
                            Text("8").tag(8)
                        }
                        LaunchHelpIcon(text: "KV-cache quantization bits. Lower values use less memory but may reduce quality or change server behavior.")
                    }
                    HStack {
                        Picker("Group size", selection: $model.launchDraft.kvGroupSize) {
                            ForEach([16, 32, 64, 128, 256, 512, 1024], id: \.self) {
                                Text("\($0)").tag($0)
                            }
                        }
                        LaunchHelpIcon(text: "Number of values grouped for KV-cache quantization. Grouping changes memory layout and compatibility.")
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.vertical, 6)
            }
            GroupBox("Sampling") {
                VStack(spacing: 10) {
                    HStack(spacing: 10) {
                        label("Temperature", "Randomness of generated text. Higher values are more creative but can become incoherent. Safe maximum is 1.0.")
                        Slider(value: decimal(\LaunchParameters.temperature), in: 0...1, step: 0.05)
                            .accessibilityLabel("Temperature")
                            .accessibilityValue(String(format: "%.2f", model.launchDraft.temperature))
                        Text(String(format: "%.2f", model.launchDraft.temperature))
                            .font(mono(11)).frame(width: 50, alignment: .trailing)
                    }
                    HStack(spacing: 10) {
                        label("Top-p", "Nucleus sampling: only the smallest set of tokens whose cumulative probability reaches this value is considered.")
                        Slider(value: decimal(\LaunchParameters.topP), in: 0.05...1, step: 0.05)
                            .accessibilityLabel("Top-p")
                            .accessibilityValue(String(format: "%.2f", model.launchDraft.topP))
                        Text(String(format: "%.2f", model.launchDraft.topP))
                            .font(mono(11)).frame(width: 50, alignment: .trailing)
                    }
                    HStack(spacing: 10) {
                        label("Top-k", "Limits each step to the K most likely tokens. 0 disables the limit.")
                        Slider(value: number(\LaunchParameters.topK), in: 0...256, step: 1)
                            .accessibilityLabel("Top-k")
                            .accessibilityValue("\(model.launchDraft.topK)")
                        Text("\(model.launchDraft.topK)")
                            .font(mono(11)).frame(width: 50, alignment: .trailing)
                    }
                    HStack(spacing: 10) {
                        label("Min-p", "Filters out tokens whose probability is below this value. 0 disables the filter.")
                        Slider(value: decimal(\LaunchParameters.minP), in: 0...1, step: 0.01)
                            .accessibilityLabel("Min-p")
                            .accessibilityValue(String(format: "%.2f", model.launchDraft.minP))
                        Text(String(format: "%.2f", model.launchDraft.minP))
                            .font(mono(11)).frame(width: 50, alignment: .trailing)
                    }
                    HStack(spacing: 10) {
                        label("Max tokens", "Maximum tokens the model may generate in one response. This does not change the context window; lower values reduce response length and latency.")
                        Slider(value: number(\LaunchParameters.maxTokens),
                               in: 256...Double(max(512, model.effectiveLaunchContext)), step: 256)
                        .disabled(model.effectiveLaunchContext <= 256)
                        .accessibilityLabel("Maximum generated tokens")
                        .accessibilityValue(tokens(model.launchDraft.maxTokens))
                        Text(tokens(model.launchDraft.maxTokens))
                            .font(mono(11)).frame(width: 50, alignment: .trailing)
                    }
                }
                .padding(.vertical, 6)
            }
            GroupBox("Timeouts") {
                VStack(spacing: 10) {
                    HStack(spacing: 10) {
                        label("Load", "Maximum time to wait for model weights to finish loading and the server to become ready.")
                        Slider(value: number(\LaunchParameters.loadTimeout),
                               in: 60...3600, step: 60)
                            .accessibilityLabel("Model load timeout")
                            .accessibilityValue("\(model.launchDraft.loadTimeout / 60) minutes")
                        Text("\(model.launchDraft.loadTimeout / 60)m")
                            .font(mono(11)).frame(width: 50, alignment: .trailing)
                    }
                    HStack(spacing: 10) {
                        label("Client", "Maximum time a client request or streamed response may run before it is cancelled.")
                        Slider(value: number(\LaunchParameters.clientTimeout),
                               in: 60...7200, step: 60)
                            .accessibilityLabel("Client request timeout")
                            .accessibilityValue("\(model.launchDraft.clientTimeout / 60) minutes")
                        Text("\(model.launchDraft.clientTimeout / 60)m")
                            .font(mono(11)).frame(width: 50, alignment: .trailing)
                    }
                }
                .padding(.vertical, 6)
            }
            GroupBox("Agent configuration") {
                VStack(alignment: .leading, spacing: 8) {
                    Text("Loading updates MLX Stack provider entries and harness symlinks. Review every affected path before approving.")
                        .font(.callout)
                        .foregroundStyle(C.dim)
                    ForEach(model.launchConfigPreview.files, id: \.self) { path in
                        Text(path)
                            .font(mono(9))
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .textSelection(.enabled)
                    }
                    Text("Backups: \(model.launchConfigPreview.backupRoot)")
                        .font(mono(9))
                        .foregroundStyle(C.dim)
                        .textSelection(.enabled)
                    Toggle("Back up and apply these agent configuration changes",
                           isOn: $model.approveConfigWrites)
                        .accessibilityLabel("Approve agent configuration backup and changes")
                }
                .padding(.vertical, 6)
            }
            if let error = model.launchError {
                ErrorBanner(message: error)
            }
            if model.loadingLaunch {
                ProgressView("Loading saved settings…")
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            HStack {
                Button("Defaults") { model.resetLaunchSettings() }
                    .disabled(!model.launchSettingsLoaded || model.savingLaunch)
                    .help("Restore recommended values")
                    .accessibilityHint("Restore recommended values")
                Spacer()
                if model.launchError != nil {
                    Button("Retry") { Task { await model.loadLaunchSettings(item) } }
                        .disabled(model.loadingLaunch)
                }
                if model.savingLaunch { ProgressView().controlSize(.small) }
                Button("Cancel") { model.pendingLaunch = nil }
                    .keyboardShortcut(.cancelAction)
                Button("Load model") { Task { await model.saveAndLoad(item, panel: panel) } }
                    .buttonStyle(.borderedProminent)
                    .keyboardShortcut(.defaultAction)
                    .disabled(model.savingLaunch || model.loadingLaunch
                              || !model.launchSettingsLoaded || !model.approveConfigWrites
                              || model.effectiveLaunchContext < 256)
                    .help(model.effectiveLaunchContext < 256
                          ? "The model does not fit a usable context with this prompt cache"
                          : "Save these settings and load the model")
            }
            }
        }
        .scrollContentBackground(.hidden)
        .padding(20)
        .frame(width: sheetWidth, height: sheetHeight)
        .background(C.surface)
        .groupBoxStyle(LaunchGroupBoxStyle())
        .task { await model.loadLaunchSettings(item) }
    }
}

private let modelActionsWidth: CGFloat = 176
/// One downloaded row plus its divider. The list height is a whole multiple
/// of this, so no row is sliced in half at the bottom edge.
private let downloadedRowPitch: CGFloat = 45

/// The columns the Models tables can be sorted by. `downloads` has no header
/// button: it is selected through the Sort picker instead.
enum ModelSortColumn: String {
    case score, model, speed, size, ram, downloads
}

private struct ModelTableHeader: View {
    let showActions: Bool
    @Binding var column: ModelSortColumn
    @Binding var ascending: Bool

    private func sort(_ key: ModelSortColumn) {
        if column == key {
            ascending.toggle()
        } else {
            column = key
            ascending = key == .model   // names ascend; numbers descend
        }
    }

    private func label(_ title: String, _ key: ModelSortColumn) -> some View {
        Button {
            sort(key)
        } label: {
            HStack(spacing: 3) {
                Text(title)
                // reserved space: the arrow never shifts the column widths
                Image(systemName: column == key && ascending ? "chevron.up" : "chevron.down")
                    .font(.system(size: 7))
                    .opacity(column == key ? 1 : 0)
            }
        }
        .buttonStyle(.plain)
        .help("Sort by \(title.lowercased())")
        .accessibilityLabel("Sort by \(title)")
        .accessibilityValue(column == key ? (ascending ? "ascending" : "descending") : "not sorted")
    }

    var body: some View {
        HStack(spacing: 12) {
            label("Score", .score).frame(width: 44, alignment: .leading)
            label("Model", .model).frame(maxWidth: .infinity, alignment: .leading)
            label("Speed", .speed).frame(width: 92, alignment: .trailing)
            label("Size", .size).frame(width: 74, alignment: .trailing)
            label("RAM", .ram).frame(width: 68, alignment: .trailing)
            if showActions {
                Text("Actions").frame(width: modelActionsWidth, alignment: .trailing)
            }
        }
        .font(mono(10, .semibold))
        .foregroundStyle(C.dim)
        .padding(.horizontal, 6)
    }
}

/// The heart mirrors the account's HF likes (list_liked_repos) and opens the
/// repo page. HF refuses likes from scripts (API tokens get 401 there), so
/// the browser is the only supported way to like — no silent 404s.
private struct LikeButton: View {
    @ObservedObject var model: ModelManagerModel
    let item: ModelInfo
    private var liked: Bool { item.liked ?? false }

    var body: some View {
        Button {
            model.openLikePage(item)
        } label: {
            Image(systemName: liked ? "heart.fill" : "heart")
                .foregroundStyle(liked ? C.red : C.dim)
                .frame(width: 16)
        }
        .buttonStyle(.plain)
        .controlSize(.small)
        .help(liked
              ? "Liked on Hugging Face — open the page to manage it"
              : "Like on Hugging Face: click the heart on the page that opens; this one updates itself")
        .accessibilityLabel("Open \(item.id) on Hugging Face to like it")
    }
}

/// Local favorite: pins the model to the top of the Downloaded list.
private struct FavoriteButton: View {
    @ObservedObject var model: ModelManagerModel
    let item: ModelInfo
    private var favorite: Bool { item.favorite ?? false }

    var body: some View {
        Button {
            Task { await model.toggleFavorite(item) }
        } label: {
            Image(systemName: favorite ? "star.fill" : "star")
                .foregroundStyle(favorite ? C.yellow : C.dim)
                .frame(width: 16)
        }
        .buttonStyle(.plain)
        .controlSize(.small)
        .help(favorite ? "Remove from favorites" : "Favorite: pin to the top of Downloaded")
        .accessibilityLabel(favorite ? "Remove \(item.id) from favorites"
                                     : "Add \(item.id) to favorites")
    }
}

private struct ModelDataColumns: View {
    let item: ModelInfo
    let loaded: Bool
    @ObservedObject var model: ModelManagerModel

    private var metadata: String {
        var values: [String] = []
        if let params = item.parametersB { values.append(paramsLabel(params)) }
        if let context = item.context { values.append("\(context) context") }
        if model.hasLoadedCatalog {
            values.append("\(compactCount(item.downloads)) downloads")
            values.append("\(compactCount(item.likes)) likes")
        }
        if let released = item.releasedAt { values.append(released) }
        return values.joined(separator: " · ")
    }

    var body: some View {
        HStack(spacing: 12) {
            Text(item.rating == nil ? "—" : String(format: "%.0f", item.score))
                .foregroundStyle(item.rating == nil ? C.dim : C.cyan)
                .frame(width: 44, alignment: .leading)
                .accessibilityLabel(item.rating == nil ? "No hardware fit rating"
                                    : "Hardware fit score \(Int(item.score)) out of 100")
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Link(destination: item.hfURL) {
                        HStack(spacing: 4) {
                            Text(item.id)
                                .underline(model.hoveredModelID == item.id)
                            Image(systemName: "globe")
                                .font(.system(size: 9))
                        }
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(item.fits == false ? C.red : C.fg)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .onHover { hovering in
                        model.hoveredModelID = hovering ? item.id : nil
                    }
                    .help("Open \(item.id) on Hugging Face")
                    .accessibilityLabel("Open \(item.id) on Hugging Face")
                    if item.helper { modelBadge("helper") }
                    if item.recommended { modelBadge("recommended") }
                    if item.downloading { modelBadge("downloading", color: C.yellow) }
                    if item.gguf { modelBadge("GGUF") }
                    if item.disk != nil {
                        modelBadge("from disk", color: C.cyan)
                            .help("The weights are larger than memory: Phollama streams the experts from the SSD and keeps only the rest in RAM")
                    }
                    if item.tools { modelBadge("tools") }
                    if loaded { modelBadge("loaded", color: C.green) }
                    if item.deletedBefore { modelBadge("deleted", color: C.yellow) }
                }
                Text(metadata)
                    .font(.system(size: 10))
                    .foregroundStyle(C.dim)
                    .lineLimit(1)
                    .help(metadata)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            VStack(alignment: .trailing, spacing: 2) {
                if let measured = item.measuredTps {
                    Text(String(format: "%.1f tok/s", measured))
                    Text("measured max")
                        .font(.system(size: 9))
                        .foregroundStyle(C.green)
                } else {
                    Text(item.rating.map { String(format: "%.1f tok/s", $0.tps) } ?? "—")
                }
            }
            .frame(width: 92, alignment: .trailing)
            .help(speedHelp(item))
            .accessibilityLabel(item.measuredTps.map {
                "Measured maximum \(String(format: "%.1f", $0)) tokens per second"
            } ?? item.rating.map {
                "Estimated \($0.tps) tokens per second"
            } ?? "Token speed unavailable")
            VStack(alignment: .trailing, spacing: 2) {
                Text(item.size.isEmpty ? "—" : humanBytes(item.sizeBytes))
                if item.installed {
                    Text("on disk")
                        .font(.system(size: 9))
                        .foregroundStyle(C.dim)
                } else if let disk = item.disk {
                    // the one quantization a download fetches
                    Text(disk.quant)
                        .font(.system(size: 9))
                        .foregroundStyle(C.dim)
                        .lineLimit(1)
                }
            }
            .frame(width: 74, alignment: .trailing)
            VStack(alignment: .trailing, spacing: 2) {
                Text(ramLabel(item))
                    .foregroundStyle(item.fits == false ? C.red : C.fg)
                if item.fits == false {
                    Text("too large")
                        .font(.system(size: 9, weight: .medium))
                        .foregroundStyle(C.red)
                } else if item.disk != nil {
                    Text("in memory")
                        .font(.system(size: 9))
                        .foregroundStyle(C.dim)
                        .help("What a load keeps in RAM: everything but the experts, plus Phollama's expert cache. The weights stay on disk.")
                }
            }
            .frame(width: 68, alignment: .trailing)
            .accessibilityElement(children: .combine)
        }
        .font(mono(11))
    }
}

private struct DownloadProgressView: View {
    let item: ModelInfo

    private var fraction: Double? {
        guard item.downloadTotal > 0 else { return nil }
        return min(1, Double(item.downloadBytes) / Double(item.downloadTotal))
    }

    private var label: String {
        let speed = item.downloadRate > 1024
            ? " · \(humanBytes(Int64(item.downloadRate)))/s"
            : ""
        let prefix = item.downloadPaused ? "Paused · " : ""
        guard let fraction else {
            return prefix + "\(humanBytes(item.downloadBytes)) downloaded\(speed)"
        }
        return prefix + String(format: "%.0f%%", fraction * 100)
            + " · \(humanBytes(item.downloadBytes))/\(humanBytes(item.downloadTotal))"
            + speed
    }

    var body: some View {
        HStack(spacing: 8) {
            if let fraction {
                ProgressView(value: fraction)
            } else {
                ProgressView().controlSize(.small)
            }
            Text(label)
                .font(mono(10))
                .foregroundStyle(C.dim)
                .lineLimit(1)
        }
        .padding(.leading, 62)
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(item.id) download")
        .accessibilityValue(label)
    }
}

private struct DownloadedModelRow: View {
    let item: ModelInfo
    @ObservedObject var model: ModelManagerModel
    @ObservedObject var panel: PanelModel
    let selected: Bool
    let onSelect: () -> Void
    let onDelete: () -> Void

    private var loaded: Bool {
        (panel.mainRunning && panel.derived?.model == item.id)
            || panel.derived?.smallModel == item.id
    }
    private var active: Bool { loaded }
    private var loading: Bool {
        panel.loadingModel == item.id || panel.launch?.model == item.id
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 10) {
                ModelDataColumns(item: item, loaded: loaded, model: model)
                HStack(spacing: 6) {
                    if item.downloading {
                        Button(item.downloadPaused ? "Resume" : "Pause") {
                            Task { await model.pauseDownload(item.id, resume: item.downloadPaused) }
                        }
                        Button("Cancel", role: .destructive) {
                            model.cancelDownload(item)
                        }
                        .accessibilityLabel("Cancel download of \(item.id)")
                    } else {
                        if model.deleting == item.id {
                            ProgressView().controlSize(.small)
                                .accessibilityLabel("Deleting \(item.id)")
                        }
                        if loading {
                            ProgressView().controlSize(.small)
                                .accessibilityLabel("Loading \(item.id)")
                        } else {
                            Button(active ? "Unload" : "Load…") {
                                if active {
                                    panel.unloadModel(item.id)
                                } else {
                                    model.beginLaunch(item)
                                }
                            }
                            .controlSize(.small)
                            .disabled(!LoadActions.enabled(canSwitch: panel.canSwitch,
                                                           actionInProgress: panel.modelActionInProgress,
                                                           deleting: model.deleting != nil))
                            .help(LoadActions.disabledReason(canSwitch: panel.canSwitch,
                                                             actionInProgress: panel.modelActionInProgress,
                                                             deleting: model.deleting != nil)
                                  ?? (active ? "Stop this model" : "Review settings before loading \(item.id)"))
                            .accessibilityLabel(active ? "Unload \(item.id)" : "Load \(item.id)")
                        }
                        LikeButton(model: model, item: item)
                        FavoriteButton(model: model, item: item)
                        Button(role: .destructive, action: onDelete) {
                            Label("Delete", systemImage: "trash")
                                .labelStyle(.iconOnly)
                        }
                        .controlSize(.small)
                        .disabled(active || loading || model.deleting != nil)
                        .help("Delete downloaded files")
                        .accessibilityLabel("Delete \(item.id) from disk")
                    }
                }
                .controlSize(.small)
                .frame(width: modelActionsWidth, alignment: .trailing)
            }
            if item.downloading {
                DownloadProgressView(item: item)
            }
            if loading, let progress = panel.launch {
                LaunchProgressView(progress: progress)
                    .padding(.leading, 62)
            }
            if let error = panel.loadError, error.model == item.id {
                Text("Couldn't launch \(item.id): \(error.reason ?? "exit status \(error.status)"). Review the log lines below before retrying.")
                    .font(.callout)
                    .foregroundStyle(C.red)
                LogRowsView(rows: panel.derived?.logRows ?? [], followsTail: false)
                    .frame(minHeight: 100, maxHeight: 240)
            }
        }
        .padding(.vertical, 7)
        .padding(.horizontal, 6)
        .frame(height: (item.downloading || loading || panel.loadError?.model == item.id)
               ? nil : downloadedRowPitch - 1)
        .background(loaded ? C.green.opacity(0.14)
                    : selected ? C.fill(0.08) : .clear)
        .selectableRow("Show model details", action: onSelect)
    }
}

/// The MFLUX runtime is not installed: offer to install it.
struct ImageRuntimeBanner: View {
    let runtime: ImageRuntimeStatus
    @ObservedObject var model: ModelManagerModel

    private var status: String {
        switch runtime.status {
        case "installing":
            if let total = runtime.downloadTotal, total > 0, let done = runtime.downloadBytes {
                return "Installing the image runtime · \(humanBytes(done))/\(humanBytes(total))"
            }
            return "Installing the image runtime · \(runtime.stage ?? "preparing")"
        case "error": return runtime.error ?? "The image runtime could not be installed"
        default: return "Image models need the MFLUX runtime (about 210 MB download, installed once)."
        }
    }

    var body: some View {
        HStack(spacing: 10) {
            Image(systemName: runtime.status == "error" ? "exclamationmark.triangle.fill" : "shippingbox")
                .foregroundStyle(runtime.status == "error" ? C.red : C.cyan)
                .accessibilityHidden(true)
            Text(status).font(.callout).foregroundStyle(C.fg).lineLimit(2)
            if runtime.status == "installing", let total = runtime.downloadTotal, total > 0,
               let done = runtime.downloadBytes {
                ProgressView(value: Double(done), total: Double(total)).frame(width: 160)
            }
            Spacer()
            if runtime.status == "error" {
                Button("Repair") { Task { await model.installImageRuntime() } }
            } else if runtime.status != "installing" {
                Button("Install image runtime") { Task { await model.installImageRuntime() } }
                    .buttonStyle(.borderedProminent)
            }
        }
        .padding(10)
        .background(C.fill(0.04), in: RoundedRectangle(cornerRadius: 8))
    }
}

/// A downloaded image checkpoint: load/unload, open in Studio, delete.
private struct ImageModelRow: View {
    let item: ModelInfo
    @ObservedObject var model: ModelManagerModel
    @ObservedObject var panel: PanelModel
    let selected: Bool
    let onSelect: () -> Void
    let onStudio: () -> Void
    let onDelete: () -> Void

    private var loaded: Bool { item.imageLoaded == true }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 10) {
                ImageDataColumns(item: item, model: model)
                HStack(spacing: 6) {
                    Button(action: onStudio) {
                        Image(systemName: "wand.and.stars").frame(width: 16)
                    }
                    .controlSize(.small)
                    .help("Open this model in the Studio")
                    .accessibilityLabel("Open \(item.title) in the Studio")
                    if loaded {
                        Button("Unload") { Task { await model.unloadImage() } }
                            .controlSize(.small)
                    } else {
                        Button("Load") { Task { await model.loadImage(item) } }
                            .controlSize(.small)
                            .help("Load the model into the image worker")
                    }
                    Button(role: .destructive, action: onDelete) {
                        Label("Delete", systemImage: "trash").labelStyle(.iconOnly)
                    }
                    .controlSize(.small)
                    .disabled(loaded || model.deleting != nil)
                    .help("Delete the downloaded checkpoint files")
                    .accessibilityLabel("Delete \(item.title) from disk")
                }
                .controlSize(.small)
                .frame(width: modelActionsWidth, alignment: .trailing)
            }
        }
        .padding(.vertical, 7)
        .padding(.horizontal, 6)
        .frame(height: downloadedRowPitch - 1)
        .background(loaded ? C.green.opacity(0.14)
                    : selected ? C.fill(0.08) : .clear)
        .selectableRow("Show model details", action: onSelect)
    }
}

/// An image checkpoint in the catalog: download it.
private struct ImageCatalogRow: View {
    let item: ModelInfo
    @ObservedObject var model: ModelManagerModel
    let selected: Bool

    private var busy: Bool {
        item.downloading || model.startingDownloads.contains(item.id)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 10) {
                ImageDataColumns(item: item, model: model)
                if item.downloading {
                    HStack(spacing: 6) {
                        Button(item.downloadPaused ? "Resume" : "Pause") {}
                            .disabled(true)
                        Button("Cancel", role: .destructive) { model.cancelDownload(item) }
                            .accessibilityLabel("Cancel download of \(item.title)")
                    }
                    .controlSize(.small)
                    .frame(width: modelActionsWidth, alignment: .trailing)
                } else {
                    Button(item.downloadError != nil ? "Retry download"
                           : item.deletedBefore ? "Download again" : "Download") {
                        Task { await model.download(item) }
                    }
                    .controlSize(.small)
                    .disabled(busy || item.fits == false || (item.gated == true && !model.hasHfToken))
                    .frame(width: modelActionsWidth, alignment: .trailing)
                    .help(item.fits == false
                          ? "\(item.minRamGB.map { "needs ~\($0) GB RAM" } ?? "Too large") — this Mac has \(model.ramGb) GB. Choose a smaller checkpoint"
                          : item.gated == true && !model.hasHfToken
                          ? "Accept the license on Hugging Face and save your token in Tools first"
                          : "Download \(humanBytes(item.sizeBytes)) of weights")
                    .accessibilityLabel("Download \(item.title)")
                }
            }
            if item.downloading {
                DownloadProgressView(item: item)
            }
            if let error = item.downloadError {
                Text(error).font(.callout).foregroundStyle(C.red)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(.vertical, 8)
        .padding(.horizontal, 6)
        .background(selected ? C.fill(0.08) : .clear)
        .contentShape(Rectangle())
    }
}

private struct ImageDataColumns: View {
    let item: ModelInfo
    @ObservedObject var model: ModelManagerModel

    private var metadata: String {
        var values: [String] = []
        if let params = item.parametersB { values.append("\(String(format: "%.0f", params))B params") }
        if let min = item.minRamGB { values.append("needs \(min) GB RAM") }
        values.append(item.capabilityLabel)
        if !item.licenseLabel.isEmpty { values.append(item.licenseLabel) }
        if let quantize = item.imageSettings?.quantize { values.append("\(quantize)-bit default") }
        return values.joined(separator: " · ")
    }

    var body: some View {
        HStack(spacing: 12) {
            Text(item.imageRating.map { String(format: "%.0f", $0.score) } ?? (item.fits == false ? "✗" : "✓"))
                .foregroundStyle(item.fits == false ? C.red : C.cyan)
                .frame(width: 44, alignment: .leading)
                .help(item.ratingHelp)
                .accessibilityLabel(item.imageRating.map { "Image fit score \(Int($0.score)) out of 100" }
                                    ?? (item.fits == false ? "Does not fit this Mac" : "Fits this Mac"))
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Link(destination: item.hfURL) {
                        HStack(spacing: 4) {
                            Text(item.title).underline(model.hoveredModelID == item.id)
                            Image(systemName: "globe").font(.system(size: 9))
                        }
                    }
                    .buttonStyle(.plain)
                    .foregroundStyle(item.fits == false ? C.red : C.fg)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .onHover { hovering in model.hoveredModelID = hovering ? item.id : nil }
                    .help("Open \(item.repo ?? item.id) on Hugging Face")
                    .accessibilityLabel("Open \(item.repo ?? item.id) on Hugging Face")
                    modelBadge("MFLUX")
                    if item.imageLoaded == true { modelBadge("loaded", color: C.green) }
                    if item.downloading { modelBadge("downloading", color: C.yellow) }
                    if item.gated == true {
                        modelBadge("license", color: C.yellow)
                            .help("Licensed model: accept the terms on Hugging Face and save your token in Tools before downloading.")
                    }
                    if item.mask == true { modelBadge("inpainting") }
                    if item.variants?.contains("upscale") == true { modelBadge("upscaler") }
                }
                Text(metadata)
                    .font(.system(size: 10))
                    .foregroundStyle(C.dim)
                    .lineLimit(2)
                    .help(metadata)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            Text(item.timePerImage ?? "—")
                .foregroundStyle(item.imageRating?.measured == true ? C.fg : C.dim)
                .frame(width: 92, alignment: .trailing)
                .help(item.ratingHelp)
                .accessibilityLabel(item.timePerImage.map { "About \($0) per image" } ?? "No time estimate")
            VStack(alignment: .trailing, spacing: 2) {
                Text(item.size.isEmpty ? "—" : humanBytes(item.sizeBytes))
                if item.installed { Text("on disk").font(.system(size: 9)).foregroundStyle(C.dim) }
            }
            .frame(width: 74, alignment: .trailing)
            VStack(alignment: .trailing, spacing: 2) {
                Text(item.minRamGB.map { "~\($0) GB" } ?? "? GB")
                    .foregroundStyle(item.fits == false ? C.red : C.fg)
                if item.fits == false {
                    Text("too large").font(.system(size: 9, weight: .medium)).foregroundStyle(C.red)
                }
            }
            .frame(width: 68, alignment: .trailing)
            .accessibilityElement(children: .combine)
        }
        .font(mono(11))
    }
}

private struct CatalogModelRow: View {
    let item: ModelInfo
    @ObservedObject var model: ModelManagerModel
    let selected: Bool

    private var busy: Bool {
        item.downloading || model.startingDownloads.contains(item.id)
    }
    private var buttonTitle: String {
        if item.downloadError != nil { return "Retry download" }
        if busy { return "Downloading…" }
        return item.deletedBefore ? "Download again" : "Download"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 10) {
                ModelDataColumns(item: item, loaded: false, model: model)
                if item.downloading {
                    HStack(spacing: 6) {
                        Button(item.downloadPaused ? "Resume" : "Pause") {
                            Task { await model.pauseDownload(item.id, resume: item.downloadPaused) }
                        }
                        Button("Cancel", role: .destructive) {
                            model.cancelDownload(item)
                        }
                        .accessibilityLabel("Cancel download of \(item.id)")
                    }
                    .controlSize(.small)
                    .frame(width: modelActionsWidth, alignment: .trailing)
                } else {
                    HStack(spacing: 6) {
                        LikeButton(model: model, item: item)
                        Button(buttonTitle) {
                            Task { await model.download(item) }
                        }
                        .disabled(busy || item.fits == false || item.disk?.available == false)
                        .help(item.fits == false
                              ? "\(ramLabel(item)) needed — this Mac has \(model.ramGb) GB. Choose a smaller quantization"
                              : item.disk?.available == false ? (item.disk?.reason ?? "")
                              : "Download \(item.id)")
                        .accessibilityLabel("\(buttonTitle) \(item.id)")
                    }
                    .controlSize(.small)
                    .frame(width: modelActionsWidth, alignment: .trailing)
                }
            }
            if item.downloading {
                DownloadProgressView(item: item)
            }
            if let error = item.downloadError {
                Text(error)
                    .font(.callout)
                    .foregroundStyle(C.red)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .padding(.vertical, 8)
        .padding(.horizontal, 6)
        .background(selected ? C.fill(0.08) : .clear)
        .contentShape(Rectangle())
    }
}

func modelBadge(_ text: String, color: Color = C.dim) -> some View {
    Text(text)
        .font(.system(size: 10, weight: .medium))
        .foregroundStyle(color)
        .padding(.horizontal, 4)
        .padding(.vertical, 1)
        .overlay(RoundedRectangle(cornerRadius: 3).stroke(color.opacity(0.55)))
}

private func paramsLabel(_ value: Double) -> String {
    String(format: "%.1fB", value)
}

private func ramLabel(_ item: ModelInfo) -> String {
    item.ramGb.map { String(format: "~%.0f GB", $0) } ?? "? GB"
}

private func speedHelp(_ item: ModelInfo) -> String {
    let estimate = item.rating.map { String(format: "External estimate: %.1f tok/s", $0.tps) }
    if let measured = item.measuredTps {
        return String(format: "Fastest real decode measured on this Mac: %.1f tok/s", measured)
            + (estimate.map { "\n" + $0 } ?? "")
    }
    return estimate ?? "No speed data"
}

private func compactCount(_ value: Int) -> String {
    if value >= 1_000_000 { return String(format: "%.1fM", Double(value) / 1_000_000) }
    if value >= 1_000 { return String(format: "%.0fK", Double(value) / 1_000) }
    return String(value)
}

func plural(_ count: Int, _ noun: String) -> String {
    "\(count) \(noun)\(count == 1 ? "" : "s")"
}

/// What the Models screen asks about before it touches disk.
enum ModelConfirmation: Identifiable {
    case delete(ModelInfo)
    case cancelDownload(ModelInfo)
    case externalStop

    var id: String {
        switch self {
        case .delete(let item): return "delete:" + item.id
        case .cancelDownload(let item): return "cancel:" + item.id
        case .externalStop: return "external-stop"
        }
    }
}

/// A row the keyboard and VoiceOver can act on: Return or Space does what a
/// click does. Tables and the Studio's history both use it.
struct SelectableRow: ViewModifier {
    var actionName = "Show details"
    let action: () -> Void

    func body(content: Content) -> some View {
        content
            .contentShape(Rectangle())
            .onTapGesture(perform: action)
            .focusable()
            .onKeyPress(.return) { action(); return .handled }
            .onKeyPress(.space) { action(); return .handled }
            .accessibilityAction(named: Text(actionName), action)
    }
}

extension View {
    /// Selectable with the name VoiceOver announces for the row's action.
    func selectableRow(_ actionName: String = "Show details", action: @escaping () -> Void) -> some View {
        modifier(SelectableRow(actionName: actionName, action: action))
    }
}
