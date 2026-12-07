import AppKit
import SwiftUI

struct ToolsView: View {
    @ObservedObject var model: PanelModel
    @ObservedObject var navigation: AppNavigation
    @ObservedObject var manager: ModelManagerModel
    private var d: Derived? { model.derived }
    @StateObject private var state = ToolsState()

    var body: some View {
        ZStack {
            VisualEffectBackground()
            C.backdrop
            VStack(spacing: 0) {
                PageHeader(navigation: navigation) {
                    if let home = d?.configHome {
                        Button("Open .mlx-stack") { reveal(home) }
                    }
                }
                if !model.everConnected {
                    VStack {
                        Spacer()
                        OfflineCard(model: model, navigation: navigation, screen: "Tools")
                        Spacer()
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        VStack(alignment: .leading, spacing: 14) {
                            Text("Tools")
                                .font(.title2.weight(.semibold))
                                .foregroundStyle(C.fg)
                            Text("Connection settings for local harnesses. Canonical copies live in ~/.mlx-stack/configs; the paths expected by each tool remain symlinks.")
                                .font(.callout)
                                .foregroundStyle(C.dim)
                            if state.tokenSaved {
                                Label("Token saved. Gated models can download now.", systemImage: "checkmark.circle")
                                    .font(.callout).foregroundStyle(C.green)
                            }
                            if let d {
                                if let backup = model.latestConfigBackup {
                                    configBackup(backup)
                                }
                                if let error = model.actionError {
                                    Text(error)
                                        .font(.callout)
                                        .foregroundStyle(C.red)
                                        .textSelection(.enabled)
                                }
                                ForEach(Array(d.clients.enumerated()), id: \.offset) { _, client in
                                    HarnessConfigRow(client: client, model: model)
                                }
                                if let mcp = manager.imageMcp {
                                    McpImagesRow(mcp: mcp, model: model)
                                }
                                stackFiles(home: d.configHome)
                                    .onAppear {
                                        // a deep link that arrived before the rows existed
                                        if navigation.toolsAnchor == .token { proxy.scrollTo("hf-token", anchor: .center) }
                                    }
                            } else {
                                ProgressView("Loading configuration…")
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                        }
                        .padding(16)
                    }
                    .onChange(of: navigation.toolsAnchor, initial: true) { _, anchor in
                        guard anchor == .token else { return }
                        proxy.scrollTo("hf-token", anchor: .center)
                    }
                }
                }
            }
        }
        .alert("Restore the latest agent config backup?",
               isPresented: $model.confirmConfigRollback) {
            Button("Cancel", role: .cancel) { }
            Button("Restore", role: .destructive) { model.rollbackLatestConfig() }
        } message: {
            if let backup = model.latestConfigBackup {
                Text("Restore \(backup.model) settings from \(backup.createdAt). Current agent configs will be replaced.")
            }
        }
        .sheet(isPresented: $state.editingToken) {
            TokenSheet(path: (d?.configHome ?? FileManager.default.homeDirectoryForCurrentUser.path + "/.mlx-stack") + "/hf-token",
                       state: state) {
                state.tokenSaved = true
                Task { await manager.reload() }
            }
        }
        .task {
            state.port = model.port
            await state.refreshAccount()
        }
    }

    private func configBackup(_ backup: Snapshot.ConfigBackup) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Agent configuration backup")
                .font(.headline)
                .foregroundStyle(C.fg)
            Text("\(backup.createdAt) · \(backup.model)")
                .font(.callout)
                .foregroundStyle(C.dim)
            Text(backup.path)
                .font(mono(10))
                .foregroundStyle(C.dim)
                .textSelection(.enabled)
            HStack {
                Button("Show in Finder") { reveal(backup.path) }
                Button("Restore latest backup") { model.confirmConfigRollback = true }
                    .disabled(model.modelActionInProgress)
            }
        }
        .padding(12)
        .background(C.fill(0.035), in: RoundedRectangle(cornerRadius: 8))
    }

    private func stackFiles(home: String) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Stack configuration")
                .font(.headline)
                .foregroundStyle(C.fg)
            ConfigFileRow(name: "Model defaults", path: home + "/model-settings.json",
                          description: "Per-model context, cache and sampling settings", model: model)
            ConfigFileRow(name: "Global context", path: home + "/context-settings.json",
                          description: "Stack-wide context and prompt-cache limits", model: model)
            ConfigFileRow(name: "omp roles", path: home + "/configs/omp-config.yml",
                          description: "Small-model role used for background calls", model: model)
            ConfigFileRow(name: "Hugging Face token", path: home + "/hf-token",
                          description: "Gated-model and download credentials",
                          model: model, secret: true, onSet: { state.editingToken = true },
                          account: state.account,
                          onSignOut: { Task { await state.logout() } })
                .id("hf-token")
            ConfigFileRow(name: "Logs", path: home + "/logs",
                          description: "Backend, proxy and model diagnostics", model: model)
        }
        .padding(.top, 8)
    }

    private func reveal(_ path: String) {
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
    }
}

/// The MCP server for image tools: what to register, for the common stdio
/// MCP clients. MLX Stack never edits these files itself.
private struct McpImagesRow: View {
    let mcp: ImageMcpInfo
    @ObservedObject var model: PanelModel

    private var command: String { mcp.command.joined(separator: " ") }
    private var claude: String { "claude mcp add mlx-stack-images -- \(command)" }
    private var jsonSnippet: String {
        let entry: [String: Any] = ["command": mcp.command.first ?? "",
                                    "args": Array(mcp.command.dropFirst())]
        let data = try! JSONSerialization.data(withJSONObject: ["mcpServers": ["mlx-stack-images": entry]],
                                               options: [.prettyPrinted, .sortedKeys])
        return String(data: data, encoding: .utf8) ?? ""
    }
    private var codex: String {
        "[mcp_servers.mlx-stack-images]\ncommand = \"\(mcp.command.first ?? "")\"\nargs = "
            + "[\(mcp.command.dropFirst().map { "\"\($0)\"" }.joined(separator: ", "))]"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline) {
                Text("Image generation (MCP)")
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(C.fg)
                Text("for coding agents")
                    .font(.callout)
                    .foregroundStyle(C.dim)
                Spacer()
                Button {
                    model.copyClient(command)
                } label: {
                    Label(model.copiedCommand == command ? "Copied" : "Copy command",
                          systemImage: model.copiedCommand == command ? "checkmark" : "doc.on.doc")
                }
                .accessibilityLabel("Copy the MCP server command")
            }
            Text("Tools: list_image_models, get_image_model_capabilities, generate_image, edit_image, get_image_job_status, cancel_image_job, get_generated_image. Every call goes through the MLX Stack job queue at \(mcp.base); the app must be running.")
                .font(.callout)
                .foregroundStyle(C.dim)
                .fixedSize(horizontal: false, vertical: true)
            let snippets: [(String, String)] = [
                ("Claude Code", claude),
                ("OMP, Cursor, Claude Desktop (mcpServers JSON)", jsonSnippet),
                ("Codex (~/.codex/config.toml)", codex),
            ]
            ForEach(Array(snippets.enumerated()), id: \.offset) { _, item in
                VStack(alignment: .leading, spacing: 3) {
                    Text(item.0).font(.system(size: 11, weight: .medium)).foregroundStyle(C.dim)
                    Text(item.1)
                        .font(mono(10))
                        .foregroundStyle(C.fg)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    Button("Copy snippet") { model.copyClient(item.1) }
                        .controlSize(.small)
                        .accessibilityLabel("Copy the \(item.0) snippet")
                }
                .padding(8)
                .background(C.fill(0.03), in: RoundedRectangle(cornerRadius: 6))
            }
        }
        .padding(12)
        .background(C.fill(0.035), in: RoundedRectangle(cornerRadius: 8))
    }
}

private struct HarnessConfigRow: View {
    let client: Snapshot.Client
    @ObservedObject var model: PanelModel

    var body: some View {
        // three lines: what it is, the command, where it writes
        VStack(alignment: .leading, spacing: 6) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(client.name)
                    .font(.callout.weight(.semibold))
                    .foregroundStyle(C.fg)
                Text(client.role ?? "Local harness")
                    .font(.callout)
                    .foregroundStyle(C.dim)
                Spacer()
                Button {
                    model.copyClient(client.command)
                } label: {
                    Label(model.copiedCommand == client.command ? "Copied" : "Copy command",
                          systemImage: model.copiedCommand == client.command ? "checkmark" : "doc.on.doc")
                }
                .controlSize(.small)
                .accessibilityLabel("Copy command for \(client.name)")
            }
            Text(client.command)
                .font(mono(11))
                .foregroundStyle(C.fg)
                .textSelection(.enabled)
                .lineLimit(2)
            HStack(spacing: 14) {
                LabeledValue(name: "Model", value: client.model ?? "—")
                LabeledValue(name: "Endpoint", value: client.apiBase ?? "—")
                Spacer()
                Text(client.configPath ?? "Config path not reported")
                    .font(mono(10))
                    .foregroundStyle(C.dim)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .textSelection(.enabled)
                    .frame(maxWidth: 300)
                if let path = client.configPath {
                    Button("Show in Finder") { reveal(path) }.controlSize(.small)
                    Button("Copy path") { model.copyClient(path) }.controlSize(.small)
                        .accessibilityLabel("Copy config path for \(client.name)")
                }
            }
        }
        .padding(10)
        .background(C.fill(0.035), in: RoundedRectangle(cornerRadius: 8))
    }

    private func reveal(_ path: String) {
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
    }
}

private struct ConfigFileRow: View {
    let name: String
    let path: String
    let description: String
    @ObservedObject var model: PanelModel
    var secret = false
    /// Opens the token editor; only the Hugging Face token is editable here.
    var onSet: (() -> Void)? = nil
    /// The verified HF account for the token row; sign-out deletes the file.
    var account: HFAccount? = nil
    var onSignOut: (() -> Void)? = nil

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 10) {
            VStack(alignment: .leading, spacing: 3) {
                Text(name)
                    .font(.callout.weight(.medium))
                    .foregroundStyle(C.fg)
                Text(description)
                    .font(.callout)
                    .foregroundStyle(C.dim)
                Text(path)
                    .font(mono(10))
                    .foregroundStyle(C.dim)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .textSelection(.enabled)
                if secret {
                    Text(account?.signedIn == true
                         ? "Signed in as \(account?.name ?? "unknown")"
                         : (account?.error
                            ?? (FileManager.default.fileExists(atPath: path)
                                ? "Token saved, not verified" : "Not signed in")))
                        .font(.callout)
                        .foregroundStyle(account?.error != nil ? C.yellow : C.cyan)
                }
            }
            Spacer()
            if secret {
                Link("Create a token", destination: URL(string: "https://huggingface.co/settings/tokens")!)
                    .help("huggingface.co/settings/tokens: a read token is enough")
                if let onSet {
                    Button(account?.signedIn == true ? "Change…" : "Sign in…", action: onSet)
                        .help("Verify the token with Hugging Face and save it to \(path)")
                }
                if account?.signedIn == true, let onSignOut {
                    Button("Sign out", action: onSignOut)
                        .help("Delete the saved token from \(path)")
                }
            }
            Button("Show in Finder") { reveal(path) }
            Button("Copy path") { model.copyClient(path) }
                .accessibilityLabel("Copy path for \(name)")
        }
        .padding(.vertical, 5)
    }

    private func reveal(_ path: String) {
        NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
    }
}

/// Validates the token with whoami, then the backend stores it (mode 0600).
private struct TokenSheet: View {
    let path: String
    @ObservedObject var state: ToolsState
    let onSaved: () -> Void
    @Environment(\.dismiss) private var dismiss
    @StateObject private var form = TokenForm()

    private var trimmed: String { form.token.trimmingCharacters(in: .whitespacesAndNewlines) }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Sign in to Hugging Face").font(.headline)
            Text("The token is verified against your account and saved to \(path). It takes effect immediately; gated models also need their license accepted on Hugging Face.")
                .font(.callout).foregroundStyle(C.dim)
                .fixedSize(horizontal: false, vertical: true)
            SecureField("hf_…", text: $form.token)
                .textFieldStyle(.roundedBorder)
                .accessibilityLabel("Hugging Face token")
                .disabled(form.saving)
            if let failure = form.failure {
                Text(failure).font(.callout).foregroundStyle(C.red)
            }
            HStack {
                Link("Create a token", destination: URL(string: "https://huggingface.co/settings/tokens")!)
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction)
                Button(form.saving ? "Signing in…" : "Sign in") { save() }
                    .keyboardShortcut(.defaultAction)
                    .disabled(trimmed.isEmpty || form.saving)
            }
        }
        .padding(20)
        .frame(width: 440)
        .background(C.surface)
    }

    private func save() {
        form.failure = nil
        form.saving = true
        Task {
            do {
                try await state.login(trimmed)
            } catch {
                form.failure = error.localizedDescription
                form.saving = false
                return
            }
            onSaved()
            dismiss()
        }
    }
}


/// The Hugging Face account behind the stored token, from GET /account.
struct HFAccount: Decodable {
    let signedIn: Bool
    let name: String?
    let error: String?
}

/// Sheet flags; a class because @State needs the SwiftUI macro plugin, which
/// a plain swiftc build cannot load (as with ImportForm).
@MainActor
final class ToolsState: ObservableObject {
    @Published var editingToken = false
    @Published var tokenSaved = false
    @Published var account: HFAccount?
    var port = 19798

    private func request(_ method: String, _ path: String,
                         _ body: [String: Any]? = nil) async throws -> HFAccount {
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)\(path)")!)
        request.httpMethod = method
        if let body {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        let (data, response) = try await URLSession.shared.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status) else {
            struct Failure: Decodable { let error: String }
            let message = (try? JSONDecoder().decode(Failure.self, from: data).error) ?? "HTTP \(status)"
            throw NSError(domain: "MLXStack", code: status,
                          userInfo: [NSLocalizedDescriptionKey: message])
        }
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(HFAccount.self, from: data)
    }

    func refreshAccount() async {
        account = try? await request("GET", "/account")
    }

    /// The backend validates with whoami before saving; a rejected token
    /// throws and never reaches the disk.
    func login(_ token: String) async throws {
        account = try await request("POST", "/account/login", ["token": token])
    }

    func logout() async {
        account = try? await request("POST", "/account/logout")
    }
}

@MainActor
final class TokenForm: ObservableObject {
    @Published var token = ""
    @Published var failure: String?
    @Published var saving = false
}

private struct LabeledValue: View {
    let name: String
    let value: String

    var body: some View {
        HStack(spacing: 5) {
            Text(name).foregroundStyle(C.dim)
            Text(value)
                .foregroundStyle(C.fg)
                .textSelection(.enabled)
                .lineLimit(1)
        }
        .font(.callout)
    }
}
