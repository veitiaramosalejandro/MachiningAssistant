import AppKit
import AVFoundation
import CryptoKit

final class App: NSObject, NSApplicationDelegate {
    var window: NSWindow!
    let devices = NSPopUpButton(), quality = NSPopUpButton(), channels = NSPopUpButton()
    let port = NSTextField(string: "8554"), user = NSTextField(string: "")
    let password = NSSecureTextField(string: "")
    let auth = NSButton(checkboxWithTitle: "Exigir utilizador e palavra-passe", target: nil, action: nil)
    let status = NSTextField(labelWithString: "Parado")
    let url = NSTextField(string: "")
    let start = NSButton(title: "Iniciar transmissão", target: nil, action: nil)
    let stop = NSButton(title: "Parar", target: nil, action: nil)
    var server: Process?, encoder: Process?, timer: Timer?
    var pipes: [Pipe] = []
    var logs = "", serverLines = ""
    var session: URL?
    var generation = UUID()
    let root = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0].appendingPathComponent("AudioRTSP")

    func applicationDidFinishLaunching(_ notification: Notification) {
        let menu = NSMenu(); let item = NSMenuItem(); menu.addItem(item)
        let appMenu = NSMenu(); appMenu.addItem(withTitle: "Sair de AudioRTSP", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        item.submenu = appMenu; NSApp.mainMenu = menu
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 620, height: 490), styleMask: [.titled, .closable, .miniaturizable], backing: .buffered, defer: false)
        window.title = "AudioRTSP · Mac"; window.center()
        let stack = NSStackView(); stack.orientation = .vertical; stack.alignment = .leading; stack.spacing = 12
        stack.translatesAutoresizingMaskIntoConstraints = false
        window.contentView!.addSubview(stack)
        NSLayoutConstraint.activate([stack.leadingAnchor.constraint(equalTo: window.contentView!.leadingAnchor, constant: 24), stack.trailingAnchor.constraint(equalTo: window.contentView!.trailingAnchor, constant: -24), stack.topAnchor.constraint(equalTo: window.contentView!.topAnchor, constant: 24)])
        func row(_ label: String, _ view: NSView) {
            let title = NSTextField(labelWithString: label); title.widthAnchor.constraint(equalToConstant: 130).isActive = true
            let line = NSStackView(views: [title, view]); line.spacing = 10
            stack.addArrangedSubview(line); line.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true
            view.widthAnchor.constraint(greaterThanOrEqualToConstant: 310).isActive = true
        }
        stack.addArrangedSubview(NSTextField(labelWithString: "Transmita o microfone para a sua rede local."))
        row("Entrada de áudio", devices)
        quality.addItems(withTitles: ["64", "128", "192", "256", "320"]); quality.selectItem(withTitle: "192")
        channels.addItems(withTitles: ["Mono", "Estéreo"])
        row("Qualidade (kb/s)", quality); row("Canais", channels); row("Porta RTSP", port)
        stack.addArrangedSubview(auth); row("Utilizador", user); row("Palavra-passe", password)
        url.isEditable = false; url.isSelectable = true; row("Ligação RTSP", url)
        start.target = self; start.action = #selector(begin)
        stop.target = self; stop.action = #selector(end); stop.isEnabled = false
        let refresh = NSButton(title: "Atualizar entradas", target: self, action: #selector(refreshDevices))
        stack.addArrangedSubview(NSStackView(views: [start, stop, refresh])); stack.addArrangedSubview(status)
        let hint = NSTextField(wrappingLabelWithString: "A transmissão para ao sair. Use RTSP sobre TCP no leitor. Para ouvir noutro computador, substitua o IP da ligação pelo IP do Mac, se necessário.")
        stack.addArrangedSubview(hint); hint.widthAnchor.constraint(equalTo: stack.widthAnchor).isActive = true
        window.makeKeyAndOrderFront(nil); NSApp.activate(ignoringOtherApps: true)
        AVCaptureDevice.requestAccess(for: .audio) { granted in
            DispatchQueue.main.async {
                if granted { self.refreshDevices() }
                else { self.status.stringValue = "Autorize o microfone em Definições do Sistema → Privacidade e Segurança." }
            }
        }
    }
    func executable(_ name: String) throws -> String {
        for path in ["/opt/homebrew/bin/", "/usr/local/bin/"] {
            if FileManager.default.isExecutableFile(atPath: path + name) { return path + name }
        }
        throw NSError(domain: "AudioRTSP", code: 1, userInfo: [NSLocalizedDescriptionKey: "Falta \(name). Execute Instalar.command."])
    }
    func error(_ message: String) {
        let alert = NSAlert(); alert.messageText = "AudioRTSP"; alert.informativeText = message; alert.runModal()
    }
    @objc func refreshDevices() {
        guard server == nil else { return }
        do {
            let binary = try executable("ffmpeg")
            devices.removeAllItems(); status.stringValue = "A procurar microfones…"; start.isEnabled = false
            DispatchQueue.global().async {
                let p = Process(), pipe = Pipe(); p.executableURL = URL(fileURLWithPath: binary)
                p.arguments = ["-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""]
                p.standardError = pipe; p.standardOutput = FileHandle.nullDevice; p.standardInput = FileHandle.nullDevice
                do {
                    try p.run()
                    let data = pipe.fileHandleForReading.readDataToEndOfFile(); p.waitUntilExit()
                    let output = String(decoding: data, as: UTF8.self)
                    let audio = output.components(separatedBy: "AVFoundation audio devices:").last ?? ""
                    let regex = try NSRegularExpression(pattern: "\\[(\\d+)\\] (.+)$", options: .anchorsMatchLines)
                    let ns = audio as NSString
                    let entries = regex.matches(in: audio, range: NSRange(location: 0, length: ns.length)).map { (ns.substring(with: $0.range(at: 1)), ns.substring(with: $0.range(at: 2)).trimmingCharacters(in: .whitespacesAndNewlines)) }
                    DispatchQueue.main.async {
                        for (index, name) in entries { self.devices.addItem(withTitle: name); self.devices.lastItem?.representedObject = index }
                        if let builtIn = self.devices.itemArray.firstIndex(where: { $0.title.localizedCaseInsensitiveContains("MacBook") || $0.title.localizedCaseInsensitiveContains("built-in") }) { self.devices.selectItem(at: builtIn) }
                        self.start.isEnabled = !entries.isEmpty
                        self.status.stringValue = entries.isEmpty ? "Nenhuma entrada encontrada. Verifique a permissão do microfone." : "Parado · selecione o microfone integrado"
                    }
                } catch { DispatchQueue.main.async { self.start.isEnabled = true; self.error(error.localizedDescription) } }
            }
        } catch { self.error(error.localizedDescription) }
    }
    func hash(_ value: String) -> String { "sha256:" + Data(SHA256.hash(data: Data(value.utf8))).base64EncodedString() }
    func launch(_ binary: String, _ arguments: [String], isServer: Bool) throws -> Process {
        let p = Process(), pipe = Pipe(); pipes.append(pipe)
        p.executableURL = URL(fileURLWithPath: binary); p.arguments = arguments
        p.standardInput = FileHandle.nullDevice; p.standardOutput = pipe; p.standardError = pipe
        let token = generation
        pipe.fileHandleForReading.readabilityHandler = { handle in
            let data = handle.availableData
            if data.isEmpty { handle.readabilityHandler = nil; return }
            let text = String(decoding: data, as: UTF8.self)
            DispatchQueue.main.async {
                guard self.generation == token else { return }
                self.logs = String((self.logs + text).suffix(12000))
                if isServer { self.serverLines = String((self.serverLines + text).suffix(8000)) }
            }
        }
        try p.run(); return p
    }
    @objc func begin() {
        guard server == nil, let index = devices.selectedItem?.representedObject as? String else { return }
        guard let number = Int(port.stringValue), (1024...65535).contains(number) else { error("Escolha uma porta entre 1024 e 65535."); return }
        if auth.state == .on && (user.stringValue.isEmpty || password.stringValue.isEmpty) { error("Preencha o utilizador e a palavra-passe."); return }
        do {
            let ffmpeg = try executable("ffmpeg"), mtx = try executable("mediamtx")
            try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
            let folder = root.appendingPathComponent(UUID().uuidString)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700]); session = folder
            let publishUser = UUID().uuidString, publishPass = UUID().uuidString
            let reader = auth.state == .on ? "user: \(hash(user.stringValue))\n    pass: \(hash(password.stringValue))" : "user: any"
            let yaml = """
            logLevel: info
            logDestinations: [stdout]
            rtsp: true
            rtspAddress: :\(number)
            rtspTransports: [tcp]
            rtspAuthMethods: [basic]
            rtmp: false
            hls: false
            webrtc: false
            srt: false
            moq: false
            api: false
            metrics: false
            pprof: false
            playback: false
            authMethod: internal
            authInternalUsers:
              - user: \(hash(publishUser))
                pass: \(hash(publishPass))
                ips: [127.0.0.1]
                permissions:
                  - action: publish
                    path: audio
              - \(reader)
                permissions:
                  - action: read
                    path: audio
            paths:
              audio:
                source: publisher
                overridePublisher: false
            """
            let config = folder.appendingPathComponent("mediamtx.yml")
            try yaml.write(to: config, atomically: true, encoding: .utf8)
            try FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: config.path)
            logs = ""; serverLines = ""; generation = UUID()
            server = try launch(mtx, [config.path], isServer: true)
            start.isEnabled = false; stop.isEnabled = true; devices.isEnabled = false
            status.stringValue = "A iniciar servidor…"
            let started = Date(); var captureStarted = false; var publishing = false
            timer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { _ in
                guard self.server?.isRunning == true else { self.failed("O servidor RTSP terminou."); return }
                let ready = self.serverLines.contains("[RTSP] listener opened")
                    || self.serverLines.contains("[RTSP] started with listeners on")
                if !captureStarted && ready {
                    captureStarted = true
                    do {
                        self.encoder = try self.launch(ffmpeg, ["-hide_banner", "-nostdin", "-thread_queue_size", "512", "-f", "avfoundation", "-i", ":" + index, "-vn", "-c:a", "aac", "-b:a", (self.quality.titleOfSelectedItem ?? "192") + "k", "-ar", "48000", "-ac", self.channels.indexOfSelectedItem == 0 ? "1" : "2", "-nostats", "-f", "rtsp", "-rtsp_transport", "tcp", "rtsp://\(publishUser):\(publishPass)@127.0.0.1:\(number)/audio"], isServer: false)
                        self.status.stringValue = "A iniciar microfone…"
                    } catch { self.failed(error.localizedDescription); return }
                }
                if let p = self.encoder, !p.isRunning { self.failed("A captura de áudio terminou. Verifique o microfone e a permissão."); return }
                if !publishing && self.serverLines.contains("is publishing to path") { publishing = true }
                if publishing {
                    self.status.stringValue = "A transmitir · AAC · RTSP/TCP"
                } else if Date().timeIntervalSince(started) > 20 { self.failed("A transmissão não arrancou em 20 segundos.") }
            }
            let addresses = Host.current().addresses.filter { $0.contains(".") && !$0.hasPrefix("127.") && !$0.hasPrefix("169.254.") }
            url.stringValue = "rtsp://\(addresses.first ?? "IP-DO-MAC"):\(number)/audio"
        } catch { end(); self.error(error.localizedDescription) }
    }
    func failed(_ reason: String) {
        // Keep diagnostics in memory; credentials are never written to a log file.
        end(); status.stringValue = "Falha · " + reason
        error(reason + "\n\nConfirme também se a porta está livre e se o FFmpeg e o MediaMTX estão atualizados.")
    }
    @objc func end() {
        timer?.invalidate(); timer = nil; generation = UUID()
        for p in [encoder, server].compactMap({ $0 }) where p.isRunning {
            p.terminate()
            DispatchQueue.global().asyncAfter(deadline: .now() + 2) { if p.isRunning { kill(p.processIdentifier, SIGKILL) } }
        }
        encoder = nil; server = nil
        for pipe in pipes { pipe.fileHandleForReading.readabilityHandler = nil }; pipes.removeAll()
        if let folder = session { try? FileManager.default.removeItem(at: folder) }; session = nil
        logs = ""; serverLines = ""; status.stringValue = "Parado"
        start.isEnabled = devices.numberOfItems > 0; stop.isEnabled = false; devices.isEnabled = true
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) { end() }
}
let app = NSApplication.shared
let delegate = App()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
