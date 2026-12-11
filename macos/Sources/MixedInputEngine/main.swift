import Foundation
import MixedCore

final class EngineXPCServiceHandler: NSObject, MixedInputEngineXPCProtocol {
    private let runtime = EngineRuntime.shared

    func ping(reply: @escaping (Data) -> Void) {
        let status = runtime.status()
        let data = (try? JSONEncoder().encode(status)) ?? Data()
        reply(data)
    }

    func decode(requestData: Data, reply: @escaping (Data) -> Void) {
        guard let req = try? JSONDecoder().decode(EngineDecodeRequest.self, from: requestData) else {
            reply(Data())
            return
        }
        let resp = runtime.decode(req)
        let data = (try? JSONEncoder().encode(resp)) ?? Data()
        reply(data)
    }

    func recordSelection(requestData: Data) {
        guard let req = try? JSONDecoder().decode(EngineSelectionRequest.self, from: requestData) else { return }
        runtime.recordSelection(req)
    }

    func revertSelection(requestData: Data) {
        guard let req = try? JSONDecoder().decode(EngineSelectionRequest.self, from: requestData) else { return }
        runtime.revertSelection(req)
    }

    func forgetSelection(requestData: Data) {
        guard let req = try? JSONDecoder().decode(EngineSelectionRequest.self, from: requestData) else { return }
        runtime.forgetSelection(req)
    }

    func recordSelectionWithFeedback(requestData: Data) {
        guard let req = try? JSONDecoder().decode(EngineFeedbackRequest.self, from: requestData) else { return }
        runtime.recordSelectionWithFeedback(req)
    }

    func revertSelectionWithFeedback(requestData: Data) {
        guard let req = try? JSONDecoder().decode(EngineFeedbackRequest.self, from: requestData) else { return }
        runtime.revertSelectionWithFeedback(req)
    }

    func observeTopicText(_ text: String) {
        runtime.observeTopicText(text)
    }

    func recordCommittedWorkspaceText(_ text: String) {
        runtime.recordCommittedWorkspaceTextAsync(text)
    }

    func refreshWorkspace() {
        runtime.refreshWorkspaceAsync()
    }

    func updateSettings(settingsData: Data) {
        guard let settings = try? JSONDecoder().decode(AppSettingsSnapshot.self, from: settingsData) else { return }
        runtime.updateSettings(settings)
    }

    func reloadEngine(reply: @escaping (Data) -> Void) {
        DispatchQueue.global(qos: .userInitiated).async {
            let status = self.runtime.reloadEngineSync()
            let data = (try? JSONEncoder().encode(status)) ?? Data()
            reply(data)
        }
    }

    func shutdownForHotUpdate(reply: @escaping () -> Void) {
        reply()
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 0.03) {
            exit(0)
        }
    }
}

final class EngineServiceDelegate: NSObject, NSXPCListenerDelegate {
    private let exportedHandler = EngineXPCServiceHandler()

    func listener(_ listener: NSXPCListener, shouldAcceptNewConnection newConnection: NSXPCConnection) -> Bool {
        newConnection.exportedInterface = NSXPCInterface(with: MixedInputEngineXPCProtocol.self)
        newConnection.exportedObject = exportedHandler
        newConnection.resume()
        return true
    }
}

// Kick off asynchronous engine warmup immediately as soon as launchd spawns the XPC service.
_ = EngineRuntime.shared

let delegate = EngineServiceDelegate()
let listener = NSXPCListener.service()
listener.delegate = delegate
listener.resume()
