import Foundation

/// Availability of the Load…/Unload buttons, in one place so the rows, the
/// banner and the tests share the same state machine. Pure and synchronous:
/// the UI never guesses a reason the backend did not report.
enum LoadActions {
    static func enabled(canSwitch: Bool, actionInProgress: Bool, deleting: Bool) -> Bool {
        canSwitch && !actionInProgress && !deleting
    }

    /// Why the button is disabled, or nil when it works. The order matches
    /// how transient the cause is: a running action first, the external
    /// stack last.
    static func disabledReason(canSwitch: Bool, actionInProgress: Bool, deleting: Bool,
                               port: Int = 19797) -> String? {
        if actionInProgress {
            return "Another model is starting or stopping — wait for it to finish"
        }
        if deleting {
            return "Wait for the model deletion to finish"
        }
        if !canSwitch {
            return "A stack started outside MLX Stack is using port \(port). "
                + "Stop it with “Stop stack…” on this screen — then the app can load and unload models"
        }
        return nil
    }
}
