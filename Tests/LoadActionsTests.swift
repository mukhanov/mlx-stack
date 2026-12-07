import Foundation

private var failures = 0

private func expect(_ condition: @autoclosure () -> Bool, _ message: String) {
    if condition() {
        print("PASS: \(message)")
    } else {
        print("FAIL: \(message)")
        failures += 1
    }
}

@main
struct LoadActionsTests {
    static func main() {
        // the app's own stack, idle: both actions work
        expect(LoadActions.enabled(canSwitch: true, actionInProgress: false, deleting: false),
               "an owned stack enables Load and Unload")
        expect(LoadActions.disabledReason(canSwitch: true, actionInProgress: false,
                                          deleting: false) == nil,
               "an enabled button has no disabled reason")

        // a foreign stack: disabled, with the recovery command named
        expect(!LoadActions.enabled(canSwitch: false, actionInProgress: false, deleting: false),
               "an external stack disables the buttons")
        let foreign = LoadActions.disabledReason(canSwitch: false, actionInProgress: false,
                                                 deleting: false) ?? ""
        expect(foreign.contains("Stop stack"),
               "the external-stack reason names the in-app recovery")
        expect(foreign.contains("19797"), "the reason names the busy port")

        // a transition is temporary and says so
        expect(!LoadActions.enabled(canSwitch: true, actionInProgress: true, deleting: false),
               "a start/stop in flight disables the buttons")
        let busy = LoadActions.disabledReason(canSwitch: true, actionInProgress: true,
                                              deleting: false) ?? ""
        expect(busy.contains("starting or stopping"), "the transition is explained")
        expect(LoadActions.disabledReason(canSwitch: false, actionInProgress: true,
                                          deleting: false)?.contains("starting or stopping") == true,
               "the transient reason wins over the external-stack one")

        // a deletion blocks model actions too
        expect(!LoadActions.enabled(canSwitch: true, actionInProgress: false, deleting: true),
               "a deletion in flight disables the buttons")
        expect(LoadActions.disabledReason(canSwitch: true, actionInProgress: false,
                                          deleting: true)?.contains("deletion") == true,
               "the deletion is explained")

        if failures > 0 { exit(1) }
        print("All load-action tests passed")
    }
}
