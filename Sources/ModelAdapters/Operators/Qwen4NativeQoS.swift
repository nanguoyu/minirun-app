import Darwin
import Foundation

/// Scoped QoS helpers for Qwen4's native Metal walk threads.
enum Qwen4NativeQoS {
    /// Current pthread's QoS class (`QOS_CLASS_*`).
    static var currentClass: qos_class_t {
        var qosClass = QOS_CLASS_UNSPECIFIED
        var relativePriority: Int32 = 0
        guard pthread_get_qos_class_np(pthread_self(), &qosClass, &relativePriority) == 0 else {
            return QOS_CLASS_UNSPECIFIED
        }
        return qosClass
    }

    /// Temporarily elevates the calling pthread to `QOS_CLASS_USER_INTERACTIVE`
    /// for the duration of `body`, restoring its previous QoS class and relative
    /// priority on exit (including on throw).
    ///
    /// If the thread is already `QOS_CLASS_USER_INTERACTIVE`, or if Darwin
    /// declines the QoS change (for example on a fixed-QoS GCD worker thread),
    /// `body` runs unchanged and no QoS state is leaked.
    @discardableResult
    static func withUserInteractive<T>(_ body: () throws -> T) rethrows -> T {
        var previousClass = QOS_CLASS_UNSPECIFIED
        var previousRelativePriority: Int32 = 0
        let gotPrevious = pthread_get_qos_class_np(
            pthread_self(), &previousClass, &previousRelativePriority) == 0
        let elevated: Bool
        if gotPrevious, previousClass != QOS_CLASS_USER_INTERACTIVE {
            elevated = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0) == 0
        } else {
            elevated = false
        }
        defer {
            if elevated {
                _ = pthread_set_qos_class_self_np(previousClass, previousRelativePriority)
            }
        }
        return try body()
    }
}
