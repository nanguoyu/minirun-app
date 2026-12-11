import Foundation

/// Every number the product prints goes through here.
///
/// Product byte values use one decimal scale. A budget and the footprint it is
/// compared with must never make the reader mentally convert GB to GiB in the
/// same sentence. Binary formatting remains available for machine-facing
/// diagnostics and old experiment assertions, not for product surfaces.
public enum MRFormat {

    // MARK: - Interface text
    //
    // The formats of section 2.1 of `docs/design/ui-audit-2026-12.md`: three
    // significant digits and a unit, durations rounded and spoken, dates
    // relative. Every function here returns text a person reads; a value that
    // cannot be shown returns nil, so the caller hides the row instead of
    // printing a placeholder.

    /// A size, decimal, to three significant digits: "517 GB", "3.41 GB",
    /// "47.6 GB", "566 MB", "1.56 TB". Zero is "None" and anything under a
    /// megabyte is "Less than 1 MB", so no size reads "0 MB".
    ///
    /// `precision` fixes the decimals instead, in the same unit: a
    /// transfer's running figure has two ("12.43 GB"), so it moves in steps
    /// of 10 MB (`DESIGN.md` section 2).
    public static func size(_ bytes: UInt64, precision: Int? = nil) -> String {
        if bytes == 0 { return "None" }
        if bytes < 1_000_000 { return "Less than 1 MB" }
        return bytesDecimal(bytes, precision: precision)
    }

    /// The same size for VoiceOver: "47.6 gigabytes".
    public static func spokenSize(_ bytes: UInt64, precision: Int? = nil) -> String {
        spokenUnits(size(bytes, precision: precision))
    }

    /// "566 MB per token".
    public static func perToken(_ bytes: UInt64) -> String {
        "\(size(bytes)) per token"
    }

    /// A transfer or read rate to three significant digits: "1.04 GB/s",
    /// "35.0 MB/s". Nil when there is no measured rate.
    public static func bytesPerSecond(_ bytesPerSecond: Double?) -> String? {
        guard let rate = bytesPerSecond, rate.isFinite, rate > 0 else { return nil }
        if rate < 1_000_000 { return "Less than 1 MB/s" }
        return "\(bytesDecimal(UInt64(rate.rounded())))/s"
    }

    /// Reply speed: "1.7 tokens/s", or "2:58 per token" below 0.2 tokens per
    /// second, where a rate would read as zero. Nil when nothing was measured.
    public static func speed(_ tokensPerSecond: Double?) -> String? {
        guard let rate = tokensPerSecond, rate.isFinite, rate > 0 else { return nil }
        if rate >= 0.2 { return String(format: "%.1f tokens/s", rate) }
        return "\(clock(1 / rate)) per token"
    }

    /// The same speed for VoiceOver: "1.7 tokens per second", "2 minutes 58
    /// seconds per token".
    public static func spokenSpeed(_ tokensPerSecond: Double?) -> String? {
        guard let rate = tokensPerSecond, rate.isFinite, rate > 0 else { return nil }
        if rate >= 0.2 { return String(format: "%.1f tokens per second", rate) }
        let total = Int((1 / rate).rounded())
        let minutes = total / 60
        let seconds = total % 60
        var parts: [String] = []
        if minutes > 0 { parts.append(plural(minutes, "minute")) }
        if seconds > 0 || minutes == 0 { parts.append(plural(seconds, "second")) }
        return "\(parts.joined(separator: " ")) per token"
    }

    /// "8,572 tokens", "1 token".
    public static func tokens(_ count: Int) -> String {
        count == 1 ? "1 token" : "\(grouped(count)) tokens"
    }

    /// A measured duration, rounded and spoken: "14 seconds", "3 minutes",
    /// "4 hours", "2 days". Under a second it is "Less than a second".
    public static func durationWords(_ seconds: TimeInterval) -> String {
        guard seconds.isFinite, seconds >= 0 else { return "Less than a second" }
        let wholeSeconds = Int(seconds.rounded())
        if wholeSeconds < 1 { return "Less than a second" }
        if wholeSeconds < 60 { return plural(wholeSeconds, "second") }
        let minutes = Int((seconds / 60).rounded())
        if minutes < 60 { return plural(minutes, "minute") }
        let hours = Int((seconds / 3600).rounded())
        if hours < 48 { return plural(hours, "hour") }
        return plural(Int((seconds / 86_400).rounded()), "day")
    }

    /// An estimate, rounded and spoken: "About 4 hours", "About 12 minutes".
    /// Under a minute it is "Less than a minute".
    public static func about(_ seconds: TimeInterval) -> String {
        guard seconds.isFinite, seconds >= 60 else { return "Less than a minute" }
        return "About \(durationWords(seconds))"
    }

    /// The time a download or check has left: "About 4 hours left".
    public static func timeLeft(_ seconds: TimeInterval) -> String {
        "\(about(seconds)) left"
    }

    /// A date as people say it: "Today, 17:46", "Yesterday, 09:05",
    /// "Monday, 17:46" within the last week, "3 Dec, 17:46" this year, and
    /// "3 Dec 2025" before that. Never ISO. The time follows the locale's
    /// clock.
    public static func relativeDate(
        _ date: Date, now: Date = Date(), calendar: Calendar = .autoupdatingCurrent,
        locale: Locale = .autoupdatingCurrent
    ) -> String {
        var calendar = calendar
        calendar.locale = locale
        let time = DateFormatter()
        time.locale = locale
        time.calendar = calendar
        time.timeZone = calendar.timeZone
        time.dateStyle = .none
        time.timeStyle = .short
        let clockTime = time.string(from: date)

        let startOfToday = calendar.startOfDay(for: now)
        let startOfDate = calendar.startOfDay(for: date)
        let days = calendar.dateComponents([.day], from: startOfDate, to: startOfToday).day ?? 0

        func formatted(_ template: String) -> String {
            let formatter = DateFormatter()
            formatter.locale = locale
            formatter.calendar = calendar
            formatter.timeZone = calendar.timeZone
            formatter.setLocalizedDateFormatFromTemplate(template)
            return formatter.string(from: date)
        }

        switch days {
        case 0, 1:
            let relative = DateFormatter()
            relative.locale = locale
            relative.calendar = calendar
            relative.timeZone = calendar.timeZone
            relative.dateStyle = .medium
            relative.timeStyle = .none
            relative.doesRelativeDateFormatting = true
            // The formatter names days against the system clock, not `now`.
            // Ask it about the day that lies as far before the real today as
            // `date` lies before `now`, so the word follows `now`.
            let realToday = calendar.startOfDay(for: Date())
            let sameDistance =
                calendar.date(byAdding: .day, value: -days, to: realToday)
                .map { $0.addingTimeInterval(12 * 3600) } ?? date
            return "\(relative.string(from: sameDistance)), \(clockTime)"
        case 2...6:
            return "\(formatted("EEEE")), \(clockTime)"
        default:
            if calendar.component(.year, from: date) == calendar.component(.year, from: now) {
                return "\(formatted("dMMM")), \(clockTime)"
            }
            return formatted("dMMMy")
        }
    }

    // MARK: - The chat's status line (section 3.10)
    //
    // The one line under the composer uses a shorter form than Instruments:
    // "1.8 tok/s", "12 s/token", "2.7 of 3.5 GB", "12% context". Figures to
    // one decimal so the line stays one line.

    /// "1.8 tok/s" at one token a second or more, "12 s/token" below it.
    /// Nil when nothing was measured.
    public static func statusRate(_ tokensPerSecond: Double?) -> String? {
        guard let rate = tokensPerSecond, rate.isFinite, rate > 0 else { return nil }
        if rate >= 1 { return String(format: "%.1f tok/s", rate) }
        return "\(Int((1 / rate).rounded())) s/token"
    }

    /// The same rate for VoiceOver.
    public static func spokenStatusRate(_ tokensPerSecond: Double?) -> String? {
        guard let rate = tokensPerSecond, rate.isFinite, rate > 0 else { return nil }
        if rate >= 1 { return String(format: "%.1f tokens per second", rate) }
        return "\(plural(Int((1 / rate).rounded()), "second")) per token"
    }

    /// "3.5 GB": a size in gigabytes to one decimal, whole from 100 GB.
    public static func statusSize(_ bytes: UInt64) -> String {
        "\(statusGigabytes(bytes)) GB"
    }

    /// "2.7 of 3.5 GB": memory in use against the chat's memory.
    public static func statusMemory(used: UInt64, of limit: UInt64) -> String {
        "\(statusGigabytes(used)) of \(statusGigabytes(limit)) GB"
    }

    /// The same for VoiceOver: "2.7 of 3.5 gigabytes".
    public static func spokenStatusMemory(used: UInt64, of limit: UInt64) -> String {
        "\(statusGigabytes(used)) of \(statusGigabytes(limit)) gigabytes"
    }

    /// "12% context": the share of the longest chat this memory holds that
    /// the conversation uses.
    public static func statusContext(_ fraction: Double) -> String {
        "\(statusPercent(fraction))% context"
    }

    /// The same for VoiceOver: "12 percent of context used".
    public static func spokenStatusContext(_ fraction: Double) -> String {
        "\(statusPercent(fraction)) percent of context used"
    }

    private static func statusGigabytes(_ bytes: UInt64) -> String {
        let gigabytes = Double(bytes) / 1e9
        return gigabytes >= 99.95
            ? String(format: "%.0f", gigabytes) : String(format: "%.1f", gigabytes)
    }

    private static func statusPercent(_ fraction: Double) -> Int {
        guard fraction.isFinite else { return 0 }
        return Int((min(max(fraction, 0), 1) * 100).rounded())
    }

    private static func plural(_ count: Int, _ unit: String) -> String {
        count == 1 ? "1 \(unit)" : "\(grouped(count)) \(unit)s"
    }

    private static func spokenUnits(_ text: String) -> String {
        let words = [
            " PB": " petabytes", " TB": " terabytes", " GB": " gigabytes", " MB": " megabytes",
        ]
        for (unit, word) in words where text.hasSuffix(unit) {
            return String(text.dropLast(unit.count)) + word
        }
        return text
    }

    // MARK: - Bytes

    /// Decimal — GB/TB, 1000-based. Stated budgets, artifact sizes, link rates.
    public static func bytesDecimal(_ bytes: UInt64, precision: Int? = nil) -> String {
        scale(
            Double(bytes), base: 1000,
            units: ["B", "kB", "MB", "GB", "TB", "PB"], minimumUnitIndex: 2,
            precision: precision)
    }

    public static func bytesDecimal(_ bytes: Int64, precision: Int? = nil) -> String {
        let sign = bytes < 0 ? "-" : ""
        return sign
            + scale(
                Double(bytes.magnitude), base: 1000,
                units: ["B", "kB", "MB", "GB", "TB", "PB"], minimumUnitIndex: 2,
                precision: precision)
    }

    /// Binary — GiB, 1024-based. Measured footprints, peaks, spare.
    public static func bytesBinary(_ bytes: UInt64, precision: Int? = nil) -> String {
        scale(
            Double(bytes), base: 1024,
            units: ["B", "KiB", "MiB", "GiB", "TiB", "PiB"], minimumUnitIndex: 2,
            precision: precision)
    }

    /// A catalog size. Zero is the catalog's sentinel for a repository whose
    /// tree did not publish a usable total; presenting it as `0 B` would turn
    /// missing metadata into a very precise claim.
    public static func publishedBytes(_ bytes: UInt64, precision: Int? = nil) -> String {
        guard bytes > 0 else { return "not published" }
        return bytesDecimal(bytes, precision: precision)
    }

    /// A measured artifact size. Absence and an empty tally both mean that no
    /// useful measurement is available on the product surface.
    public static func measuredBytes(_ bytes: UInt64?, precision: Int? = nil) -> String {
        guard let bytes, bytes > 0 else { return "not measured" }
        return bytesDecimal(bytes, precision: precision)
    }

    private static func scale(
        _ value: Double, base: Double, units: [String], minimumUnitIndex: Int,
        precision: Int?
    ) -> String {
        if value == 0 { return "0 \(units[minimumUnitIndex])" }
        if value < pow(base, Double(minimumUnitIndex)) {
            return "<1 \(units[minimumUnitIndex])"
        }
        var magnitude = value
        var index = 0
        while (magnitude >= base || index < minimumUnitIndex) && index < units.count - 1 {
            magnitude /= base
            index += 1
        }
        func digits(for value: Double) -> Int {
            precision ?? (value >= 100 ? 0 : (value >= 10 ? 1 : 2))
        }
        // Rounded as it will be printed, so the unit and the width are chosen
        // for the number the reader sees.
        func shown(_ value: Double) -> Double {
            Double(String(format: "%.\(digits(for: value))f", value)) ?? value
        }
        // A value that rounds up to the next unit is written in that unit:
        // 999.6 GB is "1.00 TB", not "1000 GB".
        if shown(magnitude) >= base, index < units.count - 1 {
            magnitude /= base
            index += 1
        }
        // One that rounds up to the next width takes that width's digits:
        // 99.97 GB is "100 GB", not "100.0 GB".
        let width = min(digits(for: magnitude), digits(for: shown(magnitude)))
        return String(format: "%.\(width)f %@", magnitude, units[index])
    }

    /// The exact count for machine-facing diagnostics and fixture assertions.
    /// Product surfaces use the human-scale formatters above.
    public static func exactBytes(_ bytes: UInt64) -> String {
        "\(grouped(bytes)) B"
    }

    public static func exactBytes(_ bytes: Int64) -> String {
        "\(grouped(bytes)) B"
    }

    public static func grouped(_ value: UInt64) -> String {
        Self.integerFormatter.string(from: NSNumber(value: value)) ?? "\(value)"
    }

    public static func grouped(_ value: Int64) -> String {
        Self.integerFormatter.string(from: NSNumber(value: value)) ?? "\(value)"
    }

    public static func grouped(_ value: Int) -> String {
        Self.integerFormatter.string(from: NSNumber(value: value)) ?? "\(value)"
    }

    private static let integerFormatter: NumberFormatter = {
        let formatter = NumberFormatter()
        formatter.numberStyle = .decimal
        formatter.groupingSeparator = ","
        formatter.maximumFractionDigits = 0
        return formatter
    }()

    // MARK: - Durations

    /// One term of a phase decomposition, which spans four orders of magnitude
    /// in the same table: a 0.004 s reclaim beside a 3-minute expert wait.
    /// `clock` rounds the first to `0:00`, which reads as a measured zero, so a
    /// short term keeps its own resolution and a long one becomes a clock.
    public static func phaseSeconds(_ seconds: Double) -> String {
        guard seconds.isFinite, seconds >= 0 else { return "—" }
        if seconds < 1 { return String(format: "%.2f s", seconds) }
        if seconds < 90 { return String(format: "%.1f s", seconds) }
        return clock(seconds)
    }

    public static func phaseSecondsSpoken(_ seconds: Double) -> String {
        guard seconds.isFinite, seconds >= 0 else { return "not reported" }
        if seconds < 90 { return String(format: "%.1f seconds", seconds) }
        if seconds < 5400 { return String(format: "%.1f minutes", seconds / 60) }
        return String(format: "%.1f hours", seconds / 3600)
    }

    /// `m:ss` for anything under an hour, `h:mm:ss` above it.
    public static func clock(_ seconds: Double) -> String {
        guard seconds.isFinite, seconds >= 0 else { return "—" }
        let total = Int(seconds.rounded())
        let hours = total / 3600
        let minutes = (total % 3600) / 60
        let secs = total % 60
        if hours > 0 { return String(format: "%d:%02d:%02d", hours, minutes, secs) }
        return String(format: "%d:%02d", minutes, secs)
    }

    public static func percent(_ fraction: Double, digits: Int = 1) -> String {
        String(format: "%.\(digits)f%%", fraction * 100)
    }

    // MARK: - Digests

    /// `7f791fb2…a0209` — head and tail, never a silent truncation that could
    /// pass for a whole digest.
    public static func shortDigest(_ hex: String, head: Int = 8, tail: Int = 5) -> String {
        guard hex.count > head + tail + 1 else { return hex }
        return "\(hex.prefix(head))…\(hex.suffix(tail))"
    }
}