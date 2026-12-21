import Foundation

/// Shared checked offset conversion and overflow-safe bounds validation helpers
/// for zero-copy `mmap` binary parsers (`MXDL01`, `MXLEX01`, `MXBPE01`, `MXEMB01`).
enum MmapBinaryBounds {
    /// Convert an unsigned 64-bit binary header offset or size to `Int` without trapping.
    /// Returns `nil` if bit 63 is set (`value > UInt64(Int.max)`).
    @inline(__always)
    static func exactOffset(_ value: UInt64) -> Int? {
        Int(exactly: value)
    }

    /// Convert an unsigned 32-bit binary header count or offset to `Int` without trapping.
    @inline(__always)
    static func exactInt(_ value: UInt32) -> Int? {
        Int(exactly: value)
    }

    /// Verify that `[offset, offset + byteCount)` fits within `[0, limit]` without signed overflow.
    /// Returns the exclusive end offset (`offset + byteCount`) on success, or `nil` on overflow/out-of-bounds.
    @inline(__always)
    static func checkedByteRange(offset: Int, byteCount: Int, limit: Int) -> Int? {
        guard offset >= 0, byteCount >= 0, limit >= 0 else { return nil }
        let (end, overflow) = offset.addingReportingOverflow(byteCount)
        guard !overflow, end <= limit else { return nil }
        return end
    }

    /// Verify that `offset` has at least `bytes` of readable headroom before `limit`.
    @inline(__always)
    static func hasHeadroom(offset: Int, bytes: Int, limit: Int) -> Bool {
        checkedByteRange(offset: offset, byteCount: bytes, limit: limit) != nil
    }

    /// Verify that `[offset, offset + count * elementSize)` fits within `[0, limit]`
    /// without multiplication or addition overflow.
    /// Returns the exclusive end offset on success, or `nil` on overflow/out-of-bounds.
    @inline(__always)
    static func checkedSectionEnd(offset: Int, count: Int, elementSize: Int, limit: Int) -> Int? {
        guard offset >= 0, count >= 0, elementSize >= 0, limit >= 0 else { return nil }
        let (sectionBytes, mulOverflow) = count.multipliedReportingOverflow(by: elementSize)
        guard !mulOverflow else { return nil }
        let (end, addOverflow) = offset.addingReportingOverflow(sectionBytes)
        guard !addOverflow, end <= limit else { return nil }
        return end
    }
}
