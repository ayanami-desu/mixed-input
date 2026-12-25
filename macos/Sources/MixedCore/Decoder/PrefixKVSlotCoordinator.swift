import Foundation

/// Mutable KV cache slot abstraction managed by `PrefixKVSlotCoordinator`.
protocol PrefixKVSlot: AnyObject {
    var cachedPrefixIDs: [Int32] { get set }
    var isValid: Bool { get set }
    var readerCount: Int { get set }
    func coversPrefix(_ prefixIDs: [Int32]) -> Bool
}

extension PrefixKVSlot {
    func coversPrefix(_ prefixIDs: [Int32]) -> Bool {
        guard isValid else { return false }
        return PrefixKVSlotCoordinator<Self>.prefix(cachedPrefixIDs, covers: prefixIDs)
    }
}

/// Double-buffered Prefix KV slot manager with split `prefillLock`, `scoreLock`, and nanosecond `slotStateLock`.
///
/// Concurrency invariants:
/// - `bosSlot` is filled once during startup and is strictly read-only thereafter (zero locks to read).
/// - `prefillLock` protects `KVPrefillBucket` input buffers and `prefill.model.prediction(...)`.
/// - `scoreLock` protects `KVScoreBucket` input buffers and `score.model.prediction(...)`.
/// - `slotStateLock` protects ONLY `activeSlot`/`stagingSlot` pointers, slot metadata (`isValid`,
///   `cachedPrefixIDs`, `readerCount`), and in-flight prefill state. CoreML/ANE inference and mask
///   rebuilding are NEVER performed while holding `slotStateLock`.
/// - A writer never overwrites a slot whose `readerCount > 0`.
final class PrefixKVSlotCoordinator<Slot: PrefixKVSlot>: @unchecked Sendable {
    let prefillLock = NSLock()
    let scoreLock = NSLock()
    let slotStateLock = NSCondition()

    let bosSlot: Slot
    private(set) var activeSlot: Slot
    private(set) var stagingSlot: Slot

    private var inFlightPrefillSlot: Slot? = nil
    private var inFlightPrefillPrefixIDs: [Int32]? = nil
    private var waitingForUnpinCount: Int = 0
    private var foregroundPrefillWaiterCount: Int = 0

    init(bosSlot: Slot, activeSlot: Slot, stagingSlot: Slot) {
        self.bosSlot = bosSlot
        self.activeSlot = activeSlot
        self.stagingSlot = stagingSlot
    }

    static func prefix(_ cached: [Int32], covers requested: [Int32]) -> Bool {
        guard !requested.isEmpty, cached.count >= requested.count else { return false }
        for i in 0..<requested.count {
            if cached[i] != requested[i] { return false }
        }
        return true
    }

    var hasForegroundPrefillWaiter: Bool {
        slotStateLock.lock()
        let waiting = foregroundPrefillWaiterCount > 0
        slotStateLock.unlock()
        return waiting
    }

    /// Background prefill into unpinned `stagingSlot` followed by atomic swap into `activeSlot`.
    /// Yields immediately if a foreground prefill waiter is active, if `shouldYield()` returns true,
    /// if `prefillLock` is already contended by foreground, or if `prefixIDs` is already covered / in-flight.
    /// Invariant: `shouldYield` and `runPrefill` are NEVER invoked while holding `slotStateLock`.
    @discardableResult
    func prewarm(
        prefixIDs: [Int32],
        shouldYield: () -> Bool = { false },
        runPrefill: (Slot) -> Bool
    ) -> Bool {
        guard !prefixIDs.isEmpty, !shouldYield() else { return false }

        slotStateLock.lock()
        if activeSlot.coversPrefix(prefixIDs) {
            slotStateLock.unlock()
            return true
        }
        if let inFlight = inFlightPrefillPrefixIDs, Self.prefix(inFlight, covers: prefixIDs) {
            slotStateLock.unlock()
            return true
        }
        if foregroundPrefillWaiterCount > 0 {
            slotStateLock.unlock()
            return false
        }
        slotStateLock.unlock()

        if shouldYield() { return false }

        // Non-blocking try(): background prewarm must never queue behind foreground prefills.
        guard prefillLock.try() else {
            return false
        }
        defer { prefillLock.unlock() }

        if shouldYield() { return false }

        slotStateLock.lock()
        if activeSlot.coversPrefix(prefixIDs) {
            slotStateLock.unlock()
            return true
        }
        if foregroundPrefillWaiterCount > 0 {
            slotStateLock.unlock()
            return false
        }
        while stagingSlot.readerCount > 0 {
            if foregroundPrefillWaiterCount > 0 {
                slotStateLock.unlock()
                return false
            }
            waitingForUnpinCount += 1
            slotStateLock.wait()
            waitingForUnpinCount -= 1
        }
        if foregroundPrefillWaiterCount > 0 {
            slotStateLock.unlock()
            return false
        }
        let targetSlot = stagingSlot
        targetSlot.isValid = false
        targetSlot.cachedPrefixIDs.removeAll(keepingCapacity: true)
        inFlightPrefillSlot = targetSlot
        inFlightPrefillPrefixIDs = prefixIDs
        slotStateLock.unlock()

        let ok = shouldYield() ? false : runPrefill(targetSlot)

        slotStateLock.lock()
        inFlightPrefillSlot = nil
        inFlightPrefillPrefixIDs = nil
        if ok {
            targetSlot.cachedPrefixIDs = prefixIDs
            targetSlot.isValid = true
            swap(&activeSlot, &stagingSlot)
        } else {
            targetSlot.isValid = false
            targetSlot.cachedPrefixIDs.removeAll(keepingCapacity: true)
        }
        slotStateLock.broadcast()
        slotStateLock.unlock()
        return ok
    }

    /// Acquire and pin a slot covering `prefixIDs` for foreground scoring.
    /// - On `activeSlot` (or idle `stagingSlot`) hit: pins under nanosecond `slotStateLock` with zero `prefillLock` wait.
    /// - On in-flight same-prefix prefill: waits for publication and reuses it without triggering a duplicate prefill.
    /// - On cache miss: acquires `prefillLock`, prefills into unpinned `stagingSlot`, atomically swaps & pins.
    func acquirePinnedSlot(covering prefixIDs: [Int32], runPrefill: (Slot) -> Bool) -> Slot? {
        guard !prefixIDs.isEmpty else { return nil }

        while true {
            slotStateLock.lock()
            if activeSlot.coversPrefix(prefixIDs) {
                let slot = activeSlot
                slot.readerCount += 1
                slotStateLock.unlock()
                return slot
            }
            if inFlightPrefillSlot !== stagingSlot && stagingSlot.coversPrefix(prefixIDs) {
                let slot = stagingSlot
                slot.readerCount += 1
                slotStateLock.unlock()
                return slot
            }
            if let inFlight = inFlightPrefillPrefixIDs, Self.prefix(inFlight, covers: prefixIDs) {
                foregroundPrefillWaiterCount += 1
                while let currentInFlight = inFlightPrefillPrefixIDs,
                      Self.prefix(currentInFlight, covers: prefixIDs) {
                    slotStateLock.wait()
                }
                foregroundPrefillWaiterCount -= 1
                if activeSlot.coversPrefix(prefixIDs) {
                    let slot = activeSlot
                    slot.readerCount += 1
                    slotStateLock.unlock()
                    return slot
                }
                if inFlightPrefillSlot !== stagingSlot && stagingSlot.coversPrefix(prefixIDs) {
                    let slot = stagingSlot
                    slot.readerCount += 1
                    slotStateLock.unlock()
                    return slot
                }
                slotStateLock.unlock()
                continue
            }

            foregroundPrefillWaiterCount += 1
            slotStateLock.unlock()
            defer {
                slotStateLock.lock()
                foregroundPrefillWaiterCount -= 1
                slotStateLock.unlock()
            }

            prefillLock.lock()
            defer { prefillLock.unlock() }

            slotStateLock.lock()
            if activeSlot.coversPrefix(prefixIDs) {
                let slot = activeSlot
                slot.readerCount += 1
                slotStateLock.unlock()
                return slot
            }
            if inFlightPrefillSlot !== stagingSlot && stagingSlot.coversPrefix(prefixIDs) {
                let slot = stagingSlot
                slot.readerCount += 1
                slotStateLock.unlock()
                return slot
            }
            while stagingSlot.readerCount > 0 {
                waitingForUnpinCount += 1
                slotStateLock.wait()
                waitingForUnpinCount -= 1
            }
            let targetSlot = stagingSlot
            targetSlot.isValid = false
            targetSlot.cachedPrefixIDs.removeAll(keepingCapacity: true)
            inFlightPrefillSlot = targetSlot
            inFlightPrefillPrefixIDs = prefixIDs
            slotStateLock.unlock()

            let ok = runPrefill(targetSlot)

            slotStateLock.lock()
            inFlightPrefillSlot = nil
            inFlightPrefillPrefixIDs = nil
            if ok {
                targetSlot.cachedPrefixIDs = prefixIDs
                targetSlot.isValid = true
                swap(&activeSlot, &stagingSlot)
                targetSlot.readerCount += 1
                slotStateLock.broadcast()
                slotStateLock.unlock()
                return targetSlot
            } else {
                targetSlot.isValid = false
                targetSlot.cachedPrefixIDs.removeAll(keepingCapacity: true)
                slotStateLock.broadcast()
                slotStateLock.unlock()
                return nil
            }
        }
    }

    func unpinSlot(_ slot: Slot) {
        slotStateLock.lock()
        if slot.readerCount > 0 {
            slot.readerCount -= 1
        }
        if slot.readerCount == 0 && waitingForUnpinCount > 0 {
            slotStateLock.broadcast()
        }
        slotStateLock.unlock()
    }
}

