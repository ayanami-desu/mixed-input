import Foundation

/// Result of attempting a lightweight settings-triggered engine rebind.
public enum EngineSettingsRebindOutcome: String, Equatable, Sendable {
    /// Rebound an existing `NeuralEngine` in-place sharing loaded weights and rescorer.
    case reboundNeural
    /// `rebinding(...)` returned the same object identity; fell back to full disk rebuild.
    case fellBackToFullRebuild
    /// Replaced a non-neural fallback engine (`LexiconEngine`) directly without disk reload.
    case replacedFallback
    /// Runtime prerequisites (`scheme`/`lexicon`/`userMemory`) were not ready; skipped safely.
    case skippedNotReady
}

/// Coordinates lightweight engine rebinding when formatting or fuzzy-typing settings change,
/// avoiding redundant CoreML disk reloads, `warmup()`, and E5 cache pruning while preserving
/// safe fallback to full rebuild if weight-sharing buffer allocation fails.
public enum EngineSettingsRebinder {
    /// Returns `true` when changing from `old` to `new` requires rebinding the active engine
    /// (formatting settings or fuzzy-typing sub-edit beam).
    public static func requiresEngineRebind(
        from old: AppSettingsSnapshot,
        to new: AppSettingsSnapshot
    ) -> Bool {
        old.enablePanguSpacing != new.enablePanguSpacing
            || old.enableSmartAutoSpace != new.enableSmartAutoSpace
            || old.enableContextPunctuation != new.enableContextPunctuation
            || old.enableFuzzyTyping != new.enableFuzzyTyping
    }

    /// Executes a lightweight settings rebind transition on `lifecycleQueue`.
    ///
    /// - Parameters:
    ///   - settings: The latest immutable `AppSettingsSnapshot`.
    ///   - currentEngine: The currently mounted engine (if any).
    ///   - neuralType: The concrete neural engine class type (defaults to `NeuralEngine.self` in production).
    ///   - makeFallback: Builds a fresh lightweight `LexiconEngine` configured with `settings`.
    ///   - rebindNeural: Produces a new neural engine sharing loaded weights with `newFallback` and `settings`.
    ///   - commitEngine: Atomically installs the replacement engine under the runtime state lock.
    ///   - invalidateCache: Invalidates `InputSessionHost` prefix caches and increments `engineEpoch`.
    ///   - fullRebuild: Safety fallback invoked only if `rebindNeural` returns the same `ObjectIdentifier`.
    @discardableResult
    public static func rebind<Neural: AnyObject & InputEngine>(
        settings: AppSettingsSnapshot,
        currentEngine: (any InputEngine)?,
        as neuralType: Neural.Type = Neural.self,
        makeFallback: (AppSettingsSnapshot) -> LexiconEngine?,
        rebindNeural: (Neural, LexiconEngine, AppSettingsSnapshot) -> Neural,
        commitEngine: (any InputEngine) -> Void,
        invalidateCache: () -> Void,
        fullRebuild: () -> Void
    ) -> EngineSettingsRebindOutcome {
        guard let newFallback = makeFallback(settings) else {
            return .skippedNotReady
        }
        if let existingNeural = currentEngine as? Neural {
            let rebound = rebindNeural(existingNeural, newFallback, settings)
            if ObjectIdentifier(rebound) == ObjectIdentifier(existingNeural) {
                fullRebuild()
                return .fellBackToFullRebuild
            }
            commitEngine(rebound)
            invalidateCache()
            return .reboundNeural
        }
        commitEngine(newFallback)
        invalidateCache()
        return .replacedFallback
    }
}
