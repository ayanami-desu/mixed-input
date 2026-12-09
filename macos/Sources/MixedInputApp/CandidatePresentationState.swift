import MixedCore

internal struct CandidatePresentationState {
    var candidates: [Candidate] = []
    var selectedIndex: Int = 0
    var isExpanded: Bool = false

    var activeCandidate: Candidate? {
        selectedIndex < candidates.count ? candidates[selectedIndex] : nil
    }

    mutating func reset() {
        candidates = []
        selectedIndex = 0
        isExpanded = false
    }

    mutating func set(_ newCandidates: [Candidate], selectedIndex: Int = 0) {
        self.candidates = newCandidates
        self.selectedIndex = newCandidates.isEmpty ? 0 : min(max(0, selectedIndex), newCandidates.count - 1)
        self.isExpanded = false
    }

    mutating func applyMove(to newIndex: Int, pageSize: Int) -> Bool {
        let shouldExpand: Bool
        if newIndex >= pageSize && candidates.count > pageSize {
            shouldExpand = true
        } else if newIndex < pageSize {
            shouldExpand = false
        } else {
            shouldExpand = isExpanded
        }
        guard newIndex != selectedIndex || shouldExpand != isExpanded else { return false }
        selectedIndex = newIndex
        isExpanded = shouldExpand
        return true
    }

    mutating func applyPaginate(to newIndex: Int, pageSize: Int) -> Bool {
        let shouldExpand = (newIndex >= pageSize && candidates.count > pageSize)
        guard newIndex != selectedIndex || shouldExpand != isExpanded else { return false }
        selectedIndex = newIndex
        isExpanded = shouldExpand
        return true
    }

    mutating func applySetExpanded(_ expanded: Bool, to newIndex: Int, pageSize: Int) -> Bool {
        let effectiveExpanded = expanded && candidates.count > pageSize
        guard effectiveExpanded != isExpanded || newIndex != selectedIndex else { return false }
        isExpanded = effectiveExpanded
        selectedIndex = newIndex
        return true
    }

    mutating func toggleExpanded(pageSize: Int) -> Bool {
        guard candidates.count > pageSize else { return false }
        isExpanded.toggle()
        if !isExpanded {
            selectedIndex = min(selectedIndex, pageSize - 1)
        }
        return true
    }
}
