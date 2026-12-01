# Pauli Propagation Development Snapshot

2026-11-26: at the user's request, further computation optimization was paused and this was published to the separate `pauli-propagation` branch.
Based on main `a4d12f2f826d588bdd0a72ebac51cc150ad68694`; not merged, and the remote main was not modified.

This round only selects the current native implementation and its runtime dependencies; it does not include multiple experimental versions, raw output, MPS, matrices,
binaries, upload/submission scripts or credentials. Source composition and platform boundaries are in the
[feature description](../../docs/pauli-propagation.md). `source-origins.json` records the provenance of the selected source relative to the development
workspace and LF-normalized SHA256; these provenance paths are traceability identifiers, not runtime dependencies.

The small-scale full flow has an independent analytic reference from Lingsheng 2223648; 28-site 2229651 only accepted one layer of 10 queries.
x86 10783 completed ordinary 0–20 and reverse prefix 0–17, with only 2/174 reverse queries; layer-3 preparation did not complete.
The SWAP direction comparison of 10796 stopped after encountering CPU contention and does not support an old-vs-new path speedup conclusion.

The rules of original operator precision, no MPO bond cap and user-chosen depth are kept. The cross-lattice/Dmax design does not mean
all inputs have been validated; a full Linux/HMPI rebuild and physical acceptance of the combination with the current mainline still require later authorization.
This round's local packaging check cannot replace that target-platform evidence.
