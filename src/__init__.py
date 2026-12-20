"""Adaptive sequential read-across with local chemical context.

Core modules:
- case_based: Molecular fingerprint parsing, Tanimoto similarity, Bernoulli KL, stopping rules.
- data: Dataset loader and Context dataclass (Lhasa spreadsheet I/O isolated here).
- models: Read-across belief models (global rho, NAM-level rho_t, local rho_{i,t}^(k)).
- full_chem / fingerprint_only: Support-scaled (n_eff) and fingerprint-only prior variants.
- bellman / bellman_myopic: Exact finite-horizon Bellman DP and one-step lookahead comparator.
- grids / nested / bellman_nested: Leak-free nested leave-one-out cross-validation engines.
- run_nested / run_bellman_nested: Parallel CLI runners for nested LOO CV.
- tuned / verify: Reference tuned settings and invariant / mathematical self-checks.
- diagnostics / thesis_style: Replay diagnostics, uncertainty metrics, and plot styling.
"""
