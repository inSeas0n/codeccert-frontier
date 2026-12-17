# codeccert-frontier — Agent Build & Verification Invariants
<!-- governance: audience=agent authority=normative lifecycle=current mutation=human-approved -->

- **Primary Verification:** Run `CUDA_VISIBLE_DEVICES=-1 uv run --no-sync pytest -v` (strictly `CUDA_VISIBLE_DEVICES=-1`, `PYTHONUTF8=1`) before committing.
- **Lean Kernel Gate (`leanprover/lean4:v4.37.0`):** Run `lake -d lean build && lake -d lean env lean -D warningAsError=true -D warn.sorry=true lean/VerifyAxioms.lean` sequentially (`concurrency = 1`); forbid `sorryAx`, `admit`, `native_decide`, `Lean.ofReduceBool`, and custom axioms.
- **Archival Checksums & Line Endings:** Keep tracked text files LF-only (`\n`) and refresh `SHA256SUMS.txt` via `agy-verify.exe publish-audit --write-sha256sums --repo codeccert-frontier`.
- **UX Gate:** Keep `README.md` `<= 12,288 B`, prose paragraphs `<= 100` words, badges `<= 6`, dual-theme `assets/hero-{light,dark}.svg`, and Constellation sentinels intact.
- **Zenodo Archival Safety:** Commit README/docs/SVG/DOI-stamp updates to `main` only; never mint a new release tag unless shipping a versioned scientific or code release.
- **Machine Index:** See `llms.txt` for epistemic tiers, exact paths, and Constellation links.
