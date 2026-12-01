# Standalone QR development and validation

Source and workflow: [sam_qr_experiment](../../circuit/tools/sam_qr_experiment/README.md).
The independent MGS2, TSQR and ScaLAPACK implementations have not been integrated
into SAM's production QR selection.

- [Numerical checks and initial timings](REPORT.md).
- [Strong scaling and conversion costs](STRONG-SCALING.md).
- [Next communication campaign](../../circuit/tools/sam_qr_experiment/COMMUNICATION.md).

The retained JSON/CSV summaries cover 168 captured practical matrices and a
fixed 30-panel scaling subset. Capture job 2116452, suite job 2116606 and
assembled-build qualification job 2116715 succeeded. The initial suite's exact
source snapshot and the separately qualified assembled build are distinguished
in the evidence archive; a later build identity must not be substituted for
the binary used in the timing campaign.

Raw matrices, executables, build trees, runtime logs and compressed archives are
not committed. On HPC2 the experiment root is
`/home/share/zhanglei/mzn/runs/SAM-qr-experiment-20261113`.
`corpus/` contains the input binaries. `evidence.tar.gz` contains the structured
per-run measurements, source snapshot, build identities, scheduler receipts
and validation evidence. The retained `evidence.sha256` authenticates that
archive and `evidence-manifest.json` lists its member hashes. A downloaded
copy may be kept alongside these records, but remains ignored by Git.

Recompute strong-scaling summaries with `analyze-strong-scaling.ps1`, followed
by `render-figures.ps1` for the figures. These scripts use the retained CSV/JSON
results and require Windows PowerShell and .NET charting. The original HPC
campaign used one node and one numerical thread per MPI rank; multi-node
communication results are not yet available.
