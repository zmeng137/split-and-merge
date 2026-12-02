# Z7 kernel policy tests

Portable unit tests of the adaptive Z7 SVD policies. Each is a single
translation unit that includes `common/sam` headers; `tools/check.py` and CI
compile them with strict warnings and run them.

- `effort_policy_test.cc`: default partial-SVD effort per chi.
- `bounded_retry_policy_test.cc`: bounded retry width/prefix policy.
- `reconstruction_check_test.cc`: checked-SVD residual acceptance rule, scale
  invariance, rejection cases and bounded cutoff policy.
- `tolerance_policy_test.cc`: truncation tolerance policy.

The MPI kernel drivers (merge, split, swap, moment, retry, threads benchmarks
and the checked-fallback control) that produced the evidence in
`records/z7-kernel-optimization-20261109`, `records/z7-layout-optimization-20261109`
and `records/z7-checked-svd-20261110` were removed from the product tree; they
are available in git history before the refactor.
