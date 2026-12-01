# Connected spin correlators

Source freeze `sam-input-connected-20260928.1` includes `connected: true` in the
existing measurement inputs. See [freeze scope](FREEZE.md). Omission is equivalent to `false`. The selected contraction kernels and
MPI backend are unchanged; connected queries reuse the existing batch path for
AB, A and B, then evaluate

```
C = AB / N - (A / N) * (B / N)
N = <psi|psi>
```

The contractions may use an unnormalized state. N must be finite and positive;
nonfinite contractions or results fail. Spin operators retain the spin-half
convention (`S = sigma/2`). Equal-site products keep their operator order and may
be complex; no symmetrization or conjugation is introduced.

## Stage 7 measurement request

Legacy strings remain accepted. An object selects a connected correlator:

```json
{
  "schema": "sam.measurement_request.v1",
  "observables": ["sz", "szz", {"kind": "szz", "connected": true},
                  {"kind": "s_dot_s", "connected": true}],
  "observable_site_ids": [10, 20]
}
```

All nine component pairs and `s_dot_s` support the flag. For `s_dot_s`, the
connected value is the sum of the three component covariances. The `connected`
field is rejected on `sx`, `sy`, and `sz`, including an explicit `false`.
The flag must be a JSON boolean. An object without the flag is an ordinary
observable. Unknown fields are rejected.

Raw and connected instances of the same kind can coexist, in input order.
Duplicates of the same `(kind, connected)` are rejected, preserving the existing
Stage 7 duplicate policy. Omitted and explicit false flags retain the historical
request fingerprint. Connected flags participate in request identity.

Each connected observable in `sam.measurement_result.v1` has
`"connected": true`; its correlator `value` fields contain C. Ordinary output
retains its old shape and normalized expectation values. Internal one-site
dependencies do not add user-visible observables. Both the circuit and
measurement product overlays use the same planner and decoder.

## Independent saved-MPS JSON entry

The `request` inside `sam.measurement.job.v1` uses the existing
`sam.saved_mps_benchmark.request.v1` query contract:

```json
{
  "schema": "sam.saved_mps_benchmark.request.v1",
  "site_ids": [10, 20],
  "queries": [
    {"kind": "expectation", "operators": [], "label": "NORM"},
    {"kind": "expectation", "operators": [[20, "Sz"], [10, "Sz"]],
     "connected": true, "label": "connected Sz(10)Sz(20)"}
  ],
  "shots": 0,
  "repeats": 1,
  "modes": ["parallel"],
  "batch_size": 0,
  "result_storage": "shared-rank0"
}
```

The `connected` field is allowed only on expectations with exactly two
operators, even when false. It is rejected on amplitudes, NORM and one-site
expectations. Operators are stored in **right-to-left application order**:
`[[20,"Sy"],[10,"Sx"]]` means `Sx(10) Sy(20)`. The order matters at equal sites.

Original query IDs, labels, order and duplicates remain intact. Existing
one-site queries are reused; missing dependencies are deduplicated and appended
internally. Dependency IDs may appear in numerical progress, while completion
records and result counts retain only original query IDs. A connected completion
is published after AB, A, B and N are available, regardless of batch completion
order. Verified checkpoint N is reused through the existing norm binding.

Output field conventions are explicit:

- `values` and completed-query `raw_value` retain the **unnormalized original
  contractions**, including raw AB for a connected query.
- `connected_values` contains `{ "query_id": ..., "value": [real, imag] }`
  for each requested connected query, in original order. These are normalized C.
- A connected completed-query record has `connected: true` and
  `normalized_value` equal to C. Ordinary completed rows retain their old
  normalized expectation/probability convention.
- `connected_value_convention` describes these meanings in fixed and final
  result rows. With shared-rank0 storage, the owner file contains the values,
  following the existing `values_file` reference.
- `connected_value_count` and `connected_value_fingerprint` are emitted on
  every rank and in completion summaries. The fingerprint covers logical query
  IDs and the exact finite connected-result bits; campaign validation checks
  these separately from the historical raw-value fingerprint. The public
  campaign `measurements[].value` selects C for a connected query, and mode
  comparisons include connected values. Missing, duplicate, nonfinite or
  inconsistent connected results fail validation.

The common formula, dependency planner and completion tracker live in
`sam/measurement/connected_correlators.*`; this file is part of both the product
and independent measurement build closures. Development tests and dense
references live outside this production source tree. Local validation does not
establish a cluster run, BiSheng/KML validation, or a performance improvement.
