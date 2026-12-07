# Circuit File Input: QSIM and OpenQASM 2.0

This page corresponds to the confirmed source freeze `sam-input-connected-20260928.1`, see the freeze notes. Computation v19.2 and measurement v27.3 are the parent numerical baselines; `CURRENT.json` records this round's file input and connected features. Target-environment compilation, installation and acceptance are still pending.

For formal backend integration, follow the fields, indexing, measurement, receipt and error rules of the [QASM integration contract](QASM-CONTRACT.md); this page gives an overview of QSIM/QASM.

The external entry point is still `sam-submit --params params.json`. The job schema is still `sam.job.v2`, and exactly one circuit source must be chosen from `experiment`, `circuit_ir_v2`, `qsim`, `qsim_package` and `qasm`. Files are read as UTF-8 text by the frontend/trusted backend and placed into the JSON; the backend does not read files from user-submitted paths. Explicit circuits must provide `execution.retention`; blocking, resource admission and Donau submission otherwise follow the original flow.

## OpenQASM 2.0 source

```json
"qasm": {
  "schema": "sam.qasm.v1",
  "topology": {"tall_height": 3, "width": 3, "trim_rightmost_bottom": 0},
  "u_convention": "qiskit",
  "measurement_policy": "reject",
  "text": "OPENQASM 2.0; include \"qelib1.inc\"; qreg q[8]; h q[1]; cx q[1],q[0];"
}
```

The full job is in [qasm.json](../../examples/circuit/qasm.json). This is file-source input; the user does not need to expand gates manually, write matrices or label each gate A/B/C/D.

| Field | Rule |
|---|---|
| schema | Must be `sam.qasm.v1` |
| text | Original OpenQASM 2.0 text; cap 16 MiB, and the complete external JSON is still subject to the original 16 MiB limit |
| topology | Required alternating tall/short column topology; all three fields required, same rules as the existing SAM topology |
| site_order | Optional integer array; a bijection from source qubit index to SAM site ID; SAM default numbering when not provided |
| measurement_policy | Default `reject`; or explicitly choose `defer-terminal` |
| u_convention | Default `qiskit`; or `paper-su2`, see below |

Multiple `qreg`s are numbered consecutively in declaration order, ascending by index within each register. `site_order[i]` is the SAM site ID of the i-th source qubit; the length must equal the total number of qubits, with no duplicates, gaps or out-of-range values. All two-qubit gates are checked for physical connectivity after index mapping, and gate control/target keep their original semantics. Unknown fields are errors.

## Syntax and gates

The standalone C++ text parser supports `OPENQASM 2.0`, `qreg/creg`, built-in `U/CX`, the controlled built-in `qelib1.inc`, user `gate` definitions, register broadcasting, parameter expressions and `barrier`. Custom gates are expanded into single/two-qubit gates, then go through the same topology and P/Q block checks; a custom three-qubit gate does not bypass the physical edge limits after expansion.

Parameter expressions support finite reals, `pi`, `+ - * / ^`, parentheses and `sin/cos/tan/exp/ln/sqrt`. Text, tokens, syntax recursion, expanded operation counts and padded circuit record counts are limited; infinite recursion or unbounded macro expansion is not allowed. Only the controlled `qelib1.inc` is accepted and arbitrary include files are not opened; `opaque`, `reset`, `if` and undefined gates are explicitly errors.

Library gates are expanded from the `qelib1.inc` macro definitions accompanying the original paper; macro names are not directly replaced with matrices that may differ in phase. The default `qiskit` convention for `U` is

`[[cos(theta/2), -exp(i*lambda)*sin(theta/2)], [exp(i*phi)*sin(theta/2), exp(i*(phi+lambda))*cos(theta/2)]]`.

The user-supplied paper arXiv:1707.03429v2 formula uses `Rz(phi) Ry(theta) Rz(lambda)`; choosing `paper-su2` multiplies the U matrix above by `exp(-i*(phi+lambda)/2)`. The chosen convention goes into the source receipt and fingerprint; the accumulated global phase of a macro is preserved. When comparing full complex amplitudes across tools, explicitly use the same convention.

## Measurement boundaries

With the default `measurement_policy="reject"`, any QASM `measure` is an error.

When `defer-terminal` is chosen explicitly, only Z-basis measurements at the end of the circuit are accepted, and the `source qubit → SAM site → classical register/bit` mapping is saved. **The computation output is the pure-state MPS before terminal measurement, not the collapsed state or already executed classical register results.** Sampling still requires calling the existing measurement entry point and interpreting/projecting full bit strings according to the receipt mapping; this round does not automatically submit additional measurement jobs, nor does it generate QASM classical register count files. Mid-circuit measurement, conditional control, measuring a qubit twice or writing a target bit twice are all explicitly rejected.

## Topology, execution layers and P/Q checks

Within an explicit QSIM `time`, two-qubit gates must belong to the same A/B/C/D set and cannot occupy a qubit twice. QASM has no such time label: execution layers are generated from the original operation dependencies, and a change of grouping starts a new execution layer; no fixed repeating ABCD sequence is required. `barrier` is a conservative global optimization boundary, and single-qubit gates are not fused across it.

Both parsers share the physical edge and matching validation, then enter the existing `ResolvedCircuit` validation, circuit IR conversion and dynamic block planner. Invalid physical edges report the source line and endpoints; when candidate layouts such as P/Q cannot accommodate a layer's valid two-qubit gates, an error is reported at the planning stage. SWAPs are not inserted automatically, the declared geometry is not changed, and the circuit is not modified to pass validation.

## QSIM compatible entry point

```json
"qsim": {
  "schema": "sam.qsim.v1",
  "topology": {"tall_height": 3, "width": 3, "trim_rightmost_bottom": 0},
  "text": "8\n0 h 1\n1 cnot 1 0\n"
}
```

The original `qsim_package` is also kept: the `.qsim` in the package is the execution source, and the static `QUBIT_ORDER` in the `.py` is used for index mapping without executing Python; an optional `.qasm` in it is still just an attachment and must not be confused with the standalone `qasm` source on this page. `../python/sam_import_qsim_package.py` can load the original directory/ZIP into a job JSON.

## Provenance and controller

The canonical job JSON keeps the original text. The import receipt saves the text SHA256, index mapping, source lines and compilation relations, which go into the job fingerprint and `source_manifest.json`. The QASM receipt key is `qasm_import`; for QSIM it is `qsim_import`. File import plans add the backend-computed `circuit_summary.layer_count`, which the Python controller reads; when the plan is verified it is recompiled and compared, so users cannot fill in the layer count arbitrarily.

New C++ modules require recompilation and packaging; you cannot just hand the new JSON to the old v19.2 binary. The local source freeze does not mean Lingsheng installation, MPI execution or performance acceptance has been completed.
