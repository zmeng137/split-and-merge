# SAM OpenQASM 2.0 Integration Contract

Applies to: source freeze `sam-input-connected-20260928.1`. API name `sam`, deployment directory `SAM`; uses the established Donau + Kunpeng KML submission flow. This contract supplements the existing [parameter interface](PLATFORM-PARAMS.md). The local source is frozen but not yet deployed; the old computation v19.2 binary cannot handle the new input directly.

## 1. Input method and responsibilities

After a `.qasm` file is uploaded on the web page, the frontend or a trusted backend reads the original text as UTF-8 and puts it in `qasm.text` of `params.json`. The backend calls the installed entry point:

```bash
sam-submit --params params.json
```

The circuit source structure is `sam.job.v2` → `qasm` → `sam.qasm.v1`. SAM compiles it to the existing circuit IR, then reuses block planning, resource admission, Donau submission and MPS computation. The platform tracks the job records produced by the original submission entry point; the platform no longer wraps this entry point in a second layer of scheduler jobs.

| Party | Responsibilities |
|---|---|
| Frontend | Collect the QASM file, topology, any required index mapping and precision settings; keep text and source lines; display backend diagnostics |
| Trusted backend | Manage file/account permissions, working directories, installed versions and queues; write the JSON; call SAM; track attempts and Donau jobs |
| SAM | Read JSON strictly; parse and expand QASM; validate physical edges and the P/Q layout; generate trusted execution layers and the resource plan; run the computation |

SAM's `qasm` object does not accept file paths, URLs, Base64 or pre-expanded matrices. The platform reads the uploaded file and embeds the text; the original file name can be stored in the platform's own records, but keys such as `qasm.path` or `qasm.filename` must not be added. Keep line breaks, comments and an optional BOM when reading, to avoid unintentionally changing line numbers and the source hash.

`--prepare-only` is still the original preparation flow and involves install, resource and platform checks; it is not a purely offline QASM syntax-check interface. This contract adds no new HTTP route or standalone validation command.

## 2. JSON fields

A complete minimal input is in [qasm.json](../../examples/circuit/qasm.json). Exactly one source must be chosen among `experiment`, `circuit_ir_v2`, `qsim`, `qsim_package` and `qasm`; when switching sources, remove the previous source object.

| Path | Type, required, default | Meaning |
|---|---|---|
| `schema` | Required string `sam.job.v2` | Outer job version |
| `job_id` | Required non-empty string | User task label; must not be treated as a Donau job ID |
| `qasm` | Required object | Standalone circuit source |
| `qasm.schema` | Required string `sam.qasm.v1` | Source version |
| `qasm.text` | Required string | Source text beginning with `OPENQASM 2.0;`, which may be preceded by whitespace, comments or a BOM |
| `qasm.topology` | Required object | The alternating tall/short column geometry currently supported by SAM |
| `qasm.topology.tall_height` | Integer, required, ≥2 | Number of qubits in a tall column; short columns have this value minus 1 |
| `qasm.topology.width` | Integer, required, ≥1 | Total number of columns |
| `qasm.topology.trim_rightmost_bottom` | Integer, required, ≥0 | Number of qubits trimmed from the bottom of the rightmost column; write 0 if none are trimmed |
| `qasm.site_order` | Optional integer array | `source qubit index → SAM site ID`; omitted means identity mapping |
| `qasm.measurement_policy` | Optional, default `reject` | `reject` or `defer-terminal`; see Section 5 |
| `qasm.u_convention` | Optional, default `qiskit` | `qiskit` or `paper-su2`; see Section 4 |
| `partition_program` | Required, existing contract | Candidate blocks per column; the backend selects usable layouts and the transition sequence |
| `execution.retention` | Required, existing contract | QASM does not contain χ or truncation precision; they come from this field |
| `measurement` | Optional, off by default in the original entry point | SAM's own measurement request, distinct from QASM `measure` |
| `output` | Optional, original entry-point rules | Run paths are bound by the trusted backend/controller |

The fields of `qasm` and its `topology` are closed sets; unknown keys are errors. All integers must be written as JSON integers, e.g. `3`; `3.0`, `"3"` and `true` cannot substitute for an integer. Omitting an optional field means using the default; `null` does not mean omitted.

Candidate block form: `schema="sam.partition_program.v1"`, `unit="columns"`, `selection="min-regroup-count"`, non-empty `candidate_layouts`. Each candidate has a unique non-empty `layout_id` and positive-integer `group_sizes` summing to the total number of columns. Precision example:

```json
"execution": {
  "retention": {
    "kind": "tolerance-with-cap",
    "maximum_bond_dimension": 10000,
    "truncation_tolerance": 1e-10
  },
  "mps_output": "final"
}
```

This is one example precision configuration; the χ cap does not guarantee a given fidelity or that it fits on any node. Other retention kinds, storage and measurement options continue to be validated under the general contract. Node count, rank count, working paths and so on are neither inferred from QASM nor written in `qasm`.

## 3. Geometry, indexing and A/B/C/D

Columns start at 0; even columns have height `h=tall_height`, odd columns have height `h−1`. Let `w=width`, `t=trim_rightmost_bottom`:

```text
N0 = ceil(w/2)*h + floor(w/2)*(h-1)
N  = N0 - t
0 <= t < h - ((w-1) mod 2)
N0 <= 1,000,000
```

The total number of qubits declared by all `qreg` must equal N, including qubits with no gates applied. SAM site IDs traverse the existing points "row first, then column", renumbering contiguously after removing trimmed points; they are not numbered contiguously by column, and adjacency cannot be judged merely by integers differing by 1.

For example, `h=3,w=3,t=0` corresponds to 8 points:

```text
          col0 col1 col2
row0       0    1    2
row1       3    4    5
row2       6    —    7
```

The physical edges in this example are A: `(0,1),(3,4)`; B: `(3,1),(6,4)`; C: `(1,2),(4,5)`; D: `(1,5),(4,7)`. The endpoint order is SAM's canonical order; the importer preserves the original QASM control/target semantics.

Multiple `qreg`s are concatenated in declaration order into a single source index sequence, ascending by index within each register. `site_order[i]` gives which SAM point the i-th source qubit maps to; the array must cover N points with no duplicates or out-of-range values. The [index mapping example](../../examples/circuit/qasm-site-order.json) swaps sources 0 and 1: `h q[0]; cx q[0],q[1];` actually acts on SAM sites 1 and 0.

QASM does not require users to label A/B/C/D. The importer generates execution layers following the original operation order and dependencies, and a different matching starts a new execution layer; no ABCD cycle is enforced. Every expanded two-qubit gate must connect a physical edge of the declared geometry. The backend additionally requires every execution layer to be accommodated by a candidate block layout; "syntactically valid" cannot substitute for this check. `barrier` is treated as a conservative global fusion boundary; the code may add identity padding or terminal carrier layers, so the number of compiled layers does not equal the number of source lines or quantum circuit cycles.

The [54-qubit layout example](../../examples/circuit/qasm-54-layout.json) uses the `(5,4)×6` geometry and `[5,2,5] ↔ [4,2,2,4]` candidate layouts, with a few illustrative gates covering A/B/C/D. It is for checking input and layout; it is not a complete 54-qubit, 20-cycle random circuit, nor a performance benchmark.

## 4. Supported QASM subset and phases

| Item | Current rule |
|---|---|
| File header | `OPENQASM 2.0;`, case-sensitive; QASM 3 not accepted |
| Registers | `qreg/creg`, declared before use; dimensions and qubit aliasing checked when broadcasting over registers |
| Primitives | `U(theta,phi,lambda)`, `CX` |
| Standard library | Only the embedded `qelib1.inc` is read; other include names are rejected and no server file is opened |
| Custom gates | Used after a `gate` declaration, with bounded, non-recursive expansion; the expansion must still satisfy physical connectivity |
| Parameters | Finite reals, `pi`, arithmetic, powers, parentheses, `sin/cos/tan/exp/ln/sqrt`; angles in radians |
| Comments, boundaries | `//` comments, whitespace and `barrier` |
| Non-unitary/control | `reset`, `if`, `opaque` rejected; measure rules in the next section |

The embedded qelib1 contains `u3,u2,u1,cx,id,x,y,z,h,s,sdg,t,tdg,rx,ry,rz,cz,cy,ch,ccx,crz,cu1,cu3`. Undeclared names are errors; e.g. if `swap` is needed, provide a valid `gate` definition yourself or expand it upstream. A multi-qubit macro being parseable does not mean its expanded circuit satisfies SAM's physical edges.

Under the default `qiskit`, the U primitive uses the following matrix (shown in the usual output-row, input-column layout):

```text
U = [[cos(theta/2),             -exp(i*lambda)*sin(theta/2)],
     [exp(i*phi)*sin(theta/2),   exp(i*(phi+lambda))*cos(theta/2)]]
```

`paper-su2` additionally multiplies by `exp[-i*(phi+lambda)/2]`. Standard gates are always expanded from the qelib1 macro definitions of the original paper supplied by the user; they are not replaced by name with another library's matrices, and global phases are not eliminated automatically. The phase convention is recorded in the receipt; keep it consistent when comparing complex amplitudes across tools. The byte SHA256 of the original qelib1 is `d5daa23fa05f73acd0a140ea0e0db587d80ecc47038776f133aeb20a926ae0e0`.

## 5. Terminal measurement and subsequent MPS measurement

`reject` is the default: any `measure` is rejected.

When the user explicitly sets `defer-terminal`, one group of Z-basis measurements at the end of the circuit is accepted, and the qubit-to-classical-bit mapping is saved. The output is still **the pure-state MPS before these measurements are performed**; this setting does not trigger sampling, collapse or classical register counts.

No quantum gate may appear after the first measure; barriers may remain. Measuring the same qubit twice, writing the same classical bit twice, mid-circuit measurement and conditional control are all rejected. Measuring only some qubits is allowed, as is writing classical bits out of index order.

The [terminal measurement example](../../examples/circuit/qasm-defer-terminal.json) declares `a[2]`, `b[6]`, `c[2]` and swaps the SAM indices of sources 0 and 1:

| Source measurement | Source index | SAM site ID | Classical target bit |
|---|---:|---:|---|
| `measure a[0] -> c[1]` | 0 | 1 | c[1] |
| `measure a[1] -> c[0]` | 1 | 0 | c[0] |

Afterwards, read the saved MPS through the existing standalone measurement entry point and set queries such as shots, seed or connected. The backend projects full SAM samples onto classical bits according to the receipt; if displaying as `c[1]c[0]` is chosen, this example takes SAM sample positions 1, 0. Native results do not produce this format automatically, and do not fabricate quantum measurement results for unmeasured classical bits. SAM connected rules are in the [measurement contract](CONNECTED-CORRELATORS.md), independent of `qasm.measurement_policy`.

## 6. Boundary between Schema and backend validation

Three JSON Schemas (Draft 2020-12) are delivered; relative `$ref`s are resolved against local files, with no need to access an online schema service:

1. [sam.qasm.v1.schema.json](../contracts/sam.qasm.v1.schema.json): the full shape of the QASM source fields.
2. [sam.job.v2.qasm-profile.schema.json](../contracts/sam.job.v2.qasm-profile.schema.json): incremental constraints for the outer QASM integration, checking source mutual exclusion, required outer fields and the shape of block fields; **not a complete general job Schema**. The full semantics of execution, measurement and output are still checked by the original SAM contract.
3. [sam.qasm_import.v1.schema.json](../contracts/sam.qasm_import.v1.schema.json): required fields of the backend import receipt that the platform may read; not submission input, and not a substitute for internal compilation-relationship validation.

A Schema `default` is documentation only and does not fill in values for the user. Standard JSON Schema may treat `3.0` as an integer, whereas SAM requires the JSON integer type. `maxLength` counts characters and cannot replace the UTF-8 byte limit. The Schema also does not understand the gates in the text, qreg counts, physical edges, index mappings or P/Q executability.

The complete external JSON is at most 16 MiB, and the source text itself at most 16 MiB; escaping and other fields take space, so a 16 MiB file is not guaranteed to be uploadable. The existing strict reader rejects duplicate keys, NaN/Inf and invalid numbers. Other compilation limits include:

| Limit | Maximum |
|---|---:|
| Total quantum/classical register bits (each) | 1,000,000 |
| Source tokens, cumulative expansion calls (each) | 1,000,000 |
| Cumulative output operation site entries and measurement records | 1,000,000 |
| Cumulative bytes of output tokens/classical register names | 16 MiB |
| Expression/gate expansion nesting depth (each) | 128 |
| Tokens per expression | 4,096 |
| Parameters/qubit formals per gate (each) | 1,024 |
| Cumulative budget of logical/transport records after import-stage padding | 1,000,000 |

These are ceilings for rejecting oversized input, not a guarantee that any input under the ceilings passes memory admission or actually runs.

## 7. Returned records and error handling

The import result is not another synchronous computation API. The original submission flow returns attempt information and saves the job ID in the original record; returning 0 or obtaining a job ID only means the corresponding preparation/submission stage succeeded. The platform determines later completion through the original Donau status mechanism.

The backend source manifest's `source_mode` is `embedded_qasm`, and its `qasm_import` object contains:

| Field | Purpose |
|---|---|
| `schema="sam.qasm_import.v1"` | Receipt type |
| `source.text_sha256` | SHA256 of the UTF-8 bytes of the complete JSON-decoded source text, including retained comments/line breaks/BOM; not the JSON file hash |
| `source.topology/site_order` | Geometry actually used, expanded index mapping |
| `source.u_convention/measurement_policy` | Default or explicit policy actually used |
| `source.terminal_measurements` | Source line, source index, SAM site, classical register and index |
| `source.state_semantics` | Fixed `before_terminal_measurements` |
| `source.source_operations` | Source call line/token of expanded operations, plus source and SAM sites; barriers may also appear |
| `resolved_fingerprint` | Identifier of the compiled logical circuit, a 16-character hexadecimal string |
| `lowering` | Original IR conversion receipt, preserving the relation between source gates and execution layers; the platform can treat it as a traceability attachment |

A receipt generated in practice is [terminal-import.json](../contracts/examples/terminal-import.json). It only proves the example went through local parsing/planning; it is not a cluster submission or scientific result. The plan additionally has `circuit_summary.num_sites/layer_count` for the controller to read; these are trusted values derived by the backend and users cannot use them as input parameters.

The `resolved_fingerprint` in this receipt and the two circuit fingerprints in lowering are all 16-character hexadecimal strings. The `job_fingerprint` in the outer source manifest is the original uint64 JSON number. JavaScript `Number` cannot represent every uint64 exactly; the backend should keep the original JSON or a lossless integer representation, and pages should treat them only as identifiers and do no arithmetic on them. SHA256 serves a different purpose from these identifiers and they are not interchangeable.

Current errors are exception/command stderr diagnostics; no new unified `{code,line,message}` error response protocol has been added. The platform keeps the full raw diagnostic and may attach a friendly explanation; do not turn the full English text of one message into a permanently compatible interface.

| Observable diagnostic feature | Meaning and handling |
|---|---|
| `OpenQASM line <n>:` | Syntax, gate, expression, include, measure or limit error; n is the source line; macro errors usually point to the call line |
| `QASM_SOURCE:` | Problem with source fields, policy, indexing or import budget; some missing required keys may be reported first by the JSON library |
| `QASM_SITE_COUNT` | Total qreg count differs from the topology site count |
| `QASM_NON_NEIGHBOR line=...` | Gate endpoints after mapping are not a valid physical edge |
| `requires exactly one circuit source` | Multiple sources submitted, or source missing |
| `not contained by any candidate` | A compiled layer cannot be accommodated by the given candidate blocks |
| `unknown field` | Undefined field; check spelling or remove UI metadata that does not belong in SAM input |

QASM carries no QSIM time labels, so consecutive different matchings usually start new layers; do not expect the QSIM error "ABCD mixed within the same time". On failure, keep the parameters and diagnostics, and avoid having the platform delete gates, insert SWAPs, renumber or change topology and then silently resubmit.

## 8. Backend acceptance checklist and version boundaries

- Confirm the install package includes this round's C++ parser and submission controller updates; an old package does not gain capabilities from new documentation.
- Use the four public JSON examples to check source, indexing, terminal measurement and the 54-qubit layout; use the counterexamples in the delivery materials to confirm item-by-item rejection.
- For inputs that pass the shape check but are semantically wrong, still call the real SAM parse/plan; keep the source-line hints.
- For deferred measure, display "pre-measurement MPS + pending measurement mapping"; submit subsequent sampling separately.
- Keep task parameters, source receipts, compiled layer counts and Donau records, distinguishing preparation, submission and completion states.

Computation v19.2 and measurement v27.3 are kept as parent baselines; this round's contract and examples are bound to the new feature freeze, see CURRENT.json and the freeze notes. Target-environment compilation, full installation and minimal-case acceptance are still to be performed. This round did not change SVD, MPS, parallel contraction kernels or resource policy.
