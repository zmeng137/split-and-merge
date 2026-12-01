# File Input and Connected Measurement Development Validation

Date: 2026-09-28. This page records local validation during feature development; the implementation was later confirmed by the user and included in the `sam-input-connected-20260928` source freeze, see the [freeze notes](FREEZE.md). The freeze stage did not change runtime source, and SHA256 re-checks confirm the implementation matches these tests. Computation v19.2 and measurement v27.3 are kept as parent baselines; the new features need recompilation and repackaging and are not yet deployed.

## Implemented

- A standalone OpenQASM 2.0 text parser, controlled qelib1, user gate expansion, parameter expressions, index mapping, execution layer generation and source receipts. `qasm` is mutually exclusive with the four existing sources.
- Integrated the existing QSIM and QSIM file package parsing; both text entry points share the physical edge and A/B/C/D checks and reuse the original P/Q planning, IR and execution kernels. The controller layer count for file circuits is taken from the backend compilation result.
- Both measurement entry points support `connected: true`: AB, A and B queries are reused, normalized by the state norm and subtracted; original query identifiers and order, same-site operator order and the original parallel contraction kernel are kept.
- Final aggregation and cross-process checks of standalone measurement now also recognize connected values, so that aggregation does not mistakenly take the raw AB when the underlying computation is correct. Old raw contraction values/fingerprints are kept, and connected results have their own explicit fields and fingerprints.

Input and output details are in the [circuit file contract](CIRCUIT-FILE-INPUTS.md) and the [connected contract](CONNECTED-CORRELATORS.md).

## Local evidence

| Check | Result and scope |
|---|---|
| Standalone QASM parser | Strict GCC/C++17 compile, 8 groups, 200 assertions passed; covers phases, broadcasting, custom gates, syntax rejection and cumulative expansion limits |
| Original paper source files | 8 QASM files from the user-provided tar: 4 parse under explicit defer-terminal; 4 are explicitly rejected at the source line for unsupported if; this does not mean they all satisfy SAM topology |
| QASM job contract and state comparison | 3,096 checks passed: actual job parsing, documentation examples, exact small-state complex amplitudes, gate direction, index mapping, barrier, four matchings, P/Q rejection, source mutual exclusion and canonical JSON round-trip |
| QASM formal integration contract | 20 actual backend integration cases passed (5 accepted, 15 rejected), including canonical JSON round-trip; 3 Draft 2020-12 Schemas, 5 measured source receipts and 4 public JSON examples validated |
| QSIM compatibility | 11,793 existing regressions passed, including in-package index mapping, source fingerprints and error localization |
| Python input and source assembly | 5 controller/packaging regressions passed; byte-level verification of both assembled trees, production dependency closure and Python 3.9 syntax checks passed; example and schema JSON fields checked |
| Input integration compilation | Under the local Linux MPI toolchain, job contract, product service and job plan JSON of both overlays, 6 items in total, passed strict syntax compilation |
| Connected contract/numerics | Actual C++ contract and Python input validation passed; product states, Bell states and complex unnormalized states, serial and parallel batched contraction match an independent dense reference |
| Connected final results | 5 aggregation regressions passed, covering the previously reproduced wrong raw values, NaN, missing/duplicate queries and cross-process inconsistency; re-review found no remaining issues |
| Local MPI measurement | Standalone measurement program passed strict compilation; 48 combinations passed: 1/2 processes, product/Bell states, verified/in-situ contracted norm, single/batch/parallel, shared-rank0/per-rank; actual result and campaign/suite aggregation checked |

Independent review raised and fixed: cumulative barrier output bypassing the cap, QSIM templates leaving a residual QASM source, connected aggregation mistakenly taking AB, and connected cross-process checks being missed. Testing also found and fixed a problem where the QASM receipt's canonical JSON round-trip fingerprint changed because of the original input key order. Re-review was completed after regressions passed.

Detailed development tests and logs are kept outside the publication repository: `tools/sam_input_development/` and `reports/sam-input-development-20260928/` in the project root. Reports include `contract-green.json`, `qsim-regression.json`, `input-linux-syntax.json`, `input-artifacts.json`, and numerical, build, MPI and review-fix evidence under `qasm-parser/` and `connected/`.

## Validation boundaries

This round did not compile, install, submit or measure performance on Lingsheng; QASM input validation used the actual compiled IR and an independent small-state reference, without rerunning the full circuit main program. MPI measurement validation used local synthetic checkpoints and does not represent acceptance in the Kunpeng/KML target environment, nor does it prove new performance improvements.

Local Clang strict checks are blocked by deprecated-literal-operator warnings from the existing third_party/json.hpp; the old Stage7 test sources also have range-loop-construct warnings under GCC strict warnings. This round did not modify third-party or historical tests to relax the checks; the related failure logs are kept separately, and these historical full suites cannot be claimed to pass. Strict GCC checks of the affected production modules and this round's independent numerical tests passed.

Full deployment still requires recompiling following the original flow, generating the install manifest and receipt, and minimal-case acceptance in the target environment. Development objects and executables were cleaned up according to an explicit list, while logs and source files are kept; the cleanup record is in the report directory above.

## 2026-09-29 PR review fixes

20 new QASM expression rejection cases first reproduced a quoted `pi` being wrongly accepted, then validated the token type fix. The standalone parser now passes 8 groups, 220 assertions; the actual QASM job/IR/small-state comparison of 3,096 items and the QSIM regression of 11,793 items pass again. Connected and numerical kernels unchanged. The logs for this round are outside the publication repository at `reports/sam-input-development-20260928/pr-contract-fixed.json`, `pr-qsim-fixed.json` and `qasm-parser/pr-quoted-expression-{red,green}.log`. The old freeze manifest and old package represent the traceable pre-fix snapshot; the current manifest has been updated separately.
