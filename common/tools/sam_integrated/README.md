# Integrated v13.1 production delivery

Repair of frozen v13: ordered parent-subset SVD qualification; bounded native checkpoint recovery with one reader/verifier per chunk. Existing v13 directed measurement communication and rectangular resource planning are retained. The next measurement optimization is deferred.

Run `start.sh CONTROLLER_DIRECTORY --circuit-only q_hpcapp`. One 54-site, 20-layer, chi=3000 circuit uses the v13 seed, gates and tolerance. Measurements remain Sz(0), Sx(0)Sy(0), the all-zero bitstring probability and 10 random samples. This explicit smoke case is not an all-site benchmark. NORM is reused evidence.

Freeze the final resident generation once. Background workers write rank-local native payloads and chunk hashes while the main thread measures that snapshot. MPI stays on the main thread. Join the writer and finish publication before reporting success. Circuit-only mode starts no disk recovery process and does not delete the new MPS.

Saved SAMNCP1 recovery supports later measurement and overlap with a different target world size. Each authenticated chunk is read/hashed once; bounded routing installs provisional target shards. All integrity and coverage checks must pass before formal state escapes. Existing SAMDPC2 disk recovery and circuit continuation remain available. SAMNCP1 is a normalized final-state format, not an intermediate circuit continuation checkpoint.

C++ planning uses live queue capacity for N/R/T and memory. With previous offline assumptions chi=3000 uses N104/R832 with world T32; the new submission receipt is authoritative. This repair changes a shared transport/recovery interface, so affected consumers must rebuild and relink. Shared cache timestamps and generated dependencies preserve incremental builds; running jobs retain immutable binaries.

The package hashes production members and records its v13 parent. No development tests, canaries or fixtures are uploaded. Use watch.py separately; Ctrl+C stops viewing only. collect.py produces sam-v13.1-result-*.tar.gz without MPS payloads. Manual reruns create fresh attempts; there is no automatic resubmission.

Local verification does not establish remote BiSheng compilation, scheduler acceptance, completed science, cluster speed or cgroup memory peaks. Each needs its own remote evidence.
