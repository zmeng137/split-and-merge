"""Independent reader for native Zn final states and step checkpoints.

Checks every byte hash and logical block-cyclic element, then streams one charge
block at a time into E0/E1/E2 and canonical checks. Optional small-system vector
and independent full-spin Trotter reference. This is not a 7x8 fidelity oracle.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compact(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checked_file(root, name, size, sha):
    path = (root / name).resolve()
    require(path.is_relative_to(root.resolve()) and path.is_file(), "Missing or escaping payload path")
    require(path.stat().st_size == size, f"File size differs: {name}")
    require(digest(path) == sha, f"SHA-256 differs: {name}")
    return path


def orbit_basis(rows):
    """Construct independently from row translation, with no SAM basis import."""
    d, seen, orbits = 1 << rows, set(), []
    for word in range(d):
        if word in seen:
            continue
        words, current = [], word
        while current not in words:
            words.append(current)
            seen.add(current)
            current = ((current << 1) & (d-1)) | (current >> (rows-1))
        orbits.append({"representative": word, "period": len(words), "words": words})
    entries, sizes = [], []
    for charge in range(rows):
        count = 0
        for oi, orbit in enumerate(orbits):
            if charge * orbit["period"] % rows == 0:
                entries.append({"orbit": oi, "charge": charge, "multiplicity": count})
                count += 1
        sizes.append(count)
    unitary = np.zeros((d, d), complex)
    weights = np.zeros(d)
    for index, entry in enumerate(entries):
        orbit = orbits[entry["orbit"]]
        for t, word in enumerate(orbit["words"]):
            unitary[word, index] = np.exp(-2j*np.pi*entry["charge"]*t/rows) / math.sqrt(orbit["period"])
        weights[index] = rows - 2*bin(orbit["representative"]).count("1")
    return {"orbits": orbits, "entries": entries}, sizes, unitary, weights


class GroupPhysicalBasis:
    """Native group ordering reconstructed from single-column sectors and multiplicities."""
    def __init__(self, sizes, z, width):
        self.one=tuple(sizes)
        self.dim=sum(sizes)
        self.width=width
        self.single_z=z
        self.single_offsets=np.cumsum([0]+list(sizes))
        self.dims=[self.one]
        for _ in range(1,width):
            previous=self.dims[-1]
            self.dims.append(tuple(sum(previous[a]*sizes[(q-a)%len(sizes)] for a in range(len(sizes)))
                                   for q in range(len(sizes))))
        self._cache={}

    def physical(self, q, *, indices=False):
        """Return z weights or flattened single-column Fourier indices, first column fastest."""
        def table(w,charge):
            key=(w,charge,indices)
            if key in self._cache:
                return self._cache[key]
            begin,end=self.single_offsets[charge:charge+2]
            if w==1:
                data=np.arange(begin,end,dtype=np.int64) if indices else self.single_z[begin:end]
            else:
                data=np.empty(self.dims[w-1][charge],dtype=np.int64 if indices else float)
                at=0
                for prefix_charge in range(len(self.one)):
                    last_charge=(charge-prefix_charge)%len(self.one)
                    prefix=table(w-1,prefix_charge)
                    for last in range(self.single_offsets[last_charge],self.single_offsets[last_charge+1]):
                        offset=last*self.dim**(w-1) if indices else self.single_z[last]
                        data[at:at+len(prefix)]=prefix+offset
                        at+=len(prefix)
                require(at==len(data),"Grouped physical basis dimension differs")
            self._cache[key]=data
            return data
        return table(self.width,q)


class NativeZnState:
    def __init__(self, manifest_path):
        self.path = Path(manifest_path).resolve()
        self.root = self.path.parent
        manifest_bytes = self.path.read_bytes()
        self.doc = json.loads(manifest_bytes)
        d = self.doc
        checkpoint = d["schema"] == "sam.zn_mps.checkpoint.v2"
        grouped = d["schema"] == "sam.zn_mps.grouped_final_state.v1" or (checkpoint and "column_groups" in d["state"])
        require((checkpoint or grouped or d["schema"] == "sam.zn_mps.final_state.v1")
                and d["complete"] is True, "Unsupported or incomplete state")
        fields = {"state_metadata_sha256", "state_metadata_canonical_json", "shards", "payload_bytes", "complete"}
        if checkpoint:
            marker_path = self.root / "COMPLETE.json"
            require(marker_path.is_file() and not marker_path.is_symlink(), "Checkpoint COMPLETE marker missing")
            marker = json.loads(marker_path.read_bytes())
            require(marker == {"schema": "sam.zn_mps.checkpoint.complete.v2",
                               "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()},
                    "Checkpoint COMPLETE marker does not authenticate manifest")
            fields.update({"measurement_completed", "runtime_moments"})
            require(type(d["measurement_completed"]) is bool
                    and (isinstance(d["runtime_moments"], dict) if d["measurement_completed"] else d["runtime_moments"] is None),
                    "Checkpoint measurement status differs")
            boundary = d["state"]
            require(type(boundary["completed_steps"]) is int and boundary["completed_steps"] > 0
                    and type(boundary["completed_operation"]) is int and boundary["completed_operation"] > 0
                    and type(boundary["completed_evolution_operation"]) is int
                    and boundary["completed_evolution_operation"] + 1 == boundary["completed_operation"],
                    "Checkpoint evolution boundary differs")
        raw = d["state_metadata_canonical_json"].encode()
        require(hashlib.sha256(raw).hexdigest() == d["state_metadata_sha256"], "Common metadata SHA differs")
        common = {k: v for k, v in d.items() if k not in fields}
        require(json.loads(raw) == common, "Manifest differs from agreed common metadata")
        require(d["encoding"] == {"scalar": "complex128", "byte_order": "little", "components": ["real", "imag"],
                    "shard_order": "local_column_major_without_padding", "tensor_row": "left+dL*physical"}, "Unsupported tensor encoding")
        self.rows, self.columns = int(d["geometry"]["rows"]), int(d["geometry"]["columns"])
        require(3 <= self.rows <= 10 and self.columns >= 3, "Unsupported geometry")
        require(d["geometry"]["logical_site_mapping"] == "(column-1)*rows+row" and
                d["geometry"]["physical_boundaries"] == "periodic_both_axes" and d["geometry"]["mps_boundaries"] == "open", "Geometry convention differs")
        s = d["state"]
        require(s["lambda_storage"] == "absorbed_once_in_tensors" and s["physical_global_scale"] == [1, 0] and
                s["normalization"] == "stored_without_export_renormalization" and s["total_charge"] == 0, "Unsupported state scaling or charge")
        require(s["retained_weight_semantics"] == "diagnostic_only_never_fidelity_or_state_scale", "Ambiguous retained-weight semantics")
        require(math.isfinite(float(s["log_retained_weight_product"])), "Nonfinite retained-weight diagnostic")
        order=s["physical_column_order"]
        self.groups=s["column_groups"] if grouped else [[c] for c in order]
        require(isinstance(self.groups,list) and all(isinstance(g,list) and 1<=len(g)<=3 for g in self.groups)
                and all(type(c) is int for g in self.groups for c in g) and [c for g in self.groups for c in g]==order
                and sorted(order)==list(range(1,self.columns+1)) and type(s["center"]) is int and 0<=s["center"]<len(self.groups),
                "Invalid column groups, column order, or group center")
        table, self.physical_dims, self.unitary, self.z = orbit_basis(self.rows)
        b = d["basis"]
        require(b["schema"] == "sam.zn_orbit_fourier.v1" and b["rows"] == self.rows and b["dimension"] == 1 << self.rows,
                "Basis dimension/version differs")
        require(b["table"] == table and b["table_sha256"] == hashlib.sha256(compact(table)).hexdigest() and
                b["charge_sizes"] == self.physical_dims, "Independent orbit basis/table hash differs")
        require(b["row_bit_order"] == "row_r_is_bit_r_low_first" and b["translation"] == "row_r_to_r_plus_1_mod_rows" and
                b["fourier_coefficient"] == "exp(-2*pi*i*k*t/rows)/sqrt(period)" and b["translation_eigenvalue"] == "exp(+2*pi*i*k/rows)" and
                b["entry_order"] == "charge_then_ascending_orbit_representative", "Basis convention differs")
        self.bonds = d["bonds"]
        require(len(self.bonds) == len(self.groups)+1 and all(len(x) == self.rows and all(type(v) is int and v >= 0 for v in x) for x in self.bonds), "Invalid bond sectors")
        require(self.bonds[0] == self.bonds[-1] == [1]+[0]*(self.rows-1), "Boundary is not charge-zero singleton")
        require(len(d["sites"]) == len(self.groups), "Site count differs")
        self.group_bases={w:GroupPhysicalBasis(self.physical_dims,self.z,w) for w in set(map(len,self.groups))}
        self.blocks = {}
        for i, site in enumerate(d["sites"]):
            site_columns=site["columns"] if grouped else [site["column"]]
            require(site["site"] == i and site_columns==self.groups[i], "Site order differs")
            pd=self.group_bases[len(site_columns)].dims[-1]
            expected = [(ql, k, (ql+k) % self.rows) for ql in range(self.rows) for k in range(self.rows)
                        if self.bonds[i][ql] and pd[k] and self.bonds[i+1][(ql+k) % self.rows]]
            require([tuple(x["charges"]) for x in site["blocks"]] == expected, "Missing/extra/noncanonical charge block")
            for bi, block in enumerate(site["blocks"]):
                ql, k, qr = block["charges"]
                dims = [self.bonds[i][ql], pd[k], self.bonds[i+1][qr]]
                require(block["block"] == bi and block["dimensions"] == dims and block["global_shape"] == [dims[0]*dims[1], dims[2]] and
                        type(block["tile"]) is int and block["tile"] > 0, "Tensor block dimensions differ")
                self.blocks[i, bi] = block
        distribution = d["distribution"]
        self.grid = distribution["grid"]
        self.rank_order = distribution["rank_order"]
        self.size = distribution["communicator_size"]
        require(len(self.grid) == 2 and all(type(x) is int and x > 0 for x in self.grid) and math.prod(self.grid) == self.size and
                sorted(self.rank_order) == list(range(self.size)) and distribution["source_coordinates"] == [0,0], "Invalid block-cyclic distribution")
        require(len(d["shards"]) == self.size and [x["rank"] for x in d["shards"]] == list(range(self.size)), "Shard rank coverage differs")
        self.parts, payload_total = {key: [] for key in self.blocks}, 0
        slots = {rank: slot for slot, rank in enumerate(self.rank_order)}
        shard_schema = "sam.zn_mps.checkpoint.shard.v2" if checkpoint else "sam.zn_mps.final_state.shard.v1"
        for rank, receipt in enumerate(d["shards"]):
            shard_path = checked_file(self.root, receipt["path"], receipt["bytes"], receipt["sha256"])
            shard = json.loads(shard_path.read_text(encoding="utf-8"))
            require(shard["schema"] == shard_schema and shard["rank"] == rank and shard["grid"] == self.grid and
                    (checkpoint or shard["rank_order"] == self.rank_order)
                    and shard["state_metadata_sha256"] == d["state_metadata_sha256"], "Shard identity differs")
            slot = slots[rank]
            coords = [slot // self.grid[1], slot % self.grid[1]]
            require(shard["process_coordinates"] == coords, "Shard grid coordinate differs")
            payload = shard["payload"]
            payload_path = checked_file(shard_path.parent, payload["path"], payload["bytes"], payload["sha256"])
            require(payload["bytes"] == receipt["payload_bytes"], "Payload byte receipt differs")
            require([(v["site"], v["block"]) for v in shard["blocks"]] == list(self.blocks), "Shard does not describe every block exactly once")
            offset = 0
            for part in shard["blocks"]:
                key = (part["site"], part["block"])
                block = self.blocks[key]
                require(part["global_shape"] == block["global_shape"] and part["tile"] == block["tile"], "Shard block descriptor differs")
                m, n = block["global_shape"]; tile = block["tile"]
                rr = np.arange(m, dtype=np.int64); rr = rr[(rr//tile) % self.grid[0] == coords[0]]
                cc = np.arange(n, dtype=np.int64); cc = cc[(cc//tile) % self.grid[1] == coords[1]]
                count = len(rr)*len(cc)*16
                require(part["local_rows"] == len(rr) and part["local_columns"] == len(cc) and part["byte_offset"] == offset and
                        part["byte_count"] == count, "Local shard shape, padding or byte coverage differs")
                self.parts[key].append((payload_path, offset, rr, cc))
                offset += count
            require(offset == payload["bytes"], "Unaccounted payload bytes")
            payload_total += offset
        require(payload_total == d["payload_bytes"], "Global payload byte total differs")

    def block(self, key):
        shape = self.blocks[key]["global_shape"]
        matrix = np.zeros(shape, complex, order="F")
        covered = np.zeros(shape, np.uint8)
        for path, offset, rr, cc in self.parts[key]:
            if not len(rr) or not len(cc):
                continue
            ix = np.ix_(rr, cc)
            require(not np.any(covered[ix]), "Duplicate global tensor element")
            data = np.memmap(path, dtype="<c16", mode="r", offset=offset, shape=(len(rr)*len(cc),))
            matrix[ix] = data.reshape((len(rr), len(cc)), order="F")
            covered[ix] = 1
            del data
        require(np.all(covered == 1) and np.isfinite(matrix).all(), "Missing or nonfinite global tensor elements")
        return matrix

    def contract(self, reconstruct=False, max_qubits=22):
        n, cols = self.rows, self.columns
        require(not reconstruct or n*cols <= max_qubits, "Full state reconstruction exceeds explicit qubit limit")
        env = [[np.zeros((v,v), complex) for v in self.bonds[0]] for _ in range(3)]
        env[0][0][0,0] = 1
        canonical = []
        psi = np.ones(1, complex) if reconstruct else None
        for i, site in enumerate(self.doc["sites"]):
            width=len(self.groups[i])
            basis=self.group_bases[width]
            next_env = [[np.zeros((v,v), complex) for v in self.bonds[i+1]] for _ in range(3)]
            left_canonical = i < self.doc["state"]["center"]
            right_canonical = i > self.doc["state"]["center"]
            canon_dims = self.bonds[i+1] if left_canonical else self.bonds[i]
            gram = [np.zeros((v,v), complex) for v in canon_dims]
            if reconstruct:
                tensor = np.zeros((sum(self.bonds[i]), 1 << (n*width), sum(self.bonds[i+1])), complex)
                lo = np.cumsum([0]+self.bonds[i]); ro = np.cumsum([0]+self.bonds[i+1])
            for bi, desc in enumerate(site["blocks"]):
                ql, k, qr = desc["charges"]
                a = self.block((i,bi)).reshape(desc["dimensions"], order="F")
                zz=basis.physical(k)
                for p in range(a.shape[1]):
                    ap = a[:,p,:]; h = ap.conj().T; z = zz[p]
                    next_env[0][qr] += h @ env[0][ql] @ ap
                    next_env[1][qr] += h @ (env[1][ql]+z*env[0][ql]) @ ap
                    next_env[2][qr] += h @ (env[2][ql]+2*z*env[1][ql]+z*z*env[0][ql]) @ ap
                    if left_canonical: gram[qr] += h @ ap
                    if right_canonical: gram[ql] += ap @ h
                if reconstruct:
                    tensor[lo[ql]:lo[ql+1], basis.physical(k,indices=True), ro[qr]:ro[qr+1]] = a
            if left_canonical or right_canonical:
                residuals = [float(np.linalg.norm(g-np.eye(len(g))) / max(1, math.sqrt(len(g)))) for g in gram if len(g)]
                canonical.append({"site": i, "direction": "left" if left_canonical else "right", "maximum_relative_frobenius": max(residuals, default=0)})
            env = next_env
            if reconstruct:
                psi = np.tensordot(psi, tensor, axes=(-1,0))
                if width>1:
                    psi=psi.reshape(psi.shape[:-2]+(1<<n,)*width+(psi.shape[-1],),order="F")
        e = np.array([channel[0][0,0] for channel in env])
        require(np.isfinite(e).all() and e[0].real > 0, "Nonpositive or nonfinite contracted norm")
        scale = e[0].real*np.array([1, n*cols, (n*cols)**2])
        result = {"norm2": float(e[0].real), "mz": float(e[1].real/scale[1]), "mz2": float(e[2].real/scale[2]),
                  "imaginary_relative_residual": (np.abs(e.imag)/scale).tolist(), "canonical": canonical,
                  "maximum_canonical_residual": max((x["maximum_relative_frobenius"] for x in canonical), default=0)}
        if reconstruct:
            psi = psi[...,0]
            for axis in range(cols):
                psi = np.moveaxis(np.tensordot(self.unitary, psi, axes=(1,axis)), 0, axis)
            psi = psi.transpose([self.doc["state"]["physical_column_order"].index(c) for c in range(1,cols+1)]).ravel(order="F")
        return result, psi


def exact_trotter(spec, steps, max_qubits=22):
    """Independent spin-space RX/diagonal ZZ, no MPS or schedule implementation."""
    rows, columns = spec["grid"]["rows"], spec["grid"]["columns"]
    n = rows*columns
    require(n <= max_qubits, "ED exceeds explicit qubit limit")
    theta = spec["initial_state"].get("theta", 0.0)
    indices = np.arange(1 << n, dtype=np.uint64)
    counts = np.array([bin(int(x)).count("1") for x in indices])
    psi = (np.cos(theta/2)**(n-counts)*np.sin(theta/2)**counts).astype(complex)
    energy = np.zeros(len(indices), float)
    for c in range(columns):
        for r in range(rows):
            a = c*rows+r
            for b in (c*rows+(r+1)%rows, ((c+1)%columns)*rows+r):
                energy += 1 - 2*((indices >> a ^ indices >> b) & 1).astype(float)
    dt = spec["evolution"]["dt"]
    zz = np.exp(-1j*spec["hamiltonian"]["J"]*dt*energy)
    angle = spec["hamiltonian"]["h"]*dt
    def rx():
        for bit in range(n):
            view = psi.reshape(-1, 2, 1 << bit)
            low, high = view[:,0,:].copy(), view[:,1,:].copy()
            view[:,0,:] = np.cos(angle/2)*low-1j*np.sin(angle/2)*high
            view[:,1,:] = np.cos(angle/2)*high-1j*np.sin(angle/2)*low
    for _ in range(steps):
        rx(); psi *= zz; rx()
    return psi


def state_errors(actual, expected):
    a, b = actual/np.linalg.norm(actual), expected/np.linalg.norm(expected)
    overlap = np.vdot(b,a)
    aligned = a*(np.conj(overlap)/abs(overlap) if abs(overlap) else 1)
    return {"state_l2_phase_aligned": float(np.linalg.norm(aligned-b)),
            "true_infidelity": float(np.linalg.norm(a-overlap*b)**2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--save-state", type=Path)
    parser.add_argument("--ed-program", type=Path)
    parser.add_argument("--require-ed-match", action="store_true")
    parser.add_argument("--max-qubits", type=int, default=22)
    parser.add_argument("--tolerance", type=float, default=1e-10)
    args = parser.parse_args()
    if args.require_ed_match and args.ed_program is None:
        parser.error("--require-ed-match requires --ed-program")
    reader = NativeZnState(args.manifest)
    moments, state = reader.contract(bool(args.save_state or args.ed_program), args.max_qubits)
    report = {"schema": "sam.zn_state_independent_readback.v1", "manifest": str(args.manifest.resolve()),
              "manifest_sha256": digest(args.manifest), "status": "PASS", "moments": moments,
              "all_payload_hashes_and_global_elements_verified": True, "no_export_renormalization": True}
    require(max(moments["imaginary_relative_residual"]+[moments["maximum_canonical_residual"]]) <= args.tolerance,
            "Readback imaginary or canonical residual exceeds tolerance")
    runtime = reader.doc["runtime_moments"]
    if runtime is not None:
        report["runtime_errors"] = {k: abs(moments[k]-runtime[k]) for k in ("norm2", "mz", "mz2")}
        require(max(report["runtime_errors"].values()) <= args.tolerance, "Readback differs from runtime moments")
    if args.ed_program:
        program = json.loads(args.ed_program.read_text(encoding="utf-8"))
        spec = program.get("spec", program)
        expected = exact_trotter(spec, reader.doc["state"]["completed_steps"], args.max_qubits)
        report["exact_state_errors"] = state_errors(state, expected)
        if args.require_ed_match:
            require(report["exact_state_errors"]["state_l2_phase_aligned"] <= args.tolerance, "Readback state differs from independent ED")
    if args.save_state:
        np.save(args.save_state, state)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "moments": {k: moments[k] for k in ("norm2", "mz", "mz2")},
                      "maximum_canonical_residual": moments["maximum_canonical_residual"]}, indent=2))


if __name__ == "__main__":
    main()
