#!/usr/bin/env python3
"""Safely package a QSIM circuit and its static qubit-order attachment."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import unicodedata
import zipfile


MEMBER_LIMIT = 16 * 1024 * 1024
TOTAL_LIMIT = 32 * 1024 * 1024
SOURCE_KEYS = ("circuit_ir_v2", "experiment", "qsim", "qsim_package", "qasm")


class PackageError(Exception):
    pass


def safe_relative_name(raw):
    if not raw or chr(92) in raw or raw.startswith("/"):
        raise PackageError(f"unsafe member name: {raw!r}")
    raw_parts = raw.split("/")
    if any(part in ("", ".", "..") for part in raw_parts):
        raise PackageError(f"unsafe member name: {raw!r}")
    for part in raw_parts:
        if ":" in part or any(unicodedata.category(char) == "Cc" for char in part):
            raise PackageError(f"unsafe member name: {raw!r}")
        if len(part.encode("utf-8")) > 255:
            raise PackageError(f"unsafe member name exceeds 255 UTF-8 bytes: {raw!r}")
    path = PurePosixPath(raw)
    if path.is_absolute() or path.as_posix() != raw:
        raise PackageError(f"unsafe member name: {raw!r}")
    return path


def normalize_circuit(value):
    path = safe_relative_name(value)
    if path.suffix:
        if path.suffix != ".qsim":
            raise PackageError("--circuit must be a relative .qsim path or stem")
        path = path.with_suffix("")
    return path.as_posix()


def checked_decode(data, name):
    if len(data) > MEMBER_LIMIT:
        raise PackageError(f"{name} exceeds the 16 MiB member limit")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PackageError(f"{name} is not valid UTF-8: {exc}") from exc


class DirectorySource:
    def __init__(self, root):
        self.root = root
        if not root.is_dir():
            raise PackageError(f"input is neither a directory nor a ZIP: {root}")
        self.root_resolved = root.resolve()

    def checked_path(self, name):
        path = self.root.joinpath(*safe_relative_name(name).parts)
        try:
            resolved = path.resolve()
            resolved.relative_to(self.root_resolved)
        except (OSError, ValueError) as exc:
            raise PackageError(f"selected file resolves outside input directory: {name}") from exc
        relative = path.relative_to(self.root)
        current = self.root
        for part in relative.parts[:-1]:
            current = current / part
            if current.is_symlink():
                raise PackageError(f"selected file has a symlink parent: {name}")
        return path

    def qsim_names(self):
        names = []
        for path in self.root.rglob("*.qsim"):
            if path.suffix != ".qsim":
                continue
            if path.is_symlink():
                names.append(path.relative_to(self.root).as_posix())
            elif path.is_file():
                names.append(path.relative_to(self.root).as_posix())
        return sorted(names)

    def exists(self, name):
        path = self.checked_path(name)
        return path.exists() or path.is_symlink()

    def read(self, name, remaining):
        path = self.checked_path(name)
        if path.is_symlink():
            raise PackageError(f"selected file is a symlink: {name}")
        if not path.is_file():
            raise PackageError(f"missing selected file: {name}")
        size = path.stat().st_size
        if size > MEMBER_LIMIT:
            raise PackageError(f"{name} exceeds the 16 MiB member limit")
        if size > remaining:
            raise PackageError("selected members exceed the 32 MiB combined limit")
        with path.open("rb") as handle:
            data = handle.read(min(MEMBER_LIMIT, remaining) + 1)
        if len(data) > MEMBER_LIMIT:
            raise PackageError(f"{name} exceeds the 16 MiB member limit")
        if len(data) > remaining:
            raise PackageError("selected members exceed the 32 MiB combined limit")
        return data


class ZipSource:
    def __init__(self, path):
        self.archive = None
        try:
            self.archive = zipfile.ZipFile(path, "r")
            self.members = {}
            for info in self.archive.infolist():
                raw_name = info.orig_filename
                checked_name = raw_name.rstrip("/") if info.is_dir() else raw_name
                safe_relative_name(checked_name)
                if info.filename != raw_name:
                    raise PackageError(f"ambiguous normalized ZIP member name: {raw_name!r}")
                if raw_name in self.members:
                    raise PackageError(f"duplicate ZIP member: {raw_name}")
                self.members[raw_name] = info
        except PackageError:
            if self.archive is not None:
                self.archive.close()
            raise
        except (OSError, EOFError, RuntimeError, zipfile.BadZipFile) as exc:
            if self.archive is not None:
                self.archive.close()
            raise PackageError(f"cannot open ZIP: {exc}") from exc

    def qsim_names(self):
        return sorted(name for name, info in self.members.items() if not info.is_dir() and PurePosixPath(name).suffix == ".qsim")

    def exists(self, name):
        info = self.members.get(name)
        return info is not None and not info.is_dir()

    def read(self, name, remaining):
        info = self.members.get(name)
        if info is None or info.is_dir():
            raise PackageError(f"missing selected file: {name}")
        mode = info.external_attr >> 16
        if stat.S_ISLNK(mode):
            raise PackageError(f"selected ZIP member is a symlink: {name}")
        if info.file_size > MEMBER_LIMIT:
            raise PackageError(f"{name} exceeds the 16 MiB member limit")
        if info.file_size > remaining:
            raise PackageError("selected members exceed the 32 MiB combined limit")
        try:
            with self.archive.open(info, "r") as handle:
                data = handle.read(min(MEMBER_LIMIT, remaining) + 1)
        except (OSError, EOFError, RuntimeError, zipfile.BadZipFile) as exc:
            raise PackageError(f"cannot read ZIP member {name}: {exc}") from exc
        if len(data) > MEMBER_LIMIT:
            raise PackageError(f"{name} exceeds the 16 MiB member limit")
        if len(data) > remaining:
            raise PackageError("selected members exceed the 32 MiB combined limit")
        return data

    def close(self):
        self.archive.close()


def choose_stem(source, requested):
    candidates = source.qsim_names()
    if requested is not None:
        stem = normalize_circuit(requested)
        qsim = stem + ".qsim"
        if qsim not in candidates:
            raise PackageError(f"selected circuit not found: {qsim}")
    else:
        if not candidates:
            raise PackageError("no .qsim circuit found")
        if len(candidates) != 1:
            raise PackageError("multiple .qsim circuits found; select one with --circuit")
        qsim = candidates[0]
        stem = PurePosixPath(qsim).with_suffix("").as_posix()
    py_name = stem + ".py"
    if not source.exists(py_name):
        raise PackageError(f"matching .py file is required: {py_name}")
    qasm_name = stem + ".qasm"
    return qsim, py_name, qasm_name if source.exists(qasm_name) else None


def build_source(source, selected, topology):
    qsim_name, py_name, qasm_name = selected
    names = [qsim_name, py_name] + ([qasm_name] if qasm_name else [])
    blobs = []
    total = 0
    for name in names:
        blob = source.read(name, TOTAL_LIMIT - total)
        total += len(blob)
        if total > TOTAL_LIMIT:
            raise PackageError("selected members exceed the 32 MiB combined limit")
        blobs.append(blob)
    texts = [checked_decode(blob, name) for blob, name in zip(blobs, names)]
    result = {
        "schema": "sam.qsim_package.v1",
        "topology": topology,
        "qsim": {"name": PurePosixPath(qsim_name).name, "text": texts[0]},
        "qubit_order": {"name": PurePosixPath(py_name).name, "text": texts[1]},
    }
    if qasm_name:
        result["qasm"] = {"name": PurePosixPath(qasm_name).name, "text": texts[2]}
    return result


def load_template(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PackageError(f"malformed job template: {exc}") from exc
    if not isinstance(value, dict) or value.get("schema") != "sam.job.v2":
        raise PackageError("job template must use schema sam.job.v2")
    return value


def rebase_value(value, old_parent, new_parent):
    if not isinstance(value, str) or not value or os.path.isabs(value):
        return value
    target = os.path.normpath(os.path.join(str(old_parent), value))
    try:
        rebased = os.path.relpath(target, str(new_parent))
    except ValueError:
        rebased = target
    return rebased.replace(os.sep, "/")


def insert_into_template(template, package, template_path, output_path):
    for key in SOURCE_KEYS:
        template.pop(key, None)
    template["qsim_package"] = package
    old_parent = template_path.resolve().parent
    new_parent = output_path.resolve().parent
    if old_parent != new_parent:
        execution = template.get("execution")
        if isinstance(execution, dict):
            for key in ("checkpoint_root", "platform_validation"):
                if key in execution:
                    execution[key] = rebase_value(execution[key], old_parent, new_parent)
        output = template.get("output")
        if isinstance(output, dict) and "root" in output:
            output["root"] = rebase_value(output["root"], old_parent, new_parent)
    return template


def validate_topology(args):
    if args.tall_height <= 0 or args.width <= 0:
        raise PackageError("--tall-height and --width must be positive")
    if args.trim_rightmost_bottom < 0 or args.trim_rightmost_bottom >= args.tall_height:
        raise PackageError("--trim-rightmost-bottom must be at least zero and less than tall height")
    return {
        "tall_height": args.tall_height,
        "width": args.width,
        "trim_rightmost_bottom": args.trim_rightmost_bottom,
    }


def write_exclusive(path, value, forbidden):
    resolved = path.resolve()
    if resolved in forbidden:
        raise PackageError("output must not overwrite an input source or job template")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    except FileExistsError as exc:
        raise PackageError(f"output already exists: {path}") from exc
    except OSError as exc:
        raise PackageError(f"cannot create output: {exc}") from exc


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="package directory or ZIP")
    parser.add_argument("--circuit", help="relative .qsim path or stem; required when ambiguous")
    parser.add_argument("--tall-height", type=int, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--trim-rightmost-bottom", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--job-template", type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    source = None
    try:
        topology = validate_topology(args)
        input_path = args.input.resolve()
        if args.input.is_dir():
            source = DirectorySource(args.input)
        elif args.input.is_file() and zipfile.is_zipfile(args.input):
            source = ZipSource(args.input)
        else:
            raise PackageError(f"input is neither a directory nor a ZIP: {args.input}")
        selected = choose_stem(source, args.circuit)
        package = build_source(source, selected, topology)
        value = package
        forbidden = {input_path}
        if args.input.is_dir():
            forbidden.update((args.input.joinpath(*PurePosixPath(name).parts)).resolve() for name in selected if name)
        if args.job_template:
            value = insert_into_template(load_template(args.job_template), package, args.job_template, args.output)
            forbidden.add(args.job_template.resolve())
        write_exclusive(args.output, value, forbidden)
        print("Packaged QSIM text and qubit order; no semantic backend validation was performed.", file=sys.stderr)
        if "qasm" in package:
            print("QASM was included as an opaque attachment and was not validated.", file=sys.stderr)
        return 0
    except PackageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        if isinstance(source, ZipSource):
            source.close()


if __name__ == "__main__":
    raise SystemExit(main())
