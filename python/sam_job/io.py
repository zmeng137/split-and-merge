"""Shared bounded I/O for the external controller."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess

LIMIT = 16 << 20


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value, name):
    require(type(value) is int and value > 0, name + " must be a positive integer")
    return value


def read_document(path):
    with Path(path).open('rb') as stream:
        data = stream.read(LIMIT + 1)
    require(len(data) <= LIMIT, "JSON exceeds 16 MiB")
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON key: " + key)
            result[key] = value
        return result
    def constant(value):
        raise ValueError("nonfinite JSON constant: " + value)
    def finite_float(value):
        number = float(value)
        require(math.isfinite(number), "nonfinite JSON number")
        return number
    value = json.loads(data.decode("utf-8-sig"), object_pairs_hook=pairs,
                       parse_constant=constant, parse_float=finite_float)
    require(isinstance(value, dict), "JSON root must be an object")
    return value, data


def read_json(path):
    return read_document(path)[0]


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def command(argv, *, timeout=120, env=None):
    try:
        result = subprocess.run([str(x) for x in argv], capture_output=True, text=True,
                                encoding="utf-8", errors="replace", timeout=timeout, env=env)
    except subprocess.TimeoutExpired as error:
        raise TimeoutError("command timed out: " + str(argv[0])) from error
    require(len(result.stdout.encode()) <= LIMIT and len(result.stderr.encode()) <= LIMIT,
            "command output exceeds bound")
    require(result.returncode == 0,
            "command failed: " + str(argv[0]) + "\n" + result.stderr[-12000:] + result.stdout[-4000:])
    return result.stdout
