"""Prepare, authenticate and submit one immutable SAM attempt."""
import datetime
import json
import os
from pathlib import Path
import re
import shlex
import sys
import uuid
import time
from .io import command, positive, read_json, require, sha256, write_json
from .planning import match_resources
from .problem import job_kind, layer_count, normalize_job
from .scientific import FILES as SCIENTIFIC_FILES, prepare_scientific

SCHEMA = "sam.auto.attempt.v1"
FROZEN = ("user.json", "site.json", "discovery.json", "job.json", "deployment.json",
          "plan.json", "plan.json.job.json", "verified-resources.json",
          "planning-command.json", "sam-command.json", "launch.sh", "submit.sh", *SCIENTIFIC_FILES)


class PreparationUnavailable(ValueError):
    """Every candidate queue failed transient read-only discovery, before submission."""
    retryable = True


def controller_hashes():
    return {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))
            if not p.name.startswith("test_")}


def check_installation(root=None, *, required=False):
    root = Path(root) if root is not None else Path(__file__).resolve().parent.parent
    path = root / "installation.json"
    if not path.is_file():
        require(not required, "installation receipt missing; install the overlay first")
        return None
    receipt = read_json(path)
    require(receipt.get("schema") == "sam.auto.installation.v1", "invalid installation receipt")
    modules = {p.name: sha256(p) for p in (root / "sam_auto").glob("*.py")
               if not p.name.startswith("test_")}
    require(modules == receipt["source_files"], "installation controller files changed")
    require(sha256(root / "site.json") == receipt["site_sha256"] and
            sha256(root / "sam-submit") == receipt["launcher_sha256"], "installation site/launcher changed")
    return receipt


def load_package(package):
    package = Path(package).resolve(strict=True)
    sys.path.insert(0, str(package))
    try:
        from tools.sam_donau_output_ab import driver as ab
    except ModuleNotFoundError as error:
        raise ValueError('legacy attempt requires its original frozen full controller/package; direct-only package cannot reinterpret it') from error
    require(ab.ROOT.resolve() == package, "imported tools differ from selected package")
    return ab


def verify_installation(ab):
    build = ab.accepted.verify_build(ab.ROOT)
    dependencies = ab.accepted.package_dependencies(ab.ROOT, verified_build=build)
    identity = dict(source_commit=build["source_commit"],
                    dependencies=dependencies)
    installed = check_installation()
    if installed is not None:
        require(installed["package"] == str(ab.ROOT) and installed["package_identity"] == identity,
                "installation package identity changed")
    return identity


def validate_site_paths(site):
    """Only the local metadata needed to find the compiler and retain evidence."""
    require(site.get("schema") == "sam.auto.site.v1", "unsupported site schema")
    for key in ("package", "work_root"):
        require(isinstance(site.get(key), str) and Path(site[key]).is_absolute(), key + " must be absolute")


def validate_site(site):
    validate_site_paths(site)
    queues = site.get("queues")
    require(isinstance(queues, list) and queues and
            all(isinstance(q, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", q) and q not in (".", "..")
                for q in queues), "site queues must be simple queue names")
    require(len(set(queues)) == len(queues), "duplicate site queues")
    require(isinstance(site.get("account"), str) and
            re.fullmatch(r"[A-Za-z0-9_.-]+", site["account"]), "invalid scheduler account")
    positive(site.get("node_memory_cap_gib"), "node memory cap")
    if site.get("max_nodes_per_job") is not None:
        positive(site["max_nodes_per_job"], "per-job node cap")


def render_scripts(ab, attempt, resources, site, queue, submit_path):
    entry = Path(__file__).parent / "__main__.py"
    launch = "\n".join([
        "#!/bin/bash -l", "set -euo pipefail",
        'test -n "$CCS_JOB_ID"', 'test -n "$CCS_ALLOC_FILE"',
        'case "$(hostname)" in login*) echo "refusing login node" >&2; exit 1;; esac',
        'sam_submit_path=' + shlex.quote(submit_path),
        "source " + shlex.quote(str(ab.ROOT / "tools/lingsheng_probe/lib/site_env.sh")),
        "export PROBE_KML_BLAS_THREAD_TYPE=OMP",
        "load_lingsheng_site_env >" + shlex.quote(str(attempt / "environment.log")) + " 2>&1",
        'export PATH="$PATH:$sam_submit_path"',
        "exec python3 -B " + shlex.quote(str(entry)) + " --run " + shlex.quote(str(attempt)), ""])
    script = ab.scheduler.render(resources, str(attempt / "plan.json"),
        str(ab.ROOT / ab.campaign.BINARIES[0]), str(attempt / "launch.sh"),
        queue, site["account"], str(attempt / "submit.sh"), [])
    return launch, script


def prepare(user_path, site, runner=command, *, representation=None, factor_diagnostics=None):
    from .representation import selection, validate_job, NAME
    launch_options = selection(representation, factor_diagnostics)
    user = read_json(user_path)
    kind = job_kind(user)
    require(kind == "circuit" or launch_options is None, "swap input does not accept legacy representation flags")
    if kind == 'swap':
        from .swap_backend import prepare_direct
        return prepare_direct(user_path, site, runner)
    validate_site_paths(site)
    ab = load_package(site["package"])
    identity = verify_installation(ab)
    validate_job(user, launch_options)
    work_root = Path(site["work_root"]).resolve()
    require(not work_root.is_relative_to(ab.ROOT.resolve()), "attempts must be outside immutable package")
    work_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = work_root / (stamp + "-" + uuid.uuid4().hex[:12])
    root.mkdir()
    write_json(root / "user.json", user)
    write_json(root / "site.json", site)
    try:
        prepare_scientific(ab.ROOT / ab.campaign.BINARIES[0], user, root)
        validate_site(site)
    except Exception as error:
        write_json(root/'resource-rejected.json', {'error': str(error)})
        raise ValueError(str(error)+'; scientific planning evidence: '+str(root)) from error
    errors = []
    retryable_errors = []
    for queue in site["queues"]:
        calls = []
        def recording(argv):
            record = {"argv": list(argv)}
            calls.append(record)
            try:
                record["stdout"] = runner(argv)
                return record["stdout"]
            except Exception as error:
                record["error"] = str(error)
                raise
        try:
            snapshot, planned = match_resources(ab.ROOT / ab.campaign.BINARIES[0], user,
                                               site, queue, root, runner=recording)
        except (ValueError, OSError, TimeoutError) as error:
            errors.append(queue + ": " + str(error))
            retryable_errors.append(bool(getattr(error, "retryable", False)))
            write_json(root / (queue + "-rejected.json"), {"error": str(error)})
            continue
        finally:
            write_json(root / (queue + "-commands.json"), {"commands": calls})
        attempt = Path(planned["attempt"])
        resources = planned["resources"]
        if kind == "circuit":
            ab.native.validate_memory_contract(planned["job"], resources)
        for name, value in (("user.json", user), ("site.json", site), ("discovery.json", snapshot)):
            write_json(attempt / name, value)
        if launch_options is not None:
            write_json(attempt / NAME, launch_options)
        from .runtime import sam_command
        write_json(attempt / "sam-command.json", {"argv": sam_command(ab, attempt, resources)})
        submit_path = os.environ.get("PATH", "")
        launch, script = render_scripts(ab, attempt, resources, site, queue, submit_path)
        for name, value in (("launch.sh", launch), ("submit.sh", script)):
            with (attempt / name).open("x", encoding="utf-8", newline="\n") as stream:
                stream.write(value)
            command(["bash", "-n", str(attempt / name)])
        (attempt / "launch.sh").chmod(0o700)
        receipt = dict(schema=SCHEMA, package=str(ab.ROOT), attempt=str(attempt),
            queue=queue, submit_path=submit_path, **identity,
            layers=planned["layers"],
            files={name: sha256(attempt / name) for name in FROZEN +
                   ((NAME,) if launch_options is not None else ())},
            controller_files=controller_hashes())
        write_json(attempt / "attempt.json", receipt)
        write_json(root / "selected.json", {"attempt": str(attempt)})
        print("READY N=%d R=%d T=%d ranks/node=%d memory/node=%.0f GiB queue=%s capacity=%d" %
              (resources["required_nodes"], resources["world_ranks"], resources["threads_per_rank"],
               resources["ranks_per_node"], resources["request"]["budget"]["node_memory_bytes"] / (1 << 30),
               queue, snapshot["capacity_nodes"]))
        return attempt
    error_type = PreparationUnavailable if retryable_errors and all(retryable_errors) else ValueError
    raise error_type("no queue can admit the complete plan; evidence: %s\n%s" % (root, "\n".join(errors)))



def prepare_recorded(user_path, site, record, runner=command, *, representation=None, factor_diagnostics=None):
    """Reserve a stable pointer before planning, retaining failure evidence."""
    record = Path(record).absolute()
    require(not record.resolve().is_relative_to(Path(site['package']).resolve()),
            'preparation record must be outside immutable package')
    with record.open('x', encoding='utf-8', newline='\n') as stream:
        state = dict(schema='sam.auto.prepare.v1', status='failed')
        try:
            options = {} if representation is None and factor_diagnostics is None else dict(representation=representation, factor_diagnostics=factor_diagnostics)
            attempt = Path(prepare(user_path, site, runner=runner, **options)).resolve()
            state.update(status='ready', attempt=str(attempt),
                         receipt_sha256=sha256(attempt/'attempt.json'))
        except Exception as error:
            state['error'] = str(error)
            raise
        finally:
            json.dump(state, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
    return attempt


def recorded_attempt(record):
    """Resolve only a completed pointer bound to an unchanged attempt receipt."""
    record = Path(record)
    require(not record.is_symlink(), 'preparation record must be a regular file')
    value = read_json(record)
    require(value.get('schema') == 'sam.auto.prepare.v1' and value.get('status') == 'ready',
            'preparation record is not ready')
    name = value.get('attempt')
    require(isinstance(name, str) and Path(name).is_absolute(), 'invalid recorded attempt')
    attempt = Path(name)
    require(not attempt.is_symlink() and not (attempt/'attempt.json').is_symlink() and
            sha256(attempt/'attempt.json') == value.get('receipt_sha256'),
            'recorded attempt receipt changed')
    return attempt


def verify_attempt(attempt):
    from .swap_backend import is_direct_attempt, verify_direct_attempt
    if is_direct_attempt(attempt):
        return verify_direct_attempt(attempt)
    started = time.monotonic()
    attempt = Path(attempt).resolve(strict=True)
    receipt = read_json(attempt / "attempt.json")
    require(receipt.get("schema") == SCHEMA, "unsupported attempt schema")
    for name, digest in receipt["files"].items():
        require(Path(name).name == name and not (attempt / name).is_symlink() and
                sha256(attempt / name) == digest, "frozen file changed: " + name)
    from .representation import NAME, read_selection
    expected_files = set(FROZEN) | ({NAME} if NAME in receipt["files"] else set())
    require(set(receipt["files"] ) == expected_files, "frozen receipt is incomplete")
    require((attempt / NAME).exists() == (NAME in receipt["files"]), "launch options are not frozen by receipt")
    launch_options = read_selection(attempt)
    require(receipt["attempt"] == str(attempt), "attempt directory changed")
    require(receipt["controller_files"] == controller_hashes(), "submission controller changed")
    ab = load_package(receipt["package"])
    identity = verify_installation(ab)
    require(all(receipt[key] == value for key, value in identity.items()), "verified installation changed")
    resources = ab.native.resources_from_binary(attempt / "plan.json")
    require(resources == read_json(attempt / "verified-resources.json"), "resource plan changed")
    site = read_json(attempt / "site.json")
    validate_site(site)
    require(Path(site["package"]).resolve() == ab.ROOT.resolve(), "site package differs")
    job = read_json(attempt / "job.json")
    from .representation import validate_job
    validate_job(job, launch_options)
    kind = job_kind(job)
    require(kind == 'circuit', 'retired submission layout; prepare a fresh direct swap attempt')
    original = normalize_job(read_json(attempt / "user.json"), attempt)
    original["execution"]["scheduler_allocation_limit_bytes"] = resources["request"]["budget"]["node_memory_bytes"]
    require(original == job, "planned job differs from scientific input")
    plan = read_json(attempt / "plan.json")
    require(receipt["layers"] == layer_count(plan["job"], plan.get("circuit_summary")), "layer count changed")
    launch, script = render_scripts(ab, attempt, resources, site, receipt["queue"], receipt["submit_path"])
    require((attempt / "launch.sh").read_text(encoding="utf-8") == launch and
            (attempt / "submit.sh").read_text(encoding="utf-8") == script, "launch script differs")
    if kind == "circuit":
        ab.native.validate_memory_contract(job, resources)
    from .runtime import sam_command
    require(read_json(attempt / "sam-command.json")["argv"] ==
            sam_command(ab, attempt, resources), "SAM command changed")
    print('SAM_CONTROLLER_AUTH mode=%s full_validations=%d receipt_hits=%d seconds=%.9f' %
          ('full-validation', 1, 0, time.monotonic()-started), file=sys.stderr, flush=True)
    return ab, receipt, resources


def submit(attempt, runner=command):
    attempt = Path(attempt).resolve()
    verify_attempt(attempt)
    write_json(attempt / "submission-started.json", {"status": "submission_started"})
    try:
        output = runner(["dsub", "-s", str(attempt / "submit.sh")])
    except Exception as error:
        write_json(attempt / "submission.json",
                   {"status": "submission_failed_or_unknown", "error": str(error)})
        raise
    write_json(attempt / "submission.json", {"status": "submitted", "output": output})
    print(output.rstrip())


def failed_run_dispatch(attempt, error):
    """Publish an unreadable/rejected run receipt without selecting a backend."""
    attempt = Path(attempt).resolve()
    # Match direct run-once semantics; exclusive writes preserve prior evidence.
    write_json(attempt / 'run-started.json',
               dict(job_id=os.environ.get('CCS_JOB_ID'), status='run_started'))
    write_json(attempt / 'result.json',
               dict(schema='sam.auto-result.v1', status='failed', phase='dispatch',
                    memory_status='NOT_VERIFIED', error=str(error)))
    return 1


def run(attempt):
    from .swap_backend import is_direct_attempt
    try:
        direct = is_direct_attempt(attempt)
    except Exception as error:
        return failed_run_dispatch(attempt, error)
    if direct:
        from .swap_runtime import run_swap
        return run_swap(attempt)
    require(os.environ.get("CCS_JOB_ID") and os.environ.get("CCS_ALLOC_FILE"),
            "run requires a Donau allocation")
    attempt = Path(attempt).resolve()
    ab, receipt, resources = verify_attempt(attempt)
    write_json(attempt / "run-started.json", {"job_id": os.environ["CCS_JOB_ID"]})
    from . import runtime
    return runtime.run(ab, attempt, receipt, resources)


def report(attempt):
    attempt = Path(attempt).resolve()
    evidence = {"attempt": str(attempt)}
    for name in ("launch-options.json", "submission.json", "run-started.json", "result.json", "qualify.json", "sam.json"):
        if (attempt / name).is_file():
            evidence[name] = read_json(attempt / name)
    print(json.dumps(evidence, ensure_ascii=False, indent=2))
