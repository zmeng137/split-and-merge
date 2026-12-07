"""Compile scientific geometry before entering any platform resource adapter."""
import copy
from pathlib import Path

from .io import command, positive, read_json, require, write_json
from .problem import job_kind, normalize_job

FILES = ('scientific-job.json', 'scientific-plan.json', 'scientific-command.json')


def prepare_scientific(binary, user, directory, *, runner=command):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    kind = job_kind(user)
    job = copy.deepcopy(user) if kind == 'swap' else normalize_job(user, directory)
    write_json(directory/'scientific-job.json', job)
    argv = [str(binary), 'science-plan', '--job', str(directory/'scientific-job.json'),
            '--output', str(directory/'scientific-plan.json')]
    write_json(directory/'scientific-command.json', {'argv': argv})
    try:
        output = runner(argv, timeout=None)
        (directory/'scientific.log').write_text(output, encoding='utf-8')
        return read_scientific(directory, kind)
    except Exception as error:
        write_json(directory/'scientific-failed.json', {'error': str(error)})
        raise


def read_scientific(directory, kind):
    report = read_json(Path(directory)/'scientific-plan.json')
    require(report.get('schema') == 'sam.scientific_plan.v1' and
            report.get('job_kind') == kind, 'invalid scientific workload report')
    positive(report.get('num_sites'), 'scientific site count')
    return report


def freeze_scientific(source, destination):
    """Preserve the exact pre-discovery evidence in the selected attempt."""
    for name in FILES:
        with (Path(destination)/name).open('xb') as stream:
            stream.write((Path(source)/name).read_bytes())
