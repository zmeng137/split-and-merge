"""Seal a complete reverse operator pool without allocating measurement ranks.

The returned authority is consumed unchanged by live_workflow's saved-state path.
This optional staging entry shares the production compiler, admission and workers.
"""
from pathlib import Path
import time

from moment_products import validate_moment_scope
from operator_artifact_metadata import integer, MAX_FILE, require
from preparation_pool import _pin, _put, _wire, controller_placement, controller_room, run_preparation
from preparation_windows import compile_preparation, load_preparation_timeline, matched_source_step


def execute(spec, output, *, retained_bytes):
    started=time.monotonic()
    placement=controller_placement(dict(spec,teams=spec['preparation']['teams']),retained_bytes)
    timeline_cap=integer(spec['timeline_bytes'],1,MAX_FILE,'timeline metadata')
    compiler_cap=integer(spec['compiler_bytes'],1,MAX_FILE,'compiler metadata')
    require(timeline_cap+compiler_cap<=controller_room(placement),'preparation metadata exceeds controller room')
    timeline,order=load_preparation_timeline(spec['program'],spec['program_sha256'],spec['reverse_depth'],
        spec.get('sites'),metadata_limit_bytes=timeline_cap,use_translation=spec.get('use_translation',False),
        with_source_order=True,source_step=matched_source_step(spec))
    coverage=validate_moment_scope(timeline,spec.get('moment_scope','full_register'))
    plan=compile_preparation(timeline,order,metadata_limit_bytes=compiler_cap)
    # The timeline is not needed by the worker pool; release it before its finite
    # plan/message admission. Keep only the small explicit coverage receipt.
    del timeline
    placement['controller_retained_bytes']+=65536+256*len(_wire(coverage))
    output=Path(output).absolute();output.mkdir(parents=True,exist_ok=False)
    _put(output/'coverage.json',_wire(coverage))
    root=output/'preparation'
    terminal=run_preparation(plan,placement,root,deadline=spec['deadline'])
    require(terminal['status']=='SEALED' and terminal['terminal_published'] and not terminal['missing'] and
        len(terminal['ready'])==coverage['logical_queries'] and
        set(terminal['settled'])==set(terminal['expected_owners']) and
        all(code==0 for code in terminal['exit_codes'].values()),'complete preparation did not seal')
    result=dict(status='PASS',measurement_scope='operator_preparation_only',coverage=coverage,
        expected_owners=len(plan['work_units']),elapsed_seconds=time.monotonic()-started,
        preparation_seconds=terminal['wall_s'],preparation_team_seconds=terminal['team_times'],
        sealed_preparation=dict(root=str(root),plan_sha256=plan['sha256'],authority=dict(
            expected_sha256=_pin((root/'EXPECTED.json').read_bytes()),
            terminal_sha256=_pin((root/'terminal.json').read_bytes()))))
    _put(output/'result.json',_wire(result))
    return result
