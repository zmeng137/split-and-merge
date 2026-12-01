"""Delete only this attempt's new checkpoint after the independent overlap passes."""
import math
from pathlib import Path
from tools.sam_auto.io import require, write_json


def delete_new_checkpoint(attempt, checkpoint, reference, overlap):
    attempt = Path(attempt).resolve(strict=True)
    checkpoint, reference = Path(checkpoint), Path(reference)
    require(not checkpoint.is_symlink(), 'new checkpoint cannot be a symlink')
    checkpoint, reference = checkpoint.resolve(strict=True), reference.resolve(strict=True)
    require(checkpoint.parent == attempt / 'checkpoints' and
            checkpoint.name in ('FINAL.native', 'FINAL.samdpc2'), 'cleanup target is outside new final checkpoint')
    require(checkpoint != reference and not reference.is_relative_to(checkpoint), 'cannot delete old reference')
    require(overlap.get('schema') == 'sam.checkpoint_overlap.v1' and overlap.get('pass') is True,
            'overlap did not pass')
    error = overlap.get('error')
    require(type(error) in (int, float) and math.isfinite(error) and -1e-13 < error < 1e-13,
            'normalized overlap error does not satisfy strict tolerance')
    require(Path(overlap['left_checkpoint']).resolve() == checkpoint and
            Path(overlap['right_checkpoint']).resolve() == reference, 'overlap checkpoint identity differs')
    files = sorted(checkpoint.rglob('*')) if checkpoint.is_dir() else [checkpoint]
    require(all(not p.is_symlink() and p.resolve().is_relative_to(checkpoint) for p in files),
            'checkpoint contains a linked or escaped path')
    inventory = [dict(path=p.relative_to(checkpoint).as_posix() if p != checkpoint else p.name,
                      bytes=p.stat().st_size) for p in files if p.is_file()]
    write_json(attempt / 'checkpoint-cleanup-planned.json', dict(
        schema='sam.integrated.cleanup.v1', checkpoint=str(checkpoint), reference=str(reference),
        status='planned', overlap=overlap, inventory=inventory))
    for path in reversed(files):
        if path.is_dir(): path.rmdir()
        else: path.unlink()
    if checkpoint.is_dir(): checkpoint.rmdir()
    require(not checkpoint.exists() and reference.exists(), 'cleanup survivor verification failed')
    result = dict(schema='sam.integrated.cleanup.v1', status='deleted', checkpoint=str(checkpoint),
                  reference=str(reference), removed_files=[r['path'] for r in inventory],
                  removed_bytes=sum(r['bytes'] for r in inventory), reference_preserved=True)
    write_json(attempt / 'checkpoint-cleanup.json', result)
    return result
