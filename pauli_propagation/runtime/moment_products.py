"""Validate observable coverage and aggregate moments at authenticated physical times."""
from operator_artifact_metadata import require
from timeline_plan import _validate_plan, aggregate_targets


def validate_moment_scope(timeline, scope='full_register'):
    require(scope in ('full_register', 'selected_sites'), 'invalid moment scope')
    query_plan, targets = _validate_plan(timeline)
    require(scope != 'full_register' or query_plan['full_register'],
            'full-register moments require all sites; subset development must explicitly opt in')
    singles = [q for q in query_plan['queries'] if q['kind'] == 'Z']
    pairs = [q for q in query_plan['queries'] if q['kind'] == 'ZZ']
    n = len(query_plan['sites'])
    require(sum(q['multiplicity'] for q in singles) == n and
            sum(q['multiplicity'] for q in pairs) == n*(n-1)//2,
            'moment contribution coverage differs')
    return dict(scope=scope, full_register=query_plan['full_register'],
                register_sites=query_plan['rows']*query_plan['columns'],
                covered_singles_per_depth=n, covered_pairs_per_depth=n*(n-1)//2,
                diagonal_identity_terms_per_depth=n,
                representative_singles_per_depth=len(singles),
                representative_pairs_per_depth=len(pairs),
                depths=[t['depth'] for t in targets],
                logical_queries=len(query_plan['queries'])*len(targets))


def require_ordinary_scope(timeline):
    require(timeline['query_plan']['full_register'],
            'ordinary measurements cover the full register; selected-site moments require saved-state measurement')


def matched_saved_moments(timeline, records, source, tolerance):
    require(source.source_step == source.operator_source_step == timeline['source_step'] and
            source.source_operation == source.operator_source_operation == timeline['source_operation'] and
            source.operator_program_sha256 == timeline['program_sha256'],
            'restored state and physical operator window differ')
    rows = aggregate_targets(timeline, records, source.norm2, imaginary_tolerance=tolerance)
    for row in rows:
        row.update(physical_target_step=row['target_step'], method='reverse_mpo', matched_time=True,
                   measurement_scope='saved_state_matched',
                   scope='full-register moments' if row['full_register'] else 'selected-site moments')
    return rows


def saved_moments(timeline, records, norm, state_step, tolerance):
    """Aggregate all requested terms without asserting a matched physical time.

    The original operator window identity is kept separate from the actual
    saved MPS step. Physical trajectory output remains a distinct product.
    """
    require(type(state_step) is int and state_step >= 0, 'invalid saved source step')
    products = aggregate_targets(timeline, records, norm, imaginary_tolerance=tolerance)
    for product in products:
        product['operator_source_step'] = product.pop('source_step')
        product['operator_target_step'] = product.pop('target_step')
        product.update(source_step=state_step, physical_target_step=None,
                       matched_time=False, measurement_scope='saved_state_performance',
                       scope='full-register moments' if product['full_register'] else 'selected-site moments')
    return products
