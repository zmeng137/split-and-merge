"""Apply explicit host exclusions without weakening resource admission."""
import copy
import re


def parse(value):
    if not value.strip():
        return ()
    hosts = [h for h in re.split(r'[\s,]+', value.strip()) if h]
    if not hosts or any(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', h) is None for h in hosts):
        raise ValueError('invalid excluded host list: use explicit hostnames, separated by commas or spaces')
    return tuple(sorted(set(hosts)))


def apply(snapshot, excluded, required):
    if not excluded:
        return snapshot
    result = copy.deepcopy(snapshot)
    blocked = set(excluded)
    # Preserve the scanner's eligibility and memory preference ordering.
    hosts = [h for h in result['candidate_hosts'] if h not in blocked]
    for row in result['nodes']:
        if row['host'] in blocked:
            row['candidate'] = False
            if 'excluded_by_user' not in row['reasons']:
                row['reasons'].append('excluded_by_user')
    enough = len(hosts) >= required
    result.update(excluded_hosts=list(excluded), candidates_found=len(hosts),
                  candidate_hosts=hosts, proposed_hosts=hosts[:required] if enough else [],
                  state='CANDIDATES_FOUND_NOT_RESERVED' if enough else 'WAITING_FOR_CANDIDATES')
    return result
