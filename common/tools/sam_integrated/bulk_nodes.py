"""Strict framing of multiple Donau long-format node records.

This parser does not choose a scheduler command. Query capability must be
confirmed separately. Complete queue membership is required, never inferred
from a truncated response or an old scan.
"""
import re
from tools.sam_auto import discovery
from tools.sam_donau_validation.resource_policy import valid_host_list

_START=re.compile(r'(?m)^[ \t]*nodeName[ \t]*:?[ \t]+([A-Za-z0-9][A-Za-z0-9_.-]*)[ \t]*\r?$')


def require_complete_fields(record,sections,host):
    # Presence and uniqueness are structural checks, independent of whether a
    # reported value is known or satisfies admission. A truncated last record
    # must invalidate the response rather than merely remove one candidate.
    for key in ('status','runningJobsCount','reservedCPU','reservedMEM','reservingJobId'):
        if not discovery._unique_field(record,key):
            raise ValueError('incomplete node detail: '+host+' '+key)
    required={'numaInfo':('architecture',),'nativeResources':('cpu','mem'),
        'loadResources':('cpuFree','memFree','memSched'),'osReservedResources':('cpu','mem')}
    for section,keys in required.items():
        for key in keys:
            values=[]
            for line in sections.get(section,[]):
                match=discovery._FIELD_RE.match(line)
                if match and match.group(1)==key:values.append(match.group(2).strip())
            if len(values)!=1 or not values[0]:
                raise ValueError('incomplete or duplicate node detail: '+host+' '+section+'.'+key)


def parse_details(text,expected_hosts):
    if not isinstance(text,str) or len(text.encode('utf-8'))>16<<20:
        raise ValueError('invalid or oversized bulk node response')
    if not text.endswith('\n'):raise ValueError('unterminated bulk node response')
    if not valid_host_list(expected_hosts):raise ValueError('invalid expected node identities')
    starts=list(_START.finditer(text))
    if not starts:raise ValueError('bulk response has no node detail records')
    hosts=[m.group(1) for m in starts]
    if not valid_host_list(hosts):raise ValueError('duplicate or invalid bulk node identities')
    missing=set(expected_hosts)-set(hosts)
    if missing:raise ValueError('bulk response missing %d required nodes: %s' %
        (len(missing),','.join(sorted(missing)[:12])))
    expected=set(expected_hosts);records={}
    for index,start in enumerate(starts):
        host=start.group(1)
        if host not in expected:continue
        end=starts[index+1].start() if index+1<len(starts) else len(text)
        record=text[start.start():end]
        if discovery._unique_field(record,'nodeName')!=host:
            raise ValueError('bulk node identity mismatch')
        sections=discovery._sections(record)
        if not {'nativeResources','loadResources','osReservedResources','numaInfo'}<=set(sections):
            raise ValueError('incomplete node detail: '+host)
        require_complete_fields(record,sections,host)
        # A down node may have unknown architecture/values. Preserve its record
        # for the ordinary admission parser to reject; never fail open for it.
        records[host]=record
    return records
