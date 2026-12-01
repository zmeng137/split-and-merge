"""Plan-derived manifest names, matching live C++ group binding."""
import math


def manifest_names(resources):
    def positive(value):
        if type(value) is not int or value <= 0:
            raise ValueError('invalid qualification resource count')
        return value

    world = positive(resources['world_ranks'])
    threads = positive(resources['threads_per_rank'])

    def default_grid(count):
        rows = math.isqrt(count)
        while count % rows:
            rows -= 1
        return rows, count // rows

    world_grid = default_grid(world)
    groups = {(tuple(range(world)), world_grid)}
    native = resources.get('request', {}).get('native_resident_memory', {})
    packed_gates = native.get('version') == 2 and native.get('packed_frame_elements', 0) > 0

    def ranks_of(values):
        if (not isinstance(values, list) or not values
                or any(type(rank) is not int or rank < 0 or rank >= world for rank in values)
                or len(set(values)) != len(values)):
            raise ValueError('invalid qualification membership')
        return tuple(values)

    def add_group(task, *, core=False, parent=None):
        ranks = ranks_of(task['ranks'])
        count = positive(task['threads'])
        if count > threads or (not core and count != threads):
            raise ValueError('qualification threads differ from frozen launch')
        grid = positive(task['process_rows']), positive(task['process_cols'])
        if grid[0] * grid[1] != len(ranks):
            raise ValueError('qualification grid differs from ranks')
        # Core density may be lower than the parent's ranks per node. Match
        # the C++ binding: an ordered parent subset, not necessarily a prefix.
        if core and (tuple(sorted(ranks)) != ranks or not set(ranks).issubset(parent)
                     or positive(task['tile']) > 2147483647):
            raise ValueError('core qualification ordered subset or tile differs')
        groups.add((ranks, grid))
        return ranks

    for stage in resources['stages']:
        for task in stage['tasks']:
            parent = add_group(task)
            core = task.get('core_svd')
            if core and core.get('ranks'):
                add_group(core, core=True, parent=parent)

    def add_pool(values):
        ranks = ranks_of(sorted(set(values)))
        if not any(member == ranks for member, _ in groups):
            groups.add((ranks, default_grid(len(ranks))))
        if packed_gates:
            groups.add((ranks, (1, len(ranks))))

    storage = {}
    for item in resources.get('mps_slices', []):
        storage.setdefault((item['candidate'], item['block_id']), []).append(item['rank'])
    for ranks in storage.values():
        add_pool(ranks)
    for owner in resources.get('resident_owners', []):
        if positive(owner['threads']) != threads:
            raise ValueError('owner qualification threads differ')
        if native.get('version') == 2:
            ranks = ranks_of(owner['ranks'])
            grid = positive(owner['process_rows']), positive(owner['process_cols'])
            if grid[0] * grid[1] != len(ranks):
                raise ValueError('owner qualification grid differs from ranks')
            groups.add((ranks, grid))
        add_pool(owner['ranks'])

    geometries = {(len(ranks), *grid) for ranks, grid in groups}
    geometries.discard((world, *world_grid))
    return ['world.json'] + [f'group-R{count}-grid{rows}x{columns}.json'
                             for count, rows, columns in sorted(geometries)]
