"""Compile portable benchmark intentions into local, validated serving cases.

The catalog remains authoritative. Derived aliases are content-addressed and
published through ordinary admission, never written into the user's catalog.
A campaign ID identifies intent, not a claim that weights or hardware match.
"""
from __future__ import annotations

import fnmatch
import hashlib
import itertools
import json
import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .. import __version__

import yaml

if TYPE_CHECKING:
    from ..leasing.endpoints import ResolvedEndpoint

SCHEMA = 'infer-stack-benchmark-suite/1'
MAX_CASES = 256
LONG_CONTEXTS = [8192, 32768, 114688, 163840, 188416]
PHASES = ('fresh', 'exact-prefix', 'extended-prefix')


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def mapping(value, keys, label):
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise ValueError(f'{label} must be a mapping')
    if keys is not None and set(value) - set(keys):
        raise ValueError(f'{label} has unsupported fields: {sorted(set(value) - set(keys))}')
    return value


def read_suite(path):
    path = Path(path).expanduser()
    data = mapping(yaml.safe_load(path.read_text()),
                   {'schema', 'name', 'catalog', 'endpoints', 'workload', 'execution'}, 'suite')
    if data.get('schema') != SCHEMA or not isinstance(data.get('name'), str) or not data['name'].strip():
        raise ValueError(f'suite requires schema: {SCHEMA} and a name')
    if not isinstance(data.get('endpoints'), list) or not data['endpoints']:
        raise ValueError('suite endpoints must be a nonempty list')
    # Reject YAML dates, sets, non-finite numbers and other nonportable values.
    digest(data)
    return data


def parse_edits(items):
    edits = {}
    for item in items or []:
        key, sep, value = item.partition('=')
        if not sep or not key or key in edits:
            raise ValueError('expected distinct --set KEY=VALUE fields')
        edits[key] = yaml.safe_load(value)
    digest(edits)
    return edits


def expand_matrix(fixed, matrix):
    """Cartesian product with explicit match dependencies (not eval)."""
    fixed = mapping(fixed, None, 'set')
    matrix = mapping(matrix, None, 'matrix')
    if set(fixed) & set(matrix):
        raise ValueError('set and matrix must not assign the same field')
    axes, matches = {}, {}
    count = 1
    for key, values in matrix.items():
        if isinstance(values, dict) and set(values) == {'match'} and isinstance(values['match'], str):
            matches[key] = values['match']
        elif isinstance(values, list) and values:
            axes[key] = values
            count *= len(values)
            if count > MAX_CASES:
                raise ValueError(f'matrix exceeds {MAX_CASES} cases')
        else:
            raise ValueError('matrix axes must be nonempty lists or {match: FIELD}')
    seen = set()
    for values in itertools.product(*axes.values()):
        changes = {**fixed, **dict(zip(axes, values))}
        pending = dict(matches)
        while pending:
            ready = [k for k, source in pending.items() if source in changes]
            if not ready:
                raise ValueError('matrix match references an unknown field or a cycle')
            for key in ready:
                changes[key] = deepcopy(changes[pending.pop(key)])
        key = digest(changes)
        if key not in seen:
            seen.add(key)
            yield changes


def workload_options(options):
    """Normalize/validate one workload. CLI and YAML use the same vocabulary."""
    from .runner import DEFAULT_CONTEXTS
    defaults = {'contexts': list(DEFAULT_CONTEXTS), 'generation_tokens': 512, 'repeats': 1,
                'timeout': 1800, 'request_timeout': 300, 'effort': None,
                'modalities': ['text'], 'image_size': 512, 'image': None}
    options = {**defaults, **mapping(options, defaults, 'workload')}
    contexts = options['contexts']
    if not isinstance(contexts, list) or not contexts or any(type(x) is not int or x < 1 for x in contexts):
        raise ValueError('contexts must be a nonempty list of positive integers')
    options['contexts'] = list(dict.fromkeys(contexts))
    for key in ('generation_tokens', 'repeats'):
        value = options[key]
        if type(value) is not int or value < 1:
            raise ValueError(f'{key} must be a positive integer')
    for key in ('timeout', 'request_timeout'):
        value = options[key]
        if (type(value) is not int and type(value) is not float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f'{key} must be finite and positive')
    from ..leasing.reasoning import EFFORT_LEVELS
    if options['effort'] is not None and options['effort'] not in EFFORT_LEVELS:
        raise ValueError('effort must be a supported reasoning effort or null')
    if options['modalities'] not in (['text'], ['image'], ['text', 'image']):
        raise ValueError('modalities must be [text], [image], or [text, image]')
    if type(options['image_size']) is not int or not 32 <= options['image_size'] <= 2048:
        raise ValueError('image_size must be between 32 and 2048')
    if options['image'] is not None and (not isinstance(options['image'], str) or 'image' not in options['modalities']):
        raise ValueError('image requires an image workload and a local file path')
    return options


def make_image(options, base=Path('.')):
    from ..vision import ImageInput, solid_color
    if 'image' not in options['modalities']:
        return None
    if options['image'] is not None:
        return ImageInput.load(base / Path(options['image']).expanduser())
    return solid_color('blue', size=options['image_size'])


def _write_field(entry, path, value):
    parts = path.split('.')
    if not all(parts):
        raise ValueError('empty component in override field')
    node = entry
    for part in parts[:-1]:
        node = node.setdefault(part, {})
        if not isinstance(node, dict):
            raise ValueError(f'override {path!r} crosses a non-mapping field')
    node[parts[-1]] = deepcopy(value)


def derive(fragment, name, changes, *, portable):
    """Use the regular catalog resolver, including derived compatibility keys."""
    from ..leasing.catalog import Catalog
    from ..leasing.launch import OPENAI_SERVER_ENGINES
    from ..vision import projector_edit

    fragment = deepcopy(fragment)
    entry = fragment['endpoints'].pop(name)
    if 'external' in entry or Catalog.from_dict({**fragment, 'endpoints': {name: entry}}).resolve_endpoint(name).engine not in OPENAI_SERVER_ENGINES:
        raise ValueError('derived benchmarks require a managed OpenAI-compatible endpoint')
    model = fragment['models'][entry['model']]
    # GPU index labels are local, not part of a portable experiment. Other
    # placement constraints (VRAM floor, etc.) are preserved.
    if portable:
        for field in ('placement', 'runtime'):
            if field in entry:
                entry[field].pop('gpu_indices', None)
    projector = changes.get('vision.projector', ...)
    cpu = changes.get('vision.cpu', False)
    if type(cpu) is not bool or ('vision.cpu' in changes and projector is ...):
        raise ValueError('vision.cpu requires vision.projector')
    if projector is not ... and 'supports_vision' in changes:
        raise ValueError('vision.projector sets supports_vision itself')
    for key, value in changes.items():
        if key.startswith(('runtime.', 'placement.')) or key in {'supports_vision', 'reasoning_efforts', 'max_output_tokens'}:
            _write_field(entry, key, value)
        elif key in {'model.source', 'model.revision', 'model.quantization', 'model.dtype'}:
            _write_field(model, key.split('.', 1)[1], value)
        elif key not in {'vision.projector', 'vision.cpu'}:
            raise ValueError(f'unsupported benchmark override field {key!r}')
    if projector is not ...:
        entry = projector_edit(entry, projector, cpu=cpu)
    # Do not attach to an existing deployment with a different capacity or
    # another client's traffic. Avoid aliases/served names of the base model.
    entry.pop('public_name', None)
    entry.pop('served_name', None)
    entry['sharing'] = 'dedicated'
    identity = digest({'model': model, 'endpoint': entry, 'profile': name})
    alias = 'bench-' + identity[:24]
    entry['served_name'] = alias
    fragment['endpoints'][alias] = entry
    catalog = Catalog.from_dict(fragment)
    return catalog.resolve_endpoint(alias), fragment


def fragment_for(catalog, name):
    from ..leasing.profile import catalog_sources
    for source in catalog_sources(catalog):
        if name in (source.get('endpoints') or {}):
            entry = source['endpoints'][name]
            model = entry.get('model')
            fragment = {'endpoints': {name: entry}, 'models': {}}
            if model in (source.get('models') or {}):
                fragment['models'][model] = source['models'][model]
            host = entry.get('host')
            if host in (source.get('runtime_hosts') or {}):
                fragment['runtime_hosts'] = {host: source['runtime_hosts'][host]}
            return deepcopy(fragment)
    raise ValueError(f'no source definition for {name!r}')


def _select_names(catalog, registry, selectors):
    expanded = []
    local = set(catalog.endpoints) if catalog is not None else set()
    for pattern in selectors:
        if any(c in pattern for c in '*?['):
            # Preserve historical glob semantics: local catalog first, then
            # registry fallback when there are no local matches.
            matches = sorted(fnmatch.filter(local, pattern) or fnmatch.filter(registry, pattern))
            if not matches:
                raise ValueError(f'no endpoint matches {pattern!r}')
            expanded.extend(matches)
        elif catalog is not None and pattern in catalog.bundles:
            expanded.extend(catalog.expand([pattern]))
        else:
            expanded.append(pattern)
    return list(dict.fromkeys(expanded))


@dataclass
class Case:
    profile: str
    case_id: str
    endpoint: ResolvedEndpoint
    fragment: dict | None
    changes: dict
    resolved_id: str

    def public(self):
        from ..leasing.provenance import endpoint_provenance
        return {'profile': self.profile, 'case_id': self.case_id, 'endpoint': self.endpoint.alias,
                'resolved_id': self.resolved_id, 'override_digest': digest(self.changes),
                'overrides': public_edits(self.changes),
                'provenance': endpoint_provenance(self.endpoint),
                'resolved_options': resolved_options(self.endpoint)}


# A conservative export projection, not generic secret detection. Arbitrary
# env/command/mount values are represented by digests, never exported verbatim.
_PUBLIC_FIELDS = {'runtime.max_model_len', 'runtime.gpu_memory_utilization',
                  'runtime.tensor_parallel_size', 'runtime.pipeline_parallel_size',
                  'runtime.data_parallel_size', 'runtime.max_num_seqs',
                  'runtime.env.LLAMA_ARG_CACHE_TYPE_K', 'runtime.env.LLAMA_ARG_CACHE_TYPE_V',
                  'runtime.env.LLAMA_ARG_FLASH_ATTN', 'placement.min_vram_gib',
                  'placement.gpu_indices', 'supports_vision', 'vision.cpu', 'max_output_tokens'}


def public_edits(changes):
    out = {}
    for key, value in changes.items():
        safe = False
        if key in _PUBLIC_FIELDS:
            if type(value) in (int, float, bool) or value is None:
                safe = True
            elif key == 'placement.gpu_indices' and isinstance(value, list) and all(type(i) is int for i in value):
                safe = True
            elif key.startswith('runtime.env.') and value in ('f16', 'f32', 'bf16', 'q8_0', 'q4_0', 'q4_1', 'q5_0', 'q5_1', 'iq4_nl', 'on', 'off', 'auto'):
                safe = True
        # These narrowly typed llama.cpp knobs identify experimental cases.
        # Do not expose unrestricted environment values or command strings.
        if key == 'runtime.env.LLAMA_ARG_SPLIT_MODE':
            safe = isinstance(value, str) and value in ('none', 'layer', 'row', 'tensor')
        elif key == 'runtime.env.LLAMA_ARG_TENSOR_SPLIT':
            import re
            safe = isinstance(value, str) and bool(re.fullmatch(r'[0-9]{1,4}(?:,[0-9]{1,4}){1,15}', value))
        elif key == 'runtime.env.LLAMA_ARG_FIT':
            safe = isinstance(value, str) and value in ('on', 'off')
        elif key == 'runtime.env.LLAMA_ARG_N_GPU_LAYERS':
            safe = isinstance(value, str) and value in ('all', 'auto')
        # Do not even publish arbitrary dotted env key names.
        if safe:
            out[key] = value
    return out


def resolved_options(endpoint):
    """Useful public serving knobs, not a second serialization of launch state."""
    if not endpoint.managed:
        return {}
    req = endpoint.to_request()
    rt = req.spec.get('runtime') or {}
    env = rt.get('env') or {}
    placement = req.spec.get('placement') or {}
    fields = {f'runtime.{k}': v for k, v in rt.items() if k != 'env'}
    fields.update({f'runtime.env.{k}': v for k, v in env.items()})
    fields.update({f'placement.{k}': v for k, v in placement.items()})
    fields['supports_vision'] = req.served.get('supports_vision')
    out = public_edits(fields)
    # Include revision-pinned public Hugging Face artifact URLs, without
    # arbitrary command strings, filesystem paths or signed query parameters.
    import re
    command = rt.get('command') or []
    for flag in ('--model-url', '--mmproj-url'):
        for i, arg in enumerate(command):
            value = (command[i + 1] if arg == flag and i + 1 < len(command)
                     else arg[len(flag) + 1:] if isinstance(arg, str) and arg.startswith(flag + '=') else None)
            if isinstance(value, str) and re.fullmatch(r'https://huggingface\.co/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/resolve/[0-9a-fA-F]{40}/[A-Za-z0-9_./-]+', value):
                out[flag] = value
    return out


def compile_cases(catalog, inventory, entries, *, campaign_id, portable=False, reserve_display_gpu=False):
    from ..leasing.discovery import discovery_catalog, endpoint_fragment, registry_endpoint_names
    from ..leasing.catalog import Catalog
    registry = registry_endpoint_names()
    discovered = None
    cases = {}
    for item in entries:
        item = {'profile': item} if isinstance(item, str) else mapping(item, {'profile', 'set', 'matrix'}, 'endpoint entry')
        name = item.get('profile')
        if not isinstance(name, str) or not name:
            raise ValueError('endpoint entry needs a profile')
        for profile in _select_names(catalog, registry, [name]):
            for changes in expand_matrix(item.get('set', {}), item.get('matrix', {})):
                case_id = digest({'campaign': campaign_id, 'profile': profile, 'set': changes})
                if case_id in cases:
                    continue
                if len(cases) >= MAX_CASES:
                    raise ValueError(f'suite exceeds {MAX_CASES} cases')
                local = catalog is not None and profile in catalog.endpoints
                if local and not changes and not portable:
                    endpoint = catalog.resolve_endpoint(profile)
                    fragment = None
                else:
                    if local:
                        source = fragment_for(catalog, profile)
                    else:
                        if profile not in registry:
                            raise ValueError(f'unknown endpoint {profile!r}; supply an inline catalog or use catalog endpoint list')
                        if discovered is None:
                            discovered = discovery_catalog(inventory, include_unfitting=True,
                                                           reserve_display_gpu=reserve_display_gpu)
                        source = endpoint_fragment(discovered, profile)
                    # A missing registry alias can be run without prior import.
                    # Keep its name when no overrides are requested outside a suite.
                    if not changes and not portable:
                        endpoint, fragment = Catalog.from_dict(source).resolve_endpoint(profile), source
                    else:
                        endpoint, fragment = derive(source, profile, changes, portable=portable)
                cases[case_id] = Case(profile, case_id, endpoint, fragment, changes, endpoint.semantic_key())
    return list(cases.values())


def scope(host, inventory, allowed_gpus=None, skip_display=False):
    """Resume only on the same identified machine and same selected GPU pool."""
    from ..hardware import available_gpu_indices
    allowed = set(available_gpu_indices(inventory, skip_display))
    if allowed_gpus is not None:
        allowed &= set(allowed_gpus)
    devices = sorted(({'index': g['index'], 'uuid': g.get('uuid'), 'name': g.get('name'),
                       'memory_gib': g.get('memory_gib'), 'compute_cap': g.get('compute_cap')}
                      for g in inventory.get('gpus', []) if g['index'] in allowed), key=lambda g: g['index'])
    ident = {'machine_id_hash': host.get('machine_id_hash'), 'devices': devices}
    # Unknown hardware identity must never count as a completed local case.
    return (digest(ident) if ident['machine_id_hash'] and devices and all(g['uuid'] for g in devices) else None), devices


def resume_records(records, metadata):
    """Return the complete evidence of a matching successful attempt, or []."""
    if metadata['scope_id'] is None:
        return []
    keys = ('campaign_id', 'case_id', 'resolved_id', 'scope_id')
    candidates = [r for r in records if r.get('kind') == 'case' and r.get('status') == 'ok'
                  and r.get('infer_stack_version') == __version__
                  and all(r.get(k) == metadata[k] for k in keys)]
    for row in sorted(candidates, key=lambda r: r.get('timestamp', ''), reverse=True):
        attempt = [r for r in records if r.get('attempt_id') == row.get('attempt_id')]
        # Never infer completion from an isolated status or reuse marker.
        if case_status(attempt, 0) == 'ok':
            return attempt
    return []


def case_status(records, failures):
    trials = [r for r in records if r.get('kind') == 'trial']
    if any(r.get('status') == 'failed' for r in records):
        return 'failed'
    if not trials and any(r.get('kind') == 'endpoint' and r.get('status') == 'skipped' for r in records):
        return 'skipped'
    if failures:
        return 'failed'
    released = any(r.get('kind') == 'release' and r.get('status') == 'ok' for r in records)
    planned = next((r for r in records if r.get('kind') == 'case' and r.get('status') == 'planned'), None)
    if not planned or not released:
        return 'skipped' if any(r.get('status') == 'skipped' for r in records) else 'failed'
    opts = planned['workload_options']
    # Every feasible target/repeat/modality needs all three phases, not just
    # one successful request. A recorded fresh skip represents all phases.
    indexed = {(r.get('vision_mode') or ('vision' if opts['modalities'] == ['image'] else 'text'),
                r['target_context'], r['repeat'], r['phase']): r['status'] for r in trials}
    for modality, target, repeat in itertools.product(opts['modalities'], opts['contexts'], range(opts['repeats'])):
        mode = 'vision' if modality == 'image' else 'text'
        if indexed.get((mode, target, repeat, 'fresh')) == 'skipped':
            continue
        if any(indexed.get((mode, target, repeat, phase)) != 'ok' for phase in PHASES):
            return 'failed'
    # A comparison must have at least one successful target in each mode.
    for modality in opts['modalities']:
        mode = 'vision' if modality == 'image' else 'text'
        if not any(k[0] == mode and status == 'ok' for k, status in indexed.items()):
            return 'skipped'
    return 'ok'


def coverage(records):
    """Coverage per intended case and host/GPU scope; retain retry counts."""
    groups = {}
    for row in records:
        if row.get('kind') != 'case':
            continue
        host = row.get('host', {})
        host_id = host.get('machine_id_hash') or ('unidentified:' + row['run_id'])
        key = (row['campaign_id'], row['case_id'], host_id, row.get('scope_id') or row['run_id'])
        group = groups.setdefault(key, {'campaign_id': key[0], 'case_id': key[1],
                                        'host': host.get('hostname'), 'scope_id': key[3],
                                        'profile': row.get('profile'), 'overrides': row.get('overrides', {}),
                                        'name': row.get('campaign_name'),
                                        'devices': row.get('scope_devices', []), 'events': []})
        group['events'].append(row)
    result = []
    for group in groups.values():
        events = sorted(group.pop('events'), key=lambda r: (r.get('timestamp', ''), r['id']))
        finished = [r for r in events if r['status'] != 'planned']
        latest = events[-1]['status']
        group['status'] = {'planned': 'outstanding', 'running': 'running-or-interrupted'}.get(latest, latest)
        group['attempts'] = len({r['attempt_id'] for r in finished if r['status'] != 'reused'})
        group['successful_attempts'] = len({r['attempt_id'] for r in finished if r['status'] == 'ok'})
        group['resolved_ids'] = sorted({r['resolved_id'] for r in events})
        group['endpoints'] = sorted({r['endpoint'] for r in events})
        result.append(group)
    return sorted(result, key=lambda r: (r['campaign_id'], r['case_id'], str(r['host']), r['scope_id']))


def placement_preview(case, inventory, *, allowed_gpus=None, skip_display=False):
    """Reuse the ordinary placer with an otherwise empty host. Not a live
    admission prediction: residents, measured weight floors and runtime health
    remain the controller's responsibility.
    """
    from ..leasing.models import Deployment, DeploymentState
    from ..leasing.placement import plan_placement
    if not case.endpoint.managed:
        return {'compatible': False, 'reason': 'requires a managed endpoint'}
    req = case.endpoint.to_request()
    deployment = Deployment('benchmark-preview', req.compat_key, req.engine, req.sharing,
                            req.capacity, req.spec, {req.endpoint: req.served},
                            DeploymentState.LIVE, 0, 0)
    result = plan_placement([deployment], inventory, allowed_gpus=allowed_gpus,
                            skip_display=skip_display)
    return {'compatible': result.ok,
            'assigned_gpu_indices': result.assignments.get(deployment.id),
            'reason': 'declared placement cannot fit selected hardware' if not result.ok else None,
            'warnings': len(result.warnings)}
