"""Tests for the `infer-stack catalog …` editor and `help tree`."""

from __future__ import annotations

import pytest
import yaml

from infer_stack.cli.commands_catalog import (
    BundleAddCLI,
    CatalogInitCLI,
    CatalogSuggestCLI,
    EndpointAddCLI,
    EndpointEditCLI,
    EndpointRmCLI,
    HostAddCLI,
    ModelAddCLI,
)
from infer_stack.leasing import Catalog


def cat_path(tmp_path):
    return str(tmp_path / 'catalog.yaml')


def _opts(tmp_path):
    return ['--catalog', cat_path(tmp_path)]


def test_init_creates_sections(tmp_path):
    CatalogInitCLI.main(argv=_opts(tmp_path))
    data = yaml.safe_load((tmp_path / 'catalog.yaml').read_text())
    assert set(data) >= {'models'}
    # an empty catalog still parses
    Catalog.load(cat_path(tmp_path))


def test_add_model_endpoint_roundtrips_and_validates(tmp_path):
    ModelAddCLI.main(argv=['smol17b', '--source', 'hf://org/SmolLM2',
                           *_opts(tmp_path)])
    EndpointAddCLI.main(argv=[
        'chat', '--engine', 'vllm', '--model', 'smol17b',
        '--max-model-len', '8192', '--gpu-mem', '0.4',
        '--extra-args=--dtype=half --enforce-eager', '--reclaim', 'keep-warm',
        *_opts(tmp_path),
    ])
    cat = Catalog.load(cat_path(tmp_path))
    ep = cat.endpoints['chat']
    assert ep.model == 'smol17b'
    assert ep.runtime['max_model_len'] == 8192
    assert ep.runtime['extra_args'] == ['--dtype=half', '--enforce-eager']
    assert ep.reclaim == 'keep-warm'


@pytest.mark.parametrize('source', ['inline', 'stdin', 'file', 'named'])
def test_endpoint_add_yaml_roundtrips(tmp_path, monkeypatch, source):
    import io
    from infer_stack.cli import ManageCLI

    ModelAddCLI.main(argv=['m', '--source', 'hf://org/M', *_opts(tmp_path)])
    entry = {
        'engine': 'llama.cpp', 'model': 'm', 'served_name': 'chat',
        'sharing': {'mode': 'shared-compatible'},
        'placement': {'min_vram_gib': 23.9, 'weight_floor': False},
        'runtime': {
            'image': 'example/llama:tag', 'max_model_len': 131072,
            'command': ['--ctx-size', '{max_model_len}', '--port', '{port}'],
            'env': {'LLAMA_ARG_FLASH_ATTN': 'on', 'LLAMA_ARG_CACHE_TYPE_K': 'q8_0',
                    'LLAMA_ARG_CACHE_TYPE_V': 'q8_0', 'TEXT': '001'},
            'mounts': {'/models': 'm/cache'},
        },
    }
    text = yaml.safe_dump({'chat': entry} if source == 'named' else entry)
    if source == 'inline':
        args = ['chat', '--yaml', text]
    elif source == 'file':
        path = tmp_path / 'endpoint with spaces.yaml'
        path.write_text(text)
        args = ['chat', '--yaml-file', str(path)]
    else:
        monkeypatch.setattr('sys.stdin', io.StringIO(text))
        args = ([] if source == 'named' else ['chat']) + ['--yaml', '-']
    # Exercise the modal parser, not only the leaf's programmatic entry point.
    ManageCLI.main(argv=['catalog', 'endpoint', 'add', *args, *_opts(tmp_path)])
    data = yaml.safe_load((tmp_path / 'catalog.yaml').read_text())
    assert data['endpoints'] == {'chat': entry}
    assert Catalog.load(cat_path(tmp_path)).endpoints['chat'].runtime['max_model_len'] == 131072


def test_endpoint_add_yaml_conflict_dry_run_and_force(tmp_path, capsys):
    ModelAddCLI.main(argv=['m', '--source', 'hf://org/M', *_opts(tmp_path)])
    path = tmp_path / 'catalog.yaml'
    original = ['e', '--yaml', '{model: m, runtime: {max_model_len: 8192}}',
                *_opts(tmp_path)]
    changed = ['e', '--yaml', '{model: m, runtime: {max_model_len: 131072}}',
               *_opts(tmp_path)]
    before = path.read_bytes()
    EndpointAddCLI.main(argv=[*original, '--dry-run'])
    assert 'max_model_len: 8192' in capsys.readouterr().out
    assert path.read_bytes() == before
    EndpointAddCLI.main(argv=original)
    before = path.read_bytes()
    stamp = path.stat().st_mtime_ns
    EndpointAddCLI.main(argv=original)
    assert path.stat().st_mtime_ns == stamp
    with pytest.raises(SystemExit, match='already exists and differs'):
        EndpointAddCLI.main(argv=changed)
    assert path.read_bytes() == before
    EndpointAddCLI.main(argv=[*changed, '--force', '--dry-run'])
    assert path.read_bytes() == before
    EndpointAddCLI.main(argv=[*changed, '--force'])
    assert Catalog.load(path).endpoints['e'].runtime['max_model_len'] == 131072


@pytest.mark.parametrize('args, match', [
    (['e', '--yaml', '[unterminated'], 'cannot read endpoint YAML'),
    (['e', '--yaml', '[a, b]'], 'nonempty YAML mapping'),
    (['--yaml', '{one: {model: m}, two: {model: m}}'], 'give NAME'),
    (['e', '--yaml', '{model: missing}'], 'unknown model'),
    (['e', '--yaml', '{model: m, served_name: new, public_name: old}'],
     'both.*served_name.*public_name'),
    (['e', '--yaml', '{model: m}', '--max-model-len', '8192'],
     'YAML input cannot be combined'),
    (['e', '--yaml', '{model: m}', '--yaml-file', 'unused.yaml'], 'not both'),
])
def test_endpoint_add_yaml_rejects_invalid_input(tmp_path, args, match):
    ModelAddCLI.main(argv=['m', '--source', 'hf://org/M', *_opts(tmp_path)])
    path = tmp_path / 'catalog.yaml'
    before = path.read_bytes()
    with pytest.raises(SystemExit, match=match):
        EndpointAddCLI.main(argv=[*args, *_opts(tmp_path)])
    assert path.read_bytes() == before


def test_endpoint_add_yaml_external_and_legacy_noop(tmp_path):
    path = tmp_path / 'catalog.yaml'
    assert EndpointAddCLI.main(argv=[
        '--yaml', 'remote: {external: {api_base: "http://box:8000/v1", model: m}}',
        *_opts(tmp_path),
    ]) == 0
    assert Catalog.load(path).endpoints['remote'].external.model == 'm'
    ModelAddCLI.main(argv=['m', '--source', 'hf://org/M', *_opts(tmp_path)])
    args = ['e', '--yaml', '{model: m, public_name: upstream}', *_opts(tmp_path)]
    EndpointAddCLI.main(argv=args)
    stamp = path.stat().st_mtime_ns
    EndpointAddCLI.main(argv=args)
    assert path.stat().st_mtime_ns == stamp
    entry = yaml.safe_load(path.read_text())['endpoints']['e']
    assert entry == {'model': 'm', 'served_name': 'upstream'}


def test_endpoint_edit_refuses_active_lease_and_prints_release_command(tmp_path, capsys):
    from infer_stack.leasing.ledger import Ledger, SqliteStore

    path = tmp_path / 'catalog.yaml'
    ledger_path = tmp_path / 'lease ledger.db'
    path.write_text(yaml.safe_dump({
        'models': {'m': {'source': 'hf://org/M'}},
        'endpoints': {'chat': {'model': 'm', 'runtime': {
            'image': 'example/vllm:tag', 'max_model_len': 4096,
            'env': {'KEEP': 'yes'},
        }}},
    }))
    before = path.read_bytes()
    ledger = Ledger(SqliteStore(ledger_path))
    requests = Catalog.load(path).resolve_requests(['chat'])
    lease = ledger.acquire('test', requests).lease
    args = ['chat', '--catalog', str(path), '--ledger', str(ledger_path),
            '--max-model-len', '131072', '--set', 'runtime.env.MODE=long']

    with pytest.raises(SystemExit) as error:
        EndpointEditCLI.main(argv=args)
    assert f"infer-stack release {lease.id} --evict --ledger '{ledger_path}'" in str(error.value)
    assert path.read_bytes() == before

    assert EndpointEditCLI.main(argv=[*args, '--dry-run']) == 0
    assert 'max_model_len: 131072' in capsys.readouterr().out
    assert path.read_bytes() == before

    ledger.release(lease.id)
    expired = Ledger(ledger.store, clock=lambda: 100)
    expired.acquire('expired', requests, ttl_seconds=180)
    assert EndpointEditCLI.main(argv=args) == 0
    runtime = Catalog.load(path).endpoints['chat'].runtime
    assert runtime == {'image': 'example/vllm:tag', 'max_model_len': 131072,
                       'env': {'KEEP': 'yes', 'MODE': 'long'}}
    ledger.store.close()


def test_endpoint_edit_refuses_lease_on_shared_deployment(tmp_path):
    from infer_stack.leasing.ledger import Ledger, SqliteStore

    path = tmp_path / 'catalog.yaml'
    entry = {'model': 'm', 'served_name': 'shared',
             'runtime': {'max_model_len': 4096}}
    path.write_text(yaml.safe_dump({
        'models': {'m': {'source': 'hf://org/M'}},
        'endpoints': {'chat': dict(entry), 'other': dict(entry)},
    }))
    cat = Catalog.load(path)
    ledger_path = tmp_path / 'ledger.db'
    ledger = Ledger(SqliteStore(ledger_path))
    original = ledger.acquire('first', cat.resolve_requests(['chat'])).lease
    shared = ledger.acquire('second', cat.resolve_requests(['other'])).lease
    assert original.deployment_ids == shared.deployment_ids
    ledger.release(original.id)

    args = ['chat', '--catalog', str(path), '--ledger', str(ledger_path),
            '--max-model-len', '131072']
    with pytest.raises(SystemExit, match=f'infer-stack release {shared.id} --evict'):
        EndpointEditCLI.main(argv=args)
    assert Catalog.load(path).endpoints['chat'].runtime['max_model_len'] == 4096
    ledger.store.close()


def test_endpoint_add_exact_gpu_pin_merges_with_vram_placement(tmp_path):
    ModelAddCLI.main(argv=['m', '--source', 'hf://org/M', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=[
        'chat', '--model', 'm', '--tensor-parallel', '2',
        '--min-vram-gib', '24', '--gpu', '0', '2', *_opts(tmp_path),
    ])
    ep = Catalog.load(cat_path(tmp_path)).endpoints['chat']
    assert ep.placement == {'min_vram_gib': 24.0, 'gpu_indices': [0, 2]}


@pytest.mark.parametrize('levels', [
    ['medium', 'high'], ['none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'],
])
def test_endpoint_add_publishes_reasoning_capability_to_gateway(tmp_path, levels):
    from infer_stack.leasing.gateway import compose_catalog_route

    ModelAddCLI.main(argv=['custom', '--source', 'hf://example/custom', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['custom', '--model', 'custom', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['custom', '--model', 'custom',
        '--force', '--reasoning-efforts', *levels, *_opts(tmp_path)])
    cat = Catalog.load(cat_path(tmp_path))
    request = cat.resolve_endpoint('custom').to_request()
    assert request.served['reasoning_efforts'] == levels
    gateway_route = compose_catalog_route('custom', request)
    assert gateway_route is not None
    route = gateway_route.entry()
    assert route['litellm_params']['allowed_openai_params'] == ['reasoning_effort']
    assert route['model_info']['reasoning_effort_levels'] == levels


@pytest.mark.parametrize('levels', [['ultra'], ['high', 'high']])
def test_endpoint_add_rejects_invalid_reasoning_capability_without_writing(tmp_path, levels):
    ModelAddCLI.main(argv=['custom', '--source', 'hf://example/custom', *_opts(tmp_path)])
    before = (tmp_path / 'catalog.yaml').read_text()
    with pytest.raises(SystemExit, match='reasoning_efforts'):
        EndpointAddCLI.main(argv=['custom', '--model', 'custom',
            '--reasoning-efforts', *levels, *_opts(tmp_path)])
    assert (tmp_path / 'catalog.yaml').read_text() == before


def test_endpoint_add_rejects_wrong_gpu_pin_count(tmp_path):
    ModelAddCLI.main(argv=['m', '--source', 'hf://org/M', *_opts(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        EndpointAddCLI.main(argv=[
            'chat', '--model', 'm', '--tensor-parallel', '2',
            '--gpu', '0', *_opts(tmp_path),
        ])
    assert 'requires exactly 2' in str(exc.value)


def test_endpoint_name_defaults_to_model(tmp_path):
    # No NAME given -> the endpoint alias defaults to `{model}-1`, so the served
    # alias / Open WebUI label is tied to the model.
    ModelAddCLI.main(argv=['smol135', '--source', 'hf://org/Smol',
                           *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['--model', 'smol135', '--max-model-len', '4096',
                              *_opts(tmp_path)])
    cat = Catalog.load(cat_path(tmp_path))
    assert cat.endpoints['smol135-1'].model == 'smol135'


def test_endpoint_default_name_slugs_ollama_tag(tmp_path):
    # An Ollama tag (`llama3:8b`) is slugified for the alias but kept as the tag.
    HostAddCLI.main(argv=['gpu0', '--engine', 'ollama', '--gpu', '0',
                          *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['--engine', 'ollama', '--model', 'llama3:8b',
                              '--host', 'gpu0', *_opts(tmp_path)])
    cat = Catalog.load(cat_path(tmp_path))
    assert 'llama3-8b-1' in cat.endpoints
    assert cat.endpoints['llama3-8b-1'].model == 'llama3:8b'


def test_endpoint_no_name_no_model_errors(tmp_path):
    CatalogInitCLI.main(argv=_opts(tmp_path))
    with pytest.raises(SystemExit):
        EndpointAddCLI.main(argv=_opts(tmp_path))   # neither NAME nor --model


def test_endpoint_default_name_autoincrements(tmp_path):
    # Repeated default-named adds for one model accumulate as -1, -2 (no clobber).
    ModelAddCLI.main(argv=['m', '--source', 'hf://org/M', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['--model', 'm', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['--model', 'm', *_opts(tmp_path)])
    cat = Catalog.load(cat_path(tmp_path))
    assert set(cat.endpoints) == {'m-1', 'm-2'}


def test_endpoint_referencing_missing_model_is_refused(tmp_path):
    CatalogInitCLI.main(argv=_opts(tmp_path))
    with pytest.raises(SystemExit):
        EndpointAddCLI.main(argv=['bad', '--engine', 'vllm', '--model', 'ghost',
                                  *_opts(tmp_path)])
    # nothing persisted
    cat = Catalog.load(cat_path(tmp_path))
    assert 'bad' not in cat.endpoints


def test_ollama_endpoint_needs_existing_host(tmp_path):
    CatalogInitCLI.main(argv=_opts(tmp_path))
    with pytest.raises(SystemExit):
        EndpointAddCLI.main(argv=['ot', '--engine', 'ollama', '--host', 'h',
                                  '--model', 'm:1b', *_opts(tmp_path)])
    HostAddCLI.main(argv=['h', '--engine', 'ollama', '--gpu', '0',
                          '--keep-alive', '5m', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['ot', '--engine', 'ollama', '--host', 'h',
                              '--model', 'm:1b', *_opts(tmp_path)])
    cat = Catalog.load(cat_path(tmp_path))
    assert cat.hosts['h'].gpu_indices == [0]
    assert cat.endpoints['ot'].host == 'h'


def test_add_existing_without_force_errors(tmp_path):
    ModelAddCLI.main(argv=['m', '--source', 'hf://a', *_opts(tmp_path)])
    with pytest.raises(SystemExit):
        ModelAddCLI.main(argv=['m', '--source', 'hf://b', *_opts(tmp_path)])
    ModelAddCLI.main(argv=['m', '--source', 'hf://b', '--force', *_opts(tmp_path)])
    cat = Catalog.load(cat_path(tmp_path))
    assert cat.models['m'].source == 'hf://b'


def test_re_adding_an_identical_entry_is_a_no_op(tmp_path):
    """Only a *differing* entry collides.

    Setup scripts get re-run; demanding --force for a request that changes
    nothing trains people to pass --force habitually, which is exactly when it
    clobbers a row that had drifted.
    """
    args = ['m', '--source', 'hf://a', '--dtype', 'bfloat16', *_opts(tmp_path)]
    ModelAddCLI.main(argv=args)
    assert ModelAddCLI.main(argv=args) == 0          # no --force, no raise
    assert Catalog.load(cat_path(tmp_path)).models['m'].dtype == 'bfloat16'

    # One differing key is still a collision, and the message names it.
    with pytest.raises(SystemExit) as ex:
        ModelAddCLI.main(
            argv=['m', '--source', 'hf://a', '--dtype', 'float16',
                  *_opts(tmp_path)])
    assert 'dtype' in str(ex.value)

    ep = ['e', '--engine', 'vllm', '--model', 'm', '--protocol', 'completions',
          '--min_vram_gib', '14', *_opts(tmp_path)]
    EndpointAddCLI.main(argv=ep)
    assert EndpointAddCLI.main(argv=ep) == 0
    cat = Catalog.load(cat_path(tmp_path))
    assert cat.endpoints['e'].protocol == 'completions'
    assert cat.endpoints['e'].placement == {'min_vram_gib': 14.0}

    with pytest.raises(SystemExit):
        EndpointAddCLI.main(
            argv=['e', '--engine', 'vllm', '--model', 'm',
                  '--protocol', 'chat', *_opts(tmp_path)])


def test_derived_endpoint_names_still_accumulate(tmp_path):
    """Idempotency is keyed on an explicit NAME; derived names are free slots."""
    ModelAddCLI.main(argv=['m', '--source', 'hf://a', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['--model', 'm', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['--model', 'm', *_opts(tmp_path)])
    assert set(Catalog.load(cat_path(tmp_path)).endpoints) == {'m-1', 'm-2'}


def test_rm_missing_errors_and_rm_removes(tmp_path):
    ModelAddCLI.main(argv=['m', '--source', 'hf://a', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['e', '--engine', 'vllm', '--model', 'm',
                              *_opts(tmp_path)])
    with pytest.raises(SystemExit):
        EndpointRmCLI.main(argv=['nope', *_opts(tmp_path)])
    EndpointRmCLI.main(argv=['e', *_opts(tmp_path)])
    cat = Catalog.load(cat_path(tmp_path))
    assert 'e' not in cat.endpoints


def test_rm_multiple_endpoints(tmp_path):
    ModelAddCLI.main(argv=['m', '--source', 'hf://a', *_opts(tmp_path)])
    for nm in ('a', 'b', 'c'):
        EndpointAddCLI.main(argv=[nm, '--model', 'm', *_opts(tmp_path)])
    # rm accepts several names at once
    EndpointRmCLI.main(argv=['a', 'c', *_opts(tmp_path)])
    cat = Catalog.load(cat_path(tmp_path))
    assert set(cat.endpoints) == {'b'}

    # one missing name -> nothing removed (atomic)
    with pytest.raises(SystemExit):
        EndpointRmCLI.main(argv=['b', 'ghost', *_opts(tmp_path)])
    assert 'b' in Catalog.load(cat_path(tmp_path)).endpoints


def test_bundle_add_and_validate(tmp_path):
    ModelAddCLI.main(argv=['m', '--source', 'hf://a', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['a', '--engine', 'vllm', '--model', 'm', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['b', '--engine', 'vllm', '--model', 'm', *_opts(tmp_path)])
    BundleAddCLI.main(argv=['pair', 'a', 'b', *_opts(tmp_path)])
    cat = Catalog.load(cat_path(tmp_path))
    assert cat.bundles['pair'] == ['a', 'b']


def test_dry_run_does_not_write(tmp_path, capsys):
    CatalogInitCLI.main(argv=_opts(tmp_path))
    ModelAddCLI.main(argv=['m', '--source', 'hf://a', '--dry-run', *_opts(tmp_path)])
    out = capsys.readouterr().out
    assert 'hf://a' in out                       # printed
    cat = Catalog.load(cat_path(tmp_path))
    assert 'm' not in cat.models                 # but not persisted


def test_catalog_writer_canonicalizes_legacy_served_name(tmp_path):
    from infer_stack.leasing.catalog_edit import (
        load_catalog_source,
        write_catalog_source,
    )

    path = tmp_path / 'catalog.yaml'
    path.write_text(yaml.safe_dump({
        'models': {'m': {'source': 'hf://a'}},
        'endpoints': {
            'e': {'engine': 'vllm', 'model': 'm', 'public_name': 'upstream'},
        },
    }))
    write_catalog_source(path, load_catalog_source(path))
    data = yaml.safe_load(path.read_text())
    assert data['endpoints']['e']['served_name'] == 'upstream'
    assert 'public_name' not in data['endpoints']['e']


def test_catalog_rejects_conflicting_served_name_spellings(tmp_path):
    from infer_stack.leasing.catalog_edit import write_catalog_source

    path = tmp_path / 'catalog.yaml'
    data = {
        'models': {'m': {'source': 'hf://a'}},
        'endpoints': {
            'e': {
                'engine': 'vllm',
                'model': 'm',
                'served_name': 'new',
                'public_name': 'old',
            },
        },
    }
    with pytest.raises(SystemExit, match='both.*served_name.*public_name'):
        write_catalog_source(path, data)
    assert not path.exists()


def test_catalog_load_rejects_non_mapping_yaml(tmp_path):
    from infer_stack.leasing.catalog_edit import load_catalog_source

    path = tmp_path / 'catalog.yaml'
    path.write_text('- not\n- a\n- mapping\n')
    with pytest.raises(SystemExit, match='YAML mapping'):
        load_catalog_source(path)


def test_rm_dry_run_validates_but_does_not_claim_removal(tmp_path, capsys):
    ModelAddCLI.main(argv=['m', '--source', 'hf://a', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['e', '--model', 'm', *_opts(tmp_path)])
    capsys.readouterr()
    EndpointRmCLI.main(argv=['e', '--dry-run', *_opts(tmp_path)])
    out = capsys.readouterr().out
    assert 'removed endpoint' not in out
    assert 'e' in Catalog.load(cat_path(tmp_path)).endpoints


def test_endpoint_show_no_name_lists_all(tmp_path, capsys):
    from infer_stack.cli.commands_catalog import EndpointShowCLI

    ModelAddCLI.main(argv=['m', '--source', 'hf://a', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['e1', '--engine', 'vllm', '--model', 'm',
                              *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['e2', '--engine', 'vllm', '--model', 'm',
                              *_opts(tmp_path)])
    capsys.readouterr()
    # no NAME -> show every endpoint (not "endpoint 'None' not found")
    assert EndpointShowCLI.main(argv=_opts(tmp_path)) == 0
    shown = yaml.safe_load(capsys.readouterr().out)['endpoints']
    assert set(shown) == {'e1', 'e2'}
    # a real name still shows just that one
    capsys.readouterr()
    EndpointShowCLI.main(argv=['e1', *_opts(tmp_path)])
    assert set(yaml.safe_load(capsys.readouterr().out)) == {'e1'}
    # an unknown name errors and lists what's available
    with pytest.raises(SystemExit) as exc:
        EndpointShowCLI.main(argv=['ghost', *_opts(tmp_path)])
    assert 'have: e1, e2' in str(exc.value)


def test_show_suggests_what_was_probably_meant(tmp_path):
    from infer_stack.cli.commands_catalog import CatalogShowCLI, EndpointShowCLI

    CatalogInitCLI.main(argv=_opts(tmp_path))
    ModelAddCLI.main(argv=['qwen3.8-27b-w4', '--source', 'hf://a/b', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['qwen3.8-27b-w4', '--model', 'qwen3.8-27b-w4', *_opts(tmp_path)])
    ModelAddCLI.main(argv=['gemma4-31b', '--source', 'hf://c/d', *_opts(tmp_path)])

    with pytest.raises(SystemExit) as exc:        # a prefix: containment, not distance
        CatalogShowCLI.main(argv=['Qwen3.8', *_opts(tmp_path)])
    assert str(exc.value) == ("'Qwen3.8' not found. Did you mean: "
                              'qwen3.8-27b-w4 (model, endpoint)?')
    with pytest.raises(SystemExit) as exc:        # a typo
        CatalogShowCLI.main(argv=['gemma4-31c', *_opts(tmp_path)])
    assert 'Did you mean: gemma4-31b (model)?' in str(exc.value)
    with pytest.raises(SystemExit) as exc:        # nothing close
        CatalogShowCLI.main(argv=['llama', *_opts(tmp_path)])
    assert 'not found in any section' in str(exc.value)
    with pytest.raises(SystemExit) as exc:        # one section
        EndpointShowCLI.main(argv=['qwen3.8', *_opts(tmp_path)])
    assert 'Did you mean: qwen3.8-27b-w4?' in str(exc.value)


def test_show_piped_output_is_plain(tmp_path, capsys):
    # Under capsys stdout is not a tty -> no ANSI escapes leak into pipes.
    from infer_stack.cli.commands_catalog import CatalogShowCLI

    CatalogInitCLI.main(argv=_opts(tmp_path))
    ModelAddCLI.main(argv=['m', '--source', 'hf://a', *_opts(tmp_path)])
    capsys.readouterr()
    CatalogShowCLI.main(argv=_opts(tmp_path))
    out = capsys.readouterr().out
    assert '\x1b[' not in out                      # color-free when piped
    assert yaml.safe_load(out)['models']['m']['source'] == 'hf://a'


def test_help_tree_lists_groups_and_leaves(capsys):
    from infer_stack.cli.commands_meta import HelpTreeCLI

    HelpTreeCLI.main(argv=[])
    out = capsys.readouterr().out
    assert 'catalog' in out
    assert 'model' in out and 'endpoint' in out
    assert 'acquire' in out                       # top-level leasing verb
    assert 'tree' in out                          # itself, under help


# ---------------------------------------------------------------------------
# catalog suggest — seed from server introspection (simulated for determinism)
# ---------------------------------------------------------------------------


def test_suggest_render_only_writes_nothing(tmp_path, capsys):
    # Default is render: prints a catalog fragment, but creates no file.
    CatalogSuggestCLI.main(
        argv=['--simulate-hardware', '2x80', *_opts(tmp_path)]
    )
    out = capsys.readouterr().out
    rendered = yaml.safe_load(out)
    assert 'qwen3.5-122b-a10b' in rendered['models']  # 2 x 80 GiB
    assert 'qwen3.5-122b-a10b' in rendered['endpoints']
    assert 'qwen2.5-72b' not in rendered['models']     # opt-in legacy model
    assert 'qwen3.5-0.8b' in rendered['models']        # tiny models are retained
    assert not (tmp_path / 'catalog.yaml').exists()    # nothing written


def test_suggest_apply_merges_and_validates(tmp_path):
    CatalogSuggestCLI.main(
        argv=['--simulate-hardware', '1x48', '--apply', *_opts(tmp_path)]
    )
    cat = Catalog.load(cat_path(tmp_path))            # parses + cross-refs ok
    assert 'qwen3.5-9b' in cat.endpoints
    assert 'qwen3.5-0.8b' in cat.endpoints
    assert 'qwen2.5-7b' not in cat.endpoints
    assert {ep.reclaim for ep in cat.endpoints.values()} == {'stop'}


def test_suggest_all_and_include_are_opt_in(tmp_path, capsys):
    options = ['--simulate-hardware', '1x48', *_opts(tmp_path)]
    CatalogSuggestCLI.main(argv=[*options, '--include', 'gpt-oss-20b'])
    include = yaml.safe_load(capsys.readouterr().out)
    assert 'gpt-oss-20b' in include['models']
    assert 'qwen2.5-7b' not in include['models']

    CatalogSuggestCLI.main(argv=[*options, '--all'])
    all_entries = yaml.safe_load(capsys.readouterr().out)
    assert {'gpt-oss-20b', 'qwen2.5-7b'} <= set(all_entries['models'])
    assert not (tmp_path / 'catalog.yaml').exists()

    with pytest.raises(SystemExit, match='unknown suggestion model'):
        CatalogSuggestCLI.main(argv=[*options, '--include', 'not-a-model'])


def test_suggest_apply_does_not_prune_prior_optional_models(tmp_path):
    # A new default frontier must not delete endpoints added by an old seed.
    CatalogSuggestCLI.main(argv=[
        '--simulate-hardware', '1x48', '--all', '--apply', *_opts(tmp_path)
    ])
    before = Catalog.load(cat_path(tmp_path))
    assert 'gpt-oss-20b' in before.endpoints
    CatalogSuggestCLI.main(argv=[
        '--simulate-hardware', '1x48', '--apply', *_opts(tmp_path)
    ])
    after = Catalog.load(cat_path(tmp_path))
    assert 'gpt-oss-20b' in after.endpoints


def test_suggest_apply_is_additive_and_idempotent(tmp_path):
    # A hand-added entry survives; re-applying changes nothing without --force.
    ModelAddCLI.main(argv=['mine', '--source', 'hf://me/Model', *_opts(tmp_path)])
    CatalogSuggestCLI.main(
        argv=['--simulate-hardware', '1x24', '--apply', *_opts(tmp_path)]
    )
    after_first = (tmp_path / 'catalog.yaml').read_text()
    CatalogSuggestCLI.main(
        argv=['--simulate-hardware', '1x24', '--apply', *_opts(tmp_path)]
    )
    assert (tmp_path / 'catalog.yaml').read_text() == after_first
    cat = Catalog.load(cat_path(tmp_path))
    assert 'mine' in cat.models                       # hand-added entry preserved


def test_suggest_apply_renames_old_dbirks_qwen38_identity(tmp_path):
    # A short-lived suggestion-pool revision emitted this third-party quantized
    # recipe under the same name we want to reserve for the official checkpoint.
    # Applying suggestions upgrades only that exact generated signature.
    old = {
        'models': {
            'qwen3.8-27b': {
                'source': 'hf://dbirks/Qwen3.8-27B-W4A16-AutoRound',
            },
        },
        'endpoints': {
            'qwen3.8-27b': {
                'engine': 'vllm',
                'model': 'qwen3.8-27b',
                'placement': {'min_vram_gib': 24, 'gpu_indices': [0]},
                'runtime': {
                    'max_model_len': 65536,
                    'gpu_memory_utilization': 0.93,
                    'image': 'ghcr.io/syv-ai/hyperqwen:sha-684e927',
                    'serve_recipe': 'hyperqwen-3090-single',
                },
            },
        },
    }
    (tmp_path / 'catalog.yaml').write_text(yaml.safe_dump(old, sort_keys=False))
    CatalogSuggestCLI.main(
        argv=['--simulate-hardware', '1x24', '--apply', *_opts(tmp_path)]
    )
    cat = Catalog.load(cat_path(tmp_path))
    new = 'qwen3.8-27b-dbirks-hyperqwen'
    assert new in cat.models and new in cat.endpoints
    assert 'qwen3.8-27b' not in cat.models
    assert 'qwen3.8-27b' not in cat.endpoints
    assert cat.endpoints[new].model == new


def test_suggest_no_fit_writes_nothing(tmp_path, capsys):
    # A box too small for any pooled model: a friendly note, no file, no crash.
    CatalogSuggestCLI.main(
        argv=['--simulate-hardware', '1x0', '--apply', *_opts(tmp_path)]
    )
    err = capsys.readouterr().err
    assert 'no pooled model fits' in err
    assert not (tmp_path / 'catalog.yaml').exists()


def test_suggest_simulator_gives_a_gpu_free_first_run(tmp_path):
    """On a host without a GPU the documented first run dead-ended; the
    simulator endpoint makes the same steps run anywhere."""
    CatalogInitCLI.main(argv=_opts(tmp_path))
    assert CatalogSuggestCLI.main(argv=[*_opts(tmp_path), '--simulator', '--apply']) == 0
    cat = Catalog.load(cat_path(tmp_path))
    (request,) = cat.resolve_names(['mock-smol'])
    assert request.spec['runtime']['simulator']['kind'] == 'llm-d-sim'


def test_endpoint_output_ceiling_add_edit_and_clear(tmp_path):
    ModelAddCLI.main(argv=['m', '--source', 'hf://org/M', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['e', '--model', 'm', '--max-model-len', '262144',
                              '--max-output-tokens', '32768', *_opts(tmp_path)])
    def resolved():
        return Catalog.load(cat_path(tmp_path)).resolve_endpoint('e').to_request()
    a = resolved()
    assert a.served['max_output_tokens'] == 32768
    args = ['e', *_opts(tmp_path), '--ledger', str(tmp_path / 'lease.db')]
    EndpointEditCLI.main(argv=[*args, '--max-output-tokens', '65536'])
    assert resolved().served['max_output_tokens'] == 65536
    with pytest.raises(SystemExit, match='max_output_tokens'):
        EndpointEditCLI.main(argv=[*args, '--max-output-tokens', '262145'])
    EndpointEditCLI.main(argv=[*args, '--set', 'max_output_tokens=null'])
    b = resolved()
    assert 'max_output_tokens' not in b.served
    assert a.spec == b.spec and a.compat_key == b.compat_key


def test_endpoint_edit_repeated_set_is_not_lossy(tmp_path):
    ModelAddCLI.main(argv=['m', '--source', 'hf://org/M', *_opts(tmp_path)])
    EndpointAddCLI.main(argv=['chat', '--model', 'm', *_opts(tmp_path)])
    EndpointEditCLI.main(argv=['chat', *_opts(tmp_path), '--set',
                               'runtime.max_model_len=8192', '--fields',
                               'runtime.env.TEST_A=a', '--set', 'runtime.env.TEST_B=b'])
    runtime = Catalog.load(cat_path(tmp_path)).endpoints['chat'].runtime
    assert runtime['max_model_len'] == 8192
    assert runtime['env'] == {'TEST_A': 'a', 'TEST_B': 'b'}


def test_endpoint_add_breeze_flags_match_tui_logged_command(tmp_path):
    import shlex
    from infer_stack import cli_equivalent
    from infer_stack.leasing import breeze

    raw = breeze.catalog_fragment([0, 1], '/example/weights', '/example/voices')
    entry = raw['endpoints']['breeze-gpu0']
    entry['runtime']['port'] = 18765
    entry['reclaim'] = {'policy': 'stop'}
    path = tmp_path / 'catalog.yaml'
    path.write_text(yaml.safe_dump({'models': raw['models']}))
    command = cli_equivalent.endpoint_add('speech', entry)
    argv = shlex.split(command)[4:]
    EndpointAddCLI.main(argv=[*argv, *_opts(tmp_path)])
    assert yaml.safe_load(path.read_text())['endpoints']['speech'] == entry


def test_endpoint_clone_keeps_imported_breeze_settings(tmp_path):
    from infer_stack.cli import ManageCLI
    from infer_stack.leasing import breeze
    from infer_stack.leasing.catalog_edit import write_catalog_source
    from copy import deepcopy

    data = breeze.catalog_fragment([0, 1], '/weights/breeze', '/voice-references', fast=True)
    source = data['endpoints'].pop('breeze-gpu0')
    source.pop('placement')
    source['runtime'].update(port=18765, model_alias='local-speech', gateway_timeout=1800)
    data['endpoints'] = {'breeze-tts2': source}
    data['bundles'] = {}
    write_catalog_source(cat_path(tmp_path), data)
    before = (tmp_path / 'catalog.yaml').read_text()
    for gpu in (0, 1):
        args = ['catalog', 'endpoint', 'clone', 'breeze-tts2', f'breeze-gpu{gpu}',
                '--gpu', str(gpu), *_opts(tmp_path)]
        ManageCLI.main(argv=[*args, '--dry-run'])
        if gpu == 0:
            assert (tmp_path / 'catalog.yaml').read_text() == before
        ManageCLI.main(argv=args)
        ManageCLI.main(argv=args)  # rerunnable without overwrite
    result = yaml.safe_load((tmp_path / 'catalog.yaml').read_text())
    assert result['endpoints']['breeze-tts2'] == source
    for gpu in (0, 1):
        expected = deepcopy(source)
        expected['placement'] = {'gpu_indices': [gpu]}
        assert result['endpoints'][f'breeze-gpu{gpu}'] == expected
    with pytest.raises(SystemExit, match='already exists and differs'):
        ManageCLI.main(argv=['catalog', 'endpoint', 'clone', 'breeze-tts2',
                             'breeze-gpu0', '--gpu', '1', *_opts(tmp_path)])


def test_endpoint_clone_llama_layer_split(tmp_path):
    from infer_stack.cli import ManageCLI
    from infer_stack.leasing.catalog_edit import write_catalog_source
    source = {'engine': 'llama.cpp', 'model': 'q',
              'runtime': {'image': 'test/llama:tag', 'command': ['--fit', 'on'],
                          'env': {'LLAMA_ARG_CACHE_TYPE_K': 'q8_0'},
                          'mounts': {'/models': 'q/cache'}}}
    write_catalog_source(cat_path(tmp_path), {'models': {'q': {'source': 'hf://org/Q'}},
                                               'endpoints': {'qwen': source}})
    ManageCLI.main(argv=['catalog', 'endpoint', 'clone', 'qwen', 'qwen-dual',
                         '--gpu', '0', '1', '--set', 'runtime.pipeline_parallel_size=2',
                         'runtime.env.LLAMA_ARG_SPLIT_MODE=layer', *_opts(tmp_path)])
    data = yaml.safe_load((tmp_path / 'catalog.yaml').read_text())
    assert data['endpoints']['qwen'] == source
    ep = Catalog.from_dict(data).endpoints['qwen-dual']
    assert ep.placement['gpu_indices'] == [0, 1]
    assert ep.runtime['pipeline_parallel_size'] == 2
    assert ep.runtime['env'] == {'LLAMA_ARG_CACHE_TYPE_K': 'q8_0', 'LLAMA_ARG_SPLIT_MODE': 'layer'}
    assert ep.runtime['command'] == source['runtime']['command']
    assert ep.runtime['mounts'] == source['runtime']['mounts']
