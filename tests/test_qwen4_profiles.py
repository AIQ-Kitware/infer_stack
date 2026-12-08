"""Qwen4 registry entries render through the existing catalog/launcher paths."""
import pytest

from infer_stack.hardware import simulate_inventory
from infer_stack.leasing import Catalog, render_compose
from infer_stack.leasing.compose import vllm_service_dict
from infer_stack.leasing.naming import openai_service_name
from infer_stack.leasing.discovery import discovery_catalog, endpoint_fragment, profile_choices
from infer_stack.leasing.models import Deployment, DeploymentState
from infer_stack.leasing.suggest import suggest_catalog
from infer_stack.profile_runtime import vllm_args


NATIVE = 'qwen4-35b-a3b'
GGUF = NATIVE + '-unsloth-q4'
IQ4_XS = NATIVE + '-unsloth-iq4-xs'


def test_native_qwen4_preserves_new_tokenizer_parser_and_runtime_settings():
    fragment = suggest_catalog(simulate_inventory('4x96@12.0'))
    request = Catalog.from_dict(fragment).resolve_endpoint(NATIVE).to_request()
    assert request.engine == 'vllm'
    assert request.spec['hf_model_id'] == 'Qwen/Qwen4-35B-A3B'
    assert request.spec['revision'] == '849378c8db0d4537b7c6731738147378729d8920'
    assert request.served['reasoning_efforts'] == ['none', 'low', 'high', 'xhigh']
    assert request.spec['placement']['weight_floor'] is False
    deployment = Deployment('qwen4-test', request.compat_key, request.engine,
                            request.sharing, request.capacity, request.spec,
                            {NATIVE: request.served}, DeploymentState.LIVE, 0, 0)
    service = vllm_service_dict(deployment)
    args = vllm_args(service)
    assert service['image'] == 'vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286'
    assert service['env']['VLLM_USE_RUST_FRONTEND'] == '1'
    assert service['shm_size'] == '16g'
    assert '--trust-remote-code' in args
    assert '--revision=' + request.spec['revision'] in args
    assert '--tensor-parallel-size=1' in args
    assert '--max-model-len=131072' in args
    assert '--language-model-only' in args
    assert '--enable-auto-tool-choice' in args
    assert args[args.index('--tool-call-parser')+1] == 'qwen4'
    assert args[args.index('--reasoning-parser')+1] == 'qwen4'
    assert args[args.index('--kv-cache-dtype')+1] == 'nvfp4'
    assert args[args.index('--attention-config.indexer_kv_dtype')+1] == 'fp8'
    assert not any('speculative' in arg for arg in args)
    from infer_stack.leasing.placement import min_vram_per_gpu
    deployment.spec['placement']['floor_vram_gib'] = 114
    assert min_vram_per_gpu(deployment) == 90


def test_native_qwen4_requires_known_supported_compute_and_roomy_gpu():
    for hardware in ['1x96', '1x80@9.0', '4x48@12.0', '1x96@8.6', '1x128@12.1']:
        assert NATIVE not in suggest_catalog(simulate_inventory(hardware))['endpoints']
    fragment = suggest_catalog(simulate_inventory('192@8.6,96@12.0'))
    assert fragment['endpoints'][NATIVE]['placement']['gpu_indices'] == [1]


def test_gguf_is_opt_in_and_pins_split_weight_url_and_image():
    inventory = simulate_inventory('1x32@8.6')
    assert GGUF not in suggest_catalog(inventory)['endpoints']
    fragment = suggest_catalog(inventory, include=[GGUF])
    request = Catalog.from_dict(fragment).resolve_endpoint(GGUF).to_request()
    runtime = request.spec['runtime']
    assert request.engine == 'llama.cpp'
    assert request.served['reasoning_efforts'] == ['none', 'low', 'high', 'xhigh']
    assert request.spec['hf_model_id'] == 'unsloth/Qwen4-35B-A3B-GGUF'
    assert request.spec['placement']['weight_floor'] is False
    revision = request.spec['revision']
    assert revision == '85a51187d937d87d799be9a10fa30732ee31432c'
    assert runtime['image'] == 'ghcr.io/ggml-org/llama.cpp@sha256:e401af28fa80f68225d6190cec7e7d4c2743bb14cbfa0ec201a36abf12a4a620'
    args = runtime['command']
    url = args[args.index('--model-url')+1]
    assert '/resolve/' + revision + '/UD-Q4_K_M/' in url
    assert url.endswith('Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf')
    assert '--no-mmproj' in args and '--jinja' in args
    assert runtime['max_model_len'] == 8192
    assert runtime['env']['LLAMA_CACHE'] == '/models'
    assert revision in runtime['mounts']['/models']
    deployment = Deployment('qwen4-gguf-test', request.compat_key, request.engine,
                            request.sharing, request.capacity, request.spec,
                            {GGUF: request.served}, DeploymentState.LIVE, 0, 0)
    rendered = render_compose([deployment], {'qwen4-gguf-test': [2]},
        images={'vllm': 'vllm:test', 'litellm': 'litellm:test', 'ollama': 'ollama:test'},
        ports={'ollama': 11434}, state={'hf_cache': '/cache/hf', 'ollama': '/cache/ollama',
                                      'runtime': '/cache/runtime'})
    service = rendered.compose['services'][f'llama-cpp-{GGUF}']
    assert service['labels']['infer-stack.engine'] == 'llama.cpp'
    command = service['command']
    assert command[command.index('--alias')+1] == GGUF
    assert command[command.index('--ctx-size')+1] == '8192'
    assert command[command.index('--port')+1] == '8000'
    assert service['environment']['LLAMA_CACHE'] == '/models'
    assert service['volumes'] == [f'/cache/runtime/qwen4-35b-a3b-unsloth/{revision}/cache:/models']
    assert not any(a.startswith('--revision') or a.startswith('--max-model-len') for a in command)
    from infer_stack.leasing.placement import min_vram_per_gpu
    deployment.spec['placement']['floor_vram_gib'] = 35
    assert min_vram_per_gpu(deployment) == 31.5
    assert GGUF not in suggest_catalog(simulate_inventory('1x24@8.6'), include=[GGUF])['endpoints']


def test_registry_browse_and_backend_scope_retain_both_choices():
    rows = {r['name']: r for r in profile_choices(simulate_inventory('4x96@12.0'))}
    assert rows[NATIVE]['hardware_fit'] and rows[NATIVE]['backend_compatible']
    assert rows[GGUF]['hardware_fit'] and rows[GGUF]['backend_compatible']
    assert rows[GGUF]['tier'] == 'optional'
    cluster = {r['name']: r for r in profile_choices(simulate_inventory('4x96@12.0'), kubeai=True)}
    assert not cluster[NATIVE]['backend_compatible']
    assert any('image' in warning for warning in cluster[NATIVE]['warnings'])
    assert not cluster[GGUF]['backend_compatible']


def test_weight_floor_passthrough_preserves_defaults_and_variant_overrides():
    from infer_stack.leasing.suggest import SuggestionModel

    normal = SuggestionModel.from_entry('normal', {'hf_model_id': 'org/normal',
        'suggestion_tier': 'frontier', 'memory_class_gib': 2})
    offload = SuggestionModel.from_entry('offload', {'hf_model_id': 'org/offload',
        'suggestion_tier': 'frontier', 'memory_class_gib': 2, 'weight_floor': False,
        'endpoint_variants': {'resident': {'weight_floor': True}}})
    fragment = suggest_catalog(simulate_inventory('1x32@8.6'),
                               pool={'normal': normal, 'offload': offload})
    assert 'weight_floor' not in fragment['endpoints']['normal']['placement']
    assert fragment['endpoints']['offload']['placement']['weight_floor'] is False
    assert fragment['endpoints']['offload-resident']['placement']['weight_floor'] is True


@pytest.mark.parametrize(('alias', 'context'), [(IQ4_XS, 131072), (IQ4_XS + '-256k', 262144)])
def test_3090_profile_routes_and_reports_the_llama_cpp_engine(alias, context):
    from infer_stack.cli.commands_leasing import _route_engine
    from infer_stack.leasing.gateway import (
        catalog_routes, deployment_routes, registry_route, remembered_rows,
    )
    from infer_stack.leasing.provenance import endpoint_provenance

    discovered = discovery_catalog(simulate_inventory('1x24@8.6'))
    fragment = endpoint_fragment(discovered, alias)
    assert fragment['endpoints'][alias]['engine'] == 'llama.cpp'
    catalog = Catalog.from_dict(fragment)
    endpoint = catalog.resolve_endpoint(alias)
    req = endpoint.to_request()
    assert req.spec['engine'] == 'llama.cpp'
    assert req.capacity['max_model_len'] == context
    assert endpoint_provenance(endpoint)['payload']['engine'] == 'llama.cpp'
    deployment = Deployment('grp-123456789', req.compat_key, req.engine,
                            req.sharing, req.capacity, req.spec,
                            {alias: req.served}, DeploymentState.LIVE, 0, 0)
    assignments = {deployment.id: [0]}
    rendered = render_compose([deployment], assignments,
        images={'vllm': 'vllm:test', 'litellm': 'litellm:test', 'ollama': 'ollama:test'},
        ports={'ollama': 11434}, state={})
    service = rendered.compose['services'][f'llama-cpp-{alias}']
    command = service['command']
    assert command[command.index('--ctx-size')+1] == str(context)
    env = service['environment']
    assert env['LLAMA_CACHE'] == '/models'
    if context == 262144:
        assert env['LLAMA_ARG_FLASH_ATTN'] == 'on'
        assert env['LLAMA_ARG_CACHE_TYPE_K'] == env['LLAMA_ARG_CACHE_TYPE_V'] == 'q8_0'
    else:
        assert 'LLAMA_ARG_CACHE_TYPE_K' not in env
        assert 'LLAMA_ARG_CACHE_TYPE_V' not in env
    static = next(route for route in catalog_routes(catalog) if route.alias == alias)
    dynamic = deployment_routes([deployment], assignments, dynamic=True)[0]
    rows = remembered_rows([deployment], assignments, defined=set())
    remembered = registry_route(alias, rows[alias])

    assert static.api_base == remembered.api_base == f'http://llama-cpp-{alias}:8000/v1'
    assert dynamic.api_base == f'http://{openai_service_name(deployment, unique=True)}:8000/v1'
    for route in (static, dynamic, remembered):
        assert _route_engine(route) == 'llama.cpp'
        assert route.max_input_tokens == context
        assert route.reasoning_efforts == ('none', 'low', 'high', 'xhigh')


def test_import_upgrades_legacy_engine_label_without_changing_launch(tmp_path):
    import yaml

    from infer_stack.cli.commands_catalog import CatalogImportCLI

    path = tmp_path / 'catalog.yaml'
    args = [IQ4_XS, '--simulate-hardware', '1x24@8.6', '--backend', 'compose',
            '--catalog', str(path)]
    fragment = suggest_catalog(simulate_inventory('1x24@8.6'), include=[IQ4_XS])
    fragment['endpoints'][IQ4_XS]['engine'] = 'vllm'
    path.write_text(yaml.safe_dump(fragment))
    before = Catalog.load(path).resolve_endpoint(IQ4_XS).to_request()
    assert before.engine == 'llama.cpp'

    assert CatalogImportCLI.main(argv=args) == 0
    actual = yaml.safe_load(path.read_text())['endpoints'][IQ4_XS]
    original = fragment['endpoints'][IQ4_XS]
    assert actual == {**original, 'engine': 'llama.cpp'}
    after = Catalog.load(path).resolve_endpoint(IQ4_XS).to_request()
    assert before.compat_key == after.compat_key


VISION = IQ4_XS + '-128k-f16-eager-vision'
VISION_LONG = IQ4_XS + '-196k-q8-eager-vision'
VISION_PROFILES = {VISION, VISION_LONG}
EAGER = {IQ4_XS + '-128k-q8-eager', IQ4_XS + '-256k-eager',
         IQ4_XS + '-196k-f16-eager'} | VISION_PROFILES
LAZY = {IQ4_XS, IQ4_XS + '-128k-q8', IQ4_XS + '-256k'}


@pytest.mark.parametrize('available', [None, 0, 14, 24, 39.99, 40, 92, 133])
def test_eager_suggestions_require_available_host_ram(available):
    inv = simulate_inventory('1x24@8.6')
    if available is not None:
        inv['host_memory'] = {'available_kib': int(available * 1024**2),
                              'total_kib': 144 * 1024**2}
    expected = EAGER if available is not None and available >= 40 else set()
    names = set(suggest_catalog(inv)['endpoints'])
    assert names & (EAGER | LAZY) == expected
    names = set(suggest_catalog(inv, all_models=True)['endpoints'])
    assert names & (EAGER | LAZY) == expected | LAZY
    # Explicit browsing/import is advisory, not a placement refusal.
    rows = {r['name']: r for r in profile_choices(inv)}
    for name in EAGER:
        assert rows[name]['hardware_fit'] == (name in expected)
        assert rows[name]['tier'] == 'frontier'
        assert '40 GiB available host RAM' in rows[name]['requirements']
        if name not in expected:
            assert any('host RAM available:' in w for w in rows[name]['warnings'])
        assert name in rows[name]['fragment']['endpoints']
    assert all(rows[name]['tier'] == 'optional' for name in LAZY)
    # Explicit model opt-in keeps the original 128K F16 recipe accessible.
    assert IQ4_XS in suggest_catalog(inv, include=[IQ4_XS])['endpoints']


@pytest.mark.parametrize('gpu', ['1x16@8.6', '1x24@7.5'])
def test_ram_alone_cannot_make_eager_profiles_fit(gpu):
    inv = simulate_inventory(gpu)
    inv['host_memory'] = {'available_kib': 133 * 1024**2}
    assert not EAGER & set(suggest_catalog(inv)['endpoints'])
    assert EAGER <= set(discovery_catalog(inv, include_unfitting=True)['endpoints'])


@pytest.mark.parametrize('suffix,ctx', [('128k-q8', 131072), ('256k', 262144)])
def test_eager_runtime_changes_only_loading_mode_and_publishes_reasoning(suffix, ctx):
    inv = simulate_inventory('1x24@8.6')
    inv['host_memory'] = {'available_kib': 92 * 1024**2}
    catalog = Catalog.from_dict(suggest_catalog(inv, all_models=True))
    name = IQ4_XS + '-' + suffix + '-eager'
    request = catalog.resolve_endpoint(name).to_request()
    lazy = catalog.resolve_endpoint(IQ4_XS + '-' + suffix).to_request()
    runtime = request.spec['runtime']
    original = lazy.spec['runtime']
    expected = list(original['command'])
    assert expected[expected.index('--lazy-mode') + 1] == 'on'
    expected[expected.index('--lazy-mode') + 1] = 'off'
    assert runtime == {**original, 'command': expected}
    assert runtime['max_model_len'] == ctx
    assert runtime['env']['LLAMA_ARG_FLASH_ATTN'] == 'on'
    assert runtime['env']['LLAMA_ARG_CACHE_TYPE_K'] == runtime['env']['LLAMA_ARG_CACHE_TYPE_V'] == 'q8_0'
    assert request.spec['placement']['min_vram_gib'] == 23.9
    assert request.spec['placement']['weight_floor'] is False
    assert request.served['reasoning_efforts'] == ['none', 'low', 'high', 'xhigh']
    assert request.compat_key != lazy.compat_key
    from infer_stack.leasing.gateway import compose_catalog_route
    entry = compose_catalog_route(name, request).entry()
    assert entry['model_info']['supports_reasoning'] is True
    assert entry['model_info']['reasoning_effort_levels'] == ['none', 'low', 'high', 'xhigh']
    assert entry['litellm_params']['allowed_openai_params'] == ['reasoning_effort']


def test_196k_f16_eager_matches_measured_recipe_and_gateway():
    from infer_stack.leasing.gateway import compose_catalog_route

    inv = simulate_inventory('1x24@8.6')
    inv['host_memory'] = {'available_kib': 92 * 1024**2}
    name = IQ4_XS + '-196k-f16-eager'
    baseline = IQ4_XS + '-256k-eager'
    catalog = Catalog.from_dict(suggest_catalog(inv))
    req = catalog.resolve_endpoint(name).to_request()
    ref = catalog.resolve_endpoint(baseline).to_request()
    runtime = req.spec['runtime']
    expected_env = {**ref.spec['runtime']['env'],
                    'LLAMA_ARG_CACHE_TYPE_K': 'f16',
                    'LLAMA_ARG_CACHE_TYPE_V': 'f16'}
    assert runtime == {**ref.spec['runtime'], 'max_model_len': 196608,
                       'env': expected_env}
    assert runtime['env']['LLAMA_ARG_FLASH_ATTN'] == 'on'
    assert req.capacity['max_model_len'] == 196608
    assert req.spec['placement'] == ref.spec['placement']
    assert req.spec['placement']['min_vram_gib'] == 23.9
    assert req.spec['placement']['weight_floor'] is False
    assert req.spec['revision'] == ref.spec['revision']
    assert req.compat_key != ref.compat_key
    deployment = Deployment('qwen4-f16-test', req.compat_key, req.engine,
                            req.sharing, req.capacity, req.spec,
                            {name: req.served}, DeploymentState.LIVE, 0, 0)
    rendered = render_compose([deployment], {deployment.id: [0]},
        images={'vllm': 'vllm:test', 'litellm': 'litellm:test', 'ollama': 'ollama:test'},
        ports={'ollama': 11434}, state={'runtime': '/cache/runtime'})
    service = rendered.compose['services'][f'llama-cpp-{name}']
    command = service['command']
    assert command[command.index('--ctx-size')+1] == '196608'
    assert command[command.index('--alias')+1] == name
    assert command[command.index('--lazy-mode')+1] == 'off'
    assert command[command.index('--fit')+1] == 'on'
    assert {k: service['environment'][k] for k in expected_env} == expected_env
    route = compose_catalog_route(name, req)
    assert route.max_input_tokens == 196608
    assert route.reasoning_efforts == ('none', 'low', 'high', 'xhigh')
    entry = route.entry()
    assert entry['model_info']['supports_reasoning'] is True
    assert entry['litellm_params']['allowed_openai_params'] == ['reasoning_effort']


def test_qwen4_vision_profile_matches_tested_projector_recipe():
    from copy import deepcopy
    from infer_stack.leasing.gateway import compose_catalog_route
    from infer_stack.vision import projector_edit, projector_disabled

    inv = simulate_inventory('2x24@8.6')
    inv['host_memory'] = {'available_kib': 92 * 1024**2}
    fragment = suggest_catalog(inv, all_models=True)
    baseline = IQ4_XS + '-128k-q8-eager'
    ref = fragment['endpoints'][baseline]
    # Reconstruct the operator's tested recipe via the public projector editor.
    projector = ('https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/'
                 '85a51187d937d87d799be9a10fa30732ee31432c/mmproj-F16.gguf')
    expected = projector_edit(ref, projector)
    expected['runtime']['env'].update(LLAMA_ARG_CACHE_TYPE_K='f16',
                                     LLAMA_ARG_CACHE_TYPE_V='f16')
    ep = fragment['endpoints'][VISION]
    assert ep == expected
    assert ep['placement'] == {'weight_floor': False, 'min_vram_gib': 23.9}
    assert ep['model'] == IQ4_XS
    assert fragment['models'][IQ4_XS]['revision'] in projector
    assert ep['runtime']['max_model_len'] == 131072
    assert ep['runtime']['gpu_memory_utilization'] == 0.92
    assert ep['runtime']['command'][-2:] == ['--mmproj-url', projector]
    assert '--no-mmproj-offload' not in ep['runtime']['command']
    assert not projector_disabled(ep['runtime'])
    assert all('supports_vision' not in fragment['endpoints'][name]
               and projector_disabled(fragment['endpoints'][name]['runtime'])
               for name in (EAGER | LAZY) - VISION_PROFILES)
    catalog = Catalog.from_dict(fragment)
    req = catalog.resolve_endpoint(VISION).to_request()
    assert req.served['supports_vision'] is True
    # Isolate projector identity from the difference in KV precision.
    text_ep = deepcopy(ref)
    text_ep['runtime']['env'].update(LLAMA_ARG_CACHE_TYPE_K='f16',
                                     LLAMA_ARG_CACHE_TYPE_V='f16')
    text_req = Catalog.from_dict({'models': fragment['models'],
                                  'endpoints': {VISION: text_ep}}).resolve_endpoint(VISION).to_request()
    assert req.compat_key != text_req.compat_key
    deployment = Deployment('qwen4-vision-test', req.compat_key, req.engine,
                            req.sharing, req.capacity, req.spec,
                            {VISION: req.served}, DeploymentState.LIVE, 0, 0)
    rendered = render_compose([deployment], {deployment.id: [1]},
        images={'vllm': 'vllm:test', 'litellm': 'litellm:test', 'ollama': 'ollama:test'},
        ports={'ollama': 11434}, state={'runtime': '/cache/runtime'})
    service = rendered.compose['services'][f'llama-cpp-{VISION}']
    command = service['command']
    assert command[command.index('--ctx-size')+1] == '131072'
    assert command[command.index('--alias')+1] == VISION
    assert command[command.index('--mmproj-url')+1] == projector
    assert '--no-mmproj' not in command
    for key, value in ep['runtime']['env'].items():
        assert service['environment'][key] == value
    route = compose_catalog_route(VISION, req)
    assert route.max_input_tokens == 131072
    assert route.reasoning_efforts == ('none', 'low', 'high', 'xhigh')
    assert route.entry()['model_info']['supports_vision'] is True
    assert route.entry()['model_info']['supports_reasoning'] is True
    rows = {r['name']: r for r in profile_choices(inv)}
    assert rows[VISION]['modalities'] == 'text, image'
    assert rows[VISION]['hardware_fit']
    assert all(rows[name]['modalities'] == 'text' for name in (EAGER | LAZY) - VISION_PROFILES)
    cluster = {r['name']: r for r in profile_choices(inv, kubeai=True)}
    assert not cluster[VISION]['backend_compatible']


@pytest.mark.parametrize('alias', sorted(VISION_PROFILES))
def test_qwen4_vision_explicit_import_remains_advisory_and_additive(alias):
    from infer_stack.leasing.catalog_edit import merge_catalog_fragment

    inv = simulate_inventory('1x16@8.6')
    inv['host_memory'] = {'available_kib': 14 * 1024**2}
    assert alias not in suggest_catalog(inv)['endpoints']
    row = {r['name']: r for r in profile_choices(inv)}[alias]
    assert not row['hardware_fit']
    assert row['modalities'] == 'text, image'
    frag = endpoint_fragment(discovery_catalog(inv, include_unfitting=True), alias)
    assert frag == row['fragment']
    assert frag['endpoints'][alias]['supports_vision'] is True
    assert 'gpu_indices' not in frag['endpoints'][alias]['placement']
    catalog, _ = merge_catalog_fragment({}, frag)
    assert catalog['models'] == frag['models']
    assert catalog['endpoints'] == frag['endpoints']
    assert merge_catalog_fragment(catalog, frag) == (catalog, [])
    # Toothbrush's locally registered alias may deliberately pin GPU 1.
    # Import must not silently replace that operator choice.
    catalog['endpoints'][alias]['placement']['gpu_indices'] = [1]
    with pytest.raises(ValueError, match='already exists and differs'):
        merge_catalog_fragment(catalog, frag)
    assert catalog['endpoints'][alias]['placement']['gpu_indices'] == [1]


def test_qwen4_196k_q8_vision_matches_measured_overrides():
    from copy import deepcopy
    from infer_stack.leasing.gateway import compose_catalog_route

    inv = simulate_inventory('2x24@8.6')
    inv['host_memory'] = {'available_kib': 92 * 1024**2}
    fragment = suggest_catalog(inv, all_models=True)
    base = fragment['endpoints'][VISION]
    expected = deepcopy(base)
    expected['runtime']['max_model_len'] = 196608
    expected['runtime']['env'].update(LLAMA_ARG_CACHE_TYPE_K='q8_0',
                                      LLAMA_ARG_CACHE_TYPE_V='q8_0')
    ep = fragment['endpoints'][VISION_LONG]
    assert ep == expected
    assert 'gpu_indices' not in ep['placement']
    catalog = Catalog.from_dict(fragment)
    req = catalog.resolve_endpoint(VISION_LONG).to_request()
    ref = catalog.resolve_endpoint(VISION).to_request()
    assert req.capacity['max_model_len'] == 196608
    assert req.compat_key != ref.compat_key
    assert req.served['supports_vision'] is True
    deployment = Deployment('qwen4-long-vision-test', req.compat_key, req.engine,
                            req.sharing, req.capacity, req.spec,
                            {VISION_LONG: req.served}, DeploymentState.LIVE, 0, 0)
    rendered = render_compose([deployment], {deployment.id: [1]},
        images={'vllm': 'vllm:test', 'litellm': 'litellm:test', 'ollama': 'ollama:test'},
        ports={'ollama': 11434}, state={'runtime': '/cache/runtime'})
    service = rendered.compose['services'][f'llama-cpp-{VISION_LONG}']
    command = service['command']
    assert command[command.index('--ctx-size') + 1] == '196608'
    assert command[command.index('--alias') + 1] == VISION_LONG
    assert command[command.index('--mmproj-url') + 1].endswith('/mmproj-F16.gguf')
    assert '--no-mmproj' not in command and '--no-mmproj-offload' not in command
    assert command[command.index('--lazy-mode') + 1] == 'off'
    assert command[command.index('--fit') + 1] == 'on'
    for key, value in ep['runtime']['env'].items():
        assert service['environment'][key] == value
    route = compose_catalog_route(VISION_LONG, req)
    assert route.max_input_tokens == 196608
    assert route.reasoning_efforts == ('none', 'low', 'high', 'xhigh')
    assert route.entry()['model_info']['supports_vision'] is True
    rows = {r['name']: r for r in profile_choices(inv)}
    assert rows[VISION_LONG]['modalities'] == 'text, image'
    assert rows[VISION_LONG]['hardware_fit']
    cluster = {r['name']: r for r in profile_choices(inv, kubeai=True)}
    assert not cluster[VISION_LONG]['backend_compatible']
