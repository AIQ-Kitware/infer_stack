"""Offline tests for the dev-only Local AI catalog importer."""

import pytest
import yaml

from dev.import_local_ai import build_fragment, register
from infer_stack.runtime_images import BREEZE_MODEL_REF, BREEZE_SOURCE_REF


@pytest.fixture
def local_ai(tmp_path):
    root = tmp_path / 'local-ai'
    service = root / 'services' / 'tts'
    service.mkdir(parents=True)
    model = tmp_path / 'custom weights' / 'BreezeBlue' / 'Breeze-TTS-2'
    model.mkdir(parents=True)
    (root / '.env').write_text(f'HF_REPOS_ROOT="{tmp_path / "unused"}"\n'
                              'TTS_BREEZE_FAST=0\nHF_TOKEN=not-for-export\n')
    (service / '.env').write_text(f'HF_REPOS_ROOT="{model.parents[1]}"\n'
                                 f'TTS_BREEZE_MODEL_REVISION={BREEZE_MODEL_REF}\n'
                                 f'TTS_BREEZE_SOURCE_REVISION={BREEZE_SOURCE_REF}\n'
                                 'TTS_BREEZE_FAST=1\nTTS_BREEZE_GPUS=0,1\n'
                                 'TTS_BREEZE_DTYPE=bf16\nTTS_BREEZE_LONGFORM_MAX_SECONDS=60\n'
                                 'TTS_BREEZE_PORT=19283\nTTS_BIND_ADDRESS=127.0.0.2\n'
                                 'TTS_BREEZE_MODEL_ALIAS=speech-custom\n'
                                 'TTS_BREEZE_START_TIMEOUT=711\nTTS_BREEZE_GATEWAY_TIMEOUT=901\n')
    (service / 'service.toml').write_text('''
[[models]]
name = "breeze-tts2"
source = "huggingface"
repository = "BreezeBlue/Breeze-TTS-2"
revision = "{TTS_BREEZE_MODEL_REVISION}"
destination = "{HF_REPOS_ROOT}/BreezeBlue/Breeze-TTS-2"
''')
    for file in ('config.json', 'generation_config.json', 'model.safetensors.index.json',
                 'model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'):
        (model / file).touch()
    (model / '.local-ai-revision').write_text(BREEZE_MODEL_REF)
    voices = service / 'voice-references'
    voices.mkdir()
    for name in ('ryan.wav', 'ryan.txt', 'custom.wav', 'custom.txt'):
        (voices / name).write_bytes(b'reference fixture')
    return root, model, voices


def test_single_auto_uses_saved_paths_and_settings(local_ai):
    root, model, voices = local_ai
    fragment = build_fragment(root)
    assert set(fragment) == {'models', 'endpoints'}
    assert set(fragment['endpoints']) == {'breeze-tts2'}
    entry = fragment['endpoints']['breeze-tts2']
    assert entry['protocol'] == 'speech' and entry['reclaim'] == 'stop'
    assert 'placement' not in entry
    assert entry['runtime'] == {'model_dir': str(model), 'voices_dir': str(voices),
                                'fast': True, 'longform_max_seconds': 60,
                                'bind_address': '127.0.0.2', 'port': 19283,
                                'model_alias': 'speech-custom', 'start_timeout': 711,
                                'gateway_timeout': 901}
    assert fragment['models']['breeze-tts2']['dtype'] == 'bfloat16'
    assert 'not-for-export' not in str(fragment)


def test_explicit_gpu_and_external_voices(local_ai, tmp_path):
    root, _, _ = local_ai
    external = tmp_path / 'other voices'
    fragment = build_fragment(root, endpoint='breeze-gpu1', voices_dir=external, gpu=1)
    entry = fragment['endpoints']['breeze-gpu1']
    assert entry['placement'] == {'gpu_indices': [1]}
    assert entry['runtime']['voices_dir'] == str(external)


@pytest.mark.parametrize('setting,match', [
    ('TTS_BREEZE_MODEL_REVISION=wrong', 'revision'),
    ('TTS_BREEZE_SOURCE_REVISION=wrong', 'revision'),
    ('TTS_BREEZE_PORT=65536', 'runtime.port'),
    ('TTS_BREEZE_PORT=garbage', 'PORT'),
    ('TTS_BIND_ADDRESS=0.0.0.0', 'loopback'),
    ('TTS_BREEZE_MODEL_ALIAS=invalid model', 'model_alias'),
    ('TTS_BREEZE_GATEWAY_TIMEOUT=0', 'gateway_timeout'),
    ('TTS_BREEZE_START_TIMEOUT=-1', 'start_timeout'),
    ('TTS_BREEZE_FAST=maybe', 'FAST'),
    ('TTS_BREEZE_LONGFORM_MAX_SECONDS=0', 'positive'),
])
def test_reject_unsupported_config(local_ai, setting, match):
    root, _, _ = local_ai
    with (root / 'services/tts/.env').open('a') as stream:
        stream.write(setting + '\n')
    with pytest.raises(ValueError, match=match):
        build_fragment(root)


def test_register_preserves_qwen_and_refuses_conflicts(local_ai, tmp_path):
    pytest.importorskip('ubelt')
    from infer_stack.leasing import Catalog

    root, _, _ = local_ai
    path = tmp_path / 'catalog.yaml'
    original = {'models': {'q': {'source': 'hf://example/qwen'}},
                'endpoints': {'qwen': {'engine': 'vllm', 'model': 'q',
                                       'placement': {'gpu_indices': [1]}}},
                'bundles': {'chat-only': ['qwen']}}
    path.write_text(yaml.safe_dump(original))
    old_bytes = path.read_bytes()
    fragment = build_fragment(root)
    assert register(fragment, path) == ['models:breeze-tts2', 'endpoints:breeze-tts2']
    assert path.read_bytes() == old_bytes
    register(fragment, path, apply=True)
    current = yaml.safe_load(path.read_text())
    for section, entries in original.items():
        for name, entry in entries.items():
            assert current[section][name] == entry
    request, = Catalog.load(path).resolve_requests(['breeze-tts2'])
    assert not request.spec['placement']
    assert register(fragment, path, apply=True) == []
    before = path.read_bytes()
    conflict = build_fragment(root, gpu=0)
    with pytest.raises(ValueError, match='already exists'):
        register(conflict, path, apply=True)
    assert path.read_bytes() == before


def test_missing_voice_does_not_write(local_ai, tmp_path):
    pytest.importorskip('ubelt')
    root, _, voices = local_ai
    (voices / 'ryan.txt').unlink()
    path = tmp_path / 'catalog.yaml'
    # An incomplete old default is fine when another usable reference exists.
    register(build_fragment(root), path)
    (voices / 'custom.txt').unlink()
    with pytest.raises(ValueError, match='WAV/transcript'):
        register(build_fragment(root), path, apply=True)
    assert not path.exists()


def test_breeze_addition_keeps_running_qwen_allocation_and_render(local_ai):
    pytest.importorskip('ubelt')
    from infer_stack.hardware import simulate_inventory
    from infer_stack.leasing import Catalog, Ledger, SqliteStore, plan_placement, render_compose
    from infer_stack.leasing import breeze
    from infer_stack.leasing.catalog_edit import merge_catalog_fragment

    root, _, _ = local_ai
    original = {'models': {'q': {'source': 'hf://example/qwen'}},
                'endpoints': {'qwen': {'engine': 'vllm', 'model': 'q'}}}
    updated, _ = merge_catalog_fragment(original, build_fragment(root))
    before, after = Catalog.from_dict(original), Catalog.from_dict(updated)
    ledger = Ledger(SqliteStore(':memory:'))
    qwen_lease = ledger.acquire('qwen-owner', before.resolve_requests(['qwen']))
    qwen = qwen_lease.deployments[0]
    speech_lease = ledger.acquire('speech-owner', after.resolve_requests(['breeze-tts2']))
    speech = speech_lease.deployments[0]
    assert speech_lease.lease.expires_at is None
    assert ledger.get_lease(qwen_lease.lease.id).state == 'active'
    inventory = simulate_inventory('2x80')
    hard = {qwen.id: [0]}
    plan = plan_placement([qwen, speech], inventory, hard=hard, required_ids={speech.id})
    assert plan.assignments == {qwen.id: [0], speech.id: [1]}
    assert not plan.errors
    full = plan_placement([qwen, speech], simulate_inventory('1x80'), hard=hard,
                          required_ids={speech.id})
    assert full.assignments == hard and full.errors
    options = dict(images={'vllm': 'test/vllm', 'ollama': 'test/ollama',
                           'litellm': 'test/litellm'}, ports={'ollama': 11434},
                   state={'runtime': '/tmp/inferstack'}, litellm=True)
    old = render_compose([qwen], hard, catalog=before, **options)
    new = render_compose([qwen, speech], plan.assignments, catalog=after, **options)
    assert not new.errors
    assert set(new.compose['services']) - set(old.compose['services']) == {
        breeze.worker_name(speech), breeze.GATEWAY}
    assert all(new.compose['services'][name] == config
               for name, config in old.compose['services'].items())
    assert new.litellm_config == old.litellm_config
    assert new.compose['services'][breeze.GATEWAY]['ports'] == ['127.0.0.2:19283:8000']
    assert new.compose['services'][breeze.GATEWAY]['environment']['BREEZE_GATEWAY_TIMEOUT'] == '901'
    assert new.compose['services'][breeze.worker_name(speech)]['healthcheck']['start_period'] == '711s'
