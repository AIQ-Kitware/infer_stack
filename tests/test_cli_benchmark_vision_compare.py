"""Exercise the actual CLI argument wiring without a GPU or gateway."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip('kwconf')
from infer_stack.benchmark import bundle, hardware, runner
from infer_stack.cli import commands_benchmark as cli
from infer_stack.hardware import simulate_inventory
from infer_stack.leasing import Catalog
from infer_stack.vision import solid_color
from test_leasing_profile import cat


@pytest.fixture(autouse=True)
def cli_logs(monkeypatch, benchmark_logs):
    # Keep the capture sink rather than resetting process-global loguru sinks.
    from infer_stack._log import logger
    monkeypatch.setattr('infer_stack._log.configure_logging', lambda: logger)
    return benchmark_logs


@pytest.fixture
def cli_backend(tmp_path, monkeypatch):
    from infer_stack import leasing
    from infer_stack.benchmark import execution
    source = cat('example', supports_vision=True)
    catalog = Catalog.from_dict(source)
    class FakeBackend:
        litellm = True
        inventory = simulate_inventory('2x24')
    controller = NS(backend=FakeBackend(), invocation_profile=lambda: {'catalogs': [source]})
    controller.backend.catalog = catalog
    monkeypatch.setattr(leasing, 'ComposeBackend', FakeBackend)
    monkeypatch.setattr(cli, '_open_controller', lambda config: controller)
    monkeypatch.setattr(cli, '_requests_catalog', lambda *a: catalog)
    monkeypatch.setattr(cli, '_catalog_path', lambda config: tmp_path / 'missing.yaml')
    monkeypatch.setattr(hardware, 'host_facts', lambda: {'hostname': 'test', 'machine_id_hash': 'test'})
    captured = []
    def execute(*args, **kwargs):
        captured.append((args, kwargs))
        return 0
    monkeypatch.setattr(execution, 'execute', execute)
    return NS(controller=controller, captured=captured, catalog=catalog)


@pytest.mark.parametrize('custom', [False, True])
def test_compare_vision_cli(tmp_path, cli_backend, custom):
    image = solid_color('red', size=224)
    image_file = tmp_path / 'test.png'
    image_file.write_bytes(image.data)
    argv = ['example', '--compare-vision', '--backend', 'compose', '--allowed-gpus', '1',
            '--contexts', '8192,32768,114688', '--generation-tokens', '256',
            '--repeats', '1', '--timeout', '7200', '--request-timeout', '3600',
            '--output', str(tmp_path / 'report'), '--results', str(tmp_path / 'ledger.jsonl')]
    if custom:
        argv += ['--image', str(image_file)]
    assert cli.BenchmarkRunCLI.main(argv=argv) == 0
    args, kw = cli_backend.captured[0]
    controller, config, cases, options, actual_image = args
    assert controller is cli_backend.controller and cases[0].endpoint.alias == 'example'
    assert options['modalities'] == ['text', 'image']
    assert options['contexts'] == [8192, 32768, 114688]
    assert options['generation_tokens'] == 256
    assert actual_image == (image if custom else solid_color('blue', size=512))
    assert config.allowed_gpus == '1'
    assert kw['archive'] == tmp_path / 'report' / 'results.zip'


def test_compare_vision_cli_conflicting_flags(cli_logs):
    with pytest.raises(SystemExit) as exc:
        cli.BenchmarkRunCLI.main(argv=['example', '--compare-vision', '--vision'])
    assert exc.value.code == 1
    assert any('already includes a vision workload' in msg for level, msg in cli_logs if level == 'ERROR')


def test_native_override_and_preset(cli_backend):
    assert cli.BenchmarkRunCLI.main(argv=['example', '--suite', 'long-context', '--set',
        'runtime.max_model_len=196608', '--compare-vision', '--backend', 'compose',
        '--allowed-gpus', '1', '--plan-only']) == 0
    args, kw = cli_backend.captured[0]
    assert args[2][0].endpoint.to_request().spec['runtime']['max_model_len'] == 196608
    assert args[2][0].endpoint.alias.startswith('bench-')
    assert args[3]['contexts'] == [8192, 32768, 114688, 163840, 188416]
    assert args[3]['generation_tokens'] == 256
    assert kw['plan_only']


def test_suite_cli_and_offline_commands(tmp_path, cli_backend, capsys, cli_logs):
    suite = tmp_path / 'suite.yaml'
    suite.write_text('schema: infer-stack-benchmark-suite/1\nname: test\nendpoints:\n'
                     '  - profile: example\n    matrix:\n      runtime.max_model_len: [4096, 8192]\n'
                     'workload:\n  contexts: [1024, 2048]\n  modalities: [text, image]\n')
    assert cli.BenchmarkRunCLI.main(argv=['--suite', str(suite), '--backend', 'compose', '--allowed-gpus', '1']) == 0
    args, kw = cli_backend.captured[0]
    assert len(args[2]) == 2 and kw['skip_incompatible']
    with pytest.raises(SystemExit) as exc:
        cli.BenchmarkRunCLI.main(argv=['--suite', str(suite), '--contexts', '2048'])
    assert exc.value.code == 1
    assert any('defines its endpoints and workload' in msg for level, msg in cli_logs if level == 'ERROR')
    ledger = tmp_path / 'ledger.jsonl'
    runner.emit(ledger, runner.record_base('run', 'example', {}, {}), kind='endpoint', status='failed')
    dest = tmp_path / 'results.zip'
    assert cli.BenchmarkExportCLI.main(argv=[str(ledger), '--output', str(dest)]) == 0
    assert len(bundle.read_archive(dest)) == 1
    assert f'Archive: {dest}' in capsys.readouterr().out
    assert cli.BenchmarkReportCLI.main(argv=[str(dest), '--output', str(tmp_path / 'report')]) == 0
    assert (tmp_path / 'report' / 'report.html').is_file()
    out = capsys.readouterr().out
    assert f'Report: {tmp_path / "report" / "report.html"}' in out
    assert f'Report directory: {tmp_path / "report"}' in out
    assert cli.BenchmarkCampaignStatusCLI.main(argv=[str(dest), '--json']) == 0
    assert capsys.readouterr().out.strip() == '[]'


def test_failed_campaign_propagates_process_exit(cli_backend, monkeypatch):
    from infer_stack.benchmark import execution
    from infer_stack.cli import main
    monkeypatch.setattr(execution, 'execute', lambda *a, **kw: 1)
    with pytest.raises(SystemExit) as exc:
        main(['benchmark', 'run', 'example', '--backend', 'compose', '--allowed-gpus', '1'])
    assert exc.value.code == 1


@pytest.mark.parametrize('modal', [False, True])
@pytest.mark.parametrize('grouped', [False, True])
def test_multiple_overrides_reach_resolved_case(cli_backend, modal, grouped):
    from infer_stack.cli import ManageCLI
    edits = ['runtime.max_model_len=196608',
             'runtime.env.LLAMA_ARG_CACHE_TYPE_K=q8_0',
             'runtime.env.LLAMA_ARG_CACHE_TYPE_V=q8_0']
    argv = ['example', '--compare-vision', '--backend', 'compose', '--allowed-gpus', '1']
    if grouped:
        argv += ['--set', *edits]
    else:
        argv += ['--set', edits[0], '--fields', edits[1], '--set', edits[2]]
    argv += ['--plan-only']
    if modal:
        assert ManageCLI.main(argv=['benchmark', 'run', *argv]) == 0
    else:
        assert cli.BenchmarkRunCLI.main(argv=argv) == 0
    args, _ = cli_backend.captured[0]
    case = args[2][0]
    assert case.changes == {'runtime.max_model_len': 196608,
                            'runtime.env.LLAMA_ARG_CACHE_TYPE_K': 'q8_0',
                            'runtime.env.LLAMA_ARG_CACHE_TYPE_V': 'q8_0'}
    runtime = case.endpoint.to_request().spec['runtime']
    assert runtime['max_model_len'] == 196608
    assert runtime['env']['LLAMA_ARG_CACHE_TYPE_K'] == 'q8_0'
    assert runtime['env']['LLAMA_ARG_CACHE_TYPE_V'] == 'q8_0'


def test_repeated_duplicate_override_is_rejected(cli_backend, cli_logs):
    with pytest.raises(SystemExit) as exc:
        cli.BenchmarkRunCLI.main(argv=['example', '--set', 'runtime.max_model_len=4096',
                                      '--set', 'runtime.max_model_len=8192'])
    assert exc.value.code == 1
    assert not cli_backend.captured
    assert any('distinct --set' in msg for level, msg in cli_logs if level == 'ERROR')


def test_repeatable_resume_arguments():
    config = cli.BenchmarkRunCLI.cli(argv=['example', '--resume', 'a.zip',
                                          '--resume', 'b.zip', 'c.zip'])
    assert config.resume == ['a.zip', 'b.zip', 'c.zip']
