"""Exercise the actual CLI argument wiring without a GPU or gateway."""
from types import SimpleNamespace as NS

import pytest

pytest.importorskip('kwconf')
from infer_stack.benchmark import hardware, runner
from infer_stack.cli import commands_benchmark as cli
from infer_stack.vision import solid_color


@pytest.mark.parametrize('custom', [False, True])
def test_compare_vision_cli(tmp_path, monkeypatch, custom):
    from infer_stack import leasing
    image = solid_color('red', size=224)
    image_file = tmp_path / 'test.png'
    image_file.write_bytes(image.data)
    class FakeBackend:
        litellm = True
    controller = NS(backend=FakeBackend())
    endpoint = NS(alias='example')
    monkeypatch.setattr(leasing, 'ComposeBackend', FakeBackend)
    monkeypatch.setattr(cli, '_open_controller', lambda config: controller)
    monkeypatch.setattr(cli, '_requests_catalog', lambda *a: None)
    monkeypatch.setattr(cli, '_select', lambda catalog, names: [endpoint])
    monkeypatch.setattr(hardware, 'host_facts', lambda: {'hostname': 'test'})
    captured = []
    def benchmark(*args, **kwargs):
        captured.append((args, kwargs))
        return 0
    monkeypatch.setattr(runner, 'benchmark_endpoint', benchmark)
    argv = ['example', '--compare-vision', '--backend', 'compose', '--allowed-gpus', '1',
            '--contexts', '8192,32768,114688', '--generation-tokens', '256',
            '--repeats', '1', '--timeout', '7200', '--request-timeout', '3600',
            '--output', str(tmp_path / 'report'), '--results', str(tmp_path / 'ledger.jsonl')]
    if custom:
        argv += ['--image', str(image_file)]
    assert cli.BenchmarkRunCLI.main(argv=argv) == 0
    assert len(captured) == 1
    args, kw = captured[0]
    assert args[0] is controller and args[1] is endpoint
    assert kw['compare_vision'] is True
    assert kw['contexts'] == [8192, 32768, 114688]
    assert kw['generation_tokens'] == 256
    assert kw['image'] == (image if custom else solid_color('blue', size=512))
    assert args[2].allowed_gpus == '1'
    assert (tmp_path / 'report' / 'report.html').exists()


def test_compare_vision_cli_conflicting_flags():
    with pytest.raises(SystemExit, match='already includes a vision workload'):
        cli.BenchmarkRunCLI.main(argv=['example', '--compare-vision', '--vision'])
