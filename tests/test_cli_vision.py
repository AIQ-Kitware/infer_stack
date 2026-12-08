"""Exercise the real kwconf CLI; no model or gateway required."""
import base64
import json

import pytest
import yaml

from infer_stack.cli.commands_catalog import EndpointAddCLI, EndpointEditCLI
from infer_stack.cli.commands_leasing import TestCLI as SmokeCLI
from infer_stack.vision import solid_color
from test_vision import BASE, URL


def test_cli_projector_edit(tmp_path, capsys):
    path = tmp_path / 'catalog.yaml'
    path.write_text(yaml.safe_dump({'models': {'m': {'source': 'hf://org/m'}}, 'endpoints': {'a': BASE}}))
    original = path.read_text()
    assert EndpointEditCLI.main(argv=['a', '--catalog', str(path), '--vision-projector', URL,
                                     '--vision-cpu', '--dry-run']) == 0
    result = yaml.safe_load(capsys.readouterr().out)['endpoints']['a']
    assert result['supports_vision'] is True
    assert result['runtime']['command'][-3:] == ['--mmproj-url', URL, '--no-mmproj-offload']
    assert path.read_text() == original
    assert EndpointEditCLI.main(argv=['a', '--catalog', str(path), '--disable-vision', '--dry-run']) == 0
    assert yaml.safe_load(capsys.readouterr().out)['endpoints']['a']['supports_vision'] is False
    with pytest.raises(SystemExit, match='requires'):
        EndpointEditCLI.main(argv=['a', '--catalog', str(path), '--vision-cpu', '--dry-run'])
    assert EndpointAddCLI.main(argv=['b', '--catalog', str(path), '--model', 'm',
                                     '--supports-vision', 'true', '--dry-run']) == 0
    assert yaml.safe_load(capsys.readouterr().out)['endpoints']['b']['supports_vision'] is True


@pytest.mark.parametrize('blind', [False, True])
def test_cli_vision_smoke_requires_two_distinct_answers(monkeypatch, capsys, blind):
    from types import SimpleNamespace as NS
    images = {solid_color(color).data: color for color in ('red', 'blue')}
    seen = []
    def post(url, **kw):
        parts = kw['json']['messages'][0]['content']
        raw = base64.b64decode(parts[0]['image_url']['url'].split(',', 1)[1])
        seen.append((raw, parts[1]['text']))
        answer = 'red' if blind else images[raw]
        return NS(status_code=200, json=lambda: {'choices': [{'message': {'content': answer}}]})
    monkeypatch.setattr('requests.post', post)
    assert SmokeCLI.main(argv=['a', '--base-url', 'http://box/v1', '--vision', '--json']) == int(blind)
    got = json.loads(capsys.readouterr().out)
    assert got['ok'] is (not blind)
    assert len(seen) == 2 and seen[0][0] != seen[1][0] and seen[0][1] == seen[1][1]


def test_cli_vision_requires_chat():
    with pytest.raises(SystemExit, match='chat protocol'):
        SmokeCLI.main(argv=['a', '--vision', '--protocol', 'completions'])
