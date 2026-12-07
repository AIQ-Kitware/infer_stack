"""Artifact announcements stay copyable and do not pollute redirected stdout."""
import io
import re
import sys

import pytest

from infer_stack._terminal import print_artifact_path


class Stream(io.StringIO):
    def __init__(self, tty):
        super().__init__()
        self.tty = tty

    def isatty(self):
        return self.tty


@pytest.mark.parametrize('tty,term,force_color,linked', [
    (True, 'xterm-256color', False, True),
    (True, 'dumb', False, False),
    (False, 'xterm-256color', False, False),
    (False, 'xterm-256color', True, False),
])
def test_artifact_path_hyperlink(monkeypatch, tmp_path, tty, term, force_color, linked):
    out = Stream(tty)
    monkeypatch.setattr(sys, 'stdout', out)
    monkeypatch.setenv('TERM', term)
    monkeypatch.delenv('FORCE_COLOR', raising=False)
    monkeypatch.delenv('TTY_COMPATIBLE', raising=False)
    monkeypatch.delenv('NO_COLOR', raising=False)
    monkeypatch.delenv('CI', raising=False)
    monkeypatch.delenv('JUPYTER_COLUMNS', raising=False)
    if force_color:
        monkeypatch.setenv('FORCE_COLOR', '1')
    monkeypatch.chdir(tmp_path)
    path = tmp_path / 'my [report] #1 %.zip'
    print_artifact_path('Archive', path.name, suffix=' (complete)')
    text = out.getvalue()
    expected = f'Archive: {path} (complete)\n'
    if linked:
        # Rich may choose an arbitrary hyperlink ID; check destination, link
        # boundaries and complete visible text rather than the ID.
        assert re.search(r'\x1b\]8;[^;]*;' + re.escape(path.as_uri()) + r'\x1b\\', text)
        assert '\x1b]8;;\x1b\\' in text
        assert re.sub(r'\x1b\]8;[^\x1b]*\x1b\\', '', text) == expected
        assert '%20' in text and '%23' in text and '%25' in text
    else:
        assert text == expected
        assert '\x1b' not in text


def test_artifact_path_escapes_control_characters(monkeypatch, tmp_path):
    out = Stream(True)
    monkeypatch.setattr(sys, 'stdout', out)
    monkeypatch.setenv('TERM', 'xterm-256color')
    monkeypatch.delenv('TTY_COMPATIBLE', raising=False)
    path = tmp_path / 'line\nbad\x1bname.zip'
    print_artifact_path('Archive', path)
    text = out.getvalue()
    assert path.as_uri() in text
    assert r'line\nbad\x1bname.zip' in text
    assert text.count('\n') == 1
