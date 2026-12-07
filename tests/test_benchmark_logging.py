"""Exercise the real terminal formatter in an isolated process."""
import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize('tty,no_color,colored', [(True, False, True), (False, False, False), (True, True, False)])
def test_benchmark_logging_uses_standard_terminal_sink(tmp_path, tty, no_color, colored):
    script = """
import sys
from infer_stack._log import configure_logging
from infer_stack.benchmark import runner

class Stderr:
    def isatty(self):
        return sys.argv[2] == 'True'
    def write(self, text):
        return sys.__stderr__.write(text)
    def flush(self):
        return sys.__stderr__.flush()

sys.stderr = Stderr()
configure_logging()
runner.emit(sys.argv[1], runner.record_base('run', 'model', {}, {}),
            kind='trial', status='failed', target_context=8192, phase='fresh', reason='HTTP 500')
"""
    env = dict(os.environ, INFER_STACK_LOG_LEVEL='ERROR')
    env.pop('NO_COLOR', None)
    if no_color:
        env['NO_COLOR'] = '1'
    result = subprocess.run([sys.executable, '-c', script, str(tmp_path / 'ledger.jsonl'), str(tty)],
                            env=env, capture_output=True, text=True, check=True)
    assert result.stdout == ''
    assert 'ERROR' in result.stderr and 'failed (HTTP 500)' in result.stderr
    assert ('\x1b[31m' in result.stderr) is colored
    if not colored:
        assert '\x1b[' not in result.stderr
