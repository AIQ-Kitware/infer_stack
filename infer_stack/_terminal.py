"""Human-readable artifact paths on stdout, with terminal file hyperlinks."""
from __future__ import annotations

import sys
from pathlib import Path


def print_artifact_path(label: str, path: str | Path, *, suffix: str = '') -> None:
    """Print an absolute path, linked via OSC 8 on a capable TTY.

    The visible text stays useful for copying, and redirected stdout contains
    no terminal escape sequences (even with Rich's FORCE_COLOR set). Link to
    the file or directory on the executing host, not a guessed remote URL.
    Call only when the artifact exists, or to announce an intended ledger path.
    """
    absolute = Path(path).expanduser().absolute()
    # Filenames can contain control characters. Encode the URI with pathlib,
    # and render control/nonprinting characters literally in the visible label.
    display = ''.join(c if c.isprintable() else repr(c)[1:-1] for c in str(absolute))
    stream = sys.stdout
    if stream.isatty():
        from rich.console import Console
        from rich.style import Style
        from rich.text import Text

        console = Console(file=stream)
        if console.is_terminal and not console.is_dumb_terminal:
            line = Text(f'{label}: ')
            line.append(display, style=Style(link=absolute.as_uri()))
            line.append(suffix)
            console.print(line, soft_wrap=True)
            stream.flush()
            return
    print(f'{label}: {display}{suffix}', file=stream, flush=True)
