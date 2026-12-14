"""Find usable reference audio/transcript pairs without assuming a voice name."""
from pathlib import Path


def usable_voices(directory: Path) -> list[str]:
    """Names understood by the candidate server, with readable, nonempty pairs.

    Audio decoding is intentionally deferred to the real startup synthesis.
    Symlinks within the mounted directory work just like ordinary files.
    """
    names = []
    for wav in directory.glob('*.wav'):
        name = wav.stem
        if name != name.lower().strip() or not name.strip() or name in {'.', '..'}:
            continue
        try:
            if (wav.is_file() and wav.stat().st_size > 0
                    and wav.with_suffix('.txt').read_text(encoding='utf-8').strip()):
                names.append(name)
        except (OSError, UnicodeError):
            continue
    return sorted(names)


def default_voice(names: list[str]) -> str:
    if not names:
        raise ValueError('Breeze requires at least one readable, nonempty WAV/transcript (.wav/.txt) pair')
    # Preserve the upstream default when available, never fabricate an alias.
    return 'ryan' if 'ryan' in names else names[0]
