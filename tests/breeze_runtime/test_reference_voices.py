"""Offline tests: no CUDA, reference audio, or model weights needed."""

import pytest

from infer_stack.runtime_images.breeze_tts2 import candidate_server, reference_voices


def test_voice_discovery_and_startup_default(tmp_path, monkeypatch):
    # A WAV-only old default and a transcript-only note are not usable pairs.
    (tmp_path / 'ryan.wav').write_bytes(b'audio fixture')
    (tmp_path / 'notes.txt').write_text('not a reference')
    (tmp_path / 'custom.wav').write_bytes(b'audio fixture')
    (tmp_path / 'custom.txt').write_text('sample transcript')
    (tmp_path / 'linked.wav').symlink_to('custom.wav')
    (tmp_path / 'linked.txt').write_text('sample transcript')
    (tmp_path / 'empty.wav').write_bytes(b'audio fixture')
    (tmp_path / 'empty.txt').write_text('   ')
    assert reference_voices.usable_voices(tmp_path) == ['custom', 'linked']
    monkeypatch.setattr(candidate_server, 'MANAGED_BREEZE', True)
    monkeypatch.setattr(candidate_server, 'VOICES_DIR', tmp_path)
    monkeypatch.setattr(candidate_server, 'REFERENCE_WAV', tmp_path / 'custom.wav')
    monkeypatch.setattr(candidate_server, 'MODEL_ALIAS', 'custom-speech')
    assert candidate_server.default_voice_name() == 'custom'
    payload = candidate_server.voice_discovery_payload()
    assert payload['default_voice'] == 'custom'
    assert payload['voices'] == ['custom', 'linked']
    assert all(row['model'] == 'custom-speech' for row in payload['data'])
    assert candidate_server.resolve_voice_files('default') == (tmp_path / 'custom.wav', 'sample transcript')
    # An explicit ryan request can still supply a transcript; it is not
    # silently redirected to a different speaker.
    assert candidate_server.resolve_voice_files('ryan') == (tmp_path / 'ryan.wav', None)
    (tmp_path / 'ryan.txt').write_text('valid transcript')
    assert candidate_server.default_voice_name() == 'ryan'


def test_missing_reference_pair(tmp_path):
    with pytest.raises(ValueError, match='WAV/transcript'):
        reference_voices.default_voice(reference_voices.usable_voices(tmp_path))


def test_managed_startup_synthesizes_discovered_voice(tmp_path, monkeypatch):
    import io
    import sys
    import wave

    (tmp_path / 'example.wav').write_bytes(b'audio fixture')
    (tmp_path / 'example.txt').write_text('sample transcript')
    audio = io.BytesIO()
    with wave.open(audio, 'wb') as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(8000)
        wav.writeframes(b'\x00\x00' * 8)
    calls = []

    class Runtime:
        device = 'cuda'

        def synthesize(self, body):
            calls.append(body)
            return audio.getvalue()

        def metadata(self):
            return {}

    class Server:
        def __init__(self, *_):
            pass

        def serve_forever(self):
            calls.append('listening')

    # main imports the bundled job queue in the Docker script's module layout.
    monkeypatch.syspath_prepend(str(candidate_server.Path(candidate_server.__file__).parent))
    monkeypatch.setattr(sys, 'argv', ['candidate_server.py'])
    monkeypatch.setattr(candidate_server, 'MANAGED_BREEZE', True)
    monkeypatch.setattr(candidate_server, 'BACKEND', 'breeze-tts2')
    monkeypatch.setattr(candidate_server, 'VOICES_DIR', tmp_path)
    monkeypatch.setattr(candidate_server, 'REFERENCE_WAV', tmp_path / 'missing.wav')
    monkeypatch.setattr(candidate_server, 'Runtime', Runtime)
    monkeypatch.setattr(candidate_server, 'ThreadingHTTPServer', Server)
    # Restore globals modified by main; do not leave a real job queue alive.
    monkeypatch.setattr(candidate_server, 'RUNTIME', None)
    monkeypatch.setattr(candidate_server, 'JOB_QUEUE', None)
    import speech_jobs
    monkeypatch.setattr(speech_jobs, 'SpeechJobQueue', lambda *_a, **_kw: object())
    monkeypatch.setenv('TTS_INFER_STACK_STARTUP_PROBE', '1')
    candidate_server.main()
    assert candidate_server.REFERENCE_WAV == tmp_path / 'example.wav'
    assert calls == [{'input': 'Ready.', 'voice': 'example', 'response_format': 'wav'}, 'listening']
