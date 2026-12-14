"""Portable defaults for the bundled Breeze runtime, not machine settings."""
from ipaddress import IPv4Address
import re

MODEL_ALIAS = 'breeze-tts2'
DEFAULTS = {
    'bind_address': '127.0.0.1',
    'port': 11441,
    'model_alias': MODEL_ALIAS,
    'gateway_timeout': 1800,
    'start_timeout': 1800,
    'fast': False,
    'longform_max_seconds': 45,
}


def runtime_settings(runtime):
    """Fill portable defaults for older catalogs and ledger records."""
    return {**DEFAULTS, **runtime}


def settings_errors(runtime):
    rt = runtime_settings(runtime)
    problems = []
    try:
        if not isinstance(rt['bind_address'], str) or not IPv4Address(rt['bind_address']).is_loopback:
            raise ValueError('not IPv4 loopback')
    except ValueError:
        problems.append('runtime.bind_address must be an IPv4 loopback address (speech has no authentication)')
    port = rt['port']
    if type(port) is not int or not 1 <= port <= 65535:
        problems.append('runtime.port must be an integer in 1..65535')
    alias = rt['model_alias']
    if not isinstance(alias, str) or not re.fullmatch(r'[A-Za-z0-9._-]+', alias):
        problems.append('runtime.model_alias must be a nonempty model name (letters, numbers, dots, underscores or hyphens)')
    for key in ('gateway_timeout', 'start_timeout', 'longform_max_seconds'):
        if type(rt[key]) is not int or rt[key] <= 0:
            problems.append(f'runtime.{key} must be a positive integer (seconds)')
    if type(rt['fast']) is not bool:
        problems.append('runtime.fast must be a boolean')
    return problems


def base_url(runtime):
    rt = runtime_settings(runtime)
    return f"http://{rt['bind_address']}:{rt['port']}/v1"
