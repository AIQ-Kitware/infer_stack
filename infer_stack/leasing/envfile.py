"""The endpoint descriptor + env-file a lease hands to a job.

This is the standard "here is the endpoint and the models" artifact the
inference-endpoint-injection brainstorm asked for, aligned with the
``contracts.py`` serving-profile-contract (same ``base_url`` / ``api_key_env`` /
``models`` shape). ``acquire`` / ``run`` emit it so a pipeline node sources one
file and gets a ready OpenAI-compatible client, instead of every team inventing
its own env-var contract.

The CLI supplies the backend's realized base URL; the null backend uses the
caller-supplied URL. Serving provenance describes the assigned launch spec.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .models import Deployment, Lease

LEASE_ENV = 'INFER_STACK_LEASE_ID'


def _request_model_name(payload: dict[str, Any], endpoint: str) -> str:
    """The name a client must pass as ``model`` to reach this endpoint."""
    return (
        payload.get('served_model_name')
        or payload.get('model')
        or endpoint
    )


def _endpoint_var(endpoint: str) -> str:
    slug = re.sub(r'[^A-Z0-9]+', '_', endpoint.upper()).strip('_')
    return f'INFER_STACK_ENDPOINT_{slug}'


def build_descriptor(
    lease: Lease | None,
    deployments: list[Deployment],
    *,
    base_url: str | None,
    api_key_env: str | None = 'LITELLM_MASTER_KEY',
    api_key: str | None = None,
    request_names: dict[str, str] | None = None,
    cuda_visible_devices: str | None = None,
    endpoints: list[str] | None = None,
) -> dict[str, Any]:
    """Build the endpoint descriptor for one lease, or for an access.

    ``endpoints`` are the aliases to describe, in order (default: the
    lease's). An endpoint a deployment serves gets its request name from
    ``request_names`` (behind a LiteLLM front door the client asks for the
    endpoint *alias*, not the upstream served name), else from the
    deployment; one no deployment serves (an external endpoint, reached
    through the front door) only from ``request_names``. Only the endpoints
    asked for are included (a coalesced deployment may serve more). With no
    lease -- an access to external endpoints only -- ``lease_id`` is
    ``None``, and the env-file carries no lease id.

    Example:
        >>> d = build_descriptor(None, [], base_url='http://h:1/v1',
        ...                      endpoints=['remote'], request_names={'remote': 'remote'})
        >>> d['lease_id'], d['endpoints']
        (None, {'remote': 'remote'})
    """
    wanted = list(lease.endpoints) if endpoints is None and lease is not None \
        else list(endpoints or [])
    from . import breeze
    speech = {}
    names: dict[str, str] = {}
    for deployment in deployments:
        for endpoint, payload in deployment.served.items():
            if endpoint in wanted:
                if deployment.engine == breeze.ENGINE:
                    rt = breeze.runtime_settings(deployment.spec['runtime'])
                    names[endpoint] = rt['model_alias']
                    speech[endpoint] = {'base_url': breeze.base_url(rt), 'model': rt['model_alias'],
                                        'protocol': 'speech', 'api_key': 'EMPTY'}
                elif request_names and endpoint in request_names:
                    names[endpoint] = request_names[endpoint]
                else:
                    names[endpoint] = _request_model_name(payload, endpoint)
    for endpoint in wanted:
        if endpoint not in names and request_names and endpoint in request_names:
            names[endpoint] = request_names[endpoint]
    # preserve the requested order
    ordered = {ep: names[ep] for ep in wanted if ep in names}
    descriptor: dict[str, Any] = {
        'schema_version': 1,
        'kind': 'infer-stack-endpoint',
        'lease_id': lease.id if lease is not None else None,
        'base_url': base_url,
        'api_key_env': api_key_env,
        'protocol': 'openai',
        'endpoints': ordered,
        'models': list(ordered.values()),
    }
    from .provenance import managed_provenance
    descriptor['serving_provenance'] = {
        endpoint: managed_provenance(deployment.engine, deployment.spec, payload)
        for deployment in deployments
        for endpoint, payload in deployment.served.items()
        if endpoint in wanted
    }
    if speech:
        descriptor['endpoint_connections'] = speech
        if len(speech) == len(ordered):
            connection = next(iter(speech.values()))
            descriptor.update(base_url=connection['base_url'], api_key_env=None, protocol='speech',
                              models=list(dict.fromkeys(c['model'] for c in speech.values())))
            api_key = 'EMPTY'
        else:
            descriptor['models'] = [m for ep, m in ordered.items() if ep not in speech]
    if api_key:
        descriptor['api_key'] = api_key
    if cuda_visible_devices is not None:
        descriptor['cuda_visible_devices'] = cuda_visible_devices
    return descriptor


def descriptor_env(descriptor: dict[str, Any]) -> dict[str, str]:
    """Flatten a descriptor into the env vars a job should see."""
    env: dict[str, str] = {}
    if descriptor.get('lease_id'):
        # No sentinel without a lease: `release --env-file` then has nothing
        # to find, which is the truth.
        env[LEASE_ENV] = descriptor['lease_id']
    if descriptor.get('base_url'):
        env['OPENAI_BASE_URL'] = descriptor['base_url']
    if descriptor.get('api_key'):
        # The actual key, so `source <env-file>` configures an OpenAI client
        # outright (OPENAI_BASE_URL + OPENAI_API_KEY) — no manual export.
        env['OPENAI_API_KEY'] = descriptor['api_key']
    if descriptor.get('api_key_env'):
        env['INFER_STACK_API_KEY_ENV'] = descriptor['api_key_env']
    for endpoint, model in descriptor.get('endpoints', {}).items():
        env[_endpoint_var(endpoint)] = model
    if descriptor.get('endpoint_connections'):
        connections = descriptor['endpoint_connections']
        for endpoint, connection in connections.items():
            env[_endpoint_var(endpoint) + '_BASE_URL'] = connection['base_url']
        first = next(iter(connections.values()))
        env['BREEZE_BASE_URL'] = first['base_url']
        env['BREEZE_MODEL'] = first['model']
    if descriptor.get('models'):
        env['INFER_STACK_MODELS'] = ','.join(descriptor['models'])
    if descriptor.get('cuda_visible_devices') is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(descriptor['cuda_visible_devices'])
    return env


def render_env_file(descriptor: dict[str, Any]) -> str:
    """Render the descriptor as a sourceable shell env-file.

    Example:
        >>> from infer_stack.leasing.models import Lease, Deployment, DeploymentState
        >>> lease = Lease('lease-1', 'me', 'active', 0.0, None, None, 0.0,
        ...     endpoints=['qwen-coder'])
        >>> grp = Deployment('g1', 'ck', 'vllm', 'shared-compatible', {},
        ...     {}, {'qwen-coder': {'served_model_name': 'qwen-coder'}},
        ...     DeploymentState.LIVE, 0.0, 0.0)
        >>> d = build_descriptor(lease, [grp], base_url='http://h:1/v1')
        >>> print(render_env_file(d), end='')
        export INFER_STACK_LEASE_ID=lease-1
        export OPENAI_BASE_URL=http://h:1/v1
        export INFER_STACK_API_KEY_ENV=LITELLM_MASTER_KEY
        export INFER_STACK_ENDPOINT_QWEN_CODER=qwen-coder
        export INFER_STACK_MODELS=qwen-coder
    """
    import shlex
    return ''.join(
        f'export {key}={shlex.quote(str(value))}\n'
        for key, value in descriptor_env(descriptor).items()
    )


def read_lease_id(env_file: str | Path) -> str | None:
    """Recover the lease id from a previously written env-file."""
    prefix = f'export {LEASE_ENV}='
    for line in Path(env_file).expanduser().read_text().splitlines():
        line = line.strip()
        if line.startswith(prefix):
            return line[len(prefix):].strip().strip('"').strip("'")
        if line.startswith(f'{LEASE_ENV}='):
            return line.split('=', 1)[1].strip().strip('"').strip("'")
    return None
