"""Construct a native, transient speed/context study for a paired GPU host.

No host paths or physical GPU indices are baked into the study. The caller
supplies the three existing matched endpoint profiles and their GPU pins.
"""
from __future__ import annotations

SPEED_CONTEXTS = '8192,28672,57344,114688,184320,237568'
SPEED_GENERATION_TOKENS = 512
SCREEN_CONTEXTS = '8192,28672'
REFINE_CONTEXTS = '8192,28672,57344'
# Prioritize the operating region before the common-size control.
LONG_SESSION_CONTEXTS = '147456,98304'
SCREEN_BUDGET_SECONDS = 900


def _tensor_command(command):
    """Disable auto-fitting for the experimental tensor split.

    The command's explicit --fit takes precedence over the environment.
    Preserve the model, pinned URL, context template, and sampling flags.
    """
    cmd = list(command)
    found = False
    for i, arg in enumerate(cmd):
        if arg in ('--fit', '-fit'):
            if found or i + 1 == len(cmd) or cmd[i + 1] not in ('on', 'off'):
                raise ValueError('ambiguous llama.cpp --fit option')
            cmd[i + 1] = 'off'
            found = True
        elif isinstance(arg, str) and arg.startswith(('--fit=', '-fit=')):
            if found or arg.split('=', 1)[1] not in ('on', 'off'):
                raise ValueError('ambiguous llama.cpp --fit option')
            cmd[i] = arg.split('=', 1)[0] + '=off'
            found = True
    if not found:
        cmd.extend(['--fit', 'off'])
    return cmd


def performance_suite(args, expected, endpoints, *, screening=False, screen_stage='initial'):
    """Return a normal benchmark suite; pins are explicit, not inherited.

    Compare the existing model at common prompt lengths, including long input
    and long output. No catalog writes or alternate benchmark implementation.
    """
    q0, q1, dual = args.qwen
    source = [endpoints[n] for n in args.qwen]
    if len({e['model'] for e in source}) != 1:
        raise ValueError('Qwen performance profiles must use the same model')
    runtimes = [e['runtime'] for e in source]
    if any(rt.get('image') != runtimes[0].get('image') or
           rt.get('command') != runtimes[0].get('command') for rt in runtimes):
        raise ValueError('Qwen performance profiles must use the same image and command')
    # The pinned recipe uses env for these knobs. Fail rather than claim a
    # controlled comparison if a caller's explicit command shadows them.
    for arg in runtimes[0]['command']:
        if isinstance(arg, str) and arg.split('=', 1)[0] in {
            '--split-mode', '-sm', '--tensor-split', '-ts', '--cache-type-k', '-ctk',
            '--cache-type-v', '-ctv', '--gpu-layers', '--n-gpu-layers', '-ngl',
        }:
            raise ValueError('performance sweep expects split/cache/layer controls in runtime.env')

    def entry(name, capacity, *, split='layer', cache='q8_0', ratio=None, tensor=False):
        changes = {
            'placement.gpu_indices': list(expected[name]),
            'runtime.max_model_len': capacity,
            'runtime.env.LLAMA_ARG_SPLIT_MODE': split,
            'runtime.env.LLAMA_ARG_CACHE_TYPE_K': cache,
            'runtime.env.LLAMA_ARG_CACHE_TYPE_V': cache,
        }
        if ratio is not None:
            changes['runtime.env.LLAMA_ARG_TENSOR_SPLIT'] = ratio
        if tensor:
            changes['runtime.command'] = _tensor_command(endpoints[name]['runtime']['command'])
            changes['runtime.env.LLAMA_ARG_FIT'] = 'off'
            changes['runtime.env.LLAMA_ARG_N_GPU_LAYERS'] = 'all'
        return {'profile': name, 'set': changes}

    favor_second = '1,2' if expected[dual][1] == expected[q1][0] else '2,1'
    if screening and screen_stage == 'long-session':
        # At 75% occupancy of 192 Ki and 128 Ki, respectively. The
        # common 96 Ki target also separates capacity from actual prompt
        # length. Prioritize the matched long-context precision pair.
        if endpoints[dual]['runtime'].get('env', {}).get('LLAMA_ARG_TENSOR_SPLIT'):
            raise ValueError('long-session comparison requires an automatically balanced dual profile')
        cases = [entry(dual, 196608),
                 entry(dual, 196608, cache='f16'),
                 entry(q1, 131072)]
    elif screening and screen_stage == 'refine':
        # Isolate cache precision at the promising asymmetric split, then
        # isolate placement at F16. Recheck the noisy single-GPU baseline
        # and sample higher capacity only after the matched comparisons.
        cases = [entry(dual, 131072, cache='f16', ratio=favor_second),
                 entry(dual, 131072, ratio=favor_second),
                 entry(dual, 131072, cache='f16'),
                 entry(q1, 131072),
                 entry(dual, 196608, cache='f16', ratio=favor_second)]
    elif screening:
        # Spend the first few model loads on the actual open questions. The
        # first GPU's 128 Ki baseline is already available from the full study.
        # Keep the matched layer/tensor pair adjacent; try the more speculative
        # asymmetric placement last, in case the deadline truncates the sweep.
        cases = [entry(q1, 131072), entry(dual, 131072), entry(dual, 196608),
                 entry(dual, 65536, cache='f16'),
                 entry(dual, 65536, split='tensor', cache='f16', tensor=True),
                 entry(dual, 131072, ratio=favor_second)]
    else:
        cases = []
        for name in (q0, q1):
            for capacity in (32768, 65536, 131072, 196608, 262144):
                cases.append(entry(name, capacity))
        for capacity in (65536, 131072, 196608, 262144):
            cases.append(entry(dual, capacity))
        # F16 is another plausible speed/capacity tradeoff, not just a tensor requirement.
        for name in (q0, q1, dual):
            cases.append(entry(name, 131072, cache='f16'))
        cases.append(entry(dual, 196608, cache='f16'))
        for ratio in ('2,1', '1,2'):
            cases.append(entry(dual, 131072, ratio=ratio))
        # Same K/V precision and configured context for the layer/tensor comparison.
        # True tensor splitting is experimental and incompatible with quantized KV
        # on the pinned llama.cpp source; do not conflate it with the layer sweep.
        cases.append(entry(dual, 65536, cache='f16'))
        cases.append(entry(dual, 65536, split='tensor', cache='f16', tensor=True))
    return {
        'schema': 'infer-stack-benchmark-suite/1',
        'name': ({'initial': 'qwen-speed-context-screen',
                  'refine': 'qwen-speed-context-refine',
                  'long-session': 'qwen-long-session-screen'}[screen_stage]
                 if screening else 'qwen-speed-context-study'),
        'endpoints': cases,
        'workload': {
            'contexts': [int(x.strip()) for x in args.contexts.split(',')],
            'generation_tokens': args.generation_tokens,
            'repeats': args.repeats,
            'modalities': ['text'],
        },
        'execution': {
            'timeout': min(args.timeout, 180) if screening else args.timeout,
            # Near-full fresh prefill can exceed the short screen's 90 s.
            # The independent wall-clock screen budget still caps the run.
            'request_timeout': min(args.timeout, 240 if screen_stage == 'long-session' else 90)
                               if screening else args.timeout,
            'incompatible_hardware': 'skip',
        },
    }
