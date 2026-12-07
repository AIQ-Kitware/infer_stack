"""Readable, dependency-free reports from local or collected JSONL ledgers."""
from __future__ import annotations

import csv
import hashlib
import html
import json
import os
import statistics
import tempfile
from contextlib import contextmanager
from pathlib import Path

from . import dashboard


def _stable(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def _identity(row):
    # Never aggregate across physical devices, configured runtimes, actual
    # image IDs, different driver/BIOS revisions or workload options.
    gpus = [{k: g.get(k) for k in ('uuid', 'name', 'pci.bus_id', 'driver_version', 'vbios_version',
                                     'pcie.link.gen.max', 'pcie.link.width.max', 'power.limit')}
            | {'index_if_no_uuid': g.get('index') if not g.get('uuid') else None,
               'pci_path': [{k: p.get(k) for k in ('bdf', 'max_link_speed', 'max_link_width')}
                            for p in g.get('pci_path', [])]} for g in row.get('gpus', [])]
    host = row.get('host', {})
    return {'host': host, 'gpus': gpus, 'provenance': row.get('provenance', {}),
            'image': row.get('runtime_image', {}).get('image_id'),
            'settings': row.get('settings', {}), 'endpoint': row['endpoint'],
            'infer_stack_version': row.get('infer_stack_version'),
            'unidentified_run': row.get('run_id') if not gpus or any(not g.get('uuid') for g in gpus) else None}


def _median(rows, key):
    values = [r.get('metrics', {}).get(key) for r in rows]
    values = [v for v in values if isinstance(v, (int, float))]
    return statistics.median(values) if values else None


def _host_summary(rows):
    # System-wide counter deltas, not per-process accounting. Report the
    # largest swap/CPU-pressure observation and minimum available memory.
    ins, outs, busy, available = [], [], [], []
    for row in rows:
        samples = row.get('host_telemetry') or []
        for sample in samples:
            v = sample.get('memory', {}).get('available_kib')
            if isinstance(v, int):
                available.append(v / 1048576)
        if len(samples) < 2:
            continue
        first, last = samples[0], samples[-1]
        for key, dest in [('pswpin', ins), ('pswpout', outs)]:
            a, b = first.get(key), last.get(key)
            if isinstance(a, int) and isinstance(b, int) and b >= a:
                dest.append(b - a)
        a, b = first.get('cpu_ticks', {}), last.get('cpu_ticks', {})
        if a and a.keys() == b.keys() and {'idle', 'iowait'} <= a.keys():
            delta = {k: b[k] - a[k] for k in a}
            total = sum(delta.values())
            if total > 0 and all(v >= 0 for v in delta.values()):
                busy.append(100 * (total - delta['idle'] - delta['iowait']) / total)
    return {'peak_host_cpu_pct': max(busy, default=None),
            'min_host_available_gib': min(available, default=None),
            'max_swap_in_pages': max(ins, default=None), 'max_swap_out_pages': max(outs, default=None)}


def summarize(records):
    groups = {}
    identities = {}
    for row in records:
        if row.get('kind') != 'trial':
            continue
        ident = _identity(row)
        digest = hashlib.sha256(_stable(ident).encode()).hexdigest()[:16]
        identities[digest] = ident
        groups.setdefault((digest, row.get('target_context'), row.get('phase')), []).append(row)
    result = []
    for (digest, target, phase), rows in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1] or 0, x[0][2] or '')):
        ident = identities[digest]
        ok = [r for r in rows if r['status'] == 'ok']
        gpu = '; '.join(f"{g.get('name')} {g.get('pci.bus_id') or '?'} {g.get('uuid') or '?'}" for g in ident['gpus']) or 'unobserved'
        links = set()
        peak = None
        for r in ok:
            for s in r.get('telemetry', []):
                if s.get('pcie.link.gen.current') and s.get('pcie.link.width.current'):
                    links.add(f"{s['uuid']}: Gen{s['pcie.link.gen.current']} x{s['pcie.link.width.current']}")
                try:
                    memory = float(s['memory.used'])
                    peak = memory if peak is None else max(peak, memory)
                except (KeyError, ValueError, TypeError):
                    pass
        result.append({'configuration': digest, 'endpoint': ident['endpoint'], 'host': ident['host'].get('hostname'),
                       'engine': ((ident.get('provenance') or {}).get('payload') or {}).get('engine'),
                       'gpu': gpu, 'target': target, 'phase': phase, 'ok': len(ok), 'total': len(rows),
                       'prompt_tokens': _median(ok, 'prompt_tokens'), 'completion_tokens': _median(ok, 'completion_tokens'),
                       'ttft_s': _median(ok, 'ttft_seconds'), 'elapsed_s': _median(ok, 'elapsed_seconds'),
                       'stream_tps': _median(ok, 'stream_tps_estimate'),
                       'e2e_tps': _median(ok, 'e2e_completion_tps'), 'prompt_per_ttft': _median(ok, 'prompt_tokens_per_ttft'),
                       'cached_tokens': _median(ok, 'cached_prompt_tokens'), 'peak_gpu_mib': peak,
                       'observed_links': '; '.join(sorted(links)), **_host_summary(rows),
                       'reason': '; '.join(sorted({str(r['reason']) for r in rows if r.get('reason')}))})
    return result, identities



# The comparison ID identifies a single acquisition, not an arbitrary pair
# of historical configurations. Never mix runs, repetitions, or prefix phases.
VISION_METRICS = ('prompt_tokens', 'completion_tokens', 'ttft_seconds',
                  'stream_tps_estimate', 'e2e_completion_tps')
VISION_COLUMNS = ('run_id', 'comparison', 'endpoint', 'host', 'target', 'phase',
                  'planned_pairs', 'text_ok', 'vision_ok', 'paired_ok',
                  *(f'{mode}_{metric}' for metric in VISION_METRICS
                    for mode in ('text', 'vision')),
                  'ttft_change_pct', 'stream_tps_change_pct', 'e2e_tps_change_pct')
VISION_NOTES = ('Matched repetitions on the same acquired deployment, at the same approximate total prompt '
                'context and prefix phase. Text runs first; the vision sweep reuses one image, so neither '
                'cold image encoding nor order effects are isolated. Only successful matched pairs contribute '
                'to medians; metric values require both sides to report them. Percent change is the median '
                'of paired (image/text - 1) × 100; positive latency and negative throughput are slower. '
                'Missing or failed pairs are not treated as zero. This compares sending an image against '
                'text on a vision-enabled endpoint, not enabling the projector against disabling it.')


def summarize_vision_comparisons(records):
    groups = {}
    for row in records:
        comparison = row.get('vision_comparison')
        if not comparison:
            continue
        group_key = (row['run_id'], comparison, row['endpoint'], row.get('host', {}).get('hostname'))
        group = groups.setdefault(group_key, {'targets': set(), 'repeats': 0, 'slots': {}})
        group['targets'].update(row.get('comparison_targets', []))
        group['repeats'] = max(group['repeats'], row.get('comparison_repeats', 0))
        if row.get('kind') == 'trial' and row.get('vision_mode') in ('text', 'vision'):
            slot = (row['target_context'], row['phase'], row['repeat'], row['vision_mode'])
            group['slots'].setdefault(slot, []).append(row)
    result = []
    for (run_id, comparison, endpoint, host), group in sorted(groups.items(), key=lambda item: str(item[0])):
        for target in sorted(group['targets']):
            for phase in dashboard.PHASES:
                pairs = []
                counts = {'text': 0, 'vision': 0}
                for repeat in range(group['repeats']):
                    sides = []
                    for mode in ('text', 'vision'):
                        rows = group['slots'].get((target, phase, repeat, mode), [])
                        row = rows[0] if len(rows) == 1 and rows[0]['status'] == 'ok' else None
                        sides.append(row)
                        counts[mode] += int(row is not None)
                    text, vision = sides
                    if text is None or vision is None:
                        continue
                    # Defend against accidentally combining observations from
                    # different placements or settings even under the same ID.
                    def comparable(row):
                        identity = _identity(row)
                        identity['settings'] = {k: v for k, v in identity['settings'].items()
                                                if k not in ('workload', 'image', 'image_prefix')}
                        return identity, row.get('deployment_id'), row.get('assigned_gpu_indices')
                    if comparable(text) == comparable(vision):
                        pairs.append((text, vision))
                item = {'run_id': run_id, 'comparison': comparison, 'endpoint': endpoint,
                        'host': host, 'target': target, 'phase': phase,
                        'planned_pairs': group['repeats'], 'text_ok': counts['text'],
                        'vision_ok': counts['vision'], 'paired_ok': len(pairs)}
                changes = {'ttft_seconds': 'ttft_change_pct', 'stream_tps_estimate': 'stream_tps_change_pct',
                           'e2e_completion_tps': 'e2e_tps_change_pct'}
                for metric in VISION_METRICS:
                    values = [(a.get('metrics', {}).get(metric), b.get('metrics', {}).get(metric))
                              for a, b in pairs]
                    values = [(a, b) for a, b in values if dashboard.number(a) and dashboard.number(b)]
                    item[f'text_{metric}'] = statistics.median(a for a, _ in values) if values else None
                    item[f'vision_{metric}'] = statistics.median(b for _, b in values) if values else None
                    if metric in changes:
                        deltas = [100 * (b / a - 1) for a, b in values if a > 0]
                        item[changes[metric]] = statistics.median(deltas) if deltas else None
                result.append(item)
    return result


VISION_DISPLAY = ('endpoint', 'host', 'comparison', 'target', 'phase', 'planned_pairs', 'text_ok', 'vision_ok', 'paired_ok',
                  'text_prompt_tokens', 'vision_prompt_tokens', 'text_ttft_seconds', 'vision_ttft_seconds',
                  'ttft_change_pct', 'text_stream_tps_estimate', 'vision_stream_tps_estimate', 'stream_tps_change_pct')
VISION_HEADERS = ('Endpoint', 'Host', 'Comparison ID', 'Target', 'Prefix phase', 'Planned pairs',
                  'Text OK', 'Image OK', 'Matched OK', 'Text prompt tokens', 'Image prompt tokens',
                  'Text TTFT (s)', 'Image TTFT (s)', 'TTFT change (%)',
                  'Text stream (tok/s)', 'Image stream (tok/s)', 'Stream change (%)')

def _fmt(value):
    if value is None:
        return '-'
    return f'{value:.3g}' if isinstance(value, float) else str(value)


COLUMNS = ('endpoint', 'engine', 'host', 'configuration', 'target', 'phase', 'ok', 'total', 'prompt_tokens',
           'completion_tokens', 'ttft_s', 'elapsed_s', 'stream_tps', 'e2e_tps', 'prompt_per_ttft', 'cached_tokens',
           'peak_gpu_mib', 'observed_links', 'peak_host_cpu_pct', 'min_host_available_gib',
           'max_swap_in_pages', 'max_swap_out_pages', 'reason')
NOTES = ('Medians across matching observations. Target context is approximate; actual tokens are API-reported. '
         'Stream t/s estimates generation from first to last observed output and can include reasoning tokens '
         'or transport batching. Elapsed time covers the entire request. Prompt tokens/TTFT includes '
         'network, queuing and processing, not pure prefill. Prefix reuse is attempted, not guaranteed. '
         'GPU peak is sampled, per-device, not an allocator high-water mark. Missing measurements are shown as -. '
         'Link observations can include idle intervals; see raw utilization and bridge samples. '
         'Host CPU busy percentage excludes idle and iowait; swap deltas are system-wide pages, not model attribution. '
         'Host summary maxima/minima span individual measured requests, including failures. '
         'Serving provenance is configured identity, not weight attestation. '
         'Image workloads include image and template tokens as reported by the server. '
         'Fresh refers to the text prefix: the same image is reused, so image encoder/KV caching '
         'is not controlled. Image trials measure performance, not recognition accuracy.')


@contextmanager
def _atomic_text(path, *, newline=None):
    """Replace each report artifact only after its complete content is written."""
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline=newline,
                                         dir=path.parent, prefix=f'.{path.name}.',
                                         delete=False) as f:
            tmp = Path(f.name)
            yield f
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _write_text(path, content):
    with _atomic_text(path) as f:
        f.write(content)


def write_report(records, directory, *, state=None, run_id=None):
    """Render a snapshot; a running report refreshes itself in the browser."""
    directory = Path(directory).expanduser()
    directory.mkdir(parents=True, exist_ok=True)
    rows, identities = summarize(records)
    from .campaign import coverage
    campaign_rows = coverage(records)
    _write_text(directory / 'coverage.json', json.dumps(campaign_rows, indent=2, sort_keys=True) + '\n')
    issues = [r for r in records if r.get('kind') not in ('trial', 'case') and r.get('status') not in ('ok', 'ready')]
    ready = [r for r in records if r.get('kind') == 'endpoint' and r.get('status') == 'ready']
    columns = (*COLUMNS, 'gpu')
    with _atomic_text(directory / 'summary.csv', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    _write_text(directory / 'configurations.json', json.dumps(identities, indent=2, sort_keys=True) + '\n')
    vision_rows = summarize_vision_comparisons(records)
    if vision_rows:
        with _atomic_text(directory / 'vision-comparison.csv', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=VISION_COLUMNS)
            writer.writeheader()
            writer.writerows(vision_rows)
    trials = [r for r in records if r.get('kind') == 'trial']
    counts = {status: sum(r.get('status') == status for r in trials)
              for status in ('ok', 'failed', 'skipped')}
    progress = (f"{len(trials)} trial observations: {counts['ok']} successful, "
                f"{counts['failed']} failed, {counts['skipped']} skipped.")
    heading = f'Run {run_id}: {state}' if run_id and state else (state or 'Ledger snapshot')
    md = ['# Infer-stack benchmark report', '', heading, '', progress, '', NOTES, '',
          f'{len(records)} records; {len(ready)} endpoint acquisitions ready; {len(issues)} endpoint/release issues.', '']
    compact = ('endpoint', 'engine', 'host', 'configuration', 'target', 'phase', 'ok', 'total', 'prompt_tokens', 'completion_tokens', 'ttft_s', 'elapsed_s', 'stream_tps', 'e2e_tps')
    def md_cell(x):
        return _fmt(x).replace('|', '\\|').replace('\n', ' ')
    md.extend(['| ' + ' | '.join(compact) + ' |', '| ' + ' | '.join(['---'] * len(compact)) + ' |'])
    md.extend('| ' + ' | '.join(md_cell(r[k]) for k in compact) + ' |' for r in rows)
    if vision_rows:
        md.extend(['', '## Text vs image comparison', '', VISION_NOTES, '',
                   '[Full comparison CSV](vision-comparison.csv)', '',
                   '| ' + ' | '.join(VISION_HEADERS) + ' |',
                   '| ' + ' | '.join(['---'] * len(VISION_DISPLAY)) + ' |'])
        md.extend('| ' + ' | '.join(md_cell(r[k]) for k in VISION_DISPLAY) + ' |' for r in vision_rows)
    if campaign_rows:
        md.extend(['', '## Campaign coverage', '', '[Machine-readable coverage](coverage.json)', '',
                   '| Profile | Overrides | Host | Endpoint | Case | Latest status | Attempts | Successful |',
                   '| --- | --- | --- | --- | --- | --- | ---: | ---: |'])
        md.extend('| ' + ' | '.join(md_cell(v) for v in (r['profile'], json.dumps(r['overrides'], sort_keys=True), r['host'],
                                                          ', '.join(r['endpoints']), r['case_id'][:12],
                                                          r['status'], r['attempts'], r['successful_attempts'])) + ' |'
                  for r in campaign_rows)
    md.extend(['', '## Acquisitions and failures', ''])
    md.extend(f"- {r['endpoint']} on {r.get('host', {}).get('hostname')}: ready in {_fmt(r.get('acquire_seconds'))} s" for r in ready)
    md.extend(f"- {_issue_label(r)}: {r['status']} ({r.get('reason', r.get('kind'))})" for r in issues)
    md.extend(['', '## Configuration identities', ''])
    for key, val in identities.items():
        md.extend([f'### {key} — {val["endpoint"]}', '', '```json', json.dumps(val, indent=2, sort_keys=True), '```', ''])
    _write_text(directory / 'report.md', '\n'.join(md) + '\n')
    acquisitions = {}
    for r in ready:
        key = hashlib.sha256(_stable(_identity(r)).encode()).hexdigest()[:16]
        acquisitions.setdefault(key, []).append(r)
    _write_text(directory / 'report.html', render_html(rows, identities, ready, issues,
                acquisitions=acquisitions, heading=heading, progress=progress,
                counts=counts, record_count=len(records), state=state, vision_rows=vision_rows,
                campaign_rows=campaign_rows))
    return directory / 'report.html'


def _issue_label(row):
    mode = row.get('vision_mode')
    return f"{row['endpoint']} ({mode})" if mode else row['endpoint']


def render_html(rows, identities, ready, issues, *, acquisitions, heading, progress,
                counts, record_count, state=None, vision_rows=(), campaign_rows=()):
    """Render the dashboard and preserve the complete underlying detail."""
    def esc(value):
        return html.escape(_fmt(value))

    columns = (*COLUMNS, 'gpu')
    raw = dashboard.table(columns, [[esc(r[k]) for k in columns] for r in rows], klass='raw')
    details = ''.join(f'<details><summary>{esc(k)} — {esc(v["endpoint"])}</summary><pre>{esc(json.dumps(v, indent=2, sort_keys=True))}</pre></details>' for k, v in identities.items())
    failures = ''.join(f'<li>{esc(_issue_label(r))}: {esc(r["status"])} — {esc(r.get("reason", r.get("kind")))}</li>' for r in issues)
    startups = ''.join(f'<li>{esc(r["endpoint"])} on {esc(r.get("host", {}).get("hostname"))}: {esc(r.get("acquire_seconds"))} s</li>' for r in ready)
    incomplete = [r for r in rows if r['ok'] < r['total']]
    trial_issues = ''.join(f'<li>{esc(r["endpoint"])} [{esc(r["configuration"])}] · {esc(dashboard.context(r["target"]))} · {esc(r["phase"])}: {r["ok"]}/{r["total"]} successful — {esc(r.get("reason") or "No reason recorded")}</li>' for r in incomplete)
    comparison_html = ''
    if vision_rows:
        comparison_html = ('<section><h2>Text vs image comparison</h2><p>' + esc(VISION_NOTES) +
                           '</p><p><a href="vision-comparison.csv">Full comparison CSV</a></p>' +
                           dashboard.table(VISION_HEADERS, [[esc(r[k]) for k in VISION_DISPLAY]
                                                           for r in vision_rows]) + '</section>')
    coverage_html = ''
    if campaign_rows:
        headers = ('Profile', 'Overrides', 'Host', 'Endpoint', 'Case', 'Latest status', 'Attempts', 'Successful')
        coverage_html = ('<section><h2>Campaign coverage</h2><p><a href="coverage.json">Coverage JSON</a> · '
                         'Unsubmitted hosts are not inferred.</p>' + dashboard.table(headers, [
                             [esc(v) for v in (r['profile'], json.dumps(r['overrides'], sort_keys=True), r['host'],
                                               ', '.join(r['endpoints']), r['case_id'][:12], r['status'],
                                               r['attempts'], r['successful_attempts'])] for r in campaign_rows]) + '</section>')
    refresh = '<meta http-equiv="refresh" content="10">' if state == 'Running' else ''
    cards = ((len(identities), 'Measured configurations'), (len(ready), 'Ready acquisitions'),
             (counts['ok'], 'Successful trials'), (counts['skipped'], 'Skipped trials'),
             (counts['failed'], 'Failed trials'))
    metrics = ''.join(f'<div class="metric"><strong>{v}</strong><span>{esc(label)}</span></div>' for v, label in cards)
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>Infer-stack benchmark</title>' + refresh + '<style>' + dashboard.STYLE + '</style></head><body><main class="page">'
            f'<header class="header"><p class="eyebrow">Infer-stack / performance</p><h1>Inference benchmark report</h1><p><strong>{esc(heading)}</strong></p><p>{esc(progress)} {record_count} records; {len(issues)} endpoint/release issues.</p><div class="metrics">{metrics}</div>'
            '<p class="muted">Compare serving performance at matched hardware and workload settings. This is not a model quality benchmark. '
            '<a href="summary.csv">Summary CSV</a> · <a href="configurations.json">Configuration JSON</a> · <a href="report.md">Markdown report</a></p></header>'
            + coverage_html + comparison_html + dashboard.dashboard_html(rows, identities, acquisitions) +
            f'<section><h2>Coverage and diagnostics</h2><h3>Unsuccessful or skipped trial groups ({len(incomplete)})</h3>'
            + (f'<ul>{trial_issues}</ul>' if trial_issues else '<p>None recorded.</p>') +
            f'<h3>Acquisitions ({len(ready)} ready)</h3><ul>{startups}</ul><h3>Endpoint and release issues ({len(issues)})</h3>'
            + (f'<ul>{failures}</ul>' if failures else '<p>None recorded.</p>') + '</section>' +
            f'<section><h2>Measurement details</h2><details><summary>Full trial summary ({len(rows)} groups)</summary>{raw}</details>'
            f'<details><summary>Configuration identities ({len(identities)})</summary>{details}</details><p class="footer">{esc(NOTES)}</p>'
            '<p class="footer">Cache share is the ratio of reported median cached and prompt counts, not a per-trial hit rate. Ready times are medians when repeated. Largest successful target is not the endpoint maximum. All rates and latencies are descriptive; missing points are gaps, and early stopping may change output length.</p></section></main></body></html>')


def has_measurements(records):
    """A planned, ready, skipped, or failed event is not a measured trial."""
    return any(r.get('kind') == 'trial' and r.get('status') == 'ok' for r in records)


class LiveReport:
    """Publish per-run snapshots after durable ledger appends, outside GPU timing.

    A reporting error must not abort a request, skip a trial, or leak a lease.
    The append-only ledger is still authoritative; the final snapshot is read
    from it by the CLI, including any observation appended before cancellation.
    Do not create a performance report until at least one trial succeeds.
    """

    def __init__(self, directory, run_id, *, enabled=True):
        self.directory = Path(directory).expanduser()
        self.run_id = run_id
        self.enabled = enabled
        self.records = []
        self.error = None

    def publish(self, records, *, state):
        import sys
        try:
            path = write_report(records, self.directory, state=state, run_id=self.run_id)
        except Exception as exc:
            message = f'{type(exc).__name__}: {exc}'
            if self.error != message:
                print(f'Benchmark report update failed (ledger remains authoritative): {message}',
                      file=sys.stderr, flush=True)
            self.error = message
            return None
        self.error = None
        return path

    def start(self):
        if self.enabled and has_measurements(self.records):
            return self.publish(self.records, state='Running')
        return None

    def record(self, row):
        if self.enabled:
            self.records.append(row)
            return self.start()
        return None

    def finish(self, records, *, state):
        if has_measurements(records):
            return self.publish(records, state=state)
        return None
