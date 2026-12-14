"""Focused tests for hardware inventory discovery."""

from __future__ import annotations

from infer_stack import hardware


def test_detect_inventory_adds_compute_capability(monkeypatch):
    def fake_run(cmd, **kwargs):
        query = next((arg for arg in cmd if arg.startswith('--query-gpu=')), '')
        if query == '--query-gpu=index,uuid,name,memory.total,display_active':
            return (
                '0, GPU-aaa, NVIDIA RTX PRO 6000 Blackwell, 97887, Disabled\n'
                '3, GPU-bbb, Quadro RTX 8000, 49152, Enabled\n'
            )
        if query == '--query-gpu=index,compute_cap':
            return '0, 12.0\n3, 7.5\n'
        raise AssertionError(cmd)

    monkeypatch.setattr(hardware, '_run', fake_run)
    inv = hardware.detect_inventory()
    assert inv['gpu_count'] == 2
    assert [gpu['index'] for gpu in inv['gpus']] == [0, 3]
    assert [gpu['compute_cap'] for gpu in inv['gpus']] == [12.0, 7.5]
    assert inv['gpus'][0]['memory_gib'] == 95.59
    assert inv['gpus'][1]['display_active'] is True


def test_detect_inventory_tolerates_missing_compute_capability(monkeypatch):
    def fake_run(cmd, **kwargs):
        query = next((arg for arg in cmd if arg.startswith('--query-gpu=')), '')
        if query == '--query-gpu=index,uuid,name,memory.total,display_active':
            return '0, GPU-aaa, NVIDIA A40, 46068, Disabled\n'
        if query == '--query-gpu=index,compute_cap':
            return ''
        raise AssertionError(cmd)

    monkeypatch.setattr(hardware, '_run', fake_run)
    inv = hardware.detect_inventory()
    assert inv['gpu_count'] == 1
    assert inv['gpus'][0]['name'] == 'NVIDIA A40'
    assert 'compute_cap' not in inv['gpus'][0]


def test_host_memory_snapshot_reads_available_not_free(tmp_path):
    path = tmp_path / 'meminfo'
    path.write_text('MemTotal: 134217728 kB\nMemFree: 100 kB\n'
                    'MemAvailable: 41943040 kB\nCached: 2048 kB\n'
                    'Shmem: 1024 kB\nSwapTotal: 4096 kB\nSwapFree: 32 kB\n'
                    'Active: 123 kB\n')
    assert hardware.host_memory_snapshot(path) == {
        'total_kib': 134217728, 'available_kib': 41943040,
        'cached_kib': 2048, 'shared_kib': 1024,
        'swap_total_kib': 4096, 'swap_free_kib': 32,
    }
    path.write_text('MemAvailable: bad kB\nSwapFree: -1 kB\nMemTotal: 32 MB\n')
    assert hardware.host_memory_snapshot(path) == {}
    assert hardware.host_memory_snapshot(tmp_path / 'missing') == {}


def test_allowed_gpu_filter_keeps_host_ram():
    from infer_stack.cli.context import _filter_inventory_to_allowed
    inv = hardware.simulate_inventory('2x24@8.6')
    inv['host_memory'] = {'available_kib': 42 * 1024**2}
    filtered = _filter_inventory_to_allowed(inv, [1])
    assert filtered['host_memory'] == inv['host_memory']
    assert [gpu['index'] for gpu in filtered['gpus']] == [1]
    assert inv['gpu_count'] == 2
