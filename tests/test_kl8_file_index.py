"""A new forecast must not reparse every old prediction/recalculation file."""
import json
from pathlib import Path
from unittest.mock import patch

from src.kl8.file_index import JsonFileIndex


def test_only_new_or_edited_files_are_parsed_and_deletions_disappear(tmp_path):
    index = JsonFileIndex()
    for number in range(100):
        (tmp_path / f'snapshot_{number}.json').write_text(json.dumps({'id': number, 'large': 'x' * 1000}))
    project = lambda path, row: {'id': row['id']}
    original = Path.read_text
    with patch.object(Path, 'read_text', autospec=True, side_effect=original) as read:
        assert len(index.read(tmp_path, 'snapshot_*.json', project)) == 100
        assert read.call_count == 100
        read.reset_mock()
        (tmp_path / 'snapshot_100.json').write_text('{"id":100}')
        assert len(index.read(tmp_path, 'snapshot_*.json', project)) == 101
        assert read.call_count == 1
        read.reset_mock()
        (tmp_path / 'snapshot_0.json').write_text('{"id":999}')
        rows = index.read(tmp_path, 'snapshot_*.json', project)
        assert {'id': 999} in rows
        assert read.call_count == 1
        read.reset_mock()
        (tmp_path / 'snapshot_0.json').unlink()
        assert len(index.read(tmp_path, 'snapshot_*.json', project)) == 100
        assert read.call_count == 0


def test_invalid_file_is_skipped_and_repaired_file_is_reread(tmp_path):
    index = JsonFileIndex()
    file = tmp_path / 'snapshot_bad.json'
    file.write_text('{')
    assert index.read(tmp_path, '*.json', lambda path, row: row) == []
    file.write_text('{"id":1}')
    assert index.read(tmp_path, '*.json', lambda path, row: row) == [{'id': 1}]


def test_settlement_changes_and_mutating_returns_do_not_poison_snapshot_index(tmp_path):
    from src.kl8 import snapshots
    snapshot_dir, settlement_dir = tmp_path / 'snapshots', tmp_path / 'settlements'
    snapshot_dir.mkdir()
    settlement_dir.mkdir()
    (snapshot_dir / 'snapshot_one.json').write_text('{"snapshot_id":"one"}')
    with patch.object(snapshots._cfg, 'KL8_SNAPSHOT_DIR', snapshot_dir), \
         patch.object(snapshots._cfg, 'KL8_SETTLEMENT_DIR', settlement_dir):
        first = snapshots.list_prediction_snapshots()
        assert first[0]['has_settlement'] is False
        first[0]['snapshot_id'] = 'changed'
        (settlement_dir / 'settlement_one.json').write_text('{}')
        second = snapshots.list_prediction_snapshots()
        assert second[0]['has_settlement'] is True
        assert second[0]['snapshot_id'] == 'one'
