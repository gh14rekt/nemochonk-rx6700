#!/usr/bin/env python3
"""Exercise immutable identity, permissions and safe restoration using a tiny real Git repository."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('restore_evidence', Path(__file__).with_name('restore_evidence.py'))
RESTORE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RESTORE)


class EvidenceRestoreTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        self.run_git('init', '-q')
        self.run_git('config', 'user.email', 'evidence-test@example.invalid')
        self.run_git('config', 'user.name', 'Evidence Test')
        self.content = b'\x00\xffimmutable\r\n'
        (self.repo / 'receipt.bin').write_bytes(self.content)
        script = self.repo / 'script.sh'
        script.write_bytes(b'#!/bin/sh\necho fixture\n')
        script.chmod(0o755)
        self.run_git('add', 'receipt.bin', 'script.sh')
        self.run_git('commit', '-qm', 'fixture')
        self.base = self.run_git('rev-parse', 'HEAD').strip()
        self.blob = self.run_git('rev-parse', 'HEAD:receipt.bin').strip()
        self.entry = dict(path='receipt.bin', git_blob=self.blob, sha256=hashlib.sha256(self.content).hexdigest(), bytes=len(self.content), mode='100644', unit='A02')
        self.output = self.root / 'output'

    def run_git(self, *args):
        return subprocess.check_output(['git', '-C', str(self.repo), *args], text=True)

    def test_exact_restore_idempotency_and_mode(self):
        first = RESTORE.restore(self.repo, self.base, self.entry, self.output)
        self.assertEqual(first['action'], 'restored')
        self.assertEqual((self.output / 'receipt.bin').read_bytes(), self.content)
        self.assertEqual((self.output / 'receipt.bin').stat().st_mode & 0o777, 0o644)
        self.assertEqual(RESTORE.restore(self.repo, self.base, self.entry, self.output)['action'], 'verified_existing')

    def test_refuses_existing_different_content(self):
        self.output.mkdir()
        target = self.output / 'receipt.bin'
        target.write_bytes(b'keep me')
        with self.assertRaisesRegex(ValueError, 'overwrite'):
            RESTORE.restore(self.repo, self.base, self.entry, self.output)
        self.assertEqual(target.read_bytes(), b'keep me')

    def test_checksum_and_blob_identity_required(self):
        for field in ('sha256', 'git_blob', 'bytes'):
            altered = self.entry | {field: 0 if field == 'bytes' else '0' * len(self.entry[field])}
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                RESTORE.restore(self.repo, self.base, altered, self.output)
        self.assertFalse(self.output.exists())

    def test_path_escape_rejected(self):
        for value in ('../escape', '/absolute', 'x/../../escape', './receipt.bin', ''):
            with self.assertRaises(ValueError):
                RESTORE.relative_path(value)

    def test_destination_symlink_refused(self):
        self.output.mkdir()
        outside = self.root / 'outside'
        outside.write_bytes(b'keep me')
        (self.output / 'receipt.bin').symlink_to(outside)
        with self.assertRaises(ValueError):
            RESTORE.restore(self.repo, self.base, self.entry, self.output)
        self.assertEqual(outside.read_bytes(), b'keep me')

    def test_executable_bit_preserved(self):
        data = (self.repo / 'script.sh').read_bytes()
        entry = self.entry | dict(path='script.sh', git_blob=self.run_git('rev-parse', 'HEAD:script.sh').strip(), sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), mode='100755')
        result = RESTORE.restore(self.repo, self.base, entry, self.output)
        self.assertEqual(result['mode'], '100755')
        self.assertEqual((self.output / 'script.sh').stat().st_mode & 0o777, 0o755)

    def test_duplicate_catalog_refused(self):
        catalog = self.root / 'catalog.json'
        fields = ['path', 'git_blob', 'sha256', 'bytes', 'mode', 'unit']
        row = [self.entry[x] for x in fields]
        catalog.write_text(json.dumps(dict(schema_version=1, columns=fields, files=[row, row])))
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            RESTORE.load_catalog(catalog)


if __name__ == '__main__':
    unittest.main()
