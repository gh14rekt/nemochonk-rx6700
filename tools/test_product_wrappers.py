"""Safe command-boundary checks for setup/update; no build, network or service."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class WrapperContract(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        for name in ('setup.sh', 'update.sh'):
            shutil.copyfile(ROOT / name, self.root / name)
        self.log = self.root / 'commands.jsonl'
        self.env = dict(os.environ, PATH=str(self.bin) + os.pathsep + os.environ['PATH'], WRAPPER_LOG=str(self.log))
        helper = ('#!/usr/bin/python3\nimport json,os,sys\n'
                  'from pathlib import Path\n'
                  'name=Path(sys.argv[0]).name\n'
                  'with open(os.environ["WRAPPER_LOG"],"a") as out: out.write(json.dumps([name,*sys.argv[1:]])+"\\n")\n'
                  'if name=="git" and sys.argv[1:3]==["pull","--ff-only"]: sys.exit(int(os.environ.get("MOCK_PULL_EXIT","0")))\n'
                  'if name=="git" and sys.argv[1:2]==["diff"]: sys.exit(int(os.environ.get("MOCK_DIRTY","0")))\n'
                  'if name=="cmake" and sys.argv[1:2]!=["--build"]: sys.exit(int(os.environ.get("MOCK_CONFIGURE_EXIT","0")))\n')
        for name in ('git', 'cmake', 'python3'):
            p = self.bin / name
            p.write_text(helper)
            p.chmod(0o755)

    def run_script(self, script, *args):
        return subprocess.run(['sh', str(self.root / script), *args], env=self.env,
                              text=True, capture_output=True)

    def commands(self):
        return [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_setup_preserves_argv_and_only_forwards(self):
        r = self.run_script('setup.sh', 'prepare', '--model', '/model with spaces.gguf', '--engine-arg=--tp')
        self.assertEqual(r.returncode, 0, r.stderr)
        commands = self.commands()
        self.assertEqual(commands[-1], ['python3', 'setup.py', 'prepare', '--model', '/model with spaces.gguf', '--engine-arg=--tp'])
        self.assertEqual(len(commands), 2)

    def test_update_builds_exact_two_engines_then_validates(self):
        r = self.run_script('update.sh', '--build-dir', 'candidate build', '--jobs', '2', '--config', '/config with spaces.json', '--', '-DSTRATA_ORCA_Q4KS_MMQ=ON')
        self.assertEqual(r.returncode, 0, r.stderr)
        commands = self.commands()
        self.assertIn(['git', 'pull', '--ff-only'], commands)
        configure = next(c for c in commands if c[0] == 'cmake' and c[1] != '--build')
        for x in ('-DSTRATA_HIP_GFX906=ON', '-DCMAKE_HIP_ARCHITECTURES=gfx906', '-DSTRATA_NATIVE_EXPERTS=ON', '-DSTRATA_ORCA_Q4KS_MMQ=ON'):
            self.assertIn(x, configure)
        self.assertIn(['cmake', '--build', 'candidate build', '--target', 'strata', 'strata-poly', '--parallel', '2'], commands)
        self.assertEqual(commands[-1], ['python3', 'setup.py', 'validate', '/config with spaces.json'])

    def test_pull_failure_never_builds_or_rewrites_history(self):
        self.env['MOCK_PULL_EXIT'] = '1'
        r = self.run_script('update.sh')
        self.assertNotEqual(r.returncode, 0)
        commands = self.commands()
        self.assertEqual(commands[-1], ['git', 'pull', '--ff-only'])
        self.assertFalse(any(c[0] == 'cmake' for c in commands))
        self.assertFalse(any(x in c for c in commands for x in ['checkout', 'reset', 'branch']))

    def test_dirty_source_refuses_fetch(self):
        self.env['MOCK_DIRTY'] = '1'
        r = self.run_script('update.sh')
        self.assertNotEqual(r.returncode, 0)
        self.assertFalse(any(c[1:2] == ['pull'] or c[0] == 'cmake' for c in self.commands()))

    def test_no_fetch_is_explicit_local_build(self):
        r = self.run_script('update.sh', '--no-fetch')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(any(c[0] == 'git' for c in self.commands()))

    def test_configure_failure_never_builds_or_validates(self):
        self.env['MOCK_CONFIGURE_EXIT'] = '1'
        r = self.run_script('update.sh', '--no-fetch', '--config', '/config.json')
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(len(self.commands()), 1)

    def test_invalid_args_have_no_side_effects(self):
        for args in [('--jobs', '0'), ('--jobs', '-1'), ('--jobs', 'wat'), ('--config',), ('--update',)]:
            with self.subTest(args=args):
                self.assertEqual(self.run_script('update.sh', *args).returncode, 2)
                self.assertEqual(self.commands(), [])


if __name__ == '__main__':
    unittest.main()
