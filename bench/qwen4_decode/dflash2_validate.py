#!/usr/bin/env python3
"""Run a pinned DFlash2 GPU benchmark against each independent oracle position.

Only the campaign lease owner runs this tool. Splitting the existing oracle into
one-block cases gives position/depth metrics using the unchanged engine ELF.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import uuid


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2) + '\n')


def oracle_cases(path, stem, out):
    raw = path.read_bytes()
    need(16 <= len(raw) <= 2 * 1024 * 1024, 'Oracle bound')
    magic, count, first = struct.unpack_from('<8sII', raw)
    need(magic == b'Q38DF2\0\0' and 1 <= count <= 32, 'Oracle protocol')
    ids = Path(str(stem) + '.ids.bin').read_bytes()
    n, at, cases = len(ids) // 4, 16, []
    for i in range(count):
        start = at
        pos, width, anchor = struct.unpack_from('<III', raw, at)
        need(2 <= width <= 8 and first <= pos and pos + width <= n, 'Oracle geometry/position')
        need(struct.unpack_from('<i', ids, pos * 4)[0] == anchor, 'Oracle anchor differs')
        at += 12
        steps = width - 1
        tokens = list(struct.unpack_from('<' + 'i' * steps, raw, at)); at += 4 * steps
        top = struct.unpack_from('<' + 'i' * (16 * steps), raw, at); at += 64 * steps
        unary = struct.unpack_from('<' + 'f' * (16 * steps), raw, at); at += 64 * steps
        at += width * 2048 * 4
        need(at <= len(raw) and all(math.isfinite(x) for x in unary), 'Oracle length/nonfinite')
        margins = []
        for t, token in enumerate(tokens):
            row, logits = top[16*t:16*(t+1)], unary[16*t:16*(t+1)]
            need(len(set(row)) == 16 and token in row, 'Oracle candidate set')
            margins.append(logits[row.index(token)] - max(v for k, v in zip(row, logits) if k != token))
        case = out / ('oracle-%02d-p%d-b%d.bin' % (i, pos, width))
        case.write_bytes(struct.pack('<8sII', magic, 1, first) + raw[start:at])
        cases.append({'position': pos, 'width': width, 'anchor': anchor, 'tokens': tokens,
                      'top_ids': list(top), 'unary': list(unary), 'chosen_unary_margins': margins,
                      'oracle_case': str(case), 'oracle_case_sha256': sha(case)})
    need(at == len(raw), 'Oracle trailing bytes')
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for x in ('binary', 'elf-sha256', 'build-receipt', 'draft', 'draft-sha256', 'target',
              'fixture', 'oracle', 'out', 'image'):
        p.add_argument('--' + x, required=True)
    p.add_argument('--timeout', type=int, default=300)
    a = p.parse_args()
    os.umask(0o077)
    binary, draft, target, stem, oracle, out = map(Path, (a.binary, a.draft, a.target, a.fixture, a.oracle, a.out))
    need(all(x.is_absolute() and ':' not in str(x) for x in (binary, draft, target, stem, oracle, out)), 'Absolute bind-safe paths required')
    need(re.fullmatch(r'sha256:[0-9a-f]{64}', a.image), 'Pinned Docker image required')
    build = json.loads(Path(a.build_receipt).read_text())
    need(build['status'] == 'COMPILE_LINK_PASS' and build['sha256']['dflash2_qwen_bench'] == a.elf_sha256,
         'Benchmark build receipt differs')
    need(sha(binary) == a.elf_sha256 and sha(draft) == a.draft_sha256, 'ELF/draft hash differs')
    fixture = json.loads((stem.parent / 'fixture.private.json').read_text())
    need(fixture['status'] == 'COMPLETE_BLOCK_INPUT_TAP_FIXTURE' and fixture['width'] == 2048 and
         fixture['tap_layers'] == [20, 24, 28, 32, 36] and fixture['uncaptured_final_rows_trimmed'] == 1,
         'Actual tap fixture coverage differs')
    for suffix in ('.ids.bin', '.taps.f32', '.start'):
        f = Path(str(stem) + suffix)
        need(sha(f) == fixture['sha256'][f.name], 'Fixture hash differs: ' + suffix)
    out.mkdir(parents=True, exist_ok=False)
    cases = oracle_cases(oracle, stem, out)
    owner = uuid.uuid4().hex
    name = 'qwen4-dflash-validate-' + owner[:12]
    cmd = ['docker', 'run', '--rm', '--name', name, '--pull', 'never', '--network', 'none',
           '--device=/dev/kfd', '--device=/dev/dri', '--group-add=video', '--ipc=host',
           '--ulimit', 'memlock=-1:-1', '--label', 'qwen4.dflash2.validation.owner=' + owner,
           '-v', str(binary) + ':/dflash-benchmark:ro']
    for path in sorted({draft.parent, target.parent, stem.parent, out}):
        cmd += ['-v', str(path) + ':' + str(path) + ':ro']
    env = {'ROCR_VISIBLE_DEVICES': '0', 'STRATA_DFLASH2_QWEN_FAST': '0',
           'STRATA_DFLASH2_QWEN_HEAD': 'reference', 'STRATA_DFLASH2_QWEN_PROFILE': 'native'}
    for key, value in env.items():
        cmd += ['-e', key + '=' + value]
    cmd += ['--entrypoint', '/dflash-benchmark', a.image, str(draft), str(target), 'validate']
    for case in cases:
        cmd += [str(stem), case['oracle_case']]
    receipt = {'status': 'RUNNING', 'elf_sha256': a.elf_sha256, 'draft_sha256': a.draft_sha256,
               'oracle_sha256': sha(oracle), 'fixture': fixture, 'cases': cases, 'cmd': cmd,
               'driver_sha256': sha(__file__),
               'owner': owner, 'env': env, 'target_stat': {'bytes': target.stat().st_size,
               'mtime_ns': target.stat().st_mtime_ns}, 'independent_oracle': 'NumPy FP32 equations',
               'production_changed': False}
    dump(out / 'receipt.private.json', receipt)
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=a.timeout)
        (out / 'native.log').write_text(result.stdout + '\n' + result.stderr)
        rows = [x for x in result.stdout.splitlines() if x.startswith('PARITY ') and not x.startswith('PARITY ALL ')]
        need(len(rows) == len(cases), 'Per-position GPU result count differs')
        for case, row in zip(cases, rows):
            fields = dict(re.findall(r'([A-Za-z0-9_]+)=([^ ]+)', row))
            need(int(fields['B']) == case['width'], 'Per-position GPU width differs')
            case['native_metrics'] = fields
            if fields['exact_blocks'] == '1/1' and fields['exact_sets'] == '%d/%d' % (case['width'] - 1, case['width'] - 1):
                case['chosen_unary_margin_absolute_error_bound'] = 2 * float(fields['logit_abs_max'])
            case['tokens_identical'] = fields['exact_blocks'] == '1/1'
        receipt['returncode'] = result.returncode
        need(result.returncode == 0 and '\nPASS ' in result.stdout, 'GPU benchmark rejected independent reference')
        receipt['status'] = 'PASS_INDEPENDENT_GPU_REFERENCE'
    except Exception as exc:
        receipt.update(status='FAIL', error=str(exc))
        if isinstance(exc, subprocess.TimeoutExpired):
            probe = subprocess.run(['docker', 'inspect', name], capture_output=True, text=True, timeout=15)
            if probe.returncode == 0:
                info = json.loads(probe.stdout)[0]
                need(info['Config']['Labels'].get('qwen4.dflash2.validation.owner') == owner, 'Container ownership changed')
                subprocess.run(['docker', 'stop', '--time', '5', name], check=True, timeout=15)
        raise
    finally:
        dump(out / 'receipt.private.json', receipt)
    print(json.dumps({'status': receipt['status'], 'cases': len(cases), 'receipt': str(out / 'receipt.private.json')}))


if __name__ == '__main__':
    main()
