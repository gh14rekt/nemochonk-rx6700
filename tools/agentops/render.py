#!/usr/bin/env python3
"""CPU-only witness of actual GCNStrata-rendered token IDs for saved requests.

Run with the source, tokenizer and config selected for each replay arm. This
does not start a model, call the API, rewrite configuration or execute tools.
The output is private provenance; it contains per-request token-ID hashes.
"""
import argparse
import contextlib
import copy
import io
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

from common import digest, encoded, strict_json, write_json


class Renderer:
    def __init__(self, source_root, config):
        self.root = Path(source_root).resolve()
        sys.path.insert(0, str(self.root))
        from serve import server as S
        from serve import frontend
        if Path(S.__file__).resolve() != self.root / 'serve/server.py':
            raise ValueError('wrong installed renderer module')
        self.S = S
        with contextlib.redirect_stdout(io.StringIO()):
            self.cfg = S.run_config(config)
        if self.cfg.get('env_to_user') is True:
            raise ValueError('ambient environment rendering is outside a reproducible CPU witness')
        directory = Path(self.cfg['tokenizer']).resolve()
        self.tok = S.load_tokenizer(directory)
        if self.tok is None:
            raise ValueError('actual tokenizer is required')
        template = directory / 'chat_template.jinja'
        if not template.is_file():
            template = self.root / 'serve/chat_template.jinja'
        argv = S.engine_args(self.cfg)
        if argv.count('--max-context') != 1:
            raise ValueError('config must declare the actual max-context')
        context = int(argv[argv.index('--max-context') + 1])
        self.service = S.Service(SimpleNamespace(max_context=context), self.tok, frontend.ChatTemplate(template),
                                 model_name=S.default_model_name(self.cfg))
        self.service.apply_settings(S.model_settings(self.cfg))
        with contextlib.redirect_stdout(io.StringIO()):
            self.service.read_shared(config)
            self.service.effort_end = bool(S.effort_end_args(self.cfg, S.engine_exe(self.cfg), self.tok))
        self.service.prompts = None
        frontend.ENV_TO_USER = self.cfg.get('env_to_user') is True
        files = sorted((self.root / 'serve').glob('*.py')) + [self.root / 'tools/strata_tokenizer.py']
        self.identity = {'renderer_files': {p.relative_to(self.root).as_posix(): digest(p.read_bytes()) for p in files},
                         'tokenizer_files': {p.relative_to(directory).as_posix(): digest(p.read_bytes())
                              for p in sorted(directory.rglob('*')) if p.is_file() and '__pycache__' not in p.parts},
                         'template_sha256': digest(template.read_bytes()),
                         'settings_sha256': digest(S.model_settings(self.cfg)), 'shared_defaults_sha256': digest(self.service.shared),
                         'effort_end': self.service.effort_end, 'env_to_user': frontend.ENV_TO_USER, 'context': context}

    def render(self, body):
        request = self.service.with_shared(copy.deepcopy(body), 'openai')
        if request.get('strata_mcp') or request.get('response_format') or request.get('strata_prefix'):
            raise ValueError('witness supports the harness\'s ordinary text/tool requests only')
        for message in request['messages']:
            if message.get('content') is not None and not isinstance(message.get('content'), str):
                raise ValueError('media or structured content is outside this witness')
        messages, tools, kwargs = self.S.openai_to_messages(request, keep_tool_ids=self.service.call_format == 'inkling')
        if self.S.tool_choice_of(request.get('tool_choice'))[0] == 'none':
            tools = None
        force = self.S.forced_call(request.get('tool_choice'), tools, self.service.call_format)
        self.service.reasoning_budget(request)
        self.S.stop_strings(request)
        self.S.check_request_sampling(request)
        ids, _, _ = self.service.prepare(messages, tools, kwargs, int(request['max_tokens']), force=force, req=request)
        return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('fresh witness output required')
    package = strict_json(args.record.read_bytes())
    if package.get('schema') != 1 or package.get('kind') != 'agentops-exact-http-requests':
        parser.error('expected a frozen harness replay package')
    renderer = Renderer(args.source_root, args.config)
    rows = []
    for row in package['rows']:
        if digest(encoded(row['request'])) != row['request_sha256']:
            raise ValueError('recorded request changed')
        ids = renderer.render(row['request'])
        if len(ids) != row['expected_usage']['prompt_tokens']:
            raise ValueError('CPU renderer differs from the recorded actual HTTP input count')
        rows.append({'request_sha256': row['request_sha256'], 'token_count': len(ids),
                     'token_ids_sha256': digest(struct.pack('<' + 'I' * len(ids), *ids))})
    write_json(args.out, {'schema': 1, 'kind': 'agentops-rendered-input-witness', 'package_sha256': digest(package),
                         'config_sha256': digest(args.config.read_bytes()), 'renderer': renderer.identity, 'rows': rows})
    print('CPU input witness PASS:', len(rows), 'requests; no model execution')


if __name__ == '__main__':
    main()
