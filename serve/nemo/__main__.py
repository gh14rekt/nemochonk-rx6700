"""python3 -m serve.nemo --engine /path/bin --model /path/model.gguf --ctx 8192"""

import argparse
import ipaddress
import json
import os
import signal
import struct
import sys
from contextlib import closing

from .chat import EngineError
from .engine import Engine
from .lanes import LaneEngine
from .progress import ProgressLog
from .server import Server, unique_object
from .tekken import Tekken


# Fixed execution policy for --config only. Most native toggles check
# presence, so even "0" is an override, not a way of disabling a feature.
QUALIFIED = {
    'NEMO_BALANCE': '1',
    'NEMO_BRANCH': '1',
    'NEMO_CDF': '1',
    'NEMO_CHAIN': '1',
    'NEMO_CHUNK': '8192',
    'NEMO_DSA_FUSE': '1',
    'NEMO_DSA_MQA': '4',
    'NEMO_DSA_RADIX': '1',
    'NEMO_DSA_TILE': '1',
    'NEMO_EARLY_HEAD': '1',
    'NEMO_FORK': '1',
    'NEMO_GDP_FUSE': '1',
    'NEMO_LOCK_EMBED': '1',
    'NEMO_MICRO': '256',
    'NEMO_MTP': '1',
    'NEMO_MX_BATCH': '1',
    'NEMO_MX_PLANE': '1',
    'NEMO_PIPE_KV': '1',
    'NEMO_Q8I': '1',
    'NEMO_Q8_FAST': '2',
    'NEMO_SPLIT_HEAD': '1',
    'NEMO_TOP1': '1',
    'NEMO_TOPK': '1',
    'NEMO_WIDE': '1',
}


def production_policy(env):
    if any(k.startswith('NEMO_') and QUALIFIED.get(k) != v for k, v in env.items()):
        raise ValueError('unqualified Nemo runtime option')
    env.update(QUALIFIED)


class StrataServer(Server):
    """The standalone service owns its engine and participates in Strata discovery."""

    def health(self):
        return {**super().health(), 'service': 'strata', 'api_monitor': False}

    def service_actions(self):
        # Run in serve_forever's thread. Unwind both context managers so the
        # supervisor sees failure only after pending handlers have drained.
        if self.engine.proc.poll() is not None:
            raise SystemExit('NemoChonk engine exited unexpectedly')


def production_config(path):
    with open(path, encoding='utf-8') as file:
        cfg = json.load(file, object_pairs_hook=unique_object)
    fixed = {'arch': 'nemo', 'exe': '/qualified-strata', 'model_name': 'mistral-5-nano',
             'context': 350000, 'bind': '0.0.0.0', 'port': 8080}
    if not isinstance(cfg, dict) or cfg.keys() != fixed.keys() | {'model'}:
        raise ValueError('invalid fields')
    for name, value in fixed.items():
        if type(cfg[name]) is not type(value) or cfg[name] != value:
            raise ValueError('invalid setting')
    model = cfg['model']
    if (not isinstance(model, str) or not os.path.isabs(model) or model.startswith('//')
            or model == '/' or os.path.normpath(model) != model or not model.isprintable()):
        raise ValueError('invalid model path')
    return argparse.Namespace(model=model, engine=cfg['exe'], model_id=cfg['model_name'],
                              ctx=cfg['context'], host=cfg['bind'], port=cfg['port'])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Native NemoChonk text chat server',
                                     allow_abbrev=False, argument_default=argparse.SUPPRESS)
    parser.add_argument('--config', action='append', help='production JSON; use alone')
    parser.add_argument('--model')
    parser.add_argument('--engine')
    parser.add_argument('--ctx', type=int)
    parser.add_argument('--host')
    parser.add_argument('--port', type=int)
    parser.add_argument('--model-id')
    parser.add_argument('--log-progress', action='store_true', help='emit content-free request progress to stderr')
    parser.add_argument('--api-key', help='comma-separated keys (prefer STRATA_API_KEY)')
    args = parser.parse_args(argv)
    if hasattr(args, 'config'):
        if len(args.config) != 1 or len(vars(args)) != 1:
            parser.error('--config must be used alone, exactly once')
        try:
            args = production_config(args.config[0])
        except (OSError, ValueError, RecursionError):
            parser.error('invalid or unreadable Nemo production config')
        key = os.environ.get('STRATA_API_KEY', '')
        if not key or ',' in key or not key.isascii() or not key.isprintable() or ' ' in key:
            parser.error('production requires one nonempty STRATA_API_KEY')
        try:
            production_policy(os.environ)
        except ValueError as exc:
            parser.error(str(exc))
        args.log_progress = True
        return args, [key]

    if not hasattr(args, 'model') or not hasattr(args, 'engine'):
        parser.error('provide --model and --engine or --config')
    defaults = dict(ctx=8192, host='127.0.0.1', port=8080, model_id='mistral-5-nano',
                    api_key=os.environ.get('STRATA_API_KEY'))
    args = argparse.Namespace(**(defaults | vars(args)))
    if not 2 <= args.ctx <= 350000 or not 0 <= args.port <= 65535:
        parser.error('invalid context or port')
    keys = [key.strip() for key in (args.api_key or '').split(',') if key.strip()]
    if args.api_key is not None and not keys:
        parser.error('empty API key')
    if not keys and args.host != 'localhost':
        try:
            local = ipaddress.ip_address(args.host).is_loopback
        except ValueError:
            local = False
        if not local:
            parser.error('set STRATA_API_KEY for non-loopback serving')

    return args, keys


def main():
    args, keys = parse_args()
    if args.engine == '/qualified-strata' and 'NEMO_MTP' in os.environ:
        # Fail closed if the deployed service cannot keep the host embedding
        # table resident. No lock is needed for target-only GPU lookup.
        os.environ['NEMO_LOCK_EMBED'] = '1'

    def terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    try:
        tok = Tekken(args.model)
        lanes = int(os.getenv('NEMO_LANES', '1'))
        make = Engine if lanes < 2 else lambda *a: LaneEngine(*a, lanes, [tok.eos])
        with closing(make(args.engine, args.model, args.ctx)) as engine:
            with StrataServer((args.host, args.port), engine, tok, args.model_id, keys) as server:
                if getattr(args, 'log_progress', False):
                    server.log_progress = ProgressLog()
                print(f'NemoChonk ready on port {server.server_port}', file=sys.stderr, flush=True)
                server.serve_forever()
    except KeyboardInterrupt:
        return 0
    except (OSError, EngineError):
        sys.exit('NemoChonk startup failed; check model, engine and listen address')
    except (KeyError, ValueError, IndexError, struct.error):
        sys.exit('Invalid NemoChonk GGUF tokenizer metadata')


if __name__ == '__main__':
    main()
