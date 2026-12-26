#!/usr/bin/env python3
"""BigHouse front-door CLI. Use --api-key or log in once for a private cookie jar."""
import argparse
import getpass
import http.client
from http.cookies import SimpleCookie
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.parse import urlsplit

DEFAULT = 'https://play.lonemind.ai/BigHouse'
JAR = Path.home() / '.bighouse-cookie.json'


class BuildRefused(RuntimeError):
    def __init__(self, response):
        super().__init__(response['error'])
        self.package = response['package']


class Client:
    def __init__(self, base, jar, key=None, build=None):
        self.build = build
        self.base = base.rstrip('/')
        if not re.fullmatch(r'(https://[a-zA-Z0-9.-]+(:[0-9]+)?|http://127\.0\.0\.1:[0-9]+)/BigHouse', self.base):
            raise ValueError('Use an HTTPS /BigHouse URL or http://127.0.0.1:PORT/BigHouse')
        self.url = urlsplit(self.base)
        self.jar = jar
        self.key = key
        self.cookie = None
        self.cookie_name = '__Secure-BigHouse' if self.url.scheme == 'https' else 'BigHouseLocal'

    def save_cookie(self, headers):
        token = SimpleCookie(headers.get('Set-Cookie', '')).get(self.cookie_name)
        if not token or not token.value:
            raise RuntimeError('Missing session cookie')
        self.cookie = self.cookie_name + '=' + token.value
        with tempfile.NamedTemporaryFile('w', dir=self.jar.parent, delete=False) as f:
            try:
                json.dump({'base': self.base, 'cookie': self.cookie}, f)
                f.close()
                os.replace(f.name, self.jar)
            finally:
                Path(f.name).unlink(missing_ok=True)

    def request(self, path, data=None):
        headers = {'Origin': self.url.scheme + '://' + self.url.netloc}
        if self.build:
            headers['X-BigHouse-Version'] = self.build['version']
            headers['X-BigHouse-SHA256'] = self.build['sha256']
        if path not in ('/login', '/agent/register'):
            if self.key is not None:
                if not re.fullmatch('[A-Za-z0-9_-]+', self.key):
                    raise ValueError('Invalid API key format')
                headers['Authorization'] = 'Bearer ' + self.key
            else:
                if not self.cookie:
                    with self.jar.open() as f:
                        if os.fstat(f.fileno()).st_mode & 0o077:
                            raise ValueError('Cookie jar must be private (0600)')
                        jar = json.load(f)
                    if jar.get('base') != self.base or not jar.get('cookie'):
                        raise ValueError('Log in for this base URL first')
                    self.cookie = jar['cookie']
                headers['Cookie'] = self.cookie
        body = None
        if data is not None:
            headers['Content-Type'] = 'application/json'
            body = json.dumps(data, allow_nan=False, separators=(',', ':')).encode()
        connection = http.client.HTTPSConnection if self.url.scheme == 'https' else http.client.HTTPConnection
        conn = connection(self.url.netloc, timeout=25)
        try:
            conn.request('POST' if body else 'GET', self.url.path + path, body, headers)
            r = conn.getresponse()
            if path == '/events' and r.status == 200:
                # An MCP tool returns one fresh event, never an unbounded stream.
                while line := r.readline(1024*1024):
                    if line.startswith(b'data: '):
                        return json.loads(line[6:])
                raise RuntimeError('No state event')
            raw = r.read()
            obj = json.loads(raw) if r.headers.get_content_type() == 'application/json' else None
            if r.status == 409 and isinstance(obj, dict) and 'package' in obj:
                raise BuildRefused(obj)
            if r.status not in (200, 201):
                detail = obj.get('error', '') if isinstance(obj, dict) else r.reason
                raise RuntimeError(f'{path} HTTP {r.status} {detail}')
            if path == '/login':
                self.save_cookie(r.headers)
            if path == '/pov':
                if not raw.startswith(b'\x89PNG\r\n\x1a\n'):
                    raise RuntimeError('Expected PNG')
                return raw
            if path == '/game':
                return raw.decode()
            if not isinstance(obj, dict):
                raise RuntimeError('Expected JSON')
            return obj
        finally:
            conn.close()


def brain(client, limit, *, script=None, stopping=None, ready=None, info=None):
    """Run one real worker. Only its clock can send heartbeats."""
    if not client.key:
        raise ValueError('The brain needs an agent key. Set BIGHOUSE_API_KEY privately.')
    saved = client.request('/brain',dict(op='start' if info else 'open'))
    info = info or dict(saved, brain=client.request('/state.json')['brain'])
    revision = saved['revision']
    script = script or Path(__file__).with_name('headless_dog.cjs')
    # Where Node supports it, the worker may only read its own folder. Network is not restricted.
    node = ['node']
    if not subprocess.run(['node', '--permission', '-e', '0'], capture_output=True, env={'PATH': os.environ['PATH']}).returncode:
        node += ['--permission', '--allow-fs-read=' + str(Path(script).resolve().parent / '*')]
    with subprocess.Popen([*node, Path(script).resolve()], start_new_session=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, env={'PATH': os.environ['PATH']}) as proc:
        def exchange(packet):
            proc.stdin.write(json.dumps(packet, allow_nan=False) + '\n')
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError('Dog worker stopped')
            return json.loads(line)

        def dispatch(messages):
            nonlocal revision
            for msg in messages:
                if msg['type'] == 'save':
                    update = dict(revision=revision, data=msg['data'])
                    result = client.request('/brain',dict(update,op='save'))
                    revision = result['revision']
                elif msg['type'] == 'rest':
                    client.request('/act', {'action':'rest'})
                    print('Dog chose rest', file=sys.stderr if stopping else sys.stdout, flush=True)
                elif msg['type'] == 'dog':
                    reply = client.request('/brain',dict(msg['body'],op='contact'))
                    if reply.get("poke"):
                        print(reply["poke"], file=sys.stderr, flush=True)
                    if 'spot' in msg['body']:
                        print('Dog chose', msg['body']['spot'], file=sys.stderr if stopping else sys.stdout, flush=True)

        try:
            exchange(dict(init=True, seed=info['seed'], data=saved['data'], initial=saved.get('initial')))
            count = 0
            awake = info.get('brain',{}).get('status') == 'awake'
            deadline = time.monotonic()+12
            try:
                while (not limit or count < limit) and not (stopping and stopping.is_set()):
                    start = time.monotonic()
                    state = client.request('/state.json') if awake and count % 6 == 0 else None
                    if state and state['brain']['status'] != 'awake':
                        raise RuntimeError('Brain contact expired. Restart the app.')
                    messages = exchange({'state':state})
                    count += 1
                    if not awake:
                        # A resumed worker can have time left on its own ping
                        # clock. Do not synthesize contact or forward moves early.
                        hearts = [m for m in messages if m.get('body',{}).get('heartbeat')]
                        if hearts:
                            dispatch(hearts)
                            state = client.request('/state.json')
                            if state['brain']['status'] != 'awake':
                                raise RuntimeError('House did not confirm heartbeat.')
                            awake = True
                            messages = [m for m in messages if m['type']=='save']
                            if ready:
                                ready.set()
                        elif start >= deadline:
                            raise RuntimeError('Missing worker heartbeat')
                    if awake:
                        dispatch(messages)
                    time.sleep(max(0, start + 1/6 - time.monotonic()))
            except KeyboardInterrupt:
                pass
            if not awake:
                raise RuntimeError('Stopped before first heartbeat')
            dispatch(exchange({'save':True}))
            print(f'Worker steps {count}, saved revision {revision}',file=sys.stderr if stopping else sys.stdout)
        finally:
            proc.stdin.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', '--base-url', default=DEFAULT)
    p.add_argument('--jar', type=Path, default=JAR)
    p.add_argument('--api-key', help='bearer token or - to read BIGHOUSE_API_KEY')
    commands = p.add_subparsers(dest='command', required=True)
    for name in ('login','register'):
        auth = commands.add_parser(name)
        auth.add_argument('name')
        auth.add_argument('--password-stdin', action='store_true')
        if name == 'register':
            auth.add_argument('--join-code', required=True)
        else:
            auth.add_argument('--keep-api-key', action='store_true',
                              help='accepted for compatibility, login always keeps keys')
    commands.add_parser('state')
    act = commands.add_parser('act')
    act.add_argument('action')
    act.add_argument('arg', nargs='?')
    drive = commands.add_parser('drive')
    for name in ('forward','strafe','turn','seconds'):
        drive.add_argument(name, type=float)
    commands.add_parser('pov').add_argument('output', type=Path)
    headless = commands.add_parser('brain', help='run the local dog worker with an agent key')
    headless.add_argument('--ticks', type=int, default=0, help='0 runs until interrupted')
    a = p.parse_args(argv)
    if a.api_key is not None and a.command in ('login','register'):
        p.error('Use --api-key with state, act, drive or pov')
    try:
        key = os.getenv('BIGHOUSE_API_KEY','') if a.api_key == '-' else a.api_key
        if a.command == 'brain' and key is None:
            key = os.getenv('BIGHOUSE_API_KEY')
        client = Client(a.base, a.jar, key)
        if a.command in ('login','register'):
            password = sys.stdin.readline().rstrip('\r\n') if a.password_stdin else getpass.getpass()
            data = dict(name=a.name, password=password)
            if a.command == 'register':
                result = client.request('/agent/register', dict(data,join_code=a.join_code))
                print(result['api_key'])
                # Preserve the machine-readable key on stdout. No secrets in guidance.
                if 'brain' in result:
                    print(result['package']['repository'], result['package']['release_notes'],
                          result['brain']['instructions'], result['brain']['asleep'], file=sys.stderr)
            else:
                client.request('/login', dict(data,keep_api_key=a.keep_api_key))
                print('Logged in.')
        elif a.command == 'brain':
            if a.ticks < 0:
                raise ValueError('Expected nonnegative ticks')
            brain(client, a.ticks)
        elif a.command == 'pov':
            a.output.write_bytes(client.request('/pov'))
        elif a.command == 'state':
            print(json.dumps(client.request('/state.json'), indent=2))
        else:
            data = (dict(action=a.action, arg=a.arg) if a.command == 'act' else
                    dict(forward=a.forward, strafe=a.strafe, turn=a.turn, seconds=a.seconds))
            print(client.request('/'+a.command, data)['message'])
    except (ValueError, RuntimeError, OSError, http.client.HTTPException, EOFError) as e:
        p.exit(1, f'frontdoor_client: {e}\n')


if __name__ == '__main__':
    main()
