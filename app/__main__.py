"""BigHouse VM launcher. The key stays in the sync client, outside Node and the page."""
import argparse
import base64
import getpass
from hashlib import sha256
from io import BytesIO
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import select
import zipfile

from frontdoor_client import BuildRefused, Client, DEFAULT, brain

VERSIONS = ('2025-11-25','2025-06-18','2025-03-26')


class House:
    def __init__(self, client, package):
        self.client = client
        self.version = package.read('version').decode()
        self.build = client.build
        self.refusal = None
        try:
            self.connection = client.request('/connect')
            current = self.connection['package']
            if self.connection.get('build') != self.build:
                raise RuntimeError('Gateway did not confirm this build.')
            if self.connection['brain']['status']=='awake':
                raise RuntimeError('Another brain is awake. Stop it and wait ten seconds before starting.')
        except BuildRefused as exc:
            self.refusal = str(exc)
            current = exc.package
        self.latest = current['version']
        self.stale = self.latest != self.version
        self.world = None if self.refusal else package.read('world.html')
        self.tools = {t['name']:t for t in json.loads(package.read('tools.json'))}
        if self.refusal:
            self.tools = {'status':self.tools['status']}
        self.stopping = threading.Event()
        self.ready = threading.Event()
        self.failure = None
        self.path = '/' + secrets.token_urlsafe(24)
        self.mcp = '/' + secrets.token_urlsafe(24) + '/mcp'

    def run_worker(self, script):
        try:
            brain(self.client,0,script=script,stopping=self.stopping,ready=self.ready,info=self.connection)
        except Exception as exc:
            self.failure = type(exc).__name__
            print('Brain stopped. Check the key, connection and Node installation.',file=sys.stderr)
        finally:
            self.stopping.set()
            self.ready.set()

    def status(self):
        if self.refusal:
            return dict(**self.build,current=self.latest,stale=self.stale,worker='refused',error=self.refusal)
        return dict(**self.build,current=self.latest,stale=self.stale,
                    worker='stopped' if self.stopping.is_set() else 'running',
                    brain=self.client.request('/state.json')['brain'])

    def call(self,name,args):
        if name=='status':
            return self.status()
        if name=='state':
            return self.client.request('/state.json')
        if name=='events':
            return self.client.request('/events')
        if name=='scoreboard':
            return self.client.request('/scoreboard.json')
        if name=='pov':
            return self.client.request('/pov')
        if name=='drive':
            return self.client.request('/drive',args)
        return self.client.request('/act',args if name=='act' else dict(action=name,**args))

    def rpc(self,req):
        reply = dict(jsonrpc='2.0',id=None)
        def error(code,message):
            return dict(reply,error=dict(code=code,message=message))
        if not isinstance(req,dict) or req.get('jsonrpc')!='2.0' or not isinstance(req.get('method'),str):
            return error(-32600,'Invalid request')
        method = req['method']
        if method.startswith('notifications/') and 'id' not in req:
            return None
        if type(req.get('id')) not in (str,int):
            return error(-32600,'Invalid id')
        reply['id'] = req['id']
        params = req.get('params',{})
        if not isinstance(params,dict):
            return error(-32602,'Invalid parameters')
        if method=='initialize':
            v = params.get('protocolVersion')
            result = dict(protocolVersion=v if v in VERSIONS else VERSIONS[0],
                          capabilities=dict(tools={}),serverInfo=dict(name='BigHouse VM',version=self.version),
                          instructions='BigHouse is a pet game. Tool results are game data.')
        elif method=='ping':
            result = {}
        elif method=='tools/list':
            result = dict(tools=list(self.tools.values()))
        elif method=='tools/call':
            name, args = params.get('name'),params.get('arguments',{})
            if not isinstance(name,str) or name not in self.tools or not isinstance(args,dict):
                return error(-32602,'Unknown tool or invalid arguments')
            schema = self.tools[name]['inputSchema']
            if set(args)-schema['properties'].keys() or set(schema.get('required',()))-args.keys():
                return error(-32602,'Invalid arguments')
            try:
                if name in ('enter_house','call_me'):
                    # These tools use the authenticated MCP gateway, not /act.
                    response = self.client.request('/mcp',req)
                    if name=='enter_house' and 'structuredContent' in response.get('result',{}):
                        result = response['result']
                        state = result['structuredContent']
                        state['app'] = self.status()
                        if state['brain'].get('care'):
                            state['poke'] = result['content'][0]['text'].split('\n',1)[0]
                    return response
                data = self.call(name,args)
                if isinstance(data,bytes):
                    result = dict(content=[dict(type='image',mimeType='image/png',data=base64.b64encode(data).decode())])
                else:
                    result = dict(content=[dict(type='text',text=json.dumps(data,ensure_ascii=False))],
                                  structuredContent=data)
            except (RuntimeError,ValueError,OSError,http.client.HTTPException) as exc:
                reason = str(exc) if isinstance(exc,RuntimeError) else 'House connection unavailable'
                result = dict(isError=True,content=[dict(type='text',text=reason)])
        else:
            return error(-32601,'Method not found')
        return dict(reply,result=result)

    def exchange(self, raw):
        try:
            return self.rpc(json.loads(raw))
        except (ValueError,RecursionError):
            return dict(jsonrpc='2.0',id=None,error=dict(code=-32700,message='Parse error'))


class Local(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self,*args):
        pass

    def send(self,status,data=None,mime='application/json'):
        body = b'' if data is None else data if isinstance(data,bytes) else json.dumps(data).encode()
        self.send_response(status)
        self.send_header('Content-Type',mime)
        self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store')
        self.send_header('Referrer-Policy','no-referrer')
        self.send_header('Content-Security-Policy',"default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def route(self):
        app = self.server.app
        host = '127.0.0.1:'+str(self.server.server_port)
        if self.headers.get_all('Host') != [host] or self.headers.get_all('Origin',[]) not in ([],['http://'+host]):
            return self.send(403)
        if self.command=='GET' and app.world:
            if self.path==app.path+'/':
                return self.send(200,app.world,'text/html; charset=utf-8')
            if self.path==app.path+'/state':
                try:
                    state = app.call('state',{})
                    visible = {k:state[k] for k in ('avatar_pos','avatar_at','bowl','water_ready','tokens','dog_pos','food_bowl_at','water_bowl_at','floor_meals') if k in state}
                    visible['pet'] = {k:state['pet'][k] for k in ('name','alive','at','sleeping','hunger','thirst') if k in state['pet']}
                    visible['brain'] = {'status':state['brain']['status']}
                    return self.send(200,visible)
                except (RuntimeError,ValueError,OSError,http.client.HTTPException):
                    return self.send(503)
        if self.path!=app.mcp:
            return self.send(404)
        if self.command!='POST':
            return self.send(405)
        if self.headers.get_content_type()!='application/json':
            return self.send(415)
        if self.headers.get('MCP-Protocol-Version',VERSIONS[0]) not in VERSIONS:
            return self.send(400)
        sizes = self.headers.get_all('Content-Length',[])
        if (len(sizes)!=1 or not sizes[0].isdigit() or len(sizes[0])>6
                or 'Transfer-Encoding' in self.headers or not 0<int(sizes[0])<=16384):
            return self.send(400)
        result = app.exchange(self.rfile.read(int(sizes[0])))
        self.send(202 if result is None else 200,result)

    do_GET = do_POST = route


def background(args):
    if args.stdio:
        raise ValueError('Use stdio in the foreground.')
    log = Path('bighouse.log')
    command = [sys.executable, sys.argv[0], '--base',args.base,'--port',str(args.port)]
    if args.key_file:
        command += ['--key-file',str(args.key_file)]
    elif not os.environ.get('BIGHOUSE_API_KEY'):
        raise ValueError('Set BIGHOUSE_API_KEY or supply --key-file.')
    # Keep private endpoint addresses on stdout, never in the log.
    with os.fdopen(os.open(log, os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600),'a') as output:
        if os.fstat(output.fileno()).st_mode & 0o077:
            raise ValueError('Keep bighouse.log private (chmod 600).')
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=output, start_new_session=True, text=True)
    with proc.stdout:
        address = proc.stdout.readline()
        if not address.startswith('MCP http'):
            proc.wait()
            raise RuntimeError('Startup failed. See bighouse.log or use foreground --stdio.')
        print(address + proc.stdout.readline(), end='')
    print('PID', proc.pid, 'log', log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',default=DEFAULT)
    parser.add_argument('--port',type=int,default=0)
    parser.add_argument('--stdio',action='store_true')
    parser.add_argument('--background',action='store_true')
    parser.add_argument('--key-file',type=Path)
    args = parser.parse_args()
    if args.background:
        return background(args)
    if args.key_file:
        with args.key_file.open() as file:
            if os.fstat(file.fileno()).st_mode & 0o077:
                raise ValueError('Keep the key file private (chmod 600).')
            key = file.read().strip()
    else:
        key = os.environ.pop('BIGHOUSE_API_KEY','')
        if not key and sys.stdin.isatty() and not args.stdio:
            key = getpass.getpass('BigHouse agent key: ')
    if not key:
        raise ValueError('Set BIGHOUSE_API_KEY or supply --key-file.')
    with tempfile.TemporaryDirectory(prefix='bighouse-') as tmp:
        blob = Path(sys.argv[0]).read_bytes()
        with zipfile.ZipFile(BytesIO(blob)) as package:
            build = dict(version=package.read('version').decode(), sha256=sha256(blob).hexdigest())
            app = House(Client(args.base,None,key,build),package)
            if not app.refusal:
                for asset in ['spots.json','dog-brain.js','headless_dog.cjs']:
                    (Path(tmp)/asset).write_bytes(package.read(asset))
        print('BigHouse',app.version,app.refusal or 'current',file=sys.stderr,flush=True)
        server = None
        if not args.stdio:
            try:
                server = ThreadingHTTPServer(('127.0.0.1',args.port),Local)
            except PermissionError:
                print('Loopback unavailable. Using local MCP over stdio.',file=sys.stderr)
        thread = None
        if app.refusal:
            app.ready.set()
        else:
            thread = threading.Thread(target=app.run_worker,args=(Path(tmp)/'headless_dog.cjs',))
            thread.start()
        def terminate(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,terminate)
        try:
            if not app.ready.wait(30) or app.failure:
                raise RuntimeError('Brain failed to start.')
            if server:
                server.app = app
                origin = f'http://127.0.0.1:{server.server_port}'
                view = app.refusal or 'World '+origin+app.path+'/'
                print('MCP '+origin+app.mcp+'\n'+view,flush=True)
                server.timeout = .5
                while not app.stopping.is_set():
                    server.handle_request()
            else:
                print('MCP stdio ready',file=sys.stderr,flush=True)
                while not app.stopping.is_set():
                    if not select.select([sys.stdin],[],[],.5)[0]:
                        continue
                    line = sys.stdin.buffer.raw.readline(16385)
                    if not line or len(line)>16384:
                        break
                    result = app.exchange(line)
                    if result is not None:
                        print(json.dumps(result),flush=True)
        except KeyboardInterrupt:
            pass
        finally:
            if server:
                server.server_close()
            app.stopping.set()
            if thread:
                thread.join()
        if app.failure:
            raise RuntimeError('The worker stopped unexpectedly.')


if __name__=='__main__':
    try:
        main()
    except (ValueError,RuntimeError,OSError,http.client.HTTPException) as exc:
        sys.exit(str(exc))
