"""Local operator console for the existing split smalldog workflow."""
import argparse
import codecs
import copy
import json
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TERMINAL = {'completed', 'failed', 'cancelled', 'interrupted'}
MAINTENANCE = {'enable':'enable', 'can_reset':'can-reset', 'home':'home'}
ACTIONS = {'status', 'check', 'camera', 'grab_preview', 'place_preview', 'switch_preview', 'grab', 'place', 'switch', 'switch_observe', *MAINTENANCE}
MOTION = {'grab', 'place', 'switch', 'switch_observe'}
OBSERVED = {'camera', 'grab', 'place', 'switch', 'switch_preview', 'switch_observe'}
REQUIRES_ACK = MOTION | {'enable', 'home'}
SSH = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=6',
       '-o', 'ServerAliveInterval=5', '-o', 'ServerAliveCountMax=3']
TUNNELS = [(8603, 'sam3'), (8604, 'planner')]


def local_addresses():
    try:
        output = subprocess.run(['ip', '-4', '-o', 'addr', 'show'], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return sorted(a for a in re.findall(r'inet (\d+\.\d+\.\d+\.\d+)/', output) if not a.startswith('127.'))


class Console:
    def __init__(self, host, runs, remote_root='/home/sunrise/dog-arm-pick-place'):
        self.host, self.runs, self.remote_root = host, Path(runs), remote_root
        # 'local': the arm and camera hang off this PC; run_server.sh runs here, no SSH.
        self.local = host == 'local'
        if self.local:
            self.remote_root = str(ROOT)
        self.runs.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.jobs, self.active, self.process = [], None, None
        self.edge_status = None
        self.viewer_port = 8611
        self.visualization = None
        self.link, self.services = None, {}
        # Name resolution alone can stall a new connection for five seconds.
        self.control_path = f'/tmp/openclawpi-ssh-{os.getuid()}-{re.sub("[^A-Za-z0-9]", "_", host)}'
        for path in sorted(self.runs.glob('*/job.json'), key=lambda p: p.stat().st_mtime)[-20:]:
            try:
                job = json.loads(path.read_text())
                if job['state'] not in TERMINAL:
                    job.update(state='interrupted', error='控制台曾重启，请重新核对设备状态')
                self.jobs.append(job)
            except (OSError, ValueError, KeyError):
                continue

    @property
    def ssh(self):
        return [*SSH, '-o', 'ControlMaster=no', '-o', f'ControlPath={self.control_path}']

    def ensure_link(self):
        """One long-lived connection that also carries the service tunnels.

        Every client falls back to its own connection if this one is down.
        Its stdio must stay detached: a master holding a job's pipe never lets it end.
        """
        if self.local:
            return
        with self.lock:
            if self.link is not None and self.link.poll() is None:
                return
            forwards = [option for port, _ in TUNNELS for option in ('-R', f'127.0.0.1:{port}:127.0.0.1:{port}')]
            Path(self.control_path).unlink(missing_ok=True)
            self.link = subprocess.Popen([*SSH, '-M', '-N', '-o', 'ExitOnForwardFailure=no', '-o', 'ControlMaster=yes',
                '-o', f'ControlPath={self.control_path}', *forwards, self.host], stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        deadline = time.monotonic() + 7
        while time.monotonic() < deadline and self.link.poll() is None and not Path(self.control_path).exists():
            time.sleep(.05)

    def close_link(self):
        if self.link is not None and self.link.poll() is None:
            self.link.terminate()

    @staticmethod
    def listening(port):
        with socket.socket() as probe:
            probe.settimeout(.05)
            return probe.connect_ex(('127.0.0.1', port)) == 0

    def start_services(self):
        """Start whatever is not already serving; loading continues in the background."""
        commands = dict(sam3=[os.environ.get('DOG_PIPER_GPU_PYTHON', sys.executable), str(HERE / 'arm_only_sam3_service.py')],
                        planner=[sys.executable, str(HERE / 'arm_only_plan_server.py')])
        directory = self.runs / 'services'
        directory.mkdir(parents=True, exist_ok=True)
        self.ensure_link()
        with self.lock:
            for port, name in TUNNELS:
                current = self.services.get(name)
                if self.listening(port) or (current is not None and current.poll() is None):
                    continue
                with open(directory / f'{name}.log', 'wb') as log:
                    self.services[name] = subprocess.Popen(commands[name], stdin=subprocess.DEVNULL, stdout=log,
                        stderr=subprocess.STDOUT, start_new_session=True, cwd=HERE)

    def service_state(self):
        state = {}
        for port, name in TUNNELS:
            process = self.services.get(name)
            if self.listening(port):
                state[name] = 'running'
            elif process is None:
                state[name] = 'stopped'
            elif process.poll() is None:
                state[name] = 'starting'
            else:
                log = self.runs / 'services' / f'{name}.log'
                tail = log.read_text(errors='replace').strip().splitlines()[-1:] if log.is_file() else []
                state[name] = 'failed'
                state[name + '_error'] = tail[0][-300:] if tail else '服务已退出'
        return state

    def maintain_history(self):
        from arm_only_retention import prune
        protected = {job['id'] for job in (self.active, *self.jobs[-1:]) if job}
        deleted = set(prune(self.runs, protected=protected))
        self.jobs = [job for job in self.jobs if job['id'] not in deleted]

    def show_trajectory(self, action, *, source='workflow', plan=None, job_id=None, empty_run=False):
        from arm_console_trajectory import build_trajectory
        profile = json.loads((ROOT / 'shared/observation_poses.json').read_text())
        data = build_trajectory(action, profile, plan, source=source, job_id=job_id, empty_run=empty_run)
        data['revision'] = uuid.uuid4().hex
        with self.lock:
            temporary = self.runs / '.trajectory.tmp'
            temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
            temporary.replace(self.runs / 'trajectory.json')
            self.visualization = {k:data[k] for k in ('revision', 'title', 'notice', 'source', 'job_id', 'action')}

    def replay_saved(self, action):
        if action not in {'grab', 'place', 'switch'}:
            raise ValueError('不支持的规划类型')
        with self.lock:
            if self.active is not None:
                raise RuntimeError('任务进行中，请等待结束后查看历史规划')
            paths = list(self.runs.glob(f'*/{action}.json'))
            for path in sorted(set(paths), key=lambda p:p.stat().st_mtime, reverse=True):
                try:
                    plan = json.loads(path.read_text())
                    metadata_path = path.parent / 'job.json'
                    metadata = json.loads(metadata_path.read_text()) if metadata_path.is_file() else {}
                    empty_run = plan.get('empty_run', metadata.get('empty_run', False)) is True
                    self.show_trajectory(action, source='historical', plan=plan, empty_run=empty_run)
                    return
                except (OSError, ValueError, KeyError, TypeError):
                    continue
        raise ValueError('没有可回放的已保存规划；可先查看流程参考动作')

    def command(self, action, name, job_id, empty_run=False, *, part=None):
        if action not in ACTIONS:
            raise ValueError('不支持的命令')
        if action in {'camera', 'grab', 'grab_preview'} and not name.strip():
            raise ValueError('请输入目标名称，例如 red cube')
        if empty_run and action not in {'place', 'place_preview'}:
            raise ValueError('空爪演练仅适用于放置')
        if action in {'switch', 'switch_preview'}:
            if part not in {'upper', 'lower'}:
                raise ValueError('请选择开关上半部或下半部')
        elif part is not None:
            raise ValueError('开关区域仅适用于开关模式')
        run = f'{self.remote_root}/runs/gui/{job_id}'
        arguments = [f'{self.remote_root}/server/run_server.sh']
        if action in {'status', 'check'}:
            arguments += [action]
        elif action in MAINTENANCE:
            arguments += [MAINTENANCE[action]]
        elif action == 'switch_observe':
            arguments += ['switch-observe', '--run-dir', run]
        elif action == 'camera':
            arguments += ['camera', '--object', name.strip(), '--output', f'{run}/observation.npz']
        elif action in {'switch', 'switch_preview'}:
            arguments += ['switch', '--part', part, '--run-dir', run,
                          '--execute' if action == 'switch' else '--plan-only']
        else:
            arguments += ['grab' if action.startswith('grab') else 'place']
            if action.startswith('grab'):
                arguments += ['--object', name.strip()]
            if empty_run:
                arguments += ['--empty-run']
            if action in MOTION:
                arguments += ['--execute', '--run-dir', run]
        command = ['env', 'PYTHONUNBUFFERED=1', 'DOG_PIPER_GUI=1', f'DOG_PIPER_GUI_JOB_ID={job_id}', *arguments]
        return command if self.local else self.ssh + [self.host, shlex.join(command)]

    def persist(self, job):
        directory = self.runs / job['id']
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / 'job.tmp'
        temporary.write_text(json.dumps(job, ensure_ascii=False, indent=2))
        temporary.replace(directory / 'job.json')

    def log(self, job, text, level='info'):
        with self.lock:
            job['logs'].append(dict(time=time.time(), text=text[:8192], level=level))
            job['logs'] = job['logs'][-800:]
            while len(job['logs'])>1 and sum(len(row['text'].encode()) for row in job['logs'])>256*1024:
                job['logs'].pop(0)

    def start(self, action, name='', *, acknowledge=False, empty_run=False, part=None):
        job_id = uuid.uuid4().hex
        self.command(action, name, job_id, empty_run, part=part)
        if action in REQUIRES_ACK and acknowledge is not True:
            raise ValueError('实际动作需要现场确认')
        name = name.strip() if action in {'camera', 'grab', 'grab_preview'} else ''
        with self.lock:
            if self.active is not None:
                raise RuntimeError('已有任务正在运行，请等待结束或处理放置确认')
            self.maintain_history()
            job = dict(id=job_id, action=action, name=name.strip(), empty_run=empty_run, part=part,
                state='queued', phase='', started_at=time.time(), logs=[], images={}, result={}, error='')
            self.jobs.append(job)
            self.jobs = self.jobs[-30:]
            self.active = job
            if action in MOTION | {'switch_preview'}:
                self.show_trajectory(action.removesuffix('_preview'), source='current', job_id=job_id, empty_run=empty_run)
            self.persist(job)
            threading.Thread(target=self._run, args=(job,), daemon=True).start()
            return copy.deepcopy(job)

    def consume(self, job, text):
        self.log(job, text.rstrip('\n'), 'error' if re.search(r'Error|failed|失败|超时|未就绪', text) else 'info')
        motion = re.match(r'^move ([a-z_]+)(?:\s|$)', text)
        if motion:
            with self.lock:
                job['phase'] = 'move_' + motion[1]
        for line in text.splitlines():
            if not line.startswith('OPENCLAW_EVENT '):
                continue
            try:
                event = json.loads(line.split(' ', 1)[1])
                with self.lock:
                    kind = event.get('type')
                    if kind == 'status':
                        self.edge_status = dict(event['status'], received_at=time.time())
                        job['result'] = event['status']
                    elif kind == 'result':
                        job['result'] = event['result']
                    elif kind == 'phase':
                        job['phase'] = event['name']
                    elif kind == 'plan' and job['action'] in MOTION | {'switch_preview'}:
                        action = job['action'].removesuffix('_preview')
                        self.show_trajectory(action, source='current', plan=event['plan'], job_id=job['id'],
                            empty_run=job.get('empty_run', False))
                        job['plan_received'] = True
                    elif ((kind == 'place_confirmation' and job['action'] == 'place')
                          or (kind == 'switch_confirmation' and job['action'] == 'switch')
                          or (kind == 'switch_observe_confirmation' and job['action'] == 'switch_observe')):
                        job['confirmation'] = dict(event, expires_at=time.time() + float(event['remaining_s']))
                        job['state'] = 'awaiting_confirmation'
                        self.persist(job)
                if event.get('type') in {'place_confirmation', 'switch_confirmation', 'switch_observe_confirmation'}:
                    self._sync_artifacts(job)
            except (ValueError, KeyError, TypeError) as error:
                self.log(job, f'事件解析失败：{error}', 'error')

    def confirm(self, job_id, decision):
        if decision not in {'PLACE', 'PRESS', 'OBSERVE', 'CANCEL'}:
            raise ValueError('确认值无效')
        with self.lock:
            job = self.active
            if job is None or job['id'] != job_id or job['state'] != 'awaiting_confirmation':
                raise RuntimeError('该任务当前不在等待确认')
            expected = {'switch':'PRESS', 'switch_observe':'OBSERVE'}.get(job['action'], 'PLACE')
            if decision not in {expected, 'CANCEL'}:
                raise ValueError('确认值与当前任务不匹配')
            if decision != 'CANCEL' and time.time() > job['confirmation']['expires_at']:
                raise RuntimeError('观测已过期，请取消并重新观测')
            if self.process is None or self.process.stdin is None:
                raise RuntimeError('任务输入通道已断开')
            self.process.stdin.write((decision + '\n').encode())
            self.process.stdin.flush()
            job['state'] = 'running'
            job['cancel_requested'] = decision == 'CANCEL'
            self.log(job, {'PLACE':'已确认放置', 'PRESS':'已确认按压', 'OBSERVE':'已确认到开关观察位', 'CANCEL':'已取消，等待板端返回'}[decision])
            self.persist(job)

    def _run(self, job):
        timer = process = None
        try:
            with self.lock:
                job['state'] = 'running'
            if job['action'] in {'grab_preview', 'place_preview'}:
                action = job['action'].split('_')[0]
                self.show_trajectory(action, empty_run=job['empty_run'])
                job['result'] = dict(hardware_connected=False, visualization='workflow_reference')
                self.log(job, '三维流程参考已更新。目标动作需要本次现场规划；此预览不操作硬件。')
                job['state'] = 'completed'
                return
            self.ensure_link()
            command = self.command(job['action'], job['name'], job['id'], job['empty_run'], part=job.get('part'))
            self.log(job, '任务已在本机启动' if self.local else f'任务已发送到 {self.host}')
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, bufsize=0)
            with self.lock:
                self.process = process
            # Killing SSH mid-motion would only hide a move that keeps running.
            if job['action'] not in MOTION | {'home'}:
                timer = threading.Timer(120., process.terminate)
                timer.daemon = True
                timer.start()
            decoder = codecs.getincrementaldecoder('utf-8')('replace')
            pending = ''
            while True:
                data = os.read(process.stdout.fileno(), 4096)
                if not data:
                    break
                pending += decoder.decode(data)
                while '\n' in pending:
                    line, pending = pending.split('\n', 1)
                    self.consume(job, line)
                if len(pending) > 8192:
                    self.consume(job, pending)
                    pending = ''
            pending += decoder.decode(b'', final=True)
            if pending:
                self.consume(job, pending)
            code = process.wait()
            if code:
                lines = [entry['text'] for entry in job['logs'] if entry['text'] and not entry['text'].startswith('OPENCLAW_EVENT ')]
                # The wrapper's closing line only names a script; the cause is above it.
                causes = [line for line in lines if re.match(r'\w*(Error|Exception): ', line)]
                last = (causes or lines or ['板端任务退出'])[-1]
                reason = '设备正被另一任务占用' if code == 75 else f'{last[-400:]}（代码 {code}）'
                raise RuntimeError(reason)
            if job['action'] in OBSERVED:
                self._sync_artifacts(job)
            with self.lock:
                job['state'] = 'cancelled' if job.get('cancel_requested') else 'completed'
        except Exception as error:
            self.log(job, str(error), 'error')
            with self.lock:
                job.update(state='failed', error=str(error))
        finally:
            if timer:
                timer.cancel()
            if process is not None and job['action'] in OBSERVED and job['state'] == 'failed':
                self._sync_artifacts(job)
            if process is not None and process.poll() is not None:
                process.stdin.close()
                process.stdout.close()
            with self.lock:
                job['finished_at'] = time.time()
                self.persist(job)
                try:
                    self.maintain_history()
                except Exception as error:
                    self.log(job, f'历史清理失败：{error}', 'warning')
                    self.persist(job)
                self.active, self.process = None, None

    def _sync_artifacts(self, job):
        if job['action'] not in OBSERVED:
            return
        stem = 'table_observation' if job['action'] == 'place' else 'observation'
        directory = self.runs / job['id']
        directory.mkdir(parents=True, exist_ok=True)
        command = ['rsync', '-a'] if self.local else [
            'rsync', '-a', '-e', f'ssh -o BatchMode=yes -o ConnectTimeout=6 -o ControlMaster=no -o ControlPath={self.control_path}']
        for name in (f'{stem}.png', f'{stem}_mask.png', f'{stem}.npz', f'{stem}_raw.npz',
                     'grab.json', 'place.json', 'switch.json', 'observe.json', 'result.json', 'after.png'):
            command.append('--include=' + name)
        source = f'{self.remote_root}/runs/gui/{job["id"]}/'
        command += ['--exclude=*', source if self.local else f'{self.host}:{source}', str(directory) + '/']
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=20)
            if result.returncode:
                self.log(job, '图像回传未完成：' + result.stderr.strip()[:500], 'warning')
            self._render_artifacts(directory, stem)
            with self.lock:
                for key, name in [('rgb', f'{stem}.png'), ('mask', f'{stem}_mask.png'),
                                  ('depth', 'depth.png'), ('overlay', 'overlay.png'), ('after', 'after.png')]:
                    path = directory / name
                    if path.is_file():
                        job['images'][key] = f'/artifacts/{job["id"]}/{name}?v={path.stat().st_mtime_ns}'
        except Exception as error:
            self.log(job, '图像回传失败：' + str(error), 'warning')

    @staticmethod
    def _render_artifacts(directory, stem):
        import numpy as np
        from PIL import Image
        source = directory / f'{stem}.npz'
        if not source.is_file():
            source = directory / f'{stem}_raw.npz'
        if not source.is_file():
            return
        with np.load(source, allow_pickle=False) as scene:
            depth = scene['depth_m']
            valid = np.isfinite(depth) & (depth > .05) & (depth < 1.5)
            value = np.clip((depth - .15) / 1.1, 0, 1)
            colors = np.stack([255 * value, 255 * (1 - np.abs(2 * value - 1)), 255 * (1 - value)], axis=-1)
            colors[~valid] = 0
            Image.fromarray(colors.astype(np.uint8)).save(directory / 'depth.png')
            if 'mask' in scene:
                rgb, mask = scene['rgb'].copy(), scene['mask'].astype(bool)
                rgb[mask] = (.55 * rgb[mask] + .45 * np.array([255, 184, 50])).astype(np.uint8)
                plan_path = directory / 'switch.json'
                if plan_path.is_file():
                    from PIL import ImageDraw
                    plan = json.loads(plan_path.read_text())
                    fx, fy, cx, cy = scene['intrinsics']
                    yy, xx = np.indices(depth.shape)
                    xyz = np.stack([(xx-cx)*depth/fx, (yy-cy)*depth/fy, depth, np.ones_like(depth)], axis=-1)
                    base = (xyz @ scene['T_camera'].T)[..., :3]
                    height = base @ np.asarray(plan['up_base'])
                    middle = np.median(height[mask & valid])
                    for upper, color in [(True, [255, 180, 40]), (False, [50, 170, 255])]:
                        region = mask & valid & ((height >= middle) if upper else (height < middle))
                        rgb[region] = (.4 * scene['rgb'][region] + .6 * np.asarray(color)).astype(np.uint8)
                    image = Image.fromarray(rgb)
                    camera_point = np.linalg.solve(scene['T_camera'], [*plan['press_point_base_m'], 1.])
                    if camera_point[2] > 0:
                        u, v = fx*camera_point[0]/camera_point[2]+cx, fy*camera_point[1]/camera_point[2]+cy
                        draw = ImageDraw.Draw(image)
                        draw.ellipse((u-7, v-7, u+7, v+7), outline='red', width=3)
                        draw.text((u+10, v-10), 'PRESS ' + plan['part'].upper(), fill='red')
                    image.save(directory / 'overlay.png')
                else:
                    Image.fromarray(rgb).save(directory / 'overlay.png')

    def snapshot(self):
        with self.lock:
            current = self.active or (self.jobs[-1] if self.jobs else None)
            return copy.deepcopy(dict(host=self.host, busy=self.active is not None,
                services=self.service_state(), status=self.edge_status, current=current, visualization=self.visualization,
                history=[{k:j.get(k) for k in ('id', 'action', 'name', 'state', 'started_at', 'error')}
                         for j in reversed(self.jobs[-12:])]))


def make_server(console, port=8610, bind='127.0.0.1'):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10.)

        def host_name(self):
            return (self.headers.get('Host') or '127.0.0.1').rpartition(':')[0] or '127.0.0.1'

        def send(self, status, body, mime='application/json'):
            if not isinstance(body, bytes):
                body = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/api/state':
                self.send(200, console.snapshot()); return
            if path in ('/', '/app.js', '/app.css'):
                name = 'index.html' if path == '/' else path[1:]
                data = (HERE / 'console' / name).read_bytes()
                if path == '/':
                    data = data.replace(b'__VIEWER_PORT__', str(console.viewer_port).encode())
                    data = data.replace(b'__VIEWER_HOST__', self.host_name().encode())
                mime = {'/':'text/html; charset=utf-8', '/app.js':'text/javascript', '/app.css':'text/css'}[path]
                self.send(200, data, mime); return
            match = re.fullmatch(r'/artifacts/([0-9a-f]{32})/([a-z_]+\.png)', path)
            if match:
                image = console.runs / match[1] / match[2]
                if image.is_file():
                    self.send(200, image.read_bytes(), 'image/png'); return
            self.send(404, {'error':'not found'})

        def do_POST(self):
            try:
                data = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))))
                if self.path == '/api/jobs':
                    job = console.start(data['action'], data.get('name', ''),
                        acknowledge=data.get('acknowledge', False), empty_run=data.get('empty_run', False), part=data.get('part'))
                    self.send(202, {'job':job})
                elif self.path == '/api/confirm':
                    console.confirm(data['job_id'], data['decision'])
                    self.send(200, {'ok':True})
                elif self.path == '/api/services':
                    console.start_services()
                    self.send(202, {'ok':True})
                elif self.path == '/api/replay':
                    console.replay_saved(data['action'])
                    self.send(200, {'ok':True})
                else:
                    self.send(404, {'error':'unknown action'})
            except (KeyError, TypeError, ValueError, RuntimeError, OSError) as error:
                self.send(409, {'error':str(error)})

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer((bind, port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='smalldog', help="SSH host of the board, or 'local' when the arm is on this PC")
    parser.add_argument('--port', type=int, default=8610)
    parser.add_argument('--bind', default='127.0.0.1', help='0.0.0.0 opens the page to the whole LAN, without login')
    parser.add_argument('--viewer-port', type=int, help='local display-only viewer port (default: port + 1)')
    parser.add_argument('--runs', type=Path, default=ROOT / 'runs/console')
    parser.add_argument('--remote-root', default=os.environ.get('DOG_PIPER_SERVER_ROOT', '/home/sunrise/dog-arm-pick-place'))
    args = parser.parse_args()
    console = Console(args.host, args.runs, args.remote_root)
    console.viewer_port = args.viewer_port or args.port + 1
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((args.bind, console.viewer_port))
        except OSError:
            parser.error(f'三维预览端口 {console.viewer_port} 已被占用，请使用 --viewer-port 选择空闲端口')
    console.show_trajectory('grab')
    server = make_server(console, args.port, args.bind)
    viewer = subprocess.Popen([sys.executable, str(HERE / 'arm_console_view.py'),
        '--snapshot', str(console.runs / 'trajectory.json'), '--port', str(console.viewer_port), '--host', args.bind])
    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)  # The viewer and link must not outlive the console.
    console.start('status')
    print(f'机械臂控制台：http://127.0.0.1:{server.server_port}', flush=True)
    if args.bind != '127.0.0.1':
        for name in local_addresses():
            print(f'局域网地址（无需登录）：http://{name}:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        console.close_link()
        viewer.terminate()
        try:
            viewer.wait(timeout=5)
        except subprocess.TimeoutExpired:
            viewer.kill()
            viewer.wait()


if __name__ == '__main__':
    main()
