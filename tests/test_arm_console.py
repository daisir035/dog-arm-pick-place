"""Local console guards and confirmation handling; no hardware or real SSH."""
import io
import json
import shlex
import sys
import tempfile
import threading
import time
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from pathlib import Path
from unittest.mock import patch


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        import arm_console
        self.module = arm_console
        self.temp = tempfile.TemporaryDirectory()
        self.console = arm_console.Console('smalldog', Path(self.temp.name))
        self.console.ensure_link = lambda: None

    def tearDown(self):
        self.temp.cleanup()

    def test_switch_commands_preserve_part_and_preview_never_executes(self):
        for action in ('switch', 'switch_preview'):
            command = shlex.split(self.console.command(action, '', 'a' * 32, part='lower')[-1])
            self.assertEqual(command[command.index('--part') + 1], 'lower')
            self.assertEqual('--execute' in command, action == 'switch')
            self.assertEqual('--plan-only' in command, action == 'switch_preview')
        with self.assertRaises(ValueError):
            self.console.command('switch', '', 'a' * 32, part='middle')
        with self.assertRaisesRegex(ValueError, '现场确认'):
            self.console.start('switch', part='upper')

    def test_switch_confirmation_cannot_be_used_for_placement(self):
        job = dict(id='a' * 32, action='switch', part='lower', state='running', logs=[], images={})
        self.console.active = job
        self.console.jobs.append(job)
        event = dict(type='switch_confirmation', part='lower', remaining_s=20.,
                     point=[.4, 0, .3], press_depth_m=.003)
        with patch.object(self.console, '_sync_artifacts'):
            self.console.consume(job, 'OPENCLAW_EVENT ' + json.dumps(event))
        self.assertEqual(job['state'], 'awaiting_confirmation')
        stream = io.BytesIO()
        self.console.process = type('Process', (), {'stdin': stream})()
        with self.assertRaises(ValueError):
            self.console.confirm(job['id'], 'PLACE')
        self.console.confirm(job['id'], 'PRESS')
        self.assertEqual(stream.getvalue(), b'PRESS\n')
        with self.assertRaises(RuntimeError):
            self.console.confirm(job['id'], 'PRESS')

    def test_command_allowlist_and_target_stays_one_quoted_argument(self):
        name = 'red cube; $(touch /tmp/nope)'
        command = self.console.command('camera', name, 'a' * 32)
        words = shlex.split(command[-1])
        self.assertEqual(words[words.index('--object') + 1], name)
        self.assertIn('camera', words)
        self.assertNotIn('--execute', words)
        with self.assertRaises(ValueError):
            self.console.command('shell', 'whoami', 'a' * 32)

    def test_one_active_job_and_execute_requires_acknowledgement(self):
        done = threading.Event()
        with patch.object(self.console, '_run', side_effect=lambda job: done.wait(2)):
            try:
                self.console.start('camera', 'red cube')
                with self.assertRaisesRegex(RuntimeError, '正在运行'):
                    self.console.start('camera', 'blue block')
            finally:
                done.set()
        with self.assertRaisesRegex(ValueError, '现场确认'):
            self.console.start('grab', 'red cube')

    def test_place_confirmation_is_bound_to_waiting_job_and_expiry(self):
        job = dict(id='a' * 32, action='place', state='awaiting_confirmation',
            confirmation={'expires_at':time.time() + 20}, logs=[], images={})
        self.console.jobs.append(job)
        self.console.active = job
        stream = io.BytesIO()
        self.console.process = type('Process', (), {'stdin':stream})()
        with self.assertRaises(RuntimeError):
            self.console.confirm('b' * 32, 'PLACE')
        self.console.confirm(job['id'], 'PLACE')
        self.assertEqual(stream.getvalue(), b'PLACE\n')
        with self.assertRaises(RuntimeError):
            self.console.confirm(job['id'], 'PLACE')
        job['state'] = 'awaiting_confirmation'
        job['confirmation']['expires_at'] = time.time() - 1
        with self.assertRaisesRegex(RuntimeError, '过期'):
            self.console.confirm(job['id'], 'PLACE')
        self.console.confirm(job['id'], 'CANCEL')
        self.assertTrue(stream.getvalue().endswith(b'CANCEL\n'))

    def test_error_output_is_returned(self):
        job = dict(id='a' * 32, action='camera', state='running', logs=[], images={})
        self.console.jobs.append(job)
        self.console.active = job
        self.console.consume(job, 'RGB-D ready\nSAM3 request failed: no confident target\n')
        text = '\n'.join(entry['text'] for entry in job['logs'])
        self.assertIn('no confident target', text)
        self.assertIn('SAM3', text)
        self.console.consume(job, 'move preplace')
        self.assertEqual(job['phase'], 'move_preplace')

    def test_subprocess_success_and_ssh_failure_are_terminal_without_retry(self):
        for code in (0, 255):
            job = dict(id='a' * 32, action='grab', name='red cube', empty_run=False,
                state='queued', logs=[], images={})
            self.console.active = job
            command = [sys.executable, '-c', f'print("transport result"); raise SystemExit({code})']
            with patch.object(self.console, 'command', return_value=command) as build, \
                    patch.object(self.console, '_sync_artifacts') as sync:
                self.console._run(job)
            self.assertEqual(build.call_count, 1)
            sync.assert_called_once()
            self.assertEqual(job['state'], 'completed' if code == 0 else 'failed')
            if code:
                self.assertIn('255', job['error'])
            self.assertIsNone(self.console.active)

    def test_place_child_prompt_without_newline_accepts_one_confirmation(self):
        waiting = threading.Event()
        original_consume = self.console.consume
        def consume(job, line):
            original_consume(job, line)
            if job['state'] == 'awaiting_confirmation':
                waiting.set()
        script = ('import json,sys; '
            'print("OPENCLAW_EVENT " + json.dumps(dict(type="place_confirmation", remaining_s=20)), flush=True); '
            'sys.stdout.write("PLACE? "); sys.stdout.flush(); '
            'answer=input(); print("received=" + answer); '
            'raise SystemExit(0 if answer == "PLACE" else 2)')
        command = [sys.executable, '-c', script]
        with patch.object(self.console, 'command', return_value=command), \
                patch.object(self.console, '_sync_artifacts'), \
                patch.object(self.console, 'consume', side_effect=consume):
            job = self.console.start('place', acknowledge=True)
            self.assertTrue(waiting.wait(3), 'child confirmation was not received')
            process = self.console.process
            self.console.confirm(job['id'], 'PLACE')
            process.wait(timeout=3)
            deadline = time.monotonic() + 3
            while self.console.active is not None and time.monotonic() < deadline:
                time.sleep(.01)
            result = self.console.snapshot()['current']
            self.assertEqual(result['state'], 'completed')
            self.assertIn('received=PLACE', '\n'.join(row['text'] for row in result['logs']))

    def test_events_are_opt_in_and_json_framed(self):
        import arm_only_events
        with patch.dict('os.environ', DOG_PIPER_GUI='1'), patch('sys.stdout', new_callable=io.StringIO) as output:
            arm_only_events.emit('phase', name='sam3_segment')
        line = output.getvalue()
        self.assertTrue(line.startswith('OPENCLAW_EVENT '))
        self.assertEqual(json.loads(line.split(' ', 1)[1])['type'], 'phase')

    def test_confirmation_lifetime_is_relative_to_receipt_not_edge_clock(self):
        job = dict(id='a' * 32, action='place', state='running', logs=[], images={})
        self.console.jobs.append(job)
        self.console.active = job
        event = dict(type='place_confirmation', expires_at=1., remaining_s=30., point=[0, 0, .2])
        with patch.object(self.console, '_sync_artifacts'):
            self.console.consume(job, 'OPENCLAW_EVENT ' + json.dumps(event))
        self.assertGreater(job['confirmation']['expires_at'], time.time() + 29.)

    def test_plan_event_updates_only_matching_job_and_marks_current_provenance(self):
        from test_arm_console_trajectory import plan
        job = dict(id='b'*32, action='grab', state='running', logs=[], images={})
        self.console.jobs.append(job)
        self.console.active = job
        self.console.consume(job, 'OPENCLAW_EVENT ' + json.dumps(dict(type='plan',action='place',plan=plan('place'))))
        self.assertIsNone(self.console.visualization)
        self.console.consume(job, 'OPENCLAW_EVENT ' + json.dumps(dict(type='plan',action='grab',plan=plan('grab'))))
        self.assertEqual(self.console.visualization['source'], 'current')
        self.assertEqual(self.console.visualization['job_id'], job['id'])
        self.assertTrue(job['plan_received'])
        with self.assertRaisesRegex(RuntimeError, '任务进行中'):
            self.console.replay_saved('place')

    def test_workflow_preview_is_local_and_does_not_launch_ssh(self):
        job = dict(id='b'*32, action='place_preview', name='', empty_run=False,
            state='queued', logs=[], images={})
        self.console.active = job
        with patch('arm_console.subprocess.Popen') as launch:
            self.console._run(job)
        launch.assert_not_called()
        self.assertEqual(job['state'], 'completed')
        self.assertEqual(self.console.visualization['source'], 'workflow')
        self.assertEqual(self.console.visualization['action'], 'place')
        with patch.object(self.console, '_run'):
            submitted = self.console.start('place_preview', name='ignored grab target')
            self.assertEqual(submitted['name'], '')

    def test_historical_empty_run_keeps_virtual_envelope_label(self):
        from test_arm_console_trajectory import plan
        directory = self.console.runs / ('c'*32)
        directory.mkdir()
        (directory / 'place.json').write_text(json.dumps(plan('place')))
        (directory / 'job.json').write_text(json.dumps(dict(empty_run=True)))
        self.console.replay_saved('place')
        self.assertIn('空爪演练', self.console.visualization['title'])
        self.assertIn('虚拟包络', self.console.visualization['notice'])

    def test_http_mutations_require_local_host_origin_token_and_explicit_action(self):
        import re
        server = self.module.make_server(self.console, 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f'http://127.0.0.1:{server.server_port}'
        try:
            with urlopen(base) as response:
                page = response.read().decode()
            token = re.search(r'name="csrf-token" content="([^"]+)"', page)[1]
            def post(headers, body):
                request = Request(base + '/api/jobs', data=json.dumps(body).encode(),
                    headers={'Content-Type':'application/json', **headers}, method='POST')
                return urlopen(request)
            for headers in ({}, {'X-CSRF-Token':token, 'Origin':'https://example.com'}):
                with self.assertRaises(HTTPError) as error:
                    post(headers, {'action':'camera','name':'red cube'})
                self.assertEqual(error.exception.code, 403)
            with self.assertRaises(HTTPError) as error:
                post({'X-CSRF-Token':token}, {'action':'grab','name':'red cube'})
            self.assertEqual(error.exception.code, 409)
            with self.assertRaises(HTTPError) as error:
                post({'X-CSRF-Token':token}, {'action':'shell','name':'id'})
            self.assertEqual(error.exception.code, 409)
            with patch.object(self.console, '_run'):
                with post({'X-CSRF-Token':token}, {'action':'camera','name':'red cube'}) as response:
                    self.assertEqual(response.status, 202)
            with self.assertRaises(HTTPError) as error:
                urlopen(Request(base + '/api/state', headers={'Host':'evil.example'}))
            self.assertEqual(error.exception.code, 403)
        finally:
            server.shutdown(); server.server_close(); thread.join(2)


if __name__ == '__main__':
    unittest.main()
