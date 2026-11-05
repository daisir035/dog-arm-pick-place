"""LAN access to a page that can move the arm; no hardware or real network."""
import http.client
import json
import stat
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import arm_console

KEY = 'correct-horse-battery'


class FakeConsole:
    viewer_port = 8611
    runs = Path('/nonexistent')

    def snapshot(self):
        return dict(ok=True)

    def start(self, *args, **kwargs):
        self.started = True
        return dict(id='x')


class AccessTests(unittest.TestCase):
    def setUp(self):
        self.console = FakeConsole()
        self.server = arm_console.make_server(self.console, 0, '127.0.0.1', KEY)
        self.port = self.server.server_port
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        # Every request is treated as coming from another machine on the LAN.
        loopback = patch.object(arm_console, 'is_loopback', return_value=False)
        loopback.start()
        self.addCleanup(loopback.stop)
        self.names = patch.object(arm_console, 'local_names', return_value={'192.168.66.100', 'localhost'})

    def request(self, method, path, body=None, host=None, headers=None):
        connection = http.client.HTTPConnection('127.0.0.1', self.port, timeout=5)
        send = {'Host':host or f'127.0.0.1:{self.port}', **(headers or {})}
        if body is not None:
            body = json.dumps(body)
            send['Content-Type'] = 'application/json'
        connection.request(method, path, body, send)
        response = connection.getresponse()
        data = response.read()
        connection.close()
        return response, data

    def login(self, key=KEY):
        with patch.object(arm_console.time, 'sleep'):
            response, _ = self.request('POST', '/api/login', dict(key=key))
        return response

    def session(self):
        return {'Cookie':self.login().getheader('Set-Cookie').split(';')[0]}

    def page_token(self, cookie):
        _, data = self.request('GET', '/', headers=cookie)
        return data.decode().split('name="csrf-token" content="')[1].split('"')[0]

    def test_unauthenticated_visitor_sees_only_the_login_page(self):
        response, data = self.request('GET', '/')
        self.assertEqual(response.status, 200)
        self.assertIn('访问口令'.encode(), data)
        self.assertNotIn(b'csrf-token', data)
        self.assertEqual(self.request('GET', '/api/state')[0].status, 401)
        self.assertEqual(self.request('GET', '/app.js')[0].status, 401)

    def test_unauthenticated_visitor_cannot_start_a_job_even_with_a_token_guess(self):
        response, _ = self.request('POST', '/api/jobs', dict(action='home', acknowledge=True), headers={'X-CSRF-Token':'x'})
        self.assertEqual(response.status, 401)
        self.assertFalse(hasattr(self.console, 'started'))

    def test_wrong_key_is_refused_and_sets_no_session(self):
        response = self.login('wrong')
        self.assertEqual(response.status, 403)
        self.assertIsNone(response.getheader('Set-Cookie'))

    def test_session_cookie_is_not_readable_by_scripts(self):
        cookie = self.login().getheader('Set-Cookie')
        self.assertIn('HttpOnly', cookie)
        self.assertIn('SameSite=Strict', cookie)

    def test_login_opens_the_page_and_jobs_still_need_the_page_token(self):
        cookie = self.session()
        self.assertEqual(self.request('GET', '/api/state', headers=cookie)[0].status, 200)
        body = dict(action='home', acknowledge=True)
        self.assertEqual(self.request('POST', '/api/jobs', body, headers=cookie)[0].status, 403)
        response, _ = self.request('POST', '/api/jobs', body, headers={**cookie, 'X-CSRF-Token':self.page_token(cookie)})
        self.assertEqual(response.status, 202)
        self.assertTrue(self.console.started)

    def test_forged_cookie_is_refused(self):
        self.assertEqual(self.request('GET', '/api/state', headers={'Cookie':f'{arm_console.SESSION_COOKIE}=forged'})[0].status, 401)

    def test_rebinding_and_foreign_origin_are_refused(self):
        self.assertEqual(self.request('GET', '/', host=f'evil.example:{self.port}')[0].status, 403)
        self.assertEqual(self.request('POST', '/api/login', dict(key=KEY), headers={'Origin':'http://evil.example'})[0].status, 403)

    def test_viewer_follows_the_address_the_visitor_used(self):
        cookie = self.session()
        response, data = self.request('GET', '/', headers=cookie)
        self.assertIn(f'http://127.0.0.1:{FakeConsole.viewer_port}/'.encode(), data)
        self.assertIn(f'frame-src http://127.0.0.1:{FakeConsole.viewer_port}', response.getheader('Content-Security-Policy'))


class LoopbackTests(unittest.TestCase):
    def test_lan_binding_without_a_key_is_refused(self):
        with self.assertRaisesRegex(ValueError, '访问口令'):
            arm_console.make_server(FakeConsole(), 0, '0.0.0.0', None)

    def test_this_pc_needs_no_login(self):
        server = arm_console.make_server(FakeConsole(), 0, '127.0.0.1', KEY)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        connection = http.client.HTTPConnection('127.0.0.1', server.server_port, timeout=5)
        connection.request('GET', '/api/state')
        self.assertEqual(connection.getresponse().status, 200)
        connection.close()

    def test_key_is_created_once_and_private(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'sub/.access_key'
            first = arm_console.load_access_key(path)
            self.assertGreaterEqual(len(first), 20)
            self.assertEqual(arm_console.load_access_key(path), first)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_short_key_is_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'key'
            path.write_text('short')
            with self.assertRaisesRegex(ValueError, '过短'):
                arm_console.load_access_key(path)
