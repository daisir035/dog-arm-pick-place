"""Retention deletion boundaries and quotas, using disposable directories only."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
import subprocess
import sys

from arm_only_retention import collect


class RetentionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name) / 'console'
        self.root.mkdir()

    def tearDown(self):
        self.temp.cleanup()

    def job(self, number, age=0, size=100, state='completed'):
        p = self.root / f'{number:032x}'
        p.mkdir()
        (p/'job.json').write_text(json.dumps(dict(id=p.name,state=state,finished_at=time.time()-age)))
        (p/'data.bin').write_bytes(b'x'*size)
        return p

    def test_count_and_bytes_remove_oldest_first(self):
        old, middle, new = self.job(1,300), self.job(2,200), self.job(3,100)
        report = collect(self.root,max_jobs=2,max_bytes=10000,max_age_s=1000)
        self.assertEqual(report['deleted_ids'],[old.name])
        report = collect(self.root,max_jobs=2,max_bytes=200,max_age_s=1000)
        self.assertFalse(middle.exists())
        self.assertTrue(new.exists())
        self.assertFalse(report['over_limit'])

    def test_age_prunes_success_and_failed_but_protects_active_and_reference(self):
        old = self.job(1,400,state='failed')
        active = self.job(2,400,state='running')
        held = self.job(3,400)
        state = self.root.parent/'latest_grab.json'
        state.write_text(json.dumps(dict(plan=str(held/'grab.json'))))
        report = collect(self.root,max_age_s=100,state_path=state)
        self.assertFalse(old.exists())
        self.assertTrue(active.exists() and held.exists())
        self.assertIn(held.name,report['protected_ids'])

    def test_symlinks_and_unowned_folders_are_never_followed(self):
        outside = Path(self.temp.name)/'outside'
        outside.mkdir(); (outside/'keep').write_text('safe')
        (self.root/('a'*32)).symlink_to(outside,target_is_directory=True)
        unknown = self.root/'calibration'; unknown.mkdir()
        protected = self.job(1,400)
        (protected/'link').symlink_to(outside,target_is_directory=True)
        collect(self.root,max_age_s=100)
        self.assertTrue((outside/'keep').exists() and unknown.exists())
        self.assertTrue((self.root/('a'*32)).is_symlink())

    def test_protected_overflow_is_reported_not_deleted(self):
        p=self.job(1,size=2000)
        report=collect(self.root,max_bytes=100,protected_ids={p.name})
        self.assertTrue(report['over_limit'])
        self.assertTrue(p.exists())

    def test_invalid_reference_blocks_cleanup(self):
        p=self.job(1,400)
        state=self.root.parent/'latest_grab.json'; state.write_text('{broken')
        with self.assertRaises(ValueError):
            collect(self.root,max_age_s=1,state_path=state)
        self.assertTrue(p.exists())

    def test_dry_run_projects_deletion_without_removing_files(self):
        p=self.job(1,400)
        report=collect(self.root,max_age_s=1,dry_run=True)
        self.assertEqual(report['deleted_ids'],[p.name])
        self.assertTrue(p.exists())

    def test_edge_supervisor_preserves_interactive_input_and_exit_status(self):
        script=Path(__file__).resolve().parents[1] / 'shared/arm_only_retention.py'
        for number,code in ((1,0),(2,3)):
            command=[sys.executable,str(script),'run','--root',str(self.root),
                '--job-id',f'{number:032x}','--',sys.executable,'-c',
                f'import sys; print("answer="+input()); sys.exit({code})']
            result=subprocess.run(command,input='PLACE\n',text=True,capture_output=True,timeout=5)
            self.assertEqual(result.returncode,code,result.stderr)
            self.assertIn('answer=PLACE',result.stdout)
            state=json.loads((self.root/f'{number:032x}'/'.retention.json').read_text())
            self.assertEqual(state['state'],'completed' if code==0 else 'failed')

    def test_edge_refuses_new_child_when_protected_data_prevents_reservation(self):
        held=self.job(1)
        with (held/'data.bin').open('wb') as stream: stream.truncate(9*1024**2)
        (self.root.parent/'latest_grab.json').write_text(json.dumps(dict(plan=str(held/'grab.json'))))
        sentinel=Path(self.temp.name)/'must-not-exist'
        script=Path(__file__).resolve().parents[1] / 'shared/arm_only_retention.py'
        result=subprocess.run([sys.executable,str(script),'run','--root',str(self.root),
            '--job-id','2'*32,'--',sys.executable,'-c',f'open({str(sentinel)!r},"w").close()'],
            capture_output=True,text=True,timeout=5)
        self.assertNotEqual(result.returncode,0)
        self.assertFalse(sentinel.exists())
        self.assertTrue(held.exists())


if __name__ == '__main__': unittest.main()
