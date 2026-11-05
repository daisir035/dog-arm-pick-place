"""Bound GUI task archives only; shared local/edge code with no hardware imports."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

MIB = 1024**2
LOCAL_BYTES, EDGE_BYTES = 32*MIB, 16*MIB
MAX_JOBS, MAX_AGE_S, RESERVE_BYTES = 20, 3*86400, 8*MIB
TERMINAL = {'completed', 'failed', 'cancelled', 'interrupted'}


def collect(root, *, max_jobs=MAX_JOBS, max_bytes=LOCAL_BYTES, max_age_s=MAX_AGE_S,
            protected_ids=(), state_path=None, protect_unfinished=True, dry_run=False):
    root = Path(root).resolve()
    root.mkdir(parents=True,exist_ok=True)
    protected = set(protected_ids)
    if state_path is not None and Path(state_path).exists():
        state = json.loads(Path(state_path).read_text())
        plan = state.get('plan')
        if not isinstance(plan,str) or not plan:
            raise ValueError('latest_grab.json 缺少有效 plan；暂停清理')
        path = Path(plan).resolve()
        try:
            protected.add(path.relative_to(root).parts[0])
        except ValueError:
            pass
    rows=[]
    for directory in root.iterdir():
        if not re.fullmatch('[0-9a-f]{32}',directory.name) or directory.is_symlink() or not directory.is_dir():
            continue
        metadata={}
        metadata_path=directory/'job.json'
        if not metadata_path.exists(): metadata_path=directory/'.retention.json'
        if metadata_path.exists():
            try:
                metadata=json.loads(metadata_path.read_text())
            except (OSError, ValueError):
                protected.add(directory.name)
        # Unfinished local jobs may still be running after an SSH disconnect.
        if protect_unfinished and metadata.get('state','completed') not in TERMINAL:
            protected.add(directory.name)
        size,stamp=0,directory.stat().st_mtime
        for parent,dirs,files in os.walk(directory,followlinks=False):
            for name in files:
                path=Path(parent)/name
                if path.is_symlink(): continue
                stat=path.stat(); size+=stat.st_size; stamp=max(stamp,stat.st_mtime)
        stamp=float(metadata.get('finished_at',stamp))
        rows.append(dict(id=directory.name,path=directory,size=size,stamp=stamp))
    total=sum(r['size'] for r in rows)
    count=len(rows)
    deleted=[]
    now=time.time()
    for row in sorted(rows,key=lambda r:(r['stamp'],r['id'])):
        if row['id'] in protected: continue
        if count>max_jobs or total>max_bytes or now-row['stamp']>max_age_s:
            if not dry_run: shutil.rmtree(row['path'])
            total-=row['size']; count-=1; deleted.append(row['id'])
    return dict(bytes=total,jobs=count,max_bytes=max_bytes,max_jobs=max_jobs,max_age_s=max_age_s,
        deleted_ids=deleted,protected_ids=sorted(p for p in protected if re.fullmatch('[0-9a-f]{32}',p)),
        over_limit=total>max_bytes or count>max_jobs)


def edge_collect(root, *, current=None, reserve=False, dry_run=False):
    root=Path(root)
    report=collect(root, max_bytes=EDGE_BYTES-(RESERVE_BYTES if reserve else 0),
        max_jobs=MAX_JOBS-(1 if reserve else 0), state_path=root.parent/'latest_grab.json',
        protected_ids=() if current is None else (current,), protect_unfinished=False,dry_run=dry_run)
    report.update(max_bytes=EDGE_BYTES,max_jobs=MAX_JOBS)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('gc','run'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--job-id')
    parser.add_argument('--dry-run',action='store_true')
    args, command=parser.parse_known_args()
    from arm_only_events import emit
    if args.action=='gc':
        if command: parser.error('unexpected cleanup arguments')
        report=edge_collect(args.root,dry_run=args.dry_run)
        report['dry_run']=args.dry_run
        print(json.dumps(report,ensure_ascii=False),flush=True)
        emit('storage',storage=report)
        return
    if args.dry_run: parser.error('--dry-run is only valid for gc')
    if not args.job_id or not re.fullmatch('[0-9a-f]{32}',args.job_id): parser.error('invalid task ID')
    if command[:1]==['--']: command=command[1:]
    if not command: parser.error('missing wrapped command')
    report=edge_collect(args.root,current=args.job_id,reserve=True)
    emit('storage',storage=report)
    if report['over_limit']:
        raise RuntimeError('远端受保护任务占用过多，无法预留 8 MiB；未启动新任务')
    directory=args.root/args.job_id
    directory.mkdir(parents=True,exist_ok=True)
    marker=directory/'.retention.json'
    marker.write_text(json.dumps(dict(state='running',started_at=time.time())))
    code=1
    try:
        # Keep the wrapper's flock descriptor in the workflow if this supervisor exits.
        code=subprocess.call(command,env=dict(os.environ,DOG_PIPER_RETENTION_WRAPPED='1'),close_fds=False)
    finally:
        marker.write_text(json.dumps(dict(state='completed' if code==0 else 'failed',finished_at=time.time())))
        try:
            report=edge_collect(args.root,current=args.job_id)
            emit('storage',storage=report)
        except Exception as error:
            print(f'历史清理失败：{error}',flush=True)
    raise SystemExit(code if code>=0 else 128-code)


if __name__=='__main__': main()
