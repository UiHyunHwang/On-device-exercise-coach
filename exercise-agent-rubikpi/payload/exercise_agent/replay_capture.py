"""Bounded original JPEG archive with independent camera timestamps."""
import json
import hashlib
import logging
import shutil
import threading
import time
from pathlib import Path
from .avatar import identifier

log=logging.getLogger(__name__)


class ReplayCapture:
    def __init__(self,root,cameras,context,enabled=True,max_bytes=2_000_000_000):
        self.root=Path(root);self.cameras=cameras;self.context=context;self.enabled=enabled
        self.max_bytes=max_bytes;self.lock=threading.Lock();self.sid=None
        self.counts=[0,0];self.bytes=0;self.error='';self.seen=set();self.files=[]
        self.thread=None;self.recording=False

    def status(self):
        with self.lock:
            return dict(enabled=self.enabled,recording=self.recording,session_id=self.sid,
                        frames=list(self.counts),bytes=self.bytes,error=self.error,
                        hardware_synchronized=False)

    def start(self):
        if self.enabled and self.thread is None:
            self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()

    def close(self):
        for stream in self.files:stream.close()
        self.files=[]

    def _open(self,sid):
        self.close();self.sid=sid;self.counts=[0,0];self.bytes=0;self.error='';self.seen=set()
        folder=self.root/'data/replay_images'/identifier(sid);folder.mkdir(parents=True,exist_ok=True,mode=0o700)
        index=folder/'index.jsonl'
        if index.exists():
            for line in index.read_text().splitlines():
                try:r=json.loads(line)
                except ValueError:continue
                self.seen.add((r['camera'],r['at'],r['sequence']));self.counts[r['camera']]+=1
        self.files=[(folder/f'camera{i}.mjpg').open('ab',buffering=0) for i in range(2)]
        self.bytes=sum(f.tell() for f in self.files)
        self.files.append(index.open('a',buffering=1))
        total=sum(p.stat().st_size for p in folder.parent.glob('*/camera*.mjpg'))
        if total>=20_000_000_000:self.error='The video storage limit has been reached. Free space by removing older footage to resume recording.'

    def capture_once(self):
        state=self.context();snapshot_at=time.monotonic()
        active=(self.enabled and state.get('active') and state.get('phase')=='exercising'
                and state.get('people')==1 and state.get('session_id') and state.get('started_at') is not None)
        with self.lock:
            self.recording=False
            if not active:return
            if self.sid!=state['session_id']:self._open(state['session_id'])
            if self.error:return
            if shutil.disk_usage(self.root).free<3_000_000_000:
                self.error='Video recording stopped because storage is low. Joint tracking continues.';return
            for side,camera in enumerate(self.cameras):
                if camera is None:continue
                for p in camera.samples():
                    key=(side,p['at'],p['sequence']);jpeg=p.get('jpeg')
                    if key in self.seen or not state.get('since',float('inf'))<=p['at']<=snapshot_at or not jpeg:continue
                    if self.bytes+len(jpeg)>self.max_bytes:
                        self.error='This workout reached its video storage limit. Joint tracking continues.';return
                    stream=self.files[side];offset=stream.tell();stream.write(jpeg)
                    entry=dict(camera=side,at=p['at'],t=round(p['at']-state['started_at'],4),
                               sequence=p['sequence'],source_sequence=p['source_sequence'],pts_ns=p['pts_ns'],
                               set=state['set'],epoch=state['epoch'],offset=offset,length=len(jpeg),
                               size=[p['frame'].shape[1],p['frame'].shape[0]])
                    self.files[2].write(json.dumps(entry)+'\n')
                    self.bytes+=len(jpeg);self.counts[side]+=1;self.seen.add(key)
            self.recording=True

    def run(self):
        while True:
            try:self.capture_once()
            except Exception:
                log.exception('Replay image archive failed')
                with self.lock:self.error='Could not save the video. Joint tracking continues.';self.recording=False
            time.sleep(.06)


class ImageArchive:
    def __init__(self,root,sid,*,set_number=None):
        self.folder=Path(root)/'data/replay_images'/identifier(sid);self.entries=[[],[]]
        path=self.folder/'index.jsonl'
        if path.exists():
            for line in path.read_text().splitlines():
                try:r=json.loads(line)
                except ValueError:continue
                if set_number is not None and r.get('set',1)!=set_number:continue
                if r.get('camera') in (0,1):self.entries[r['camera']].append(r)
        for entries in self.entries:entries.sort(key=lambda r:r['at'])

    def image(self,entry,with_digest=False):
        import cv2
        import numpy as np
        if not 0<entry['length']<8_000_000 or entry['offset']<0:raise ValueError('Invalid image index')
        with (self.folder/f"camera{entry['camera']}.mjpg").open('rb') as stream:
            stream.seek(entry['offset']);raw=stream.read(entry['length'])
        image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if image is None or list(image.shape[1::-1])!=entry['size']:raise ValueError('Incomplete replay image')
        return (image,hashlib.sha256(raw).hexdigest()) if with_digest else image
