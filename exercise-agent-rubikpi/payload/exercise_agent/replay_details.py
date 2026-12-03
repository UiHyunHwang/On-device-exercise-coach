"""Bounded background landmarks for replay, independent of the rep counter."""
import logging
import threading
import time
from .avatar import record_pose

log=logging.getLogger(__name__)


class ReplayDetails:
    def __init__(self,root,stereo,enabled=True,context=None):
        self.root=root;self.stereo=stereo;self.enabled=enabled;self.model=None
        self.condition=threading.Condition();self.job=None;self.thread=None
        self.error='';self.latency_ms=None;self.completed=0;self.skipped=0
        self.context=context;self.tracked=0

    def status(self):
        with self.condition:
            return dict(enabled=self.enabled,error=self.error,latency_ms=self.latency_ms,
                        busy=self.job is not None,completed=self.completed,skipped=self.skipped,tracked=self.tracked)

    def submit(self,session_id,packet,bbox,detector,record):
        if not self.enabled or packet is None:return False
        with self.condition:
            # Keep every primary pose; sample detail only when the worker is free.
            if self.job is not None:self.skipped+=1;return False
            pair=self.stereo.prepare(packet)
            self.job=(session_id,packet,list(bbox),detector,dict(record),pair)
            if self.thread is None:
                self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
            self.condition.notify_all()
            return True

    def wait(self,session_id,timeout=5):
        with self.condition:
            return self.condition.wait_for(lambda:self.job is None or self.job[0]!=session_id,timeout)

    def run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda:self.job is not None)
                sid,packet,bbox,detector,record,pair=self.job
            started=time.monotonic();error=''
            try:
                if self.model is None:
                    from .wholebody import WholeBodyPose
                    self.model=WholeBodyPose(self.root,threads=1)
                wholebody,_=self.model.observation(packet['frame'],bbox)
                stereo=self.stereo.capture(packet,wholebody,detector,self.model,pair=pair or {'mode':'missing','other':None})
                if not record_pose(self.root,sid,**record,wholebody=wholebody,stereo=stereo,details_only=True):
                    raise ValueError('Invalid replay details or recording limit reached')
                from .replay_tracking import track_replay
                self.tracked+=track_replay(self.root,self.stereo,sid,packet,pair,stereo,record,self.context,wholebody)
            except Exception:
                error='Face, foot and depth recording is delayed. Basic joint tracking continues.'
                log.exception('Background replay detail failed')
            finally:
                with self.condition:
                    self.error=error;self.latency_ms=round((time.monotonic()-started)*1000,1)
                    self.completed+=not bool(error);self.job=None;self.condition.notify_all()
