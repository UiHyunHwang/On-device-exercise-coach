import threading,time,hashlib
from collections import deque
import cv2,numpy as np,requests

class CameraClient:
    def __init__(self, url):
        self.url = url
        self.lock = threading.Lock()
        self.frame, self.at, self.sequence, self.error = None, 0, 0, ''
        self.jpeg, self.source_token = None, None
        self.history = deque(maxlen=48)
        self.poll_interval = .03
        self.wake = threading.Event()

    def accept(self, response):
        response.raise_for_status()
        age = float(response.headers.get('X-Camera-Age-Ms', '0')) / 1000
        if not np.isfinite(age) or not 0 <= age < 2.5:
            raise RuntimeError('카메라에서 새 프레임이 오지 않습니다.')
        token = response.headers.get('X-Camera-Sequence') or hashlib.sha256(response.content).digest()
        with self.lock:
            if token == self.source_token:
                if time.monotonic()-self.at > 2.5:
                    raise RuntimeError('카메라 영상이 멈췄습니다. 캡처를 복구하고 있습니다.')
                return
        frame = cv2.imdecode(np.frombuffer(response.content, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError('카메라 이미지 디코딩 실패')
        with self.lock:
            self.frame, self.at, self.error = frame, time.monotonic()-age, ''
            self.jpeg, self.source_token = response.content, token
            self.sequence += 1
            pts=response.headers.get('X-Camera-PTS-Ns')
            if pts and self.history and self.history[-1]['pts_ns'] is not None and int(pts)<=self.history[-1]['pts_ns']:
                self.history.clear()
            self.history.append({'frame':frame,'jpeg':self.jpeg,'at':self.at,'sequence':self.sequence,
                                 'source_sequence':str(token),'pts_ns':int(pts) if pts else None})

    def preview(self):
        with self.lock:
            if self.error or time.monotonic()-self.at > 2.5:
                return None
            return self.jpeg

    def status(self):
        with self.lock:
            age = time.monotonic()-self.at if self.at else None
            return {'live': bool(self.jpeg and not self.error and age is not None and age < 2.5),
                    'frame_age_ms': age*1000 if age is not None else None, 'sequence': self.sequence}

    def set_poll_interval(self, seconds):
        seconds = max(.03, min(.5, float(seconds)))
        if seconds != self.poll_interval:
            self.poll_interval = seconds
            self.wake.set()

    def run(self):
        client = requests.Session()
        while True:
            started = time.monotonic()
            try:
                response = client.get(self.url, timeout=(2, 3))
                self.accept(response)
            except Exception as error:
                with self.lock:
                    self.error = str(error)
            self.wake.wait(max(.005, self.poll_interval-(time.monotonic()-started)))
            self.wake.clear()

    def read(self):
        with self.lock:
            return self.frame, self.at, self.sequence, self.error

    def packet(self, sequence=None):
        with self.lock:
            if self.error:return None
            for sample in reversed(self.history):
                if sequence is None or sample['sequence']==sequence:return dict(sample)
        return None

    def nearest(self, pts_ns, tolerance_ms=20):
        with self.lock:
            candidates=[p for p in self.history if p['pts_ns'] is not None and time.monotonic()-p['at']<2]
            if self.error or pts_ns is None or not candidates:return None
            sample=min(candidates,key=lambda p:abs(p['pts_ns']-pts_ns))
            return dict(sample) if abs(sample['pts_ns']-pts_ns)<=tolerance_ms*1e6 else None

    def samples(self):
        with self.lock:
            if self.error:return []
            now=time.monotonic()
            return [dict(p) for p in self.history if p['pts_ns'] is not None and 0<=now-p['at']<2]

    def bracket(self, pts_ns):
        if pts_ns is None:return None
        samples=sorted(self.samples(),key=lambda p:p['pts_ns'])
        for i in range(1,len(samples)-1):
            previous,before,after=samples[i-1:i+2]
            if before['pts_ns']<=pts_ns<after['pts_ns']:
                gaps=np.diff([previous['pts_ns'],before['pts_ns'],after['pts_ns']])/1e6
                if np.all((gaps>0)&(gaps<=90)):return previous,before,after
        return None
