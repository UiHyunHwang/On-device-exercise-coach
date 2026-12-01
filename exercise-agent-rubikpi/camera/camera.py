#!/usr/bin/env python3
import argparse
import json
import signal
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from collections import deque
from urllib.parse import urlsplit

import gi

gi.require_version("Gst", "1.0")
from gi.repository import Gst

Gst.init(None)


def log(message):
    # The native camera stack can invalidate stdout during pipeline teardown.
    # Diagnostics must never terminate the capture/recovery worker.
    try:
        print(message, file=sys.stderr, flush=True)
    except OSError:
        pass


class Camera:
    def __init__(self, stereo=False):
        if stereo:
            settings = Path('/var/cache/camera/camxoverridesettings.txt').read_text()
            values = dict(line.strip().split('=', 1) for line in settings.splitlines()
                          if '=' in line and not line.lstrip().startswith('#'))
            if values.get('enableDualIFE', '').strip().lower() not in ('false', '0'):
                raise RuntimeError('Stereo requires enableDualIFE=FALSE in camxoverridesettings.txt.')
        self.condition = threading.Condition()
        self.channels = {i: {'frame': None, 'sequence': 0, 'captured_at': 0,
                             'pts': None, 'times': deque(maxlen=60)}
                         for i in range(2 if stereo else 1)}
        self.error = None
        self.running = True
        self.start_pipeline()
        self.worker = threading.Thread(target=self.capture, daemon=True)
        self.worker.start()

    def start_pipeline(self):
        self.pipeline = Gst.parse_launch(' '.join(
            f"qtiqmmfsrc camera={i} name=cam{i} cam{i}.video_0 ! "
            "video/x-raw,format=NV12,width=1280,height=720,framerate=14/1 ! "
            "queue ! jpegenc quality=85 ! "
            f"appsink name=frames{i} max-buffers=1 drop=true sync=false"
            for i in self.channels))
        self.sinks = {i: self.pipeline.get_by_name(f"frames{i}") for i in self.channels}
        with self.condition:
            for channel in self.channels.values():
                channel['frame'] = None
                channel['times'].clear()
                channel['pts'] = None
        if self.pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self.pipeline.set_state(Gst.State.NULL)
            raise RuntimeError("Camera could not start. Check cam-server.service.")

    def recover(self, reason):
        with self.condition:
            self.error = reason
            self.condition.notify_all()
        log(f'Camera recovery: {reason}')
        self.pipeline.set_state(Gst.State.NULL)
        self.pipeline.get_state(3 * Gst.SECOND)
        time.sleep(1)
        self.start_pipeline()

    def capture(self):
        last_sample = {i: time.monotonic() for i in self.channels}
        while self.running:
            try:
                bus = self.pipeline.get_bus()
                message = bus.timed_pop_filtered(0, Gst.MessageType.ERROR | Gst.MessageType.EOS)
                if message:
                    raise RuntimeError(str(message.parse_error()[0]) if message.type == Gst.MessageType.ERROR else 'Camera stopped.')
                for i, sink in self.sinks.items():
                    sample = sink.emit("try-pull-sample", 40 * Gst.MSECOND)
                    if sample:
                        buffer = sample.get_buffer()
                        frame = buffer.extract_dup(0, buffer.get_size())
                        last_sample[i] = time.monotonic()
                        with self.condition:
                            channel = self.channels[i]
                            channel['frame'] = frame
                            channel['captured_at'] = last_sample[i]
                            channel['sequence'] += 1
                            channel['pts'] = None if buffer.pts == Gst.CLOCK_TIME_NONE else int(buffer.pts)
                            channel['times'].append(last_sample[i])
                            if all(c['frame'] is not None for c in self.channels.values()):
                                self.error = None
                            self.condition.notify_all()
                    elif time.monotonic() - last_sample[i] > 5:
                        raise RuntimeError(f'No fresh camera {i} frames for 5 seconds.')
            except Exception as error:
                try:
                    self.recover(str(error))
                except Exception as recovery_error:
                    log(f'Camera recovery failed: {recovery_error}')
                    time.sleep(2)
                last_sample = {i: time.monotonic() for i in self.channels}

    def read_sample(self, previous=0, timeout=2, camera_id=0):
        with self.condition:
            channel = self.channels[camera_id]
            ready = self.condition.wait_for(
                lambda: (channel['frame'] is not None and channel['sequence'] > previous
                         and time.monotonic()-channel['captured_at'] < 2.5)
                or self.error or not self.running, timeout=timeout
            )
            if self.error or not ready or not self.running:
                raise RuntimeError(self.error or "No camera frames received.")
            return (channel['sequence'], channel['frame'],
                    (time.monotonic()-channel['captured_at'])*1000, channel['pts'])

    def read(self, previous=0, timeout=2, camera_id=0):
        return self.read_sample(previous, timeout, camera_id)[:3]

    def status(self):
        with self.condition:
            now = time.monotonic()
            channels = []
            for i, channel in self.channels.items():
                times = channel['times']
                age = now-channel['captured_at'] if channel['frame'] else None
                channels.append({'id': i, 'live': bool(age is not None and age < 2.5 and not self.error),
                                 'sequence': channel['sequence'], 'age_ms': round(age*1000, 1) if age is not None else None,
                                 'fps': round((len(times)-1)/(times[-1]-times[0]), 2) if len(times)>1 and times[-1]>times[0] else None,
                                 'pts_ns': channel['pts']})
            return {'cameras': channels, 'error': self.error, 'width': 1280, 'height': 720,
                    'hardware_sync_verified': False, 'calibrated': False}

    def close(self):
        with self.condition:
            self.running = False
            self.condition.notify_all()
        self.worker.join(timeout=2)
        self.pipeline.set_state(Gst.State.NULL)
        self.pipeline.get_state(3 * Gst.SECOND)


def serve(camera, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == '/status.json':
                data = json.dumps(camera.status()).encode()
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if path == "/":
                page = b'<!doctype html><meta name="viewport" content="width=device-width"><title>RUBIK Pi Camera</title><body style="background:#15171a;color:white;font:18px sans-serif;text-align:center"><h2>RUBIK Pi Camera</h2><p>1280 x 720 / 14 fps</p><img src="/stream" style="max-width:100%"><p><a style="color:#8fcaff" href="/photo.jpg" download="camera.jpg">Save photo</a></p></body>'
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.end_headers()
                self.wfile.write(page)
                return
            camera_id = 0
            parts = path.strip('/').split('/')
            if len(parts) == 3 and parts[0] == 'camera' and parts[1] in ('0', '1'):
                camera_id = int(parts[1])
                path = '/' + parts[2]
            if path not in ("/stream", "/photo.jpg") or camera_id not in camera.channels:
                self.send_error(404)
                return
            try:
                sequence, frame, age_ms, pts = camera.read_sample(camera_id=camera_id)
            except RuntimeError as error:
                self.send_error(503, str(error))
                return
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Camera-Sequence", str(sequence))
            self.send_header("X-Camera-Age-Ms", str(round(age_ms, 1)))
            self.send_header('X-Camera-Id', str(camera_id))
            if pts is not None:
                self.send_header('X-Camera-PTS-Ns', str(pts))
            self.send_header("Content-Type", "image/jpeg" if path == "/photo.jpg" else "multipart/x-mixed-replace; boundary=frame")
            if path == "/photo.jpg":
                self.send_header("Content-Length", str(len(frame)))
            self.end_headers()
            try:
                if path == "/photo.jpg":
                    self.wfile.write(frame)
                    return
                while camera.running:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(frame)).encode() + b"\r\n\r\n" + frame + b"\r\n")
                    self.wfile.flush()
                    sequence, frame, age_ms = camera.read(sequence, camera_id=camera_id)
            except (BrokenPipeError, ConnectionResetError, RuntimeError):
                return

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        log(f"Camera ready at http://127.0.0.1:{port}. Press Ctrl+C to stop.")
        server.serve_forever()


def main():
    parser = argparse.ArgumentParser(description="RUBIK Pi IMX708 camera")
    parser.add_argument("mode", choices=("photo", "serve"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument('--stereo', action='store_true')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    camera = Camera(stereo=args.stereo)
    try:
        for camera_id in camera.channels:
            camera.read(timeout=15, camera_id=camera_id)
        if args.mode == "photo":
            time.sleep(2)
            _, frame, _ = camera.read()
            output = args.output or Path.home() / "camera" / "photos" / datetime.now().strftime("%Y%m%d_%H%M%S_%f.jpg")
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(frame)
            log(f"Saved: {output}")
        else:
            serve(camera, args.port)
    except KeyboardInterrupt:
        pass
    finally:
        camera.close()


if __name__ == "__main__":
    main()
