"""Latest-frame MJPEG transport, independent of dashboard polling.

No per-client frame queue: after each socket write, read the newest frame.
Analysis JPEGs stay paired with the image used for inference.
"""
import time


def latest_frame(engine, view, now=None):
    now = time.monotonic() if now is None else now
    if view == 'analysis':
        with engine.lock:
            if (engine.mode == 'workout' and engine.active and
                    engine.observation.get('valid') and engine.analysis_jpeg and
                    0 <= now-engine.frame_at < 1.2):
                return engine.analysis_jpeg, ('analysis', engine.pose_seq), engine.frame_at
    # Paused, missing, or stale poses use the latest unannotated camera image.
    with engine.camera.lock:
        camera = engine.camera
        if camera.jpeg and not camera.error and 0 <= now-camera.at < 2.5:
            return camera.jpeg, ('live', camera.sequence), camera.at
    return None


def frames(engine, view):
    previous = None
    last_sent = time.monotonic()
    while True:
        sample = latest_frame(engine, view)
        if sample is not None:
            jpeg, token, at = sample
            if token != previous:
                previous = token
                last_sent = time.monotonic()
                header = (f'--frame\r\nContent-Type: image/jpeg\r\n'
                          f'Content-Length: {len(jpeg)}\r\n'
                          f'X-Frame-Source: {token[0]}\r\n'
                          f'X-Frame-Sequence: {token[1]}\r\n'
                          f'X-Frame-Age-Ms: {max(0, (last_sent-at)*1000):.1f}\r\n\r\n')
                yield header.encode('ascii') + jpeg + b'\r\n'
        if time.monotonic()-last_sent > 3:
            return  # Client reconnects; never hold a dead frame indefinitely.
        time.sleep(.01)
