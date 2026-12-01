"""Container launcher with the same checkpoint behavior as the board app."""
import logging
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from exercise_agent.app import create_app

os.sched_setaffinity(0, {4, 5, 6, 7})
logging.basicConfig(level=logging.INFO)
logging.getLogger('werkzeug').setLevel(logging.WARNING)
app = create_app(ROOT)


def shutdown(signum, frame):
    app.extensions['engine'].checkpoint()
    raise SystemExit(0)


signal.signal(signal.SIGTERM, shutdown)
signal.signal(signal.SIGINT, shutdown)
app.run(host=os.getenv('APP_HOST', '127.0.0.1'),
        port=int(os.getenv('APP_PORT', '8090')), threaded=True, use_reloader=False)
