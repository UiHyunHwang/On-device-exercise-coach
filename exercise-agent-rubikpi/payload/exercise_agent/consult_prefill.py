"""Prepare the next direct spoken reply's llama.cpp prefix while the coach is idle."""
import fcntl
import json
import logging
import time
import uuid
from pathlib import Path
from urllib.request import Request, urlopen

from .chat_prompt import CHAT_PROMPT, SPOKEN_STYLE, chat_history

APP = 'http://127.0.0.1:8090/api/chat/voice-state'
LLAMA = 'http://127.0.0.1:8081'
AVATARS = Path(__file__).resolve().parents[2] / 'state/data/avatars'


def request(url, data=None, timeout=5):
    body = json.dumps(data).encode() if data is not None else None
    with urlopen(Request(url, data=body, headers={'Content-Type': 'application/json'}), timeout=timeout) as response:
        return json.load(response)


def idle_history():
    state = request(APP)
    if state['mode'] != 'consult' or state['llm_busy']:
        return None
    for name in ('worker.lock', 'preprocess.lock'):
        try:
            with (AVATARS / name).open('rb') as lock:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except FileNotFoundError:
            pass
        except BlockingIOError:
            return None
    # Match the running app during a rolling deployment, including before its first restart.
    return chat_history([{'role': row['role'], 'content': row['text'], 'source': row.get('source')}
                         for row in state['messages']], voice=state.get('voice_history_turns') == 1)


def prefill(history, still_idle=lambda: True):
    # Render exactly as chat/completions will, stopping before the unknown user text.
    marker = uuid.uuid4().hex
    messages = [{'role': 'system', 'content': CHAT_PROMPT + SPOKEN_STYLE},
                *history, {'role': 'user', 'content': marker}]
    formatted = request(LLAMA + '/apply-template', {'messages': messages,
                        'chat_template_kwargs': {'enable_thinking': False}}, timeout=20)['prompt']
    prefix, found, _ = formatted.rpartition(marker)
    if not found:
        raise ValueError('Chat template did not include the user marker.')
    tokens = request(LLAMA + '/tokenize', {'content': prefix, 'parse_special': True, 'add_special': True})['tokens']
    # Yield the single inference slot between batches if a question or replay arrives.
    for start in range(0, len(tokens), 64):
        if not still_idle():
            return False
        request(LLAMA + '/completion', {'prompt': tokens[:start + 64], 'cache_prompt': True,
                'n_predict': 1, 'temperature': 0}, timeout=35)
    return True


def main():
    prepared = None
    refreshed = 0
    last_error = None
    while True:
        try:
            history = idle_history()
            if history is None:
                prepared = None
            elif history != prepared or time.monotonic() - refreshed >= 12:
                # /props reports sleep without waking the model.
                if history != prepared or request(LLAMA + '/props')['is_sleeping']:
                    prepared = None
                    if prefill(history, lambda: idle_history() == history):
                        prepared = history
                        refreshed = time.monotonic()
                        logging.info('Voice prompt ready')
                else:
                    request(LLAMA + '/tokenize', {'content': ' '})
                    refreshed = time.monotonic()
            last_error = None
        except (OSError, ValueError, KeyError) as exc:
            if str(exc) != last_error:
                logging.warning('Voice prompt preparation unavailable: %s', exc)
                last_error = str(exc)
            prepared = None
        time.sleep(1)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    main()
