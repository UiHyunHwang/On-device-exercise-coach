"""Measure the two GGUFs with the same llama.cpp server and prompts."""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

path = Path(sys.argv[1]).resolve()
runtime = Path('exercise-agent-rubikpi/state/runtime/llama-b12651').resolve()
env = dict(os.environ, LD_LIBRARY_PATH=str(runtime))
with socket.socket() as sock:
    sock.bind(('127.0.0.1', 0))
    port = sock.getsockname()[1]
url = f'http://127.0.0.1:{port}'
rows = []
started = time.perf_counter()
process = subprocess.Popen([str(runtime/'llama-server'),'-m',str(path),'-c','4096','-t','2','-tb','2',
    '-np','1','-ngl','0','--jinja','--reasoning','off','--host','127.0.0.1','--port',str(port),'--poll','0'],env=env)


def post(route, data):
    response = requests.post(url+route, json=data, timeout=600)
    response.raise_for_status()
    return response.json()


try:
    while time.perf_counter()-started < 180:
        if process.poll() is not None:
            raise RuntimeError(f'server exited {process.returncode}')
        try:
            if requests.get(url+'/health',timeout=1).ok:
                break
        except requests.RequestException:
            pass
        time.sleep(.25)
    load = time.perf_counter()-started
    prompt = ('You are a fitness coach. Give a short practical tip for keeping both feet stable during a squat. '*8)
    tokens = post('/tokenize',dict(content=prompt,add_special=False))['tokens'][:96]
    assert len(tokens)==96
    for i in range(int(os.environ.get("BENCH_REPEATS", "3"))):
        # Vary the leading token to prevent KV reuse across trials.
        d=post('/completion',dict(prompt=[tokens[i+1],*tokens[1:]],n_predict=16,ignore_eos=True,
               temperature=0,seed=42,cache_prompt=False))
        rows.append(dict(run=i,timings=d['timings'],text=d['content']))
    questions=[
        ('I completed 8 squats, rested, then did 7 more. How many total?', '15'),
        ('My target is 12 push-ups. I have completed 9. How many remain?', '3'),
        ('I did 3 sets of 6 squats. How many squats was that?', '18'),
        ('Which exercise did I do more of, 8 squats or 6 push-ups? Answer with the exercise name.', 'squats'),
        ('How many seconds are in two minutes?', '120')]
    answers=[]
    for question,expected in questions:
        d=post('/v1/chat/completions',dict(messages=[
            dict(role='system',content='Respond with only the number or exercise name requested.'),
            dict(role='user',content=question)],temperature=0,seed=42,max_tokens=24))
        answer=d['choices'][0]['message']['content']
        answers.append(dict(question=question,expected=expected,actual=answer,
                            correct=answer.strip().lower().rstrip('.')==expected))
    peak=int(next(l.split()[1] for l in Path(f'/proc/{process.pid}/status').read_text().splitlines()
                  if l.startswith('VmHWM:')))
    output=dict(file=path.name,bytes=path.stat().st_size,ready_s=load,rss_kib=peak,rows=rows,answers=answers)
    Path(__file__).with_name(path.stem+'.json').write_text(json.dumps(output, indent=2))
finally:
    process.terminate()
    process.wait(timeout=30)
