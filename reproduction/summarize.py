"""Summarize session JSONs and completed per-set replays without identifiers or images."""
import argparse
import json
from pathlib import Path
from statistics import median


def summarize(data):
    table = {}
    for path in sorted((data / 'sessions').glob('*.json')):
        session = json.loads(path.read_text())
        counter = session['counter']
        group = table.setdefault(counter['rules']['exercise'], dict(sessions=0, completed=0, count=0, good=0, invalid=0))
        group['sessions'] += 1
        group['completed'] += (session.get('workout') or {}).get('phase') == 'complete'
        for field in ('count', 'good', 'invalid'):
            group[field] += counter[field]
    replays = []
    for pattern in ('*/status.json', '*/set-*/status.json'):
        for path in (data / 'avatars').glob(pattern):
            status = json.loads(path.read_text())
            if status.get('backend') == 'board_instanthmr' and status.get('state') == 'ready':
                replays.append(dict(frames=status['frames'], seconds=status.get('total_generation_seconds'),
                                    stereo_body_used=status.get('stereo_body_used')))
    replays.sort(key=lambda row: row['frames'])
    timings = [row['seconds'] for row in replays if row['seconds'] is not None]
    return dict(workouts=table, ready_replays=replays, median_seconds=median(timings) if timings else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    print(json.dumps(summarize(parser.parse_args().data), indent=2))
