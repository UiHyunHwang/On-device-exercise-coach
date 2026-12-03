"""Bounded, read-only context tools for the local assistant."""
import ast
import io
import json
import math
import operator
import os
import re
import threading
import time
import uuid
from pathlib import Path
from urllib.parse import urlparse

import requests

from .avatar import atomic_json, identifier


def definition(name, description, properties=None, required=None):
    return dict(type='function', function=dict(name=name, description=description,
        parameters=dict(type='object', properties=properties or {}, required=required or [], additionalProperties=False)))


TOOLS = [
    definition('get_workout_record', 'Read the selected or most recent workout counts, angles and rep events.'),
    definition('get_replay_status', 'Read actual stereo usage, floor source and reconstruction limits for the latest replay.'),
    definition('get_system_status', 'Read current camera freshness, app mode and loaded compute settings. This does not view images.'),
    definition('search_documents', 'Find evidence in user-uploaded reference documents. Use for questions about attached documents.',
        {'query': {'type': 'string'}}, ['query']),
    definition('search_web', 'Search public web information when freshness or external sources are needed. Never include private workout data.',
        {'query': {'type': 'string'}}, ['query']),
    definition('calculate', 'Evaluate a numerical arithmetic expression exactly where possible. Use for arithmetic.',
        {'expression': {'type': 'string'}}, ['expression']),
]


def terms(text):
    words = re.findall(r'[가-힣]+|[a-z0-9_]+', text.lower())
    return set(words + [w[i:i+2] for w in words if re.search('[가-힣]', w) for i in range(len(w)-1)])


class Documents:
    def __init__(self, root):
        self.folder = Path(root)/'data/assistant_documents'
        self.lock = threading.RLock()

    def listing(self):
        result = []
        for p in sorted(self.folder.glob('*.json')):
            try:
                d = json.loads(p.read_text())
                result.append({k: d[k] for k in ('id', 'name', 'characters', 'created_at')})
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(result, key=lambda x: x['created_at'], reverse=True)

    def add(self, name, raw):
        name = Path(str(name).replace('\\', '/')).name[:120]
        suffix = Path(name).suffix.lower()
        if suffix not in ('.txt', '.md', '.pdf') or not 0 < len(raw) <= 2_000_000:
            raise ValueError('Choose a PDF, TXT or Markdown file no larger than 2 MB.')
        if suffix == '.pdf':
            from pypdf import PdfReader
            try:
                reader = PdfReader(io.BytesIO(raw))
                if reader.is_encrypted or len(reader.pages) > 50:
                    raise ValueError('Use a PDF with up to 50 pages and no password protection.')
                text = '\n'.join(f'[Page {i+1}]\n'+(page.extract_text() or '') for i, page in enumerate(reader.pages))
            except ValueError:
                raise
            except Exception as error:
                raise ValueError('Could not read the text in this PDF.') from error
        else:
            try:
                text = raw.decode('utf-8-sig')
            except UnicodeError as error:
                raise ValueError('Save TXT and Markdown files as UTF-8.') from error
        text = text.replace('\x00', '').strip()
        if not text or len(text) > 250_000:
            raise ValueError('The document is empty or too long. Convert scanned PDFs to searchable text before uploading.')
        with self.lock:
            if len(self.listing()) >= 30:
                raise ValueError('You can store up to 30 reference documents.')
            self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
            key = uuid.uuid4().hex
            atomic_json(self.folder/(key+'.json'), dict(id=key, name=name, text=text,
                characters=len(text), created_at=time.time()))
        return key

    def remove(self, key):
        key = identifier(key)
        with self.lock:
            (self.folder/(key+'.json')).unlink(missing_ok=True)

    def search(self, query):
        tokens = terms(query)
        ranked = []
        for p in self.folder.glob('*.json'):
            try:
                doc = json.loads(p.read_text())
                text = doc['text']
                if not isinstance(text, str):continue
                identifier(doc['id'])
                str(doc['name'])
            except (OSError, ValueError, KeyError, TypeError):
                continue
            for start in range(0, len(text), 450):
                chunk = text[start:start+650]
                score = len(tokens & terms(chunk)) + 3*len(tokens & terms(doc['name']))
                if score:
                    ranked.append((score, doc['id'], doc['name'], chunk))
        ranked.sort(key=lambda x: x[0], reverse=True)
        return [dict(document_id=key, title=name, excerpt=chunk,
                     url='/api/assistant/documents/'+key) for _, key, name, chunk in ranked[:2]]


def calculate(expression):
    if not isinstance(expression, str) or len(expression) > 160:
        raise ValueError('Invalid arithmetic expression')
    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
              ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
    count = 0

    def evaluate(node):
        nonlocal count
        count += 1
        if count > 60:
            raise ValueError('Expression is too complex')
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            result = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            result = evaluate(node.operand)*(1 if isinstance(node.op, ast.UAdd) else -1)
        elif isinstance(node, ast.BinOp) and type(node.op) in binary:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 12 or abs(left) > 1e12):
                raise ValueError('Exponent is too large')
            result = binary[type(node.op)](left, right)
        else:
            raise ValueError('Only numerical arithmetic is supported')
        if not isinstance(result, (int, float)) or not math.isfinite(result) or abs(result) > 1e18:
            raise ValueError('Arithmetic result is out of range')
        return result

    return dict(expression=expression, result=evaluate(ast.parse(expression, mode='eval').body))


class AssistantTools:
    def __init__(self, root=None, context=None):
        self.root = Path(root) if root is not None else None
        self.context = context or {}
        self.refs = []
        self.calls = []

    def session_id(self):
        sid = self.context.get('session_id')
        if sid:
            return identifier(sid)
        if self.root:
            paths = sorted((self.root/'data/sessions').glob('*.json'), key=lambda p: p.stat().st_mtime, reverse=True)
            if paths:
                return identifier(paths[0].stem)
        return None

    def call(self, name, arguments):
        self.calls.append(name)
        if not isinstance(arguments, dict):
            return {'error': 'Tool arguments must be an object'}
        try:
            if name == 'get_system_status':
                return dict(status={k: self.context.get(k) for k in ('mode', 'active', 'camera', 'stereo', 'compute', 'assistant_model')},
                    limitations='Configuration and camera freshness only. This is not a measurement of current CPU utilization or image content.')
            if name == 'get_workout_record':
                sid = self.session_id()
                if self.context.get('counter') and sid == self.context.get('session_id'):
                    return dict(session_id=sid, counter=self.context['counter'], workout=self.context.get('workout'),
                        observation=self.context.get('observation', {}), recent_events=self.context.get('events', [])[-8:],
                        limitations='Angles are camera 2D projections. Counts do not certify safe or correct whole-body form.')
                path = self.root/'data/sessions'/f'{sid}.json' if self.root and sid else None
                if not path or not path.exists():
                    return {'available': False, 'reason': 'No recorded workout'}
                data = json.loads(path.read_text())
                return {k: data.get(k) for k in ('id', 'counter', 'workout', 'feedback')}
            if name == 'get_replay_status':
                sid = self.session_id()
                path = self.root/'data/avatars'/str(sid)/'status.json' if self.root and sid else None
                if not path or not path.exists():
                    return {'available': False, 'reason': 'No replay for the selected workout'}
                data = json.loads(path.read_text())
                keys = ('state', 'model', 'stereo_depth_used', 'stereo_body_used', 'stereo_feet_used',
                        'stereo_floor_used', 'stereo_depth_scope', 'floor_mode')
                result = {k: data.get(k) for k in keys}
                result.update(session_id=sid, frames=data.get('frames'),
                    limitations='Depth was not measured directly in every frame. This record does not provide an exact foot height.')
                if data.get('floor_mode')=='historical_prior_refined':
                    result['floor_explanation']='The floor estimate combines an earlier floor reference with foot observations from this session. There was no new checkerboard measurement in this recording.'
                return result
            if name == 'search_documents':
                query = self.query(arguments)
                results = Documents(self.root).search(query) if self.root else []
                self.refs.extend({'title': r['title'], 'url': r['url']} for r in results)
                return dict(results=results, source_type='uploaded_document', untrusted_content=True)
            if name == 'search_web':
                query = self.query(arguments)
                key = os.environ.get('BRAVE_SEARCH_API_KEY')
                if not key:
                    return dict(available=False,error='Live web search is unavailable, so current facts could not be verified.')
                response = requests.get('https://api.search.brave.com/res/v1/web/search', params={'q': query, 'count': 3},
                    headers={'X-Subscription-Token':key,'Accept':'application/json'}, timeout=(3, 8))
                response.raise_for_status()
                if len(response.content) > 1_000_000:
                    raise ValueError('Search response too large')
                results = []
                for item in response.json().get('web',{}).get('results',[])[:3]:
                    url = item.get('url') or ''
                    if urlparse(url).scheme not in ('https', 'http'):
                        continue
                    results.append(dict(title=str(item.get('title',''))[:180], url=url,
                        snippet=str(item.get('description',''))[:500]))
                if not results:
                    raise ValueError('No usable web search results')
                self.refs.extend({'title': r['title'], 'url': r['url']} for r in results)
                return dict(results=results, source_type='web_search_snippets', untrusted_content=True,
                            limitation='Search snippets may be incomplete or outdated. Do not claim to have read full pages.')
            if name == 'calculate':
                return calculate(arguments.get('expression'))
            return {'error': 'Unknown tool'}
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError, SyntaxError, requests.RequestException) as error:
            return {'available': False, 'error': str(error)[:240]}

    @staticmethod
    def query(arguments):
        value = arguments.get('query')
        if not isinstance(value, str) or not value.strip() or len(value) > 300:
            raise ValueError('Query must contain 1 to 300 characters')
        return value.strip()
