import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'payload'))
from exercise_agent import consult_prefill
from exercise_agent.chat_prompt import chat_history


class ConsultPrefillTests(unittest.TestCase):
    def test_voice_uses_one_pair_and_skips_unrelated_cues(self):
        history = [
            {'role': 'user', 'content': 'Earlier question'},
            {'role': 'assistant', 'content': 'Earlier reply'},
            {'role': 'user', 'content': 'Last question'},
            {'role': 'assistant', 'content': 'Set complete.', 'source': 'rule'},
            {'role': 'assistant', 'content': 'Last reply.', 'source': 'llm'},
            {'role': 'assistant', 'content': 'Go!', 'source': 'rule'},
        ]
        self.assertEqual([m['content'] for m in chat_history(history, voice=True)], ['Last question', 'Last reply.'])
        self.assertEqual(len(chat_history(history)), 6)
        self.assertEqual(chat_history(history + [{'role': 'user', 'content': 'Pending'}], voice=True), [])

    def test_prefill_stops_between_batches_and_excludes_placeholder(self):
        def reply(url, data, timeout=5):
            if url.endswith('/apply-template'):
                return {'prompt': 'real prefix' + data['messages'][-1]['content'] + 'generation header'}
            if url.endswith('/tokenize'):
                self.assertEqual(data['content'], 'real prefix')
                return {'tokens': list(range(130))}
            self.assertEqual(data['prompt'], list(range(64)))
            return {}
        with patch.object(consult_prefill, 'request', side_effect=reply) as requests:
            self.assertFalse(consult_prefill.prefill([], iter([True, False]).__next__))
            self.assertEqual(requests.call_count, 3)


if __name__ == '__main__':
    unittest.main()
