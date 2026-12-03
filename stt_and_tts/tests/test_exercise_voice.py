import unittest
from unittest.mock import Mock, call, patch

from stt_and_tts.exercise_voice import ask_coach, transcribe_question
from stt_and_tts.piper_worker import speech_chunks
from stt_and_tts.stt import STTError


USER = dict(role='user', id='turn', text='Hello')
QUESTION = 'I want to fix my unbalanced movement during squat.'


def snapshot(text=None, *, busy=False, stream=False, source='llm', epoch=3):
    messages = [USER]
    if text is not None:
        messages.append(dict(role='assistant', id='reply', text=text, source=source, speech_stream=stream))
    return dict(mode='consult', llm_busy=busy, messages=messages, voice_epoch=epoch)


class VoiceReplyTests(unittest.TestCase):
    def test_repeated_transcript_retries_original_audio_before_chat(self):
        for count in (2, 3, 11, 20):
            fast = (QUESTION+' ') * count + 'I want to fix my unbalanced movement du'
            whisper = Mock()
            whisper.transcribe.side_effect = [Mock(text=fast), Mock(text=QUESTION)]
            self.assertEqual(transcribe_question(whisper, 'question.wav'), QUESTION)
            self.assertEqual(whisper.transcribe.call_args_list, [
                call('question.wav', language='en', adaptive_context=True),
                call('question.wav', language='en', decode_timestamps=True)])

    def test_failed_recovery_does_not_return_a_chat_question(self):
        for bad in (('During squat! DURING squat? during squat.'), 'x'*601):
            whisper = Mock()
            whisper.transcribe.return_value = Mock(text=bad)
            with self.assertRaises(STTError):
                transcribe_question(whisper, 'question.wav')
            self.assertEqual(whisper.transcribe.call_count, 2)

    def test_normal_question_and_short_emphasis_take_one_pass(self):
        for text in (QUESTION, 'It feels very, very uneven. How do I fix it?'):
            whisper = Mock()
            whisper.transcribe.return_value = Mock(text=text)
            self.assertEqual(transcribe_question(whisper, 'question.wav'), text)
            self.assertEqual(whisper.transcribe.call_count, 1)

    def run_reply(self, states, spoken):
        with patch('stt_and_tts.exercise_voice.app_request', side_effect=[snapshot(), *states]), \
                patch('stt_and_tts.exercise_voice.time.sleep'):
            return ask_coach('Hello', 'consult', spoken.append)

    def test_direct_reply_forwards_first_character_and_each_delta_once(self):
        spoken = []
        first = snapshot('Start here. Next', busy=True, stream=True)
        answer = self.run_reply([snapshot('S', busy=True, stream=True), first, first,
                                 snapshot('Start here. Next step.')], spoken)
        self.assertEqual(spoken, ['S', 'tart here. Next', ' step.'])
        self.assertEqual(''.join(spoken), answer)

    def test_tool_draft_is_never_spoken(self):
        spoken = []
        self.run_reply([snapshot('Checking now. Please wait.', busy=True), snapshot('You did six reps.')], spoken)
        self.assertEqual(spoken, ['You did six reps.'])

    def test_command_and_legacy_app_speak_final_reply(self):
        for state in (snapshot('Workout paused.', source='rule'), snapshot('All done.')):
            state.pop('voice_epoch')
            spoken = []
            self.run_reply([state], spoken)
            self.assertEqual(spoken, [state['messages'][-1]['text']])

    def test_conversation_change_discards_remaining_speech(self):
        spoken = []
        with self.assertRaisesRegex(RuntimeError, 'conversation changed'):
            self.run_reply([snapshot(busy=True), snapshot('Wrong turn.', epoch=4)], spoken)
        self.assertEqual(spoken, [])

    def test_first_word_before_next_piece_then_flush_at_end(self):
        received = []
        def deltas():
            for part in ['St', 'art ', 'with 1.', '5 reps, then stop.']:
                received.append(part)
                yield part
        chunks = speech_chunks(deltas())
        self.assertEqual(next(chunks), 'Start')
        self.assertEqual(received, ['St', 'art '])
        self.assertEqual(list(chunks), ['with 1.5 reps,', 'then stop.'])
        self.assertEqual(list(speech_chunks(['Y', 'es.'])), ['Yes.'])
