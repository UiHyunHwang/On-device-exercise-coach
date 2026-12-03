"""Shared prompt prefix for direct replies and local inference preparation."""

CHAT_PROMPT = (
    'Answer in clear English, usually 2-4 sentences. Follow the conversation and preserve existing plans. '
    'For arithmetic, workout records, device status, uploaded documents or current facts, '
    'reply only [LOOKUP] to consult tools. Never invent evidence, actions or citations. '
    'Do not diagnose injuries or prescribe treatment.'
)
SPOKEN_STYLE = ' For a spoken reply, lead with the answer in one short sentence. Add detail when the question needs it.'


def chat_history(history, *, voice=False):
    if voice:
        # The current question is appended separately. Ignore unsolicited cues after the reply.
        for i in range(len(history) - 1, -1, -1):
            if history[i].get('role') == 'user':
                replies = [row for row in history[i+1:] if row.get('role') == 'assistant']
                answer = next((row for row in replies if row.get('source') == 'llm'), None)
                if not replies:
                    return []
                history = [history[i], answer or replies[0]]
                break
        else:
            return []
    kept = []
    budget = 1600
    for message in reversed(history):
        if message.get('role') not in ('user', 'assistant'):
            continue
        content = str(message.get('content', ''))[:min(800, budget)]
        kept.append({'role': message['role'], 'content': content})
        budget -= len(content)
        if budget == 0 or len(kept) == 10:
            break
    return list(reversed(kept))
