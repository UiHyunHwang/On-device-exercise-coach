"""Answer recorded workout facts without asking a language model to infer them."""
import re


def recorded_answer(text, context):
    compact = re.sub(r'\s+', '', text).lower()
    if any(w in compact for w in ('번역', '영어로', '라는문장', '코드', '반복문')):
        return None
    count_question = (any(w in compact for w in ('몇회', '몇번', '몇개', '몇세트', '횟수', '카운트'))
        and any(w in compact for w in ('했', '도달', '현재', '지금', '방금', '이번', '내가', '오늘'))
        and not any(w in compact for w in ('해야', '할까', '하면', '하는게', '추천', '늘리', '줄이')))
    angle_question = any(w in compact for w in ('지금몇도', '현재각도', '지금각도', '내관절각'))
    review_question = any(w in compact for w in ('내자세어때', '내자세는어때', '방금운동어땠', '내운동결과'))
    count_question |= bool(re.search(r'\bhow many (reps|repetitions|sets) (have i|did i) (done|do|completed|complete)\b',text,re.I))
    angle_question |= bool(re.search(r'\b(?:current|my) (?:knee |elbow |joint )?angle\b',text,re.I))
    if not (count_question or angle_question or review_question):
        return None
    if not context or context.get('mode') not in ('workout', 'summary', 'consult') or not context.get('session_id'):
        return 'There is no workout selected. Start a workout or open the results of a completed workout.'
    counter = context['counter']
    if angle_question:
        observation = context.get('observation', {})
        if not observation.get('valid') or observation.get('angle') is None:
            return 'There is no current joint angle. Check that the workout screen is tracking your joints.'
        return f"The current camera-measured joint angle is {observation['angle']:.1f} degrees."
    exercise = {'squat': 'squat', 'pushup': 'push-up'}.get(counter['rules']['exercise'], 'exercise')
    answer = f"Your {exercise} session has {counter['count']} counted reps. Of those, {counter['good']} met the target depth."
    if counter['invalid']:
        answer += f" {counter['invalid']} movements were not counted."
    workout = context.get('workout')
    if workout and ('세트' in compact or re.search(r'\bsets?\b',text,re.I)):
        answer += (f" You are on set {workout['current_set']} of {workout['sets']}, with "
                   f"{workout['set_count']} of {workout['reps']} reps completed in this set.")
    if review_question:
        answer += ' These results describe measured joint angles. They cannot establish how safe your overall form was.'
    return answer
