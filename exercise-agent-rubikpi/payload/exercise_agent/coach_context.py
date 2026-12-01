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
    if not (count_question or angle_question or review_question):
        return None
    if not context or context.get('mode') not in ('workout', 'summary', 'consult') or not context.get('session_id'):
        return '현재 선택된 운동 기록이 없어요. 운동을 시작하거나 방금 마친 운동의 결과 화면에서 확인해 주세요.'
    counter = context['counter']
    if angle_question:
        observation = context.get('observation', {})
        if not observation.get('valid') or observation.get('angle') is None:
            return '지금 확인할 수 있는 최신 관절각이 없어요. 운동 화면에서 관절이 검출되는지 확인해 주세요.'
        return f"현재 카메라에서 측정한 관절각은 {observation['angle']:.1f}°예요."
    exercise = {'squat': '스쿼트', 'pushup': '팔굽혀펴기'}.get(counter['rules']['exercise'], '운동')
    answer = (f"이번 {exercise} 기록은 총 {counter['count']}회이고, "
              f"그중 {counter['good']}회가 설정한 목표 깊이에 도달했어요.")
    if counter['invalid']:
        answer += f" 횟수로 인정되지 않은 동작은 {counter['invalid']}회예요."
    workout = context.get('workout')
    if workout and '세트' in compact:
        answer += (f" 총 {workout['sets']}세트 중 {workout['current_set']}세트이며, "
                   f"이 세트는 목표 {workout['reps']}회 중 {workout['set_count']}회를 기록했어요.")
    if review_question:
        answer += ' 이 기록은 측정된 관절각 기준이며, 전신 자세가 정확하거나 안전하다는 판정은 아니에요.'
    return answer
