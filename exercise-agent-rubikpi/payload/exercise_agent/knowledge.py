"""Reviewed answer cards, paraphrased from primary sources on 2026-11-24.

The small local LLM selects IDs; it cannot invent exercise prescriptions.
"""
NHS='https://www.nhs.uk/live-well/exercise/strength-exercises/'
STRENGTH='https://www.nhs.uk/live-well/exercise/how-to-improve-strength-flexibility/'
MAYO='https://www.mayoclinic.org/healthy-lifestyle/fitness/in-depth/weight-training/art-20045842?p=1&pg=1'
CARDS={
 'beginner':{'title':'운동을 처음 시작할 때','url':NHS,'source':'NHS · 근력 운동',
  'text':'처음에는 편안하게 할 수 있는 범위에서 천천히 시작하세요. 익숙해지면 반복 횟수를 조금씩 늘려 보세요. 다른 사람의 횟수보다 자신의 상태에 맞추는 것이 좋아요.'},
 'squat':{'title':'스쿼트 방법과 적절한 깊이','url':NHS,'source':'NHS · 미니 스쿼트',
  'text':'스쿼트 깊이를 처음부터 한 각도에 맞출 필요는 없어요. NHS의 미니 스쿼트는 안정적인 의자를 잡고 발을 엉덩이 너비로 둔 뒤, 무릎을 편안한 범위까지만 천천히 굽혔다가 일어나는 방법이에요. 불편한 깊이까지 억지로 내려가지 마세요.'},
 'pushup':{'title':'팔굽혀펴기 기본 자세와 사용하는 근육','url':'https://www.nasm.org/resource-center/exercise-library/push-up','source':'NASM · Push-Up',
  'text':'팔굽혀펴기는 가슴과 팔 뒤쪽 근육을 사용하며 몸통의 안정성도 필요해요. 손을 어깨보다 약간 넓게 두고, 머리부터 발뒤꿈치까지 정렬을 유지하며 팔꿈치를 굽혔다가 다시 올라오세요. 허리가 처지거나 반동이 생기지 않도록 조절해 주세요.'},
 'easier_pushup':{'title':'팔굽혀펴기가 어려울 때의 쉬운 방법','url':NHS,'source':'NHS · 벽 팔굽혀펴기',
  'text':'바닥 팔굽혀펴기가 어렵다면 벽을 이용한 동작부터 연습할 수 있어요. 벽에서 팔 길이 정도 떨어져 가슴 높이에 손을 대고, 등을 곧게 유지하며 팔을 천천히 굽혔다가 돌아오세요. 이 앱의 자동 횟수 판정은 바닥 팔굽혀펴기를 기준으로 합니다.'},
 'frequency':{'title':'일주일 운동 빈도와 근력 운동 루틴','url':STRENGTH,'source':'NHS · 근력과 유연성',
  'text':'일반 성인의 근력 활동은 주요 근육을 골고루 사용하며 주 2일 이상 하는 것이 권장돼요. 처음부터 많은 양을 채우기보다는 수 주에 걸쳐 점진적으로 늘려 보세요. 질환이나 부상에 따라 적절한 양은 달라질 수 있어요.'},
 'reps':{'title':'세트와 반복 횟수의 의미','url':STRENGTH,'source':'NHS · 근력과 유연성',
  'text':'한 번의 완전한 동작이 1회이고, 여러 반복을 묶은 것이 한 세트예요. NHS는 일반적인 근력 활동의 예로 8~12회씩 2세트 이상을 안내하지만, 처음부터 이 양을 맞출 필요는 없어요. 자신의 경험과 상태에 맞게 시작해 주세요.'},
 'rest':{'title':'휴식과 매일 같은 근육 운동하기','url':MAYO,'source':'Mayo Clinic · 근력 운동 방법',
  'text':'같은 근육을 강하게 운동했다면 회복할 시간을 주세요. Mayo Clinic은 같은 근육을 이틀 연속 운동하기보다 쉬는 날을 두거나 다른 근육군을 번갈아 훈련하는 방법을 안내해요.'},
 'breathing':{'title':'운동할 때 호흡과 숨 참기','url':MAYO,'source':'Mayo Clinic · 근력 운동 방법',
  'text':'근력 운동 중에는 숨을 오래 참지 않도록 해 주세요. 일반적인 중량 운동에서는 힘을 써서 들어 올릴 때 내쉬고, 내릴 때 들이쉬는 방법이 안내돼요. 편안하게 호흡을 유지할 수 있는 속도로 움직여 주세요.'},
 'warmup':{'title':'워밍업과 준비 운동','url':MAYO,'source':'Mayo Clinic · 근력 운동 방법',
  'text':'근력 운동 전에 가벼운 유산소 활동으로 몸을 준비해 주세요. Mayo Clinic은 빠르게 걷기 같은 활동으로 5~10분 정도 워밍업하는 방법을 안내해요. 현재 상태에 맞게 강도를 조절해 주세요.'},
 'app_angles':{'title':'카메라 각도, 횟수 판정, 앱의 사용법','url':None,'source':'이 앱의 판정 규칙',
  'text':'카메라를 몸의 측면에 두고 전신이 나오게 해 주세요. 펴진 관절은 약 180°이며 굽힐수록 작아져요. 이 앱은 스쿼트 135° 이하, 팔굽혀펴기 130° 이하까지 내려간 뒤 160° 이상으로 돌아오면 1회를 기록해요. 100° 이하는 설정된 목표 깊이이며, 개인의 적절한 운동 깊이를 뜻하지는 않아요.'}
}
FOLLOWUPS={'exercise':'스쿼트와 팔굽혀펴기 중 어떤 운동부터 해 보고 싶으세요?',
           'experience':'처음 시작하는 중인가요, 아니면 기존에 운동해 오셨나요?',
           'none':''}

def render_selection(selection):
    ids=selection.get('ids',[]) if isinstance(selection,dict) else []
    ids=list(dict.fromkeys(i for i in ids if isinstance(i,str) and i in CARDS))[:2] if isinstance(ids,list) else []
    if not ids:return '현재 확인된 자료만으로는 이 질문에 정확히 답하기 어려워요. 스쿼트·팔굽혀펴기 방법, 운동 빈도, 휴식, 준비 운동에 대해서는 도와드릴 수 있어요.',[]
    answer='\n\n'.join(CARDS[i]['text'] for i in ids)
    key=selection.get('followup','none');followup=FOLLOWUPS.get(key,'') if isinstance(key,str) else ''
    if followup:answer+='\n\n'+followup
    refs=[{'title':CARDS[i]['source'],'url':CARDS[i]['url']} for i in ids if CARDS[i]['url']]
    return answer,refs
