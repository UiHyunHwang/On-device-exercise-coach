"""English display text for app-generated notices stored by earlier releases."""

REPLAY_NOTICES = {
    '단일 카메라 기반의 골반 중심 3D 추정입니다. 얼굴·발 관측이 부족한 구간은 기본 자세와 연속성으로 보완하므로 실제 방향과 다를 수 있습니다. 얼굴 외형·옷·손가락과 실제 이동 경로는 복원하지 않습니다. 관측이 부족한 구간은 상태 문구로 표시합니다.':
        'This single-camera 3D estimate is centered on the pelvis. Where face or foot tracking is weak, the replay infers orientation from a default pose and nearby frames. Status messages mark these intervals. Facial appearance, clothing, finger movements and the actual path through the room are not reconstructed.',
    '두 카메라의 보정값으로 검증된 관절 깊이를 반영한 골반 중심 복기입니다. 좌우 대응이 부족한 관절은 단일 영상 추정으로 보완합니다. 바닥과 촬영 시각의 정밀 검증은 아직 완료되지 않았습니다. 얼굴 외형·옷·손가락과 실제 이동 경로는 복원하지 않습니다.':
        'This pelvis-centered replay uses joint depths verified by both calibrated cameras. Single-view estimates fill gaps in stereo matches. Floor position and capture timing still need verification. Facial appearance, clothing, finger movements and the actual path through the room are not reconstructed.',
    '두 영상에 몸·목·발을 함께 맞춘 복기입니다. 관측이 충분한 구간은 측정한 바닥과 골반 위치를 사용합니다. 가려진 관절과 관측이 끊긴 구간은 추정으로 보완하며 정확도 검증이 필요합니다. 얼굴 외형·옷은 복원하지 않습니다.':
        'The body, neck and feet are fitted to both views. Where observations allow, the replay uses the measured floor and pelvis position. Hidden joints and gaps are estimated and still need accuracy checks. Facial appearance and clothing are not reconstructed.',
    '양쪽에서 확인된 관절 깊이로 몸 자세를 보정한 복기입니다. 가려진 골반·관절과 체형은 모델 추정이며 측정값이 아닙니다. 바닥 기준이 없는 구간은 골반 중심으로 표시합니다. 얼굴·옷은 복원하지 않습니다.':
        'The replay uses joint depths confirmed in both views. The model estimates hidden joints, the pelvis and body shape. Frames without a floor reference are centered on the pelvis. Facial appearance and clothing are not reconstructed.',
    '두 영상의 관절과 움직임을 보드에서 분석한 복기입니다. 스테레오 조건을 통과한 관절만 깊이 보정에 사용합니다. 가려진 관절·손가락·체형은 추정이며 실제 얼굴과 옷은 복원하지 않습니다.':
        'The board analyzed joints and movement in both views. Only joints that passed stereo checks were used for depth correction. Hidden joints, fingers and body shape are estimated. Facial appearance and clothing are not reconstructed.',
    '관측 관절과 시간에 따른 관절각을 이용한 복기입니다. 가려진 관절·발 접촉·골반 이동은 추정하며, 전체 구간을 동일한 바닥 방향으로 표시합니다. 얼굴·옷은 복원하지 않습니다.':
        'This replay uses observed joints and changes in joint angles over time. Hidden joints, foot contact and pelvis movement are estimated. The floor orientation is fixed throughout. Facial appearance and clothing are not reconstructed.',
    '영상에서 몸과 손의 자세를 추정한 복기입니다. 스테레오 깊이 보정은 적용하지 않았습니다. 가려진 관절과 손가락은 실제 동작과 다를 수 있습니다.':
        'The replay estimates body and hand poses from the footage without stereo depth correction. Hidden joints and fingers may differ from their actual positions.',
    '정면·측면 측정으로 맞춘 추정 체형입니다. 옷과 카메라 원근에 영향을 받으며 얼굴·머리카락은 개인화하지 않습니다.':
        'Body shape is estimated from the front and side measurements. Clothing and perspective can affect the fit. The face and hair are generic.',
    '저장된 영상의 손 관절과 몸 주변 특징점을 앞뒤로 추적해 반영했습니다. 가려진 부위는 여전히 추정입니다.':
        'Hand joints and nearby body features were tracked backward and forward through the saved footage. Hidden regions are still estimated.',
    '손은 저장된 2D 관절로 맞추고 관측 사이를 추정했습니다. 손 깊이와 가려진 손가락은 실측이 아닙니다.':
        'Hand poses were fitted to saved 2D joints and estimated between observations. Hand depth and hidden fingers were not directly measured.',
    '체형 측정과 모델 차이가 커 기본 비율을 사용합니다. 몸에 붙는 옷으로 다시 측정해 주세요.':
        'The measurements differ substantially from the model, so the avatar uses default proportions. Try again in fitted clothing.',
    '발이 멈춘 구간에 접지 보정을 적용했습니다. 체형은 표시용으로 조금 슬림하게 조정했습니다.':
        'Foot contact was adjusted while the feet were stationary. The displayed body shape was slightly slimmed.',
    '손은 두 영상의 특징점을 사용하며, 가려진 관절과 손가락은 실제 동작과 다를 수 있습니다.':
        'Hands are fitted to features in both views. Hidden joints and fingers may differ from their actual positions.',
    '기본 긴소매·긴바지와 머리 표현입니다. 실제 얼굴·의상 질감을 복원한 것은 아닙니다.':
        'The avatar uses a generic head, long sleeves and trousers. Facial features and clothing textures are not reconstructed.',
    '등록한 키를 적용하고 체형은 영상에서 추정했습니다. 바닥 높이와 방향도 추정값입니다.':
        'The avatar uses your saved height and a body shape estimated from the footage. Floor height and orientation are also estimates.',
    '양쪽 영상과 신뢰할 수 있는 몸 관절의 스테레오 깊이로 자세를 보정했습니다.':
        'The pose was refined using both views and reliable stereo depth observations of body joints.',
    '새 복기 생성에 실패했어요. 기존 결과를 보존했습니다. 다시 생성해 주세요.':
        'Could not generate the new replay. Your previous replay is still available. Try again.',
    '일부 체형 보정이 제한 범위에 도달했습니다. 비율을 더 늘리지 않았습니다.':
        'Some shape adjustments reached their limits. Those proportions were capped.',
    '3D 생성에 실패했어요. 관절 기록과 보드 로그를 확인해 주세요.':
        'Could not generate the 3D replay. Check the joint records and board logs.',
    '스테레오 관측으로 멈춰 있는 발의 위치와 방향을 보정했습니다.':
        'Stereo observations refine the position and direction of stationary feet.',
    '체형 너비 측정 범위를 벗어났습니다. 다시 측정해 주세요.':
        'Body width is outside the measurement range. Take another measurement.',
    '과거 바닥과 이번 운동의 발 관측으로 바닥을 추정했습니다.':
        'The floor was estimated from an earlier floor reference and foot observations from this workout.',
    '이번 운동의 스테레오 바닥 점군으로 지면을 추정했습니다.':
        'The floor was estimated from stereo floor points in this workout.',
    '가려진 관절과 손가락은 실제 동작과 다를 수 있습니다.':
        'Hidden joints and fingers may differ from their actual positions.',
    '스테레오 발 관측은 바닥 높이 추정에 사용했습니다.':
        'Stereo foot observations were used to estimate floor height.',
    '새 정면·측면 측정을 완료하면 체형을 반영합니다.':
        'Capture new front and side views to personalize body shape.',
    '영상에서 몸과 손의 자세를 추정한 복기입니다.':
        'This replay estimates body and hand poses from the footage.',
    '3D 생성이 중단됐어요. 다시 시도해 주세요.':
        '3D replay generation stopped. Try again.',
    '촬영 기록의 사전 분석을 마무리하고 있어요.':
        'Finishing the initial analysis of the recording…',
    '이번 운동의 발 위치로 바닥을 추정했습니다.':
        'The floor was estimated from foot positions in this workout.',
    '바닥 높이와 방향은 자세에서 추정했습니다.':
        'Floor height and orientation were estimated from the pose.',
    '생성이 중단됐어요. 다시 생성해 주세요.':
        'Replay generation was interrupted. Generate it again.',
    '보드에서 SMPL-X 복기를 완성했어요.':
        'The SMPL-X replay is ready.',
    '체형 측정 데이터가 올바르지 않습니다.':
        'Invalid body measurements.',
    '입력한 키에 맞춘 기본 체형입니다.':
        'The default body shape is scaled to your height.',
    'MHR 몸통 측정 단면이 부족합니다.':
        'Too few torso cross sections for the MHR model.',
    '새 모델로 운동 복기를 완성했어요.':
        'The new model has finished generating your replay.',
    '복기 화면을 준비하고 있어요.':
        'Preparing the replay…',
    '3D 복기를 생성해 주세요.':
        'Generate a 3D replay to view this workout.',
    '측정한 바닥을 사용합니다.':
        'The replay uses the measured floor.',
    '3D 복기가 준비됐어요.':
        'Your 3D replay is ready.',
    '아바타가 준비됐어요.':
        'Your avatar is ready.',
    '주황색 구간은 몸 자세 추정의 신뢰도가 낮습니다.':
        'The status below marks segments with limited tracking data.',
}


def translate_replay_notices(record):
    for key in ("message", "note", "style_note", "upgrade_error"):
        text = record.get(key)
        if isinstance(text, str) and not text.isascii():
            for original, english in REPLAY_NOTICES.items():
                text = text.replace(original, english)
            record[key] = text
