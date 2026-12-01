'use strict';
const images = [0, 1].map(i => document.getElementById(`camera${i}`));
const previews = images.map(image => new MJPEGPreview(image));
const testPreviews=[0,1].map(i=>new MJPEGPreview(document.getElementById(`testCamera${i}`),status=>{
  document.getElementById(`testCameraStatus${i}`).textContent=status==='live'?'실시간':status==='connecting'?'연결 중':'대기';
}));
let largeVisible=false,miniVisible=false;
const visibilityObserver=new IntersectionObserver(entries=>{
  for(const entry of entries){
    if(entry.target.classList.contains('test-previews'))miniVisible=entry.isIntersecting;
    else largeVisible=entry.isIntersecting;
  }
  if(!largeVisible)previews.forEach(p=>p.stop());
  if(!miniVisible)testPreviews.forEach(p=>p.stop());
});
visibilityObserver.observe(document.querySelector('.test-previews'));
visibilityObserver.observe(document.querySelector('.stereo-grid'));
let calibrationApplied = false;
const displaySelect = document.getElementById('stereoDisplay');
const lineToggle = document.getElementById('alignmentLines');
function displayLines() { document.querySelector('.stereo-grid').classList.toggle('aligned', lineToggle.checked && displaySelect.value === 'rectified' && calibrationApplied); }
lineToggle.addEventListener('change', displayLines);
displaySelect.addEventListener('change', () => { stopStreams(); displayLines(); });
function stopStreams() {
  previews.forEach(preview => preview.stop());
  testPreviews.forEach(preview => preview.stop());
}
async function update() {
  if (!document.hidden) {
    try {
      const response = await fetch('/api/stereo/status', {cache: 'no-store'});
      if (!response.ok) throw new Error('Camera unavailable');
      const state = await response.json();
      calibrationApplied = !!state.calibration?.enabled;
      const timing=state.calibration?.timing;
      document.getElementById('stereoApplied').textContent = calibrationApplied
        ? `렌즈 보정 적용 · ${timing?.ready ? '시각 보정 준비됨' : '연속 영상 확인 중'}${Number.isFinite(timing?.raw_delta_ms) ? ` · 원본 시각 차이 ${Math.abs(timing.raw_delta_ms).toFixed(1)}ms` : ''}`
        : '저장된 보정값을 적용하기 전이에요.';
      displayLines();
      showQuality(state.calibration || {});
      for (let i = 0; i < 2; i++) {
        const camera = state.cameras.find(item => item.id === i);
        document.getElementById(`cameraStatus${i}`).textContent = camera?.live
          ? `실시간 · ${camera.fps ?? '—'} fps` : '연결 확인 중';
        if(miniVisible && camera?.live)testPreviews[i].start(`/api/stereo/${i}/stream.mjpg`);
        else testPreviews[i].stop();
        if(!largeVisible){previews[i].stop();continue;}
        const prefix = calibrationApplied && displaySelect.value === 'rectified' ? '/api/stereo/rectified' : '/api/stereo';
        if (displaySelect.value === 'diagnostic') {
          previews[i].stop();
          document.getElementById(`cameraStatus${i}`).textContent = state.calibration?.observation_fresh ? '최근 분석에 사용한 프레임' : '새 관절 관측 대기';
          if (state.calibration?.observation_fresh) {
            images[i].hidden=false;
            images[i].src=`/api/stereo/diagnostic/${i}.jpg?t=${Date.now()}`;
          }
        } else if (camera?.live) previews[i].start(`${prefix}/${i}/stream.mjpg`);
        else previews[i].stop();
      }
      const live = state.cameras.filter(camera => camera.live).length;
      document.getElementById('stereoStatus').textContent = live === 2
        ? '두 카메라가 촬영 중입니다. 1280 × 720'
        : '카메라 연결을 확인하고 있습니다.';
    } catch {
      stopStreams();
      showQuality({});
      calibrationApplied=false;displayLines();
      document.getElementById('stereoApplied').textContent='보드 연결 대기';
      [0,1].forEach(i=>{document.getElementById(`cameraStatus${i}`).textContent='연결 확인 중';});
      document.getElementById('stereoStatus').textContent = '보드 연결을 확인하고 있습니다. 자동으로 다시 연결합니다.';
    }
  }
  setTimeout(update, 1500);
}
document.addEventListener('visibilitychange', () => { if (document.hidden) stopStreams(); });
window.addEventListener('pagehide', stopStreams);
update();

function showQuality(state) {
  const container=document.getElementById('qualityRegions');container.replaceChildren();
  const fresh=state.observation_fresh;
  document.getElementById('qualityMessage').textContent=fresh
    ? `깊이에 사용한 관절 ${state.valid_landmarks}/23개 · 좌표 갱신 ${state.observed_hz ?? 0}회/초 (영상 추적 포함) · 신경망 분석 ${state.network_hz ?? 0}회/초`
    : '운동 중 새 관절 관측을 기다려요. 양쪽 영상에서 얼굴과 양발이 보여야 해요.';
  if (fresh) for (const [key,label] of [['head','머리'],['body','몸'],['left_foot','왼발'],['right_foot','오른발']]) {
    const region=state.regions?.[key];if (!region) continue;
    const item=document.createElement('span');item.textContent=`${label} ${region.valid}/${region.total}`;container.append(item);
  }
  const names={low_confidence:'검출 불확실',tracking:'좌우 대응·이동 추적 불확실',vertical:'수직 위치 불일치',depth_or_body:'깊이·신체 길이 기준 초과'};
  document.getElementById('qualityReasons').textContent=fresh
    ? Object.entries(state.rejected || {}).map(([name,count])=>`${names[name] || name} ${count}개`).join(' · ')
    : '프레임 준비 비율과 관절 관측률은 서로 다른 값이며, 깊이 정확도를 보장하는 수치는 아니에요.';
}

const startButton = document.getElementById('captureStart');
const pauseButton = document.getElementById('capturePause');
const newButton = document.getElementById('captureNew');
let commandPending = false;
let commandError = '';
function showCalibration(state) {
  document.getElementById('captureCount').textContent = `${state.count} / ${state.total}쌍`;
  document.getElementById('captureInstruction').textContent = state.phase === 'solving'
    ? '촬영 완료. 판을 내려놓아도 돼요.' : state.instruction;
  document.getElementById('captureMessage').textContent = commandError || state.message;
  document.getElementById('holdProgress').value = state.hold;
  state.detected.forEach((found, i) => {
    document.getElementById(`detection${i}`).textContent = `카메라 ${i} · ${state.phase === 'capturing' ? (found ? '48개 검출' : '판 확인 중') : '대기'}`;
  });
  startButton.disabled = commandPending || !['idle', 'paused'].includes(state.phase);
  startButton.textContent = state.phase === 'paused' ? '촬영 계속하기' : '자동 촬영 시작';
  pauseButton.disabled = commandPending || state.phase !== 'capturing';
  newButton.hidden = !['paused', 'complete', 'review', 'error'].includes(state.phase);
  newButton.disabled = commandPending;
  const result = document.getElementById('calibrationResult');
  result.hidden = !state.result;
  if (state.result) {
    const m = state.result.metrics;
    const failed = Object.entries(state.result.checks).filter(([, ok]) => !ok).map(([name]) => ({
      intrinsics:'렌즈 보정 오차', stereo:'양쪽 영상 보정 오차', heldout_vertical:'검증 영상 수직 정렬',
      heldout_projection:'검증 영상 위치 오차', tilt_diversity:'기울기 다양성', distance_diversity:'거리 다양성',
      baseline_plausible:'카메라 간격', finite:'계산값 유효성'
    }[name]));
    result.textContent = `영상 오차 검사: ${state.result.quality_passed ? '통과' : '재검토 필요'}\n검증 영상 수직 오차(P95): ${m.heldout_vertical_p95_px.toFixed(2)}px\n추정 카메라 간격: ${(m.estimated_baseline_m * 1000).toFixed(1)}mm\n${failed.length ? `확인할 항목: ${failed.join(', ')}\n` : ''}실제 거리 확인과 시간 동기 검증은 아직 완료되지 않았어요.`;
    document.getElementById('captureInstruction').textContent = '촬영과 계산이 끝났어요. 결과를 확인해 주세요.';
  }
}
async function pollCalibration() {
  if(document.hidden){setTimeout(pollCalibration,500);return;}
  try {
    if (!commandPending) {
      const response = await fetch('/api/stereo/calibration', {cache: 'no-store'});
      if (!response.ok) throw new Error('보정 안내에 연결할 수 없어요.');
      const state = await response.json();
      if (!commandPending) showCalibration(state);
    }
  } catch {
    startButton.disabled = true;
    document.getElementById('captureMessage').textContent = '보정 안내 연결을 확인하고 있어요. 판을 잠시 그대로 유지해 주세요.';
  }
  setTimeout(pollCalibration, 500);
}
async function calibrationCommand(action) {
  commandPending = true;
  commandError = '';
  startButton.disabled = pauseButton.disabled = newButton.disabled = true;
  try {
    const response = await fetch('/api/stereo/calibration', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({action})
    });
    const state = await response.json();
    if (!response.ok) throw new Error(state.error || '요청을 처리하지 못했어요.');
    commandPending = false;
    showCalibration(state);
  } catch (error) {
    commandError = error.message;
    document.getElementById('captureMessage').textContent = commandError;
  } finally { commandPending = false; }
}
startButton.addEventListener('click', () => calibrationCommand('start'));
pauseButton.addEventListener('click', () => calibrationCommand('pause'));
newButton.addEventListener('click', () => calibrationCommand('new'));
pollCalibration();

let floorPending=false;let floorPhase='idle';let floorError='';
const floorStart=document.getElementById('floorStart');
const floorCancel=document.getElementById('floorCancel');
const floorConfirmed=document.getElementById('floorConfirmed');
function floorButtons() {
  floorStart.disabled=floorPending || floorPhase==='capturing' || !floorConfirmed.checked;
  floorCancel.disabled=floorPending || floorPhase!=='capturing';
}
function showFloor(state) {
  floorPhase=state.phase;floorButtons();
  document.getElementById('floorCount').textContent=`${state.count} / ${state.total}회`;
  document.getElementById('floorMessage').textContent=floorError || state.message;
  const m=state.result?.metrics;
  document.getElementById('floorResult').textContent=m
    ? `저장된 바닥 기준 · 추정 카메라 높이 ${m.camera_height_m.toFixed(2)}m · 영상 위치 오차 ${m.reprojection_p95_px.toFixed(2)}px`
    : '바닥 기준을 저장하기 전에는 기존 추정 바닥으로 복기해요.';
}
async function floorCommand(action) {
  floorPending=true;floorError='';floorButtons();
  try {
    const response=await fetch('/api/stereo/floor',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action,confirmed_floor:floorConfirmed.checked})});
    const result=await response.json();if (!response.ok) throw Error(result.error || '바닥 측정 요청을 확인해 주세요.');
    showFloor(result);
  } catch (error) {floorError=error.message;document.getElementById('floorMessage').textContent=floorError;}
  finally {floorPending=false;floorButtons();}
}
async function pollFloor() {
  if(document.hidden){setTimeout(pollFloor,1000);return;}
  try {
    if (!floorPending) {
      const response=await fetch('/api/stereo/floor',{cache:'no-store'});
      if (!response.ok) throw Error('Unavailable');
      const state=await response.json();if (!floorPending) showFloor(state);
    }
  } catch {document.getElementById('floorMessage').textContent='보드 연결을 기다리고 있어요. 연결 후 바닥 측정을 시작해 주세요.';floorStart.disabled=true;}
  setTimeout(pollFloor,1000);
}
floorConfirmed.addEventListener('change',floorButtons);
floorStart.addEventListener('click',()=>floorCommand('start'));
floorCancel.addEventListener('click',()=>floorCommand('cancel'));
images.forEach(img=>img.addEventListener('error',()=>{if (displaySelect.value==='diagnostic') {img.hidden=true;img.removeAttribute('src');}}));
floorButtons();pollFloor();

async function testCommand(action,mode) {
  try {
    const response=await fetch('/api/stereo/test',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action,mode})});
    const state=await response.json();if(!response.ok)throw new Error(state.error);
    showTest(state);
  } catch(error) { document.getElementById('testMessage').textContent=error.message; }
}
function showTest(state) {
  const busy=['countdown','recording','analyzing'].includes(state.phase);
  document.getElementById('testBoard').disabled=busy;document.getElementById('testMotion').disabled=busy;document.getElementById('testCancel').disabled=!busy;
  document.getElementById('testMessage').textContent=state.message;
  document.getElementById('testProgress').textContent=`${state.phase==='recording'?`촬영 남은 시간 ${state.remaining}초 · `:''}저장 프레임 ${(state.counts||[0,0]).join(' / ')}`;
  const files=document.getElementById('testFiles');files.replaceChildren();
  if(state.phase==='complete')for(const [filename,label] of [['camera0.avi','왼쪽 영상'],['camera1.avi','오른쪽 영상'],['result.json','검사 결과'],['timestamps.jsonl','촬영 시각'],['observations.json','관절·보정 검사']]) {
    const link=document.createElement('a');link.href=`/api/stereo/test/${state.id}/${filename}`;link.textContent=label;files.append(link);
  }
}
document.getElementById('testBoard').onclick=()=>testCommand('start','board');
document.getElementById('testMotion').onclick=()=>testCommand('start','motion');
document.getElementById('testCancel').onclick=()=>testCommand('cancel');
async function pollTest() {
  if(document.hidden){setTimeout(pollTest,1000);return;}
  try {const r=await fetch('/api/stereo/test');if(r.ok)showTest(await r.json());}catch{}
  setTimeout(pollTest,1000);
}
pollTest();
