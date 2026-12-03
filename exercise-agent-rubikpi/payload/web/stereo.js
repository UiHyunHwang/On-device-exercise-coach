'use strict';
const images = [0, 1].map(i => document.getElementById(`camera${i}`));
const previews = images.map(image => new MJPEGPreview(image));
const testPreviews=[0,1].map(i=>new MJPEGPreview(document.getElementById(`testCamera${i}`),status=>{
  document.getElementById(`testCameraStatus${i}`).textContent=status==='live'?'Live':status==='connecting'?'Connecting':'Waiting';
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
        ? `Lens calibration applied · ${timing?.ready ? 'Timing correction ready' : 'Checking consecutive frames'}${Number.isFinite(timing?.raw_delta_ms) ? ` · Raw time difference: ${Math.abs(timing.raw_delta_ms).toFixed(1)}ms` : ''}`
        : 'Saved calibration has not been applied yet.';
      displayLines();
      showQuality(state.calibration || {});
      for (let i = 0; i < 2; i++) {
        const camera = state.cameras.find(item => item.id === i);
        document.getElementById(`cameraStatus${i}`).textContent = camera?.live
          ? `Live · ${camera.fps ?? '—'} fps` : 'Checking connection';
        if(miniVisible && camera?.live)testPreviews[i].start(`/api/stereo/${i}/stream.mjpg`);
        else testPreviews[i].stop();
        if(!largeVisible){previews[i].stop();continue;}
        const prefix = calibrationApplied && displaySelect.value === 'rectified' ? '/api/stereo/rectified' : '/api/stereo';
        if (displaySelect.value === 'diagnostic') {
          previews[i].stop();
          document.getElementById(`cameraStatus${i}`).textContent = state.calibration?.observation_fresh ? 'Latest frame used for analysis' : 'Waiting for new joint observations';
          if (state.calibration?.observation_fresh) {
            images[i].hidden=false;
            images[i].src=`/api/stereo/diagnostic/${i}.jpg?t=${Date.now()}`;
          }
        } else if (camera?.live) previews[i].start(`${prefix}/${i}/stream.mjpg`);
        else previews[i].stop();
      }
      const live = state.cameras.filter(camera => camera.live).length;
      document.getElementById('stereoStatus').textContent = live === 2
        ? 'Both cameras are recording at 1280 × 720.'
        : 'Checking camera connections…';
    } catch {
      stopStreams();
      showQuality({});
      calibrationApplied=false;displayLines();
      document.getElementById('stereoApplied').textContent='Waiting for the board';
      [0,1].forEach(i=>{document.getElementById(`cameraStatus${i}`).textContent='Checking connection';});
      document.getElementById('stereoStatus').textContent = 'Checking the board connection. Reconnecting automatically.';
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
    ? `Joints used for depth: ${state.valid_landmarks}/23 · Position updates: ${state.observed_hz ?? 0}/s (including video tracking) · Neural network analysis: ${state.network_hz ?? 0}/s`
    : 'Waiting for new joint observations during a workout. Keep your face and both feet visible in both views.';
  if (fresh) for (const [key,label] of [['head','Head'],['body','Body'],['left_foot','Left foot'],['right_foot','Right foot']]) {
    const region=state.regions?.[key];if (!region) continue;
    const item=document.createElement('span');item.textContent=`${label} ${region.valid}/${region.total}`;container.append(item);
  }
  const names={low_confidence:'Low detection confidence',tracking:'Uncertain stereo match or motion tracking',vertical:'Vertical mismatch',depth_or_body:'Depth or limb length outside range'};
  document.getElementById('qualityReasons').textContent=fresh
    ? Object.entries(state.rejected || {}).map(([name,count])=>`${names[name] || name} ${count}`).join(' · ')
    : 'Frame availability and joint observation rate measure different things. Neither verifies depth accuracy.';
}

const startButton = document.getElementById('captureStart');
const pauseButton = document.getElementById('capturePause');
const newButton = document.getElementById('captureNew');
let commandPending = false;
let commandError = '';
function showCalibration(state) {
  document.getElementById('captureCount').textContent = `${state.count} / ${state.total} pairs`;
  document.getElementById('captureInstruction').textContent = state.phase === 'solving'
    ? 'Capture complete. You can put the board down.' : state.instruction;
  document.getElementById('captureMessage').textContent = commandError || state.message;
  document.getElementById('holdProgress').value = state.hold;
  state.detected.forEach((found, i) => {
    document.getElementById(`detection${i}`).textContent = `Camera ${i} · ${state.phase === 'capturing' ? (found ? '48 corners detected' : 'Looking for the board') : 'Waiting'}`;
  });
  startButton.disabled = commandPending || !['idle', 'paused'].includes(state.phase);
  startButton.textContent = state.phase === 'paused' ? 'Resume capture' : 'Start auto capture';
  pauseButton.disabled = commandPending || state.phase !== 'capturing';
  newButton.hidden = !['paused', 'complete', 'review', 'error'].includes(state.phase);
  newButton.disabled = commandPending;
  const result = document.getElementById('calibrationResult');
  result.hidden = !state.result;
  if (state.result) {
    const m = state.result.metrics;
    const failed = Object.entries(state.result.checks).filter(([, ok]) => !ok).map(([name]) => ({
      intrinsics:'Lens calibration error', stereo:'Stereo calibration error', heldout_vertical:'Vertical alignment on validation frames',
      heldout_projection:'Position error on validation frames', tilt_diversity:'Range of tilt angles', distance_diversity:'Range of distances',
      baseline_plausible:'Camera spacing', finite:'Numeric validity'
    }[name]));
    result.textContent = `Image error check: ${state.result.quality_passed ? 'Passed' : 'Review required'}\nVertical error on validation frames (95th percentile): ${m.heldout_vertical_p95_px.toFixed(2)} px\nEstimated camera spacing: ${(m.estimated_baseline_m * 1000).toFixed(1)}mm\n${failed.length ? `Check: ${failed.join(', ')}\n` : ''}Physical distances and camera synchronization still need verification.`;
    document.getElementById('captureInstruction').textContent = 'Capture and calibration complete. Review the results.';
  }
}
async function pollCalibration() {
  if(document.hidden){setTimeout(pollCalibration,500);return;}
  try {
    if (!commandPending) {
      const response = await fetch('/api/stereo/calibration', {cache: 'no-store'});
      if (!response.ok) throw new Error('Could not connect to the calibration service.');
      const state = await response.json();
      if (!commandPending) showCalibration(state);
    }
  } catch {
    startButton.disabled = true;
    document.getElementById('captureMessage').textContent = 'Reconnecting to the calibration service. Hold the board still.';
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
    if (!response.ok) throw new Error(state.error || 'Could not complete the request.');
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
  document.getElementById('floorCount').textContent=`${state.count} / ${state.total} samples`;
  document.getElementById('floorMessage').textContent=floorError || state.message;
  const m=state.result?.metrics;
  document.getElementById('floorResult').textContent=m
    ? `Saved floor reference · Estimated camera height: ${m.camera_height_m.toFixed(2)} m · Reprojection error: ${m.reprojection_p95_px.toFixed(2)}px`
    : 'Replays use the estimated floor until you save a floor reference.';
}
async function floorCommand(action) {
  floorPending=true;floorError='';floorButtons();
  try {
    const response=await fetch('/api/stereo/floor',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action,confirmed_floor:floorConfirmed.checked})});
    const result=await response.json();if (!response.ok) throw Error(result.error || 'Could not complete the floor measurement request.');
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
  } catch {document.getElementById('floorMessage').textContent='Waiting for the board. Start the floor measurement after it connects.';floorStart.disabled=true;}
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
  document.getElementById('testProgress').textContent=`${state.phase==='recording'?`Recording time left: ${state.remaining} s · `:''}Saved frames: ${(state.counts||[0,0]).join(' / ')}`;
  const files=document.getElementById('testFiles');files.replaceChildren();
  if(state.phase==='complete')for(const [filename,label] of [['camera0.avi','Left video'],['camera1.avi','Right video'],['result.json','Test results'],['timestamps.jsonl','Capture timestamps'],['observations.json','Joint and calibration checks']]) {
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
