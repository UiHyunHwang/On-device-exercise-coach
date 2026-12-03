'use strict';
const $=id=>document.getElementById(id);
let state=null,selected='squat',view='analysis',lastMessages='',objectURL=null,inRequest=false,videoConnection=null,videoFrames=0;
let voiceTurn=null;
const phaseLabels={ready:'Checking your starting position',top:'Ready. Lower yourself slowly.',down:'Return to the starting position to count the rep.'};
function fail(message){$('error').textContent=message;$('error').hidden=false;}
async function post(path,data){
  try{const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});const result=await response.json();if(!response.ok)throw Error(result.error||'Could not complete the request.');$('error').hidden=true;render(result);return true;}
  catch(e){fail(e.message);return false;}
}
const action=(name,extra={})=>post('/api/action',{action:name,...extra});
document.querySelectorAll('[data-exercise]').forEach(button=>button.onclick=()=>{selected=button.dataset.exercise;document.querySelectorAll('[data-exercise]').forEach(b=>{const yes=b.dataset.exercise===selected;b.classList.toggle('selected',yes);b.setAttribute('aria-pressed',String(yes));b.querySelector('.choose').textContent=yes?'Selected':'Select';});$('startLabel').textContent=selected==='squat'?'Set squat goals':'Set push-up goals';});
const qualityHints={balanced:'Prioritizes accuracy and rechecks uncertain joints. Stand sideways to the camera.',accurate:'Tracks joints more precisely. Video feedback may be slower.',realtime:'Choose this mode for faster feedback.'};
$('quality').onchange=()=>{$('qualityHint').textContent=qualityHints[$('quality').value];};
$('start').onclick=async()=>{if($('start').disabled)return;$('start').disabled=true;try{await action('setup',{exercise:selected,quality:$('quality').value});}finally{$('start').disabled=false;}};
$('goalForm').onsubmit=async event=>{event.preventDefault();if($('goalSubmit').disabled)return;$('goalSubmit').disabled=true;try{await action('start',{exercise:state.counter.rules.exercise,quality:$('quality').value,sets:Number($('sets').value),reps:Number($('reps').value),rest_seconds:Number($('restSeconds').value)});}finally{$('goalSubmit').disabled=false;}};
$('setupBack').onclick=()=>action('home');$('resultHome').onclick=()=>action('home');
$('retry').onclick=()=>action('setup',{exercise:state.last_session.counter.rules.exercise});
$('homeNav').onclick=()=>action('home');$('consultNav').onclick=()=>action('consult');
$('newChat').onclick=()=>action('new_chat');
$('pause').onclick=()=>action(state.active?'pause':'resume');$('finish').onclick=()=>action('finish');
$('quiet').onclick=()=>action('quiet',{value:!state.quiet});
$('analysisView').onclick=()=>{view='analysis';syncPreview();};$('liveView').onclick=()=>{view='live';syncPreview();};
$('chatForm').onsubmit=async event=>{event.preventDefault();const value=$('question').value.trim();if(!value||inRequest||voiceTurn)return;inRequest=true;$('send').disabled=true;try{if(await post('/api/chat',{text:value,reply_mode:$('replyMode').value}))$('question').value='';}finally{inRequest=false;$('send').disabled=!!(state?.llm_busy||voiceTurn);}};
const hasVoiceControls=mode=>['home','summary','consult','workout'].includes(mode);
async function sendVoice(data,keepalive=false){
  const response=await fetch('/api/voice',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data),keepalive});
  const result=await response.json();
  if(!response.ok)throw Error(result.error||'Voice input could not finish.');
  return result;
}
function clearVoice(turn){
  if(voiceTurn!==turn)return;
  clearTimeout(turn.timeout);
  voiceTurn=null;
  $('send').disabled=!!(state?.llm_busy||inRequest);
}
window.addEventListener('keydown',event=>{
  if(event.code!=='Space'||event.isComposing||event.altKey||event.ctrlKey||event.metaKey||
      event.target.closest?.('input,textarea,select,[contenteditable]')||
      document.querySelector('dialog[open]')||!hasVoiceControls(state?.mode))return;
  event.preventDefault();
  if(event.repeat||voiceTurn||inRequest||state?.llm_busy)return;
  const turn={ready:false,released:false,timeout:null,start:null};
  voiceTurn=turn;$('send').disabled=true;
  $('voiceStatus').textContent='Starting the headset microphone…';
  turn.start=sendVoice({action:'start'}).then(result=>{
    turn.ready=true;
    if(voiceTurn===turn&&!turn.released){
      $('voiceStatus').textContent='Listening… keep holding Space while speaking.';
      turn.timeout=setTimeout(()=>releaseVoice('cancel','Recording timed out. Release Space, then hold it again.'),result.max_hold_seconds*1000);
    }
    return result;
  }).catch(error=>{$('voiceStatus').textContent=error.message;clearVoice(turn);return null;});
});
async function releaseVoice(action,message){
  const turn=voiceTurn;
  if(!turn||turn.released)return;
  if(action==='stop'&&!turn.ready){
    action='cancel';message='Hold Space until Listening appears, then speak.';
  }
  turn.released=true;
  clearTimeout(turn.timeout);
  $('voiceStatus').textContent=action==='stop'?'Processing your English question…':message;
  const recording=await turn.start;
  if(!recording||voiceTurn!==turn)return;
  try{
    const result=await sendVoice({action,token:recording.token},action==='cancel');
    if(action==='stop')$('voiceStatus').textContent=`Heard: ${result.transcript}`;
  }catch(error){if(action==='stop')$('voiceStatus').textContent=error.message;}
  finally{clearVoice(turn);}
}
window.addEventListener('keyup',event=>{
  if(event.code==='Space'&&voiceTurn){event.preventDefault();releaseVoice('stop');}
});
const cancelVoice=()=>releaseVoice('cancel','Recording cancelled. Hold Space to try again.');
window.addEventListener('blur',cancelVoice);
window.addEventListener('pagehide',cancelVoice);
document.addEventListener('visibilitychange',()=>{if(document.hidden)cancelVoice();});
document.querySelectorAll('.suggestions button').forEach(button=>button.onclick=()=>{$('question').value=button.dataset.question;$('chatForm').requestSubmit();});
function render(s){
  const previousMode=state?.mode;
  const qualities=s.available_qualities||['balanced','accurate','realtime'];
  for(const option of $('quality').options){option.disabled=!qualities.includes(option.value);option.hidden=option.disabled;}
  if(!qualities.includes($('quality').value))$('quality').value=s.quality;
  state=s;const workout=s.mode==='workout',consult=s.mode==='consult',setup=s.mode==='setup',summary=s.mode==='summary';
  if(previousMode&&previousMode!==s.mode)window.scrollTo({top:0,behavior:'instant'});
  $('main').dataset.mode=s.mode;$('pageLabel').textContent=consult?'Ask the coach':workout?'Workout in progress':setup?'Set goals':summary?'Workout results':'Start a workout';
  $('home').hidden=s.mode!=='home';$('setup').hidden=!setup;$('summary').hidden=!summary;$('workout').hidden=!workout;$('consultIntro').hidden=!consult;$('chatPanel').hidden=!(workout||consult);
  $('homeNav').classList.toggle('active',!consult);$('consultNav').classList.toggle('active',consult);
  $('homeNav').setAttribute('aria-current',consult?'false':'page');$('consultNav').setAttribute('aria-current',consult?'page':'false');
  const dual=!!s.stereo?.enabled,both=s.camera.live&&(!dual||s.stereo.right_camera?.live);
  $('dot').classList.toggle('online',both);$('connection').textContent=s.camera.standby?'Cameras on standby':both?(dual?'Both cameras connected':'Camera connected'):!s.camera.live?'Checking camera 0':'Checking camera 1';
  if(s.last_session){$('lastSession').hidden=false;const c=s.last_session.counter;$('sessionSummary').textContent=`${c.rules.exercise==='squat'?'Squat':'Push-up'} · Completed reps: ${c.count} · At target depth: ${c.good} · Shallow: ${c.count-c.good} · Not counted: ${c.invalid}`;}
  if(setup){
    $('setupTitle').textContent=`${s.counter.rules.exercise==='squat'?'Squat':'Push-up'} goals`;
    if(previousMode!=='setup'){$('quality').value=s.quality;$('sets').focus();}
  }
  if(summary&&s.last_session){
    const result=s.last_session,c=result.counter,w=result.workout;
    $('summaryTitle').textContent=w?.phase==='complete'?'All sets complete!':'Workout finished';
    $('resultExercise').textContent=c.rules.exercise==='squat'?'Squat':'Push-up';
    $('resultCounts').textContent=`${w?`${w.completed_sets} / ${w.sets} sets complete · `:''}Total reps: ${c.count} · At target depth: ${c.good} · Shallow: ${c.count-c.good} · Not counted: ${c.invalid}`;
    $('resultFeedback').textContent=result.feedback||'No workout feedback was recorded.';
  }
  if(workout){
    const c=s.counter,o=s.observation,stale=s.pose_age_ms===null||s.pose_age_ms>1200,valid=o.valid&&!stale&&s.active;
    $('exerciseTitle').textContent=c.rules.exercise==='squat'?'Squat':'Push-up';$('jointName').textContent=c.rules.exercise==='squat'?'Knee angle':'Elbow angle';
    const w=s.workout;
    $('setProgress').textContent=`Set ${w.current_set} of ${w.sets}`;
    $('goalProgress').textContent=`Reps per set: ${w.reps} · Rest: ${w.rest_seconds} s`;
    const cues={calibration:'Checking your starting position',announcing:'Get ready to begin.',countdown:String(w.remaining_seconds),rest:`Rest for ${w.remaining_seconds} seconds`,exercising:w.start_signal?'Go!':'Continue at a steady pace.'};
    const pushupSetup=c.rules.exercise==='pushup' && ['calibration','announcing','countdown'].includes(w.phase);
    if(pushupSetup && w.phase==='calibration'){
      cues.calibration=!valid?'Show your side in a high plank':o.angle<c.rules.up
        ? `Straighten your arms · ${o.angle}° / ${c.rules.up}°`:'Starting position found · Hold still';
    }
    $('workoutCue').textContent=!s.active?'Paused':cues[w.phase]||'';
    $('workoutCue').dataset.phase=w.phase;
    $('count').textContent=w.set_count;$('repTarget').textContent=`/ ${w.reps}`;$('totalCount').textContent=`Total reps: ${c.count} across all sets`;
    $('good').textContent=c.good;$('shallow').textContent=c.count-c.good;$('invalid').textContent=c.invalid;
    $('angle').textContent=valid?`${o.angle}°`:'—';$('depth').value=valid?180-o.angle:0;
    $('phase').textContent=!s.active?'Paused. Resume to check your starting position.':w.phase==='exercising'?(phaseLabels[c.phase]||''):cues[w.phase]||'';
    $('pause').textContent=s.active?'Pause':'Resume';$('quiet').textContent=s.quiet?'Enable encouragement':'Mute encouragement';
    $('quiet').setAttribute('aria-pressed',String(s.quiet));document.querySelector('.camera-card').dataset.paused=String(!s.active);
    $('elapsed').textContent=`${String(Math.floor(s.elapsed_s/60)).padStart(2,'0')}:${String(s.elapsed_s%60).padStart(2,'0')}`;
    $('trackingMessage').textContent=!s.active?'Workout paused.':s.model_error?'Reconnecting joint tracking.':w.phase==='rest'?'Rest now, then return to your starting position before the next set.':o.message||'Loading the joint tracking model.';
    $('trackingMessage').title=[s.replay_detail?.error,s.replay_capture?.error,s.stereo?.message].filter(Boolean).join(' ');
    if(s.active && pushupSetup && valid && o.angle>=c.rules.up)
      $('trackingMessage').textContent='Hold this position until you hear or see “Go!”';
    if(s.active&&s.replay_detail?.error)$('trackingMessage').textContent+=' Replay processing reported an error.';
    if(s.active&&s.replay_capture?.enabled)$('trackingMessage').textContent+=' '+(s.replay_capture.error?'Replay recording reported an error.':
      s.replay_capture.recording?'Recording both cameras for the replay.':'Replay recording starts with the workout.');
    if(s.active&&s.stereo?.enabled)$('trackingMessage').textContent+=' Stereo calibration is loaded.';
    $('rulesText').textContent=`Rep threshold ≤ ${c.rules.minimum}° · Target depth ≤ ${c.rules.target}° · Finish position ≥ ${c.rules.up}°. Straighten again after bending to complete the rep.`;
    $('liveLabel').textContent=!s.active?'Tracking paused':view==='analysis'?(valid?'Tracking joints':'Checking pose'):'Live camera';
    const e=s.last_event;$('lastEvent').textContent=e?`Last rep: ${e.min_angle}° · ${e.result==='target'?'Target depth reached':e.result==='shallow'?'Counted short of target depth':'Not counted'}`:'';
    const labels={left_elbow:'Left elbow',right_elbow:'Right elbow',left_knee:'Left knee',right_knee:'Right knee',left_hip:'Left hip',right_hip:'Right hip'};
    $('jointAngles').replaceChildren();if(valid)Object.entries(o.all_angles||{}).forEach(([key,value])=>{const span=document.createElement('span');span.textContent=`${labels[key]} ${value}°`;$('jointAngles').append(span);});
  }
  $('analysisView').classList.toggle('selected',view==='analysis');$('liveView').classList.toggle('selected',view==='live');
  $('analysisView').setAttribute('aria-pressed',String(view==='analysis'));$('liveView').setAttribute('aria-pressed',String(view==='live'));
  $('chatNote').textContent=s.assistant?.web_search_configured?'Check the sources for important information. Web searches send your search terms to an external service.':'Check the sources for important information. Live web search is unavailable.';
  $('voiceControls').hidden=!hasVoiceControls(s.mode);
  $('newChat').disabled=!!(s.llm_busy||voiceTurn);$('send').disabled=!!(s.llm_busy||inRequest||voiceTurn);
  $('typing').hidden=!s.llm_busy;$('chatTitle').textContent=consult?'Ask the coach':'Workout Coach';
  $('chatSubtitle').textContent=consult?'Review your workout and ask questions':'Feedback on your movement';
  $('question').placeholder=consult?'Ask your coach a question…':'Ask your coach, or say “mute coach” to turn off encouragement.';
  const key=s.messages.map(m=>`${m.id}:${m.text.length}:${m.refs?.length}`).join(',');
  if(key!==lastMessages){lastMessages=key;$('messages').replaceChildren();s.messages.forEach(message=>{
    const div=document.createElement('div');div.className=`message ${message.role}`;
    if(message.role==='assistant'){const label=document.createElement('span');label.className='source-label';label.textContent='AI coach';div.append(label);}
    div.append(document.createTextNode(message.text));
    if(message.refs?.length){const refs=document.createElement('div');refs.className='refs';message.refs.forEach(ref=>{const a=document.createElement('a');a.textContent=`Source · ${ref.title} ↗`;a.href=ref.url;a.target='_blank';a.rel='noopener noreferrer';refs.append(a);});div.append(refs);}
    $('messages').append(div);
  });$('messages').scrollTop=$('messages').scrollHeight;}
  syncPreview();
}
async function poll(){
  try{const response=await fetch('/api/state');if(!response.ok)throw Error('Could not connect to the server.');render(await response.json());}
  catch(e){$('connection').textContent='Reconnecting to the server…';$('dot').classList.remove('online');stopPreview();}
  finally{setTimeout(poll,400);}
}
// One continuous connection; /api/state only updates dashboard text and controls.
function stopPreview(){
  const old=videoConnection;videoConnection=null;if(old)old.controller.abort();
  $('cameraPlaceholder').hidden=false;$('fps').textContent='';
  $('preview').removeAttribute('src');
  if(objectURL){URL.revokeObjectURL(objectURL);objectURL=null;}
}
function syncPreview(){
  if(!state||state.mode!=='workout'||!state.camera.live){if(videoConnection)stopPreview();return;}
  if(videoConnection?.view===view)return;
  stopPreview();
  const connection={view,controller:new AbortController()};videoConnection=connection;
  receiveVideo(connection);
}
async function receiveVideo(connection){
  let reader,watchdog,url;
  const alive=()=>videoConnection===connection&&!connection.controller.signal.aborted;
  const armWatchdog=()=>{clearTimeout(watchdog);watchdog=setTimeout(()=>connection.controller.abort(),5000);};
  let intervalStart=performance.now(),shown=0;
  try{
    armWatchdog();
    const response=await fetch(`/video.mjpg?view=${connection.view}`,{signal:connection.controller.signal,cache:'no-store'});
    if(!response.ok||!response.body)throw Error('Video connection failed');
    reader=response.body.getReader();const decoder=new MJPEGDecoder();
    while(alive()){
      const {done,value}=await reader.read();if(done)throw Error('Video connection ended');
      const batch=decoder.push(value);if(!batch.length)continue;
      armWatchdog();
      // If rendering/network delivery falls behind, skip older complete frames.
      const frame=batch[batch.length-1];
      if(!alive())break;
      url=URL.createObjectURL(new Blob([frame.jpeg],{type:'image/jpeg'}));
      const previous=objectURL;objectURL=url;$('preview').src=url;
      if(previous)URL.revokeObjectURL(previous);
      await $('preview').decode();
      if(!alive())break;
      $('cameraPlaceholder').hidden=true;videoFrames++;shown++;
      // Diagnostics describe browser presentation, not sensor-to-screen latency.
      $('preview').dataset.frames=String(videoFrames);
      $('preview').dataset.source=frame.source;
      $('preview').dataset.sequence=frame.sequence;
      $('preview').dataset.serverAgeMs=String(frame.ageMs);
      const elapsed=performance.now()-intervalStart;
      if(elapsed>=1000){
        const fps=(shown*1000/elapsed).toFixed(1);
        $('fps').textContent=`${frame.source==='analysis'?'Tracking':'Video'} ${fps} fps`;
        $('preview').dataset.displayFps=fps;shown=0;intervalStart=performance.now();
      }
    }
  }catch(e){
    if(videoConnection===connection){$('cameraPlaceholder').hidden=false;$('fps').textContent='Reconnecting video…';}
  }finally{
    clearTimeout(watchdog);connection.controller.abort();
    if(reader){try{await reader.cancel();}catch(e){}}
    if(videoConnection===connection){videoConnection=null;setTimeout(syncPreview,500);}
    if(url&&url!==objectURL)URL.revokeObjectURL(url);
  }
}
window.addEventListener('pagehide',stopPreview);
poll();

