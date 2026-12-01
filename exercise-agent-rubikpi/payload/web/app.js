'use strict';
const $=id=>document.getElementById(id);
let state=null,selected='squat',view='analysis',lastMessages='',objectURL=null,inRequest=false,videoConnection=null,videoFrames=0;
const phaseLabels={ready:'준비 자세 확인 중',top:'준비 완료 · 천천히 내려가세요',down:'동작 중 · 다시 올라오면 1회'};
function fail(message){$('error').textContent=message;$('error').hidden=false;}
async function post(path,data){
  try{const response=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});const result=await response.json();if(!response.ok)throw Error(result.error||'요청을 처리하지 못했어요.');$('error').hidden=true;render(result);return true;}
  catch(e){fail(e.message);return false;}
}
const action=(name,extra={})=>post('/api/action',{action:name,...extra});
const autoFramer=new AutoFramer();let autoFrameEnabled=true;
$('autoFrame').onclick=()=>{
  autoFrameEnabled=!autoFrameEnabled;
  $('autoFrame').setAttribute('aria-pressed',String(autoFrameEnabled));
  $('autoFrameToggle').textContent=autoFrameEnabled?'켜짐':'꺼짐';
  autoFramer.reset();applyFraming();
};
function applyFraming(){
  const tracking=state?.active?state?.framing:null;
  const crop=autoFramer.update(autoFrameEnabled?tracking?.box:null,performance.now());
  $('preview').style.transform=`scale(${crop.zoom}) translate(${-crop.x*100}%, ${-crop.y*100}%)`;
  $('preview').dataset.zoom=crop.zoom.toFixed(2);
  const labels={multiple:'여러 명 감지 · 전체 화면',partial:'머리부터 발끝까지 보여 주세요',searching:'전신을 찾고 있어요'};
  $('framingStatus').textContent=!autoFrameEnabled?'전체 화면 · 1.0×':!state?.active?'전체 화면 · 분석 일시정지':tracking?.status==='tracking'?`자동 맞춤 · ${crop.zoom.toFixed(1)}×`:labels[tracking?.status]||labels.searching;
}
document.querySelectorAll('[data-exercise]').forEach(button=>button.onclick=()=>{selected=button.dataset.exercise;document.querySelectorAll('[data-exercise]').forEach(b=>{const yes=b.dataset.exercise===selected;b.classList.toggle('selected',yes);b.setAttribute('aria-pressed',String(yes));b.querySelector('.choose').textContent=yes?'선택됨':'선택하기';});$('startLabel').textContent=selected==='squat'?'스쿼트 목표 설정':'팔굽혀펴기 목표 설정';});
const qualityHints={balanced:'정확도를 우선하며 불확실한 관절은 다시 확인합니다. 카메라에 몸의 측면을 보여 주세요.',accurate:'더 정밀하게 분석하지만 영상 피드백이 느릴 수 있습니다.',realtime:'빠른 피드백이 필요할 때 선택하세요.'};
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
$('chatForm').onsubmit=async event=>{event.preventDefault();const value=$('question').value.trim();if(!value||inRequest)return;inRequest=true;$('send').disabled=true;try{if(await post('/api/chat',{text:value,reply_mode:$('replyMode').value}))$('question').value='';}finally{inRequest=false;$('send').disabled=false;}};
document.querySelectorAll('.suggestions button').forEach(button=>button.onclick=()=>{$('question').value=button.dataset.question;$('chatForm').requestSubmit();});
function render(s){
  const previousMode=state?.mode;
  const qualities=s.available_qualities||['balanced','accurate','realtime'];
  for(const option of $('quality').options){option.disabled=!qualities.includes(option.value);option.hidden=option.disabled;}
  if(!qualities.includes($('quality').value))$('quality').value=s.quality;
  state=s;const workout=s.mode==='workout',consult=s.mode==='consult',setup=s.mode==='setup',summary=s.mode==='summary';
  if(previousMode&&previousMode!==s.mode)window.scrollTo({top:0,behavior:'instant'});
  $('main').dataset.mode=s.mode;$('pageLabel').textContent=consult?'AI 코치 상담':workout?'진행 중인 운동':setup?'목표 설정':summary?'운동 결과':'운동 시작';
  $('home').hidden=s.mode!=='home';$('setup').hidden=!setup;$('summary').hidden=!summary;$('workout').hidden=!workout;$('consultIntro').hidden=!consult;$('chatPanel').hidden=!(workout||consult);
  $('homeNav').classList.toggle('active',!consult);$('consultNav').classList.toggle('active',consult);
  $('homeNav').setAttribute('aria-current',consult?'false':'page');$('consultNav').setAttribute('aria-current',consult?'page':'false');
  const dual=!!s.stereo?.enabled,both=s.camera.live&&(!dual||s.stereo.right_camera?.live);
  $('dot').classList.toggle('online',both);$('connection').textContent=both?(dual?'카메라 2대 연결됨':'카메라 연결됨'):!s.camera.live?'카메라 0 확인 중':'카메라 1 확인 중';
  if(s.last_session){$('lastSession').hidden=false;const c=s.last_session.counter;$('sessionSummary').textContent=`${c.rules.exercise==='squat'?'스쿼트':'팔굽혀펴기'} ${c.count}회 완료 · 목표 깊이 ${c.good}회 · 깊이 보완 ${c.count-c.good}회 · 미인정 ${c.invalid}회`;}
  if(setup){
    $('setupTitle').textContent=`${s.counter.rules.exercise==='squat'?'스쿼트':'팔굽혀펴기'}, 얼마나 진행할까요?`;
    if(previousMode!=='setup'){$('quality').value=s.quality;$('sets').focus();}
  }
  if(summary&&s.last_session){
    const result=s.last_session,c=result.counter,w=result.workout;
    $('summaryTitle').textContent=w?.phase==='complete'?'모든 세트를 마쳤어요!':'운동을 마쳤어요.';
    $('resultExercise').textContent=c.rules.exercise==='squat'?'스쿼트':'팔굽혀펴기';
    $('resultCounts').textContent=`${w?`${w.completed_sets} / ${w.sets}세트 완료 · `:''}총 ${c.count}회 · 목표 깊이 ${c.good}회 · 깊이 보완 ${c.count-c.good}회 · 미인정 ${c.invalid}회`;
    $('resultFeedback').textContent=result.feedback||'기록된 자세 피드백이 없습니다.';
  }
  if(workout){
    const c=s.counter,o=s.observation,stale=s.pose_age_ms===null||s.pose_age_ms>1200,valid=o.valid&&!stale&&s.active;
    $('exerciseTitle').textContent=c.rules.exercise==='squat'?'스쿼트':'팔굽혀펴기';$('jointName').textContent=c.rules.exercise==='squat'?'무릎 각도':'팔꿈치 각도';
    const w=s.workout;
    $('setProgress').textContent=`${w.current_set} / ${w.sets}세트`;
    $('goalProgress').textContent=`세트당 ${w.reps}회 · 휴식 ${w.rest_seconds}초`;
    const cues={calibration:'준비 자세 확인 중',announcing:'자, 이제 시작하겠습니다.',countdown:String(w.remaining_seconds),rest:`고생하셨어요! 휴식 ${w.remaining_seconds}초`,exercising:w.start_signal?'시작!':'목표 횟수까지 천천히 진행해 주세요.'};
    $('workoutCue').textContent=!s.active?'일시정지':cues[w.phase]||'';
    $('workoutCue').dataset.phase=w.phase;
    $('count').textContent=w.set_count;$('repTarget').textContent=`/ ${w.reps}회`;$('totalCount').textContent=`전체 누적 ${c.count}회 · 아래 기록은 전체 세트 기준`;
    $('good').textContent=c.good;$('shallow').textContent=c.count-c.good;$('invalid').textContent=c.invalid;
    $('angle').textContent=valid?`${o.angle}°`:'—';$('depth').value=valid?180-o.angle:0;
    $('phase').textContent=!s.active?'일시정지 · 다시 시작하면 준비 자세부터 확인해요':w.phase==='exercising'?(phaseLabels[c.phase]||''):cues[w.phase]||'';
    $('pause').textContent=s.active?'일시정지':'다시 시작';$('quiet').textContent=s.quiet?'자동 응원 켜기':'자동 응원 끄기';
    $('quiet').setAttribute('aria-pressed',String(s.quiet));document.querySelector('.camera-card').dataset.paused=String(!s.active);
    $('elapsed').textContent=`${String(Math.floor(s.elapsed_s/60)).padStart(2,'0')}:${String(s.elapsed_s%60).padStart(2,'0')}`;
    $('trackingMessage').textContent=!s.active?'운동을 잠시 쉬고 있어요.':s.model_error?'분석 연결을 복구하고 있어요.':w.phase==='rest'?'편하게 쉬세요. 다음 세트 전 팔이나 다리를 편 준비 자세를 잡아 주세요.':o.message||'분석 모델을 준비하고 있어요.';
    if(s.active&&s.replay_detail?.error)$('trackingMessage').textContent+=' '+s.replay_detail.error;
    if(s.active&&s.replay_capture?.enabled)$('trackingMessage').textContent+=' '+(s.replay_capture.error||
      (s.replay_capture.recording?'복기용 좌우 영상 저장 중.':'운동이 시작되면 복기용 영상을 저장해요.'));
    if(s.active&&s.stereo?.enabled)$('trackingMessage').textContent+=' '+s.stereo.message;
    $('rulesText').textContent=`최소 인정: ${c.rules.minimum}° 이하 · 목표 깊이: ${c.rules.target}° 이하 · 완료 자세: ${c.rules.up}° 이상. 충분히 굽혔어도 다시 펴기 전에는 횟수가 올라가지 않아요.`;
    $('liveLabel').textContent=!s.active?'분석 일시정지':view==='analysis'?(valid?'관절 분석 중':'자세 확인 중'):'실시간 카메라';
    const e=s.last_event;$('lastEvent').textContent=e?`최근 반복: ${e.min_angle}° · ${e.result==='target'?'목표 깊이 도달':e.result==='shallow'?'깊이 보완':'미인정'}`:'';
    const labels={left_elbow:'왼팔',right_elbow:'오른팔',left_knee:'왼무릎',right_knee:'오른무릎',left_hip:'왼엉덩관절',right_hip:'오른엉덩관절'};
    $('jointAngles').replaceChildren();if(valid)Object.entries(o.all_angles||{}).forEach(([key,value])=>{const span=document.createElement('span');span.textContent=`${labels[key]} ${value}°`;$('jointAngles').append(span);});
  }
  $('analysisView').classList.toggle('selected',view==='analysis');$('liveView').classList.toggle('selected',view==='live');
  $('analysisView').setAttribute('aria-pressed',String(view==='analysis'));$('liveView').setAttribute('aria-pressed',String(view==='live'));
  $('chatNote').textContent=s.assistant?.web_search_configured?'중요한 정보는 출처를 확인해 주세요. 웹 검색을 사용하면 검색어가 외부 검색 서비스로 전송돼요.':'중요한 정보는 출처를 확인해 주세요. 실시간 웹 검색은 현재 연결되어 있지 않아요.';
  $('newChat').disabled=s.llm_busy;$('send').disabled=s.llm_busy||inRequest;
  $('typing').hidden=!s.llm_busy;$('chatTitle').textContent=consult?'AI 코치 상담':'운동 코치';
  $('chatSubtitle').textContent=consult?'운동 기록과 고민을 함께 살펴봐요':'움직임에 맞춘 피드백';
  $('question').placeholder=consult?'코치에게 궁금한 점을 물어보세요.':'코치에게 말하기 · “말 그만”으로 조용히 운동하기';
  const key=s.messages.map(m=>`${m.id}:${m.text.length}:${m.refs?.length}`).join(',');
  if(key!==lastMessages){lastMessages=key;$('messages').replaceChildren();s.messages.forEach(message=>{
    const div=document.createElement('div');div.className=`message ${message.role}`;
    if(message.role==='assistant'){const label=document.createElement('span');label.className='source-label';label.textContent='AI 코치';div.append(label);}
    div.append(document.createTextNode(message.text));
    if(message.refs?.length){const refs=document.createElement('div');refs.className='refs';message.refs.forEach(ref=>{const a=document.createElement('a');a.textContent=`참고 · ${ref.title} ↗`;a.href=ref.url;a.target='_blank';a.rel='noopener noreferrer';refs.append(a);});div.append(refs);}
    $('messages').append(div);
  });$('messages').scrollTop=$('messages').scrollHeight;}
  syncPreview();
}
async function poll(){
  try{const response=await fetch('/api/state');if(!response.ok)throw Error('서버 연결 실패');render(await response.json());}
  catch(e){$('connection').textContent='서버 연결 확인 중';$('dot').classList.remove('online');stopPreview();}
  finally{setTimeout(poll,400);}
}
// One continuous connection; /api/state only updates dashboard text and controls.
function stopPreview(){
  const old=videoConnection;videoConnection=null;if(old)old.controller.abort();
  $('cameraPlaceholder').hidden=false;$('fps').textContent='';
  $('preview').removeAttribute('src');autoFramer.reset();$('preview').style.transform='none';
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
      $('cameraPlaceholder').hidden=true;videoFrames++;shown++;applyFraming();
      // Diagnostics describe browser presentation, not sensor-to-screen latency.
      $('preview').dataset.frames=String(videoFrames);
      $('preview').dataset.source=frame.source;
      $('preview').dataset.sequence=frame.sequence;
      $('preview').dataset.serverAgeMs=String(frame.ageMs);
      const elapsed=performance.now()-intervalStart;
      if(elapsed>=1000){
        const fps=(shown*1000/elapsed).toFixed(1);
        $('fps').textContent=`${frame.source==='analysis'?'분석':'영상'} ${fps} fps`;
        $('preview').dataset.displayFps=fps;shown=0;intervalStart=performance.now();
      }
    }
  }catch(e){
    if(videoConnection===connection){$('cameraPlaceholder').hidden=false;$('fps').textContent='영상 재연결 중';}
  }finally{
    clearTimeout(watchdog);connection.controller.abort();
    if(reader){try{await reader.cancel();}catch(e){}}
    if(videoConnection===connection){videoConnection=null;setTimeout(syncPreview,500);}
    if(url&&url!==objectURL)URL.revokeObjectURL(url);
  }
}
window.addEventListener('pagehide',stopPreview);
poll();

