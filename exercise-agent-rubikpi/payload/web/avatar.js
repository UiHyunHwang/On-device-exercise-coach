'use strict';
(() => {
  const el=id=>document.getElementById(id);
  let sid=null,meta=null,frame=0,playing=false,revision=0,imageBusy=false,imageURL=null,pollTimer=null,playTimer=null,playOrigin=0,playStarted=0;
  const dialog=el('avatarReplay');
  async function api(path,data){
    const response=await fetch(path,data===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const result=await response.json();if(!response.ok)throw Error(result.error||'요청 실패');return result;
  }
  function profile(p){
    el('avatarHeight').value=p.height_cm;
    el('avatarProfileStatus').textContent=`키 ${p.height_cm}cm · 정면 ${p.captures?.front?.version===2?'측정됨':'새 측정 필요'} · 측면 ${p.captures?.side?.version===2?'측정됨':'새 측정 필요'}`;
  }
  api('/api/avatar/profile').then(profile).catch(e=>{el('avatarProfileStatus').textContent=e.message;});
  el('saveAvatarHeight').onclick=async()=>{
    try{profile(await api('/api/avatar/profile',{height_cm:Number(el('avatarHeight').value)}));}
    catch(e){el('avatarProfileStatus').textContent=e.message;}
  };
  for(const view of ['front','side'])el(view==='front'?'captureFront':'captureSide').onclick=async()=>{
    const buttons=[el('captureFront'),el('captureSide'),el('saveAvatarHeight'),el('previewAvatar')];buttons.forEach(b=>b.disabled=true);
    try{
      await api('/api/avatar/profile',{height_cm:Number(el('avatarHeight').value)});
      el('avatarProfileStatus').textContent='3초 후 촬영합니다. 전신이 나오게 준비해 주세요.';
      await new Promise(resolve=>setTimeout(resolve,3000));
      el('avatarProfileStatus').textContent='여러 프레임을 측정하고 있어요. 같은 자세를 유지해 주세요.';
      profile(await api('/api/avatar/capture',{view}));
    }catch(e){el('avatarProfileStatus').textContent=e.message;}
    finally{buttons.forEach(b=>b.disabled=false);}
  };
  const detail=document.querySelector('.avatar-profile');
  const preview=new MJPEGPreview(el('avatarCamera'),status=>{
    const label=el('avatarCameraStatus');
    label.hidden=status==='stopped';
    const text={connecting:'카메라 연결 중…',live:'실시간 영상',reconnecting:'영상 연결을 복구하고 있어요.'}[status]||'';
    if(label.textContent!==text)label.textContent=text;
  });
  function syncCamera(){
    if(detail.open&&!el('home').hidden&&!document.hidden&&!dialog.open)preview.start('/video.mjpg?view=live');
    else preview.stop();
  }
  detail.addEventListener('toggle',syncCamera);
  document.addEventListener('visibilitychange',syncCamera);
  new MutationObserver(syncCamera).observe(el('home'),{attributes:true,attributeFilter:['hidden']});
  window.addEventListener('pagehide',()=>preview.stop());
  window.addEventListener('pageshow',syncCamera);
  function stop(refresh=true){const wasPlaying=playing;playing=false;clearTimeout(playTimer);el('replayPlay').textContent='재생';if(wasPlaying&&refresh)image();}
  function sources(){
    if(!meta||!dialog.open||!el('replaySources').open||el('replaySources').hidden)return;
    el('replaySourceHint').textContent=playing?'일시정지하면 해당 자세의 원본 영상을 볼 수 있어요.':'가까운 시각의 좌우 원본입니다. 두 카메라의 촬영 순간은 조금 다릅니다.';
    for(let camera=0;camera<2;camera++){
      const target=el(`replaySource${camera}`);target.hidden=playing;
      if(!playing)target.src=`/api/avatar/replay/${encodeURIComponent(sid)}/source.jpg?frame=${frame}&camera=${camera}&overlay=${camera===0&&meta.image_comparison&&el('replayOverlay').checked?1:0}`;
    }
  }
  el('replaySources').addEventListener('toggle',sources);
  el('replayOverlay').addEventListener('change',sources);
  async function image(){
    sources();
    if(playing&&meta&&dialog.open){
      revision++;playOrigin=meta.playbackTimes[frame];playStarted=performance.now();
      const query=new URLSearchParams({frame,yaw:el('replayYaw').value,pitch:el('replayPitch').value,zoom:el('replayZoom').value,speed:el('replaySpeed').value});
      el('replayImage').src=`/api/avatar/replay/${encodeURIComponent(sid)}/stream.mjpg?${query}`;
      if(imageURL)URL.revokeObjectURL(imageURL);imageURL=null;
      return;
    }
    revision++;if(imageBusy||!meta||!dialog.open)return;
    imageBusy=true;
    while(dialog.open&&meta&&!playing){
      const wanted=revision,id=sid,index=frame;
      const query=new URLSearchParams({frame:index,yaw:el('replayYaw').value,pitch:el('replayPitch').value,zoom:el('replayZoom').value});
      try{
        const response=await fetch(`/api/avatar/replay/${encodeURIComponent(id)}/frame.jpg?${query}`);
        if(!response.ok)throw Error('복기 이미지를 불러오지 못했어요.');
        const blob=await response.blob();
        // Always present completed frames; a slow board must not starve playback
        // just because the requested timeline advanced while a JPEG was rendering.
        if(id===sid&&dialog.open&&!playing){
          const next=URL.createObjectURL(blob);el('replayImage').src=next;
          if(imageURL)URL.revokeObjectURL(imageURL);imageURL=next;
        }
      }catch(e){el('replayStatus').textContent=e.message;stop(false);break;}
      if(wanted===revision)break;
    }
    imageBusy=false;
  }
  function seek(value,render=true){
    frame=Math.max(0,Math.min(meta.frames-1,Number(value)));el('replayTimeline').value=frame;
    el('replayTime').textContent=`${meta.times[frame].toFixed(1)}초`;
    const gap=frame>0&&meta.segments[frame]!==meta.segments[frame-1];
    el('replayFrameInfo').textContent=sid==='profile-preview'?`${meta.profile.personalized?'키와 정면·측면 측정으로 맞춘 추정 체형':'입력한 키에 맞춘 기본 체형'} · 드래그해서 회전합니다.`:`${meta.sets[frame]}세트 · ${meta.reliable[frame]?'자세 추정':'가림 또는 자세 복원 불확실'}${gap?' · 기록 없는 구간을 건너뛰었습니다.':''}`;
    if(meta.detail_supported&&sid!=='profile-preview'){
      const labels=['머리','왼발','오른발'],missing=labels.filter((_,i)=>!meta.detail_supported[frame][i]);
      if(missing.length)el('replayFrameInfo').textContent+=` · ${missing.join('·')} 방향 관측 부족`;
    }
    if(meta.stereo_fit_landmarks&&sid!=='profile-preview'){
      const count=meta.stereo_fit_landmarks[frame];
      el('replayFrameInfo').textContent+=count>0?` · 스테레오 관절 ${count}개로 보정`:' · 앞뒤 관측으로 자세 추정';
    }else if(meta.stereo_landmarks&&sid!=='profile-preview')el('replayFrameInfo').textContent+=meta.stereo_landmarks[frame]>=6?' · 좌우 깊이 반영':' · 깊이 관측 부족';
    if(meta.backend==='board_instanthmr')el('replayFrameInfo').textContent+=meta.stereo_body_supported?.[frame]?' · 스테레오 관측으로 자세 보정':' · 영상 기반 자세 추정';
    if(meta.ground_supported&&sid!=='profile-preview')el('replayFrameInfo').textContent+=meta.ground_supported[frame]?(meta.floor_mode==='stereo_background_plane'?' · 스테레오로 추정한 바닥 기준':' · 측정한 바닥 기준'):' · 바닥·위치 추정';
    if(meta.contact_supported&&sid!=='profile-preview'){
      const feet=meta.contact_supported[frame]||[], names=['왼발','오른발'].filter((_,i)=>feet[i]);
      if(names.length)el('replayFrameInfo').textContent+=` · ${names.length===2?'양발':names[0]} 접지 보정`;
      else el('replayFrameInfo').textContent+=' · 발 이동 유지';
    }
    if(render)image();
  }
  function tick(){
    if(!playing||!meta||!dialog.open)return;
    const target=playOrigin+(performance.now()-playStarted)/1000*Number(el('replaySpeed').value);
    let low=frame,high=meta.frames-1;
    while(low<high){const mid=Math.ceil((low+high)/2);if(meta.playbackTimes[mid]<=target+1e-6)low=mid;else high=mid-1;}
    if(low!==frame)seek(low,false);
    if(frame>=meta.frames-1){stop();return;}
    playTimer=setTimeout(tick,16);
  }
  function ready(data){
    meta=data;meta.playbackTimes=[0];
    for(let i=1;i<data.frames;i++){const gap=data.segments[i]!==data.segments[i-1]||data.times[i]-data.times[i-1]>.7;meta.playbackTimes.push(meta.playbackTimes[i-1]+(gap?1/(data.display_fps||5):data.times[i]-data.times[i-1]));}
    el('replayViewer').hidden=false;el('buildReplay').hidden=true;
    if(data.model_update_available){el('buildReplay').hidden=false;el('buildReplay').textContent='새 모델로 복기 생성';}
    el('replayStatus').textContent=`${data.source_frames||data.frames}개 추정 자세${data.display_fps?' · '+data.display_fps+'fps 보간 재생':''} · ${data.profile.personalized?'등록한 체형':'기본 체형'} · 키 ${data.profile.height_cm}cm`;
    if(data.backend==='moro_smplx_stereo')el('replayStatus').textContent=`SMPL-X · ${data.source_frames}개 원본 영상 · ${data.display_fps}fps 재생 · 스테레오 보정 적용`;
    if(data.backend==='board_smplx_stereo'){
      const depth=data.stereo_summary?.direct_source_frames||0;
      el('replayStatus').textContent=`SMPL-X · ${data.source_frames}개 자세 · ${data.display_fps}fps 재생 · ${depth>0?'스테레오 보정':'관측 가능한 자세로 추정'}`;
    }
    if(data.backend==='board_instanthmr'){
      const floorLabel=data.floor_mode==='stereo_background_plane'?'바닥 점군':'바닥 높이 추정';
      const depth=[data.stereo_body_used&&'몸',data.stereo_feet_used&&'발',data.stereo_floor_used&&floorLabel].filter(Boolean);
      const ground=depth.length?`스테레오 반영: ${depth.join('·')}`:'스테레오 깊이 미반영';
      el('replayStatus').textContent=`${data.source_frames}개 원본 영상 · ${data.display_fps}fps 재생 · ${ground}`;
      if(Number.isFinite(data.total_generation_seconds))el('replayStatus').textContent+=` · 준비 포함 ${Math.round(data.total_generation_seconds)}초`;
      else if(data.processing_scope==='complete_replay_from_recorded_images'&&Number.isFinite(data.processing_seconds))el('replayStatus').textContent+=` · 복원 계산 ${Math.round(data.processing_seconds)}초`;
    }
    if(data.upgrade_error)el('replayStatus').textContent+=' · '+data.upgrade_error;
    el('replayNote').textContent=((data.note||'')+' '+(data.style_note||'')).replace('주황색 구간은 몸 자세 추정의 신뢰도가 낮습니다.','관측이 부족한 구간은 아래 상태 문구로 표시합니다.');
    el('replaySources').hidden=!data.visual_tracking?.archive_frames?.some(n=>n>0);
    el('replayOverlayLabel').hidden=!data.image_comparison;el('replayOverlayLegend').hidden=!data.image_comparison;
    el('replayTimeline').max=data.frames-1;
    el('replayPlay').disabled=data.frames<2;
    el('replayRep').replaceChildren(new Option('전체',''));
    data.events.forEach((event,i)=>{
      if(!Number.isFinite(event.replay_time))return;
      const start=event.replay_time-(event.duration_s||0);
      const index=data.times.findIndex(t=>t>=start);
      if(index>=0)el('replayRep').add(new Option(`${event.set||1}세트 · ${i+1}번째 동작${event.result==='invalid'?' (미인정)':''}`,String(index)));
    });
    seek(0);
  }
  async function refresh(){
    const id=sid;clearTimeout(pollTimer);
    try{
      const data=await api(`/api/avatar/replay/${encodeURIComponent(id)}`);
      if(id!==sid||!dialog.open)return;
      el('replayStatus').textContent=data.message+(data.state==='processing'&&Number.isFinite(data.elapsed_seconds)?` · ${Math.floor(data.elapsed_seconds/60)}분 ${data.elapsed_seconds%60}초 경과`:'');
      if(data.state==='processing'&&Number.isFinite(data.preparation?.pairs))el('replayStatus').textContent+=` · 영상 ${data.preparation.pairs}쌍 분석 완료`;
      if(data.state==='ready'){ready(data);return;}
      el('buildReplay').hidden=data.state==='processing';
      el('buildReplay').textContent='3D 복기 생성';
      if(data.state==='processing')pollTimer=setTimeout(refresh,1000);
    }catch(e){el('replayStatus').textContent=e.message;}
  }
  function open(id){
    el('replaySources').open=false;
    stop();sid=id;meta=null;revision++;el('replayViewer').hidden=true;el('buildReplay').hidden=true;
    if(!dialog.open)dialog.showModal();syncCamera();
    if(!id){el('replayStatus').textContent='먼저 운동을 진행해 주세요.';return;}
    el('replayStatus').textContent='기록을 확인하고 있어요.';refresh();
  }
  el('lastReplay').onclick=el('resultReplay').onclick=()=>open(state?.last_session?.id);
  el('previewAvatar').onclick=async()=>{
    el('previewAvatar').disabled=true;
    try{
      await api('/api/avatar/profile',{height_cm:Number(el('avatarHeight').value)});
      await api('/api/avatar/replay',{session_id:'profile-preview'});open('profile-preview');
    }catch(e){el('avatarProfileStatus').textContent=e.message;}
    finally{el('previewAvatar').disabled=false;}
  };
  el('buildReplay').onclick=async()=>{
    el('buildReplay').disabled=true;
    try{
      await api('/api/avatar/replay',{session_id:sid,replace:!!meta?.model_update_available});
      stop(false);meta=null;el('replayViewer').hidden=true;el('replayImage').removeAttribute('src');refresh();
    }
    catch(e){el('replayStatus').textContent=e.message;}
    finally{el('buildReplay').disabled=false;}
  };
  el('closeReplay').onclick=()=>dialog.close();
  dialog.addEventListener('close',()=>{drag=null;el('replayImage').classList.remove('dragging');stop();clearTimeout(pollTimer);revision++;meta=null;el('replayImage').removeAttribute('src');if(imageURL)URL.revokeObjectURL(imageURL);imageURL=null;syncCamera();});
  el('replayPlay').onclick=()=>{if(playing)stop();else{if(frame>=meta.frames-1)seek(0);playing=true;playOrigin=meta.playbackTimes[frame];playStarted=performance.now();el('replayPlay').textContent='일시정지';image();tick();}};
  el('replaySpeed').onchange=()=>{if(playing)image();};
  el('replayImage').onerror=()=>{if(playing){stop(false);el('replayStatus').textContent='영상 연결이 끊겼어요. 재생을 다시 눌러 주세요.';}};
  el('replayTimeline').oninput=()=>{stop();seek(el('replayTimeline').value);};
  el('replayRep').onchange=()=>{stop();seek(el('replayRep').value||0);};
  for(const id of ['replayYaw','replayPitch','replayZoom'])el(id).oninput=image;
  document.querySelectorAll('[data-replay-yaw]').forEach(button=>button.onclick=()=>{el('replayYaw').value=button.dataset.replayYaw;image();});
  let drag=null;
  el('replayImage').onpointerdown=e=>{
    if(e.button!==0||drag||!meta)return;
    drag={id:e.pointerId,x:e.clientX,y:e.clientY,yaw:Number(el('replayYaw').value),pitch:Number(el('replayPitch').value),resume:playing};
    stop(false);e.preventDefault();e.currentTarget.setPointerCapture(e.pointerId);e.currentTarget.classList.add('dragging');image();
  };
  el('replayImage').onpointermove=e=>{
    if(!drag||e.pointerId!==drag.id)return;
    el('replayYaw').value=((drag.yaw-(e.clientX-drag.x)*.6)%360+360)%360;
    el('replayPitch').value=Math.max(-60,Math.min(60,drag.pitch-(e.clientY-drag.y)*.3));image();
  };
  function endDrag(e){
    if(!drag||e.pointerId!==drag.id)return;
    const resume=drag.resume&&e.type==='pointerup';drag=null;
    e.currentTarget.classList.remove('dragging');
    if(e.currentTarget.hasPointerCapture(e.pointerId))e.currentTarget.releasePointerCapture(e.pointerId);
    if(resume&&dialog.open&&meta)el('replayPlay').onclick();
  }
  el('replayImage').onpointerup=el('replayImage').onpointercancel=el('replayImage').onlostpointercapture=endDrag;
  el('replayImage').addEventListener('wheel',e=>{
    if(!meta||!dialog.open)return;e.preventDefault();
    el('replayZoom').value=Math.max(.5,Math.min(2,Number(el('replayZoom').value)+(e.deltaY<0?.1:-.1))).toFixed(1);image();
  },{passive:false});
  const link=new URLSearchParams(location.search).get('replay');if(link&&/^[a-zA-Z0-9_-]{1,64}$/.test(link))open(link);
})();
