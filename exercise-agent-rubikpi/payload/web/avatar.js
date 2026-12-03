'use strict';
(() => {
  const el=id=>document.getElementById(id);
  let sid=null,meta=null,frame=0,playing=false,revision=0,imageBusy=false,imageURL=null,pollTimer=null,playTimer=null,playOrigin=0,playStarted=0;
  let selectedSet=1,selectionVersion=0,replaceReplay=false;
  const dialog=el('avatarReplay');
  async function api(path,data){
    const response=await fetch(path,data===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    const result=await response.json();if(!response.ok)throw Error(result.error||'Request failed.');return result;
  }
  function profile(p){
    el('avatarHeight').value=p.height_cm;
    el('avatarProfileStatus').textContent=`Height: ${p.height_cm} cm · Front view: ${p.captures?.front?.version===2?'measured':'new measurement needed'} · Side view: ${p.captures?.side?.version===2?'measured':'new measurement needed'}`;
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
      el('avatarProfileStatus').textContent='Capture starts in 3 seconds. Keep your whole body in view.';
      await new Promise(resolve=>setTimeout(resolve,3000));
      el('avatarProfileStatus').textContent='Measuring across several frames. Hold your pose.';
      profile(await api('/api/avatar/capture',{view}));
    }catch(e){el('avatarProfileStatus').textContent=e.message;}
    finally{buttons.forEach(b=>b.disabled=false);}
  };
  const detail=document.querySelector('.avatar-profile');
  const preview=new MJPEGPreview(el('avatarCamera'),status=>{
    const label=el('avatarCameraStatus');
    label.hidden=status==='stopped';
    const text={connecting:'Connecting to camera…',live:'Live video',reconnecting:'Reconnecting video…'}[status]||'';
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
  function stop(refresh=true){const wasPlaying=playing;playing=false;clearTimeout(playTimer);el('replayPlay').textContent='Play';if(wasPlaying&&refresh)image();}
  function sources(){
    if(!meta||!dialog.open||!el('replaySources').open||el('replaySources').hidden)return;
    el('replaySourceHint').textContent=playing?'Pause to see the original footage for this pose.':'These left and right frames were captured at slightly different times, close to the displayed pose.';
    for(let camera=0;camera<2;camera++){
      const target=el(`replaySource${camera}`);target.hidden=playing;
      if(!playing)target.src=`/api/avatar/replay/${encodeURIComponent(sid)}/source.jpg?set=${selectedSet}&frame=${frame}&camera=${camera}&overlay=${camera===0&&meta.image_comparison&&el('replayOverlay').checked?1:0}`;
    }
  }
  el('replaySources').addEventListener('toggle',sources);
  el('replayOverlay').addEventListener('change',sources);
  async function image(){
    sources();
    if(playing&&meta&&dialog.open){
      revision++;playOrigin=meta.playbackTimes[frame];playStarted=performance.now();
      const query=new URLSearchParams({set:selectedSet,frame,yaw:el('replayYaw').value,pitch:el('replayPitch').value,zoom:el('replayZoom').value,speed:el('replaySpeed').value});
      el('replayImage').src=`/api/avatar/replay/${encodeURIComponent(sid)}/stream.mjpg?${query}`;
      if(imageURL)URL.revokeObjectURL(imageURL);imageURL=null;
      return;
    }
    revision++;if(imageBusy||!meta||!dialog.open)return;
    imageBusy=true;
    while(dialog.open&&meta&&!playing){
      const wanted=revision,id=sid,index=frame,version=selectionVersion;
      const query=new URLSearchParams({set:selectedSet,frame:index,yaw:el('replayYaw').value,pitch:el('replayPitch').value,zoom:el('replayZoom').value});
      try{
        const response=await fetch(`/api/avatar/replay/${encodeURIComponent(id)}/frame.jpg?${query}`);
        if(!response.ok)throw Error('Could not load the replay image.');
        const blob=await response.blob();
        // Always present completed frames; a slow board must not starve playback
        // just because the requested timeline advanced while a JPEG was rendering.
        if(id===sid&&version===selectionVersion&&dialog.open&&!playing){
          const next=URL.createObjectURL(blob);el('replayImage').src=next;
          if(imageURL)URL.revokeObjectURL(imageURL);imageURL=next;
        }
      }catch(e){if(version===selectionVersion){el('replayStatus').textContent=e.message;stop(false);break;}}
      if(wanted===revision)break;
    }
    imageBusy=false;
  }
  function seek(value,render=true){
    frame=Math.max(0,Math.min(meta.frames-1,Number(value)));el('replayTimeline').value=frame;
    el('replayTime').textContent=`${meta.times[frame].toFixed(1)} s`;
    const gap=frame>0&&meta.segments[frame]!==meta.segments[frame-1];
    el('replayFrameInfo').textContent=sid==='profile-preview'?`${meta.profile.personalized?'Body shape estimated from your height and front and side measurements':'Default body shape scaled to your height'} · Drag to rotate.`:`Set ${meta.sets[frame]} · ${meta.reliable[frame]?'Estimated pose':'Occlusion or uncertain pose'}${gap?' · Skipped a gap in the recording.':''}`;
    if(meta.detail_supported&&sid!=='profile-preview'){
      const labels=['Head','Left foot','Right foot'],missing=labels.filter((_,i)=>!meta.detail_supported[frame][i]);
      if(missing.length)el('replayFrameInfo').textContent+=` · ${missing.join('·')} orientation uncertain`;
    }
    if(meta.stereo_fit_landmarks&&sid!=='profile-preview'){
      const count=meta.stereo_fit_landmarks[frame];
      el('replayFrameInfo').textContent+=count>0?` · Adjusted using ${count} stereo joints`:' · Pose estimated from nearby frames';
    }else if(meta.stereo_landmarks&&sid!=='profile-preview')el('replayFrameInfo').textContent+=meta.stereo_landmarks[frame]>=6?' · Stereo depth applied':' · Insufficient depth data';
    if(meta.backend==='board_instanthmr')el('replayFrameInfo').textContent+=meta.stereo_body_supported?.[frame]?' · Pose refined using stereo observations':' · Pose estimated from video';
    if(meta.ground_supported&&sid!=='profile-preview')el('replayFrameInfo').textContent+=meta.ground_supported[frame]?(meta.floor_mode==='stereo_background_plane'?' · Floor estimated from stereo footage':' · Measured floor reference'):' · Estimated floor and position';
    if(meta.contact_supported&&sid!=='profile-preview'){
      const feet=meta.contact_supported[frame]||[], names=['Left foot','Right foot'].filter((_,i)=>feet[i]);
      if(names.length)el('replayFrameInfo').textContent+=` · ${names.length===2?'Both feet':names[0]} contact adjusted`;
      else el('replayFrameInfo').textContent+=' · Recorded foot movement retained';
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
    if(data.model_update_available){el('buildReplay').hidden=false;el('buildReplay').textContent=`Regenerate set ${selectedSet} replay`;}
    el('replayStatus').textContent=`${data.source_frames||data.frames} estimated poses${data.display_fps?' · '+data.display_fps+' fps interpolated playback':''} · ${data.profile.personalized?'Personalized body shape':'Default body shape'} · Height: ${data.profile.height_cm} cm`;
    if(data.backend==='moro_smplx_stereo')el('replayStatus').textContent=`SMPL-X · ${data.source_frames?data.source_frames+' source frames':data.frames+' replay frames'} · ${data.display_fps} fps playback · Stereo correction applied`;
    if(data.backend==='board_smplx_stereo'){
      const depth=data.stereo_summary?.direct_source_frames||0;
      el('replayStatus').textContent=`SMPL-X · ${data.source_frames} poses · ${data.display_fps} fps playback · ${depth>0?'Stereo correction':'Pose estimated from visible joints'}`;
    }
    if(data.backend==='board_instanthmr'){
      const floorLabel=data.floor_mode==='stereo_background_plane'?'floor point cloud':'estimated floor height';
      const depth=[data.stereo_body_used&&'body',data.stereo_feet_used&&'feet',data.stereo_floor_used&&floorLabel].filter(Boolean);
      const ground=depth.length?`Stereo depth used for ${depth.join('·')}`:'Stereo depth unavailable';
      el('replayStatus').textContent=`${data.source_frames?data.source_frames+' source frames':data.frames+' replay frames'} · ${data.display_fps} fps playback · ${ground}`;
      if(Number.isFinite(data.total_generation_seconds))el('replayStatus').textContent+=` · Total time including setup: ${Math.round(data.total_generation_seconds)} s`;
      else if(data.processing_scope==='complete_replay_from_recorded_images'&&Number.isFinite(data.processing_seconds))el('replayStatus').textContent+=` · Reconstruction time: ${Math.round(data.processing_seconds)} s`;
    }
    if(data.upgrade_error)el('replayStatus').textContent+=' · '+data.upgrade_error;
    el('replayNote').textContent=((data.note||'')+' '+(data.style_note||'')).replace('Orange segments indicate low confidence in the estimated pose.','The status below marks segments with limited tracking data.');
    el('replaySources').hidden=!data.visual_tracking?.archive_frames?.some(n=>n>0);
    el('replayOverlayLabel').hidden=!data.image_comparison;el('replayOverlayLegend').hidden=!data.image_comparison;
    el('replayTimeline').max=data.frames-1;
    el('replayPlay').disabled=data.frames<2;
    el('replayRep').replaceChildren(new Option('All',''));
    data.events.forEach((event,i)=>{
      if(!Number.isFinite(event.replay_time))return;
      const start=event.replay_time-(event.duration_s||0);
      const index=data.times.findIndex(t=>t>=start);
      if(index>=0)el('replayRep').add(new Option(`Set ${event.set||1} · Rep ${i+1}${event.result==='invalid'?' (not counted)':''}`,String(index)));
    });
    seek(0);
  }
  async function refresh(){
    const id=sid,version=selectionVersion;clearTimeout(pollTimer);
    try{
      const data=await api(`/api/avatar/replay/${encodeURIComponent(id)}?set=${selectedSet}`);
      if(version!==selectionVersion||id!==sid||!dialog.open)return;
      el('replayStatus').textContent=data.message+(data.state==='processing'&&Number.isFinite(data.elapsed_seconds)?` · ${Math.floor(data.elapsed_seconds/60)} min ${data.elapsed_seconds%60} s elapsed`:'');
      if(data.state==='processing'&&Number.isFinite(data.preparation?.pairs))el('replayStatus').textContent+=` · Analyzed ${data.preparation.pairs} image pairs`;
      replaceReplay=!!data.model_update_available;
      if(data.state==='ready'){ready(data);return;}
      el('buildReplay').hidden=data.state==='processing';
      el('buildReplay').textContent=id==='profile-preview'?'Generate avatar preview':`Generate 3D replay for set ${selectedSet}`;
      if(data.state==='processing')pollTimer=setTimeout(refresh,1000);
    }catch(e){if(version===selectionVersion)el('replayStatus').textContent=e.message;}
  }
  function selectSet(number){
    selectedSet=number;selectionVersion++;revision++;replaceReplay=false;
    stop(false);clearTimeout(pollTimer);meta=null;frame=0;
    el('replayViewer').hidden=true;el('buildReplay').hidden=true;
    el('replayImage').removeAttribute('src');el('replaySources').open=false;
    el('replayStatus').textContent='Loading workout records…';
    refresh();
  }
  el('replaySet').onchange=()=>selectSet(Number(el('replaySet').value));
  async function open(id){
    stop(false);clearTimeout(pollTimer);sid=id;meta=null;revision++;
    const version=++selectionVersion;
    el('replaySetLabel').hidden=true;el('replayViewer').hidden=true;el('buildReplay').hidden=true;
    if(!dialog.open)dialog.showModal();syncCamera();
    if(!id){el('replayStatus').textContent='Complete a workout first.';return;}
    if(id==='profile-preview'){selectSet(1);return;}
    el('replayStatus').textContent='Loading recorded sets…';
    try{
      const sets=await api(`/api/avatar/replay/${encodeURIComponent(id)}/sets`);
      if(version!==selectionVersion||!dialog.open)return;
      if(!sets.length){el('replayStatus').textContent='No sets were recorded for this workout.';return;}
      el('replaySet').replaceChildren(...sets.map(n=>new Option(`Set ${n}`,String(n))));
      el('replaySetLabel').hidden=false;
      selectSet(sets[0]);
    }catch(e){if(version===selectionVersion)el('replayStatus').textContent=e.message;}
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
    const version=selectionVersion;
    el('buildReplay').disabled=true;
    try{
      await api('/api/avatar/replay',{session_id:sid,set:selectedSet,replace:replaceReplay});
      if(version!==selectionVersion)return;
      stop(false);meta=null;el('replayViewer').hidden=true;el('replayImage').removeAttribute('src');refresh();
    }
    catch(e){if(version===selectionVersion)el('replayStatus').textContent=e.message;}
    finally{el('buildReplay').disabled=false;}
  };
  el('closeReplay').onclick=()=>dialog.close();
  dialog.addEventListener('close',()=>{selectionVersion++;drag=null;el('replayImage').classList.remove('dragging');stop();clearTimeout(pollTimer);revision++;meta=null;el('replayImage').removeAttribute('src');if(imageURL)URL.revokeObjectURL(imageURL);imageURL=null;syncCamera();});
  el('replayPlay').onclick=()=>{if(playing)stop();else{if(frame>=meta.frames-1)seek(0);playing=true;playOrigin=meta.playbackTimes[frame];playStarted=performance.now();el('replayPlay').textContent='Pause';image();tick();}};
  el('replaySpeed').onchange=()=>{if(playing)image();};
  el('replayImage').onerror=()=>{if(playing){stop(false);el('replayStatus').textContent='Video disconnected. Select Play to try again.';}};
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
