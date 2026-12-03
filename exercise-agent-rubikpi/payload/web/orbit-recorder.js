'use strict';
(() => {
  if(new URLSearchParams(location.search).get('capture')!=='1')return;
  const el=id=>document.getElementById(id),img=el('replayImage');
  const controls=document.createElement('p'),start=document.createElement('button'),stop=document.createElement('button'),link=document.createElement('a');
  start.textContent='Start screen recording';stop.textContent='Stop recording';stop.disabled=true;
  start.className=stop.className='secondary';link.textContent='Save recording';link.hidden=true;
  controls.append(start,' ',stop,' ',link);el('replayStatus').after(controls);
  const canvas=document.createElement('canvas');canvas.width=720;canvas.height=1024;
  const ctx=canvas.getContext('2d');let recorder=null,parts=[],active=false,started=0,point=null,gestureUntil=0;
  img.addEventListener('pointerdown',e=>{point={id:e.pointerId,x:e.clientX,y:e.clientY,sx:e.clientX,sy:e.clientY};gestureUntil=performance.now()+1600;});
  img.addEventListener('pointermove',e=>{if(point&&point.id===e.pointerId){point.x=e.clientX;point.y=e.clientY;gestureUntil=performance.now()+1600;}});
  img.addEventListener('pointerup',()=>{gestureUntil=performance.now()+1600;});
  function draw(){
    if(!active)return;
    ctx.fillStyle='#f7f8f3';ctx.fillRect(0,0,720,1024);
    ctx.fillStyle='#263224';ctx.font='bold 32px sans-serif';ctx.fillText('See your movement from another angle',28,57);
    ctx.font='20px sans-serif';ctx.fillStyle='#596453';ctx.fillText('Workout replay · Playback and view controls',28,94);
    const x=24,y=130,w=672,h=504;
    if(img.complete&&img.naturalWidth){try{ctx.drawImage(img,x,y,w,h);}catch{}}
    if(point&&performance.now()<gestureUntil){
      const box=img.getBoundingClientRect(),px=x+(point.x-box.left)/box.width*w,py=y+(point.y-box.top)/box.height*h;
      const sx=x+(point.sx-box.left)/box.width*w,sy=y+(point.sy-box.top)/box.height*h;
      ctx.strokeStyle='#e5a135';ctx.lineWidth=4;ctx.beginPath();ctx.moveTo(sx,sy);ctx.lineTo(px,py);ctx.stroke();
      ctx.beginPath();ctx.arc(px,py,15,0,Math.PI*2);ctx.stroke();
    }
    ctx.fillStyle='#263224';ctx.font='bold 24px sans-serif';
    ctx.fillText(el('replayPlay').textContent==='Pause'?'Playing workout':'Paused · Adjust view',28,683);
    ctx.font='22px sans-serif';ctx.fillText('Workout time: '+el('replayTime').textContent,28,725);
    const progress=Number(el('replayTimeline').value)/Math.max(1,Number(el('replayTimeline').max));
    ctx.fillStyle='#d9dfd2';ctx.fillRect(28,750,664,8);ctx.fillStyle='#53793d';ctx.fillRect(28,750,664*progress,8);
    ctx.fillStyle='#596453';ctx.font='21px sans-serif';
    ctx.fillText('Horizontal: '+el('replayYaw').value+'°  ·  Vertical: '+el('replayPitch').value+'°  ·  '+el('replayZoom').value+'×',28,808);
    ctx.fillText('Drag down to view from above',28,861);
    ctx.fillText('Drag right to see your left side',28,899);
    ctx.font='18px sans-serif';ctx.fillText('Hidden joints and hand positions are estimated.',28,963);
    ctx.fillStyle='#9a3934';ctx.fillText('REC  '+((performance.now()-started)/1000).toFixed(1)+'s',560,94);
    requestAnimationFrame(draw);
  }
  start.onclick=()=>{
    parts=[];active=true;started=performance.now();link.hidden=true;start.disabled=true;stop.disabled=false;
    const stream=canvas.captureStream(20);
    recorder=new MediaRecorder(stream,{mimeType:'video/webm;codecs=vp8',videoBitsPerSecond:3000000});
    recorder.ondataavailable=e=>{if(e.data.size)parts.push(e.data);};
    recorder.onstop=()=>{link.href=URL.createObjectURL(new Blob(parts,{type:'video/webm'}));link.download='exercise-orbit-capture.webm';link.hidden=false;stream.getTracks().forEach(t=>t.stop());};
    recorder.start(1000);draw();
  };
  stop.onclick=()=>{active=false;recorder.stop();start.disabled=false;stop.disabled=true;};
})();
