'use strict';
// HTTP chunks may split headers/JPEGs anywhere or contain several frames.
class MJPEGDecoder {
  constructor(){this.buffer=new Uint8Array(0);this.decoder=new TextDecoder();}
  push(chunk){
    const data=new Uint8Array(this.buffer.length+chunk.length);
    data.set(this.buffer);data.set(chunk,this.buffer.length);
    let offset=0;const frames=[];
    while(offset<data.length){
      let end=-1;
      for(let i=offset;i+3<data.length;i++){
        if(data[i]===13&&data[i+1]===10&&data[i+2]===13&&data[i+3]===10){end=i;break;}
      }
      if(end<0)break;
      const header=this.decoder.decode(data.subarray(offset,end));
      const length=Number(/Content-Length:\s*(\d+)/i.exec(header)?.[1]);
      if(!header.includes('--frame')||!Number.isInteger(length)||length<1||length>4*1024*1024)throw Error('Invalid video frame');
      const start=end+4;
      if(data.length<start+length)break;
      frames.push({jpeg:data.slice(start,start+length),
        source:/X-Frame-Source:\s*(\w+)/i.exec(header)?.[1]||'live',
        sequence:/X-Frame-Sequence:\s*(\d+)/i.exec(header)?.[1]||'',
        ageMs:Number(/X-Frame-Age-Ms:\s*([\d.]+)/i.exec(header)?.[1])});
      offset=start+length;
    }
    this.buffer=data.slice(offset);
    if(this.buffer.length>4*1024*1024+4096)throw Error('Video buffer exceeded limit');
    return frames;
  }
}

// Keep reading while an image decodes. Only one pending frame is retained, so
// a slow display catches up to the live camera instead of replaying a queue.
class MJPEGPreview {
  constructor(image,onStatus=()=>{}){
    this.image=image;this.onStatus=onStatus;this.connection=null;
    this.url=null;this.retry=null;this.objectURL=null;this.frames=0;
  }
  start(url){
    if(this.url===url)return;
    this.stop();this.url=url;this.connect();
  }
  clearImage(){
    this.image.hidden=true;this.image.removeAttribute('src');
    if(this.objectURL)URL.revokeObjectURL(this.objectURL);
    this.objectURL=null;
  }
  stop(){
    this.url=null;clearTimeout(this.retry);this.retry=null;
    const old=this.connection;this.connection=null;
    if(old){old.pending=null;old.controller.abort();}
    this.clearImage();this.onStatus('stopped');
  }
  alive(connection){return this.connection===connection&&!connection.controller.signal.aborted;}
  async present(connection){
    connection.painting=true;
    try{
      while(this.alive(connection)&&connection.pending){
        const frame=connection.pending;connection.pending=null;
        const url=URL.createObjectURL(new Blob([frame.jpeg],{type:'image/jpeg'}));
        try{
          const decoded=new Image();decoded.src=url;await decoded.decode();
          if(!this.alive(connection))break;
          // A browser suspension/slow decode must not expose an old frame.
          if(performance.now()-frame.receivedAt>1000)continue;
          const previous=this.objectURL;this.objectURL=url;
          this.image.src=url;this.image.hidden=false;
          if(previous)URL.revokeObjectURL(previous);
          this.image.dataset.frames=String(++this.frames);
          this.image.dataset.sequence=frame.sequence;
          this.image.dataset.serverAgeMs=String(frame.ageMs);
          this.image.dataset.decodeMs=(performance.now()-frame.receivedAt).toFixed(1);
          connection.shown++;
          const elapsed=performance.now()-connection.intervalStart;
          if(elapsed>=1000){
            this.image.dataset.displayFps=(connection.shown*1000/elapsed).toFixed(1);
            connection.shown=0;connection.intervalStart=performance.now();
          }
          this.onStatus('live');
        }finally{if(url!==this.objectURL)URL.revokeObjectURL(url);}
      }
    }catch(e){if(this.alive(connection))connection.controller.abort();}
    finally{connection.painting=false;}
  }
  async connect(){
    if(!this.url||this.connection)return;
    const connection={controller:new AbortController(),pending:null,painting:false,shown:0,intervalStart:performance.now()};
    this.connection=connection;this.onStatus('connecting');
    let reader,watchdog;
    const arm=()=>{clearTimeout(watchdog);watchdog=setTimeout(()=>connection.controller.abort(),3000);};
    try{
      arm();
      const response=await fetch(this.url,{signal:connection.controller.signal,cache:'no-store'});
      if(!response.ok||!response.body)throw Error('Video connection failed');
      reader=response.body.getReader();const decoder=new MJPEGDecoder();
      while(this.alive(connection)){
        const {done,value}=await reader.read();if(done)break;
        const batch=decoder.push(value);if(!batch.length)continue;
        arm();
        if(!this.alive(connection))break;
        connection.pending={...batch[batch.length-1],receivedAt:performance.now()};
        if(!connection.painting)this.present(connection);
      }
    }catch(e){/* Retry while this preview is visible. */}
    finally{
      clearTimeout(watchdog);connection.pending=null;connection.controller.abort();
      if(reader){try{await reader.cancel();}catch(e){}}
      if(this.connection===connection){
        this.connection=null;this.clearImage();this.onStatus('reconnecting');
        this.retry=setTimeout(()=>this.connect(),500);
      }
    }
  }
}
