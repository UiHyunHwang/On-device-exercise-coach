'use strict';
// Normalized coordinates use the same crop fraction on both axes: no stretching.
class AutoFramer {
  constructor(){this.reset();}
  reset(){this.x=.5;this.y=.5;this.size=1;this.at=null;this.stableAt=null;this.target=null;}
  update(box,now){
    const dt=this.at===null?0:Math.min(.2,Math.max(0,(now-this.at)/1000));this.at=now;
    const valid=Array.isArray(box)&&box.length===4&&box.every(Number.isFinite)&&
      box[0]>=0&&box[1]>=0&&box[2]<=1&&box[3]<=1&&box[2]>box[0]&&box[3]>box[1];
    if(!valid){
      // Lost/ambiguous tracking must expose the full frame immediately.
      this.x=.5;this.y=.5;this.size=1;this.stableAt=null;this.target=null;
      return {x:0,y:0,zoom:1};
    }
    const clamp=(v,lo,hi)=>Math.max(lo,Math.min(hi,v));
    const desiredSize=clamp(Math.max(box[2]-box[0],box[3]-box[1])*1.4,.5,1);
    const desiredX=clamp((box[0]+box[2])/2,desiredSize/2,1-desiredSize/2);
    const desiredY=clamp((box[1]+box[3])/2,desiredSize/2,1-desiredSize/2);
    if(this.stableAt===null)this.stableAt=now;
    // Hold a stable target through small detector jitter; avoid rep-by-rep zoom pumping.
    if(!this.target||Math.abs(desiredSize-this.target.size)>.06||
       Math.abs(desiredX-this.target.x)>.025||Math.abs(desiredY-this.target.y)>.025){
      this.target={x:desiredX,y:desiredY,size:desiredSize};
    }
    const zoomOut=this.target.size>this.size;
    if(now-this.stableAt>=800||zoomOut){
      const a=1-Math.exp(-dt/(zoomOut?.12:2.0));
      this.size+=(this.target.size-this.size)*a;
      const pan=1-Math.exp(-dt/.35);
      this.x+=(this.target.x-this.x)*pan;this.y+=(this.target.y-this.y)*pan;
    }
    // Expand immediately if motion would leave the current crop. Never clip a known box.
    this.size=Math.min(1,Math.max(this.size,2*Math.max(this.x-box[0],box[2]-this.x,this.y-box[1],box[3]-this.y)+.04));
    this.x=clamp(this.x,this.size/2,1-this.size/2);
    this.y=clamp(this.y,this.size/2,1-this.size/2);
    return {x:this.x-this.size/2,y:this.y-this.size/2,zoom:1/this.size};
  }
}
