/* =====================================================================
   BEWEGINGEN HERKENNEN - gedeeld door het spel en de bewegingstest
   Voeten hoeven niet in beeld: hoofd tot heupen is genoeg.
   Alle grenzen zijn een deel van iemands eigen lengte. Die schatten we
   uit de afstand tussen schouders en heupen. Zo werkt het hetzelfde voor
   groot en klein, en voor dichtbij en ver weg.
   ===================================================================== */
const CDN='https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/';
const MODEL='https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
const clamp=(v,a,z)=>Math.max(a,Math.min(z,v));

export const LIM={opzij:.16,terug:.09,sprong:.055,sprongHoog:.085,snel:.3,buk:.13,bukUit:.075};
const ROMP=.29; /* schouders tot heupen is ongeveer 29% van je lengte */

export function read(p,ar){ /* ar = breedte/hoogte van het beeld */
  const ok=(...i)=>i.every(k=>p[k]&&(p[k].visibility??1)>.5);
  if(!ok(11,12))return null;
  const m=(a,b,k)=>(p[a][k]+p[b][k])/2,hips=ok(23,24)&&m(23,24,'y')<1.02;
  return{ar,sx:m(11,12,'x')*ar,sy:m(11,12,'y'),hx:m(23,24,'x')*ar,hy:m(23,24,'y'),hips,
    arms:ok(15,16)&&p[15].y<p[0].y-.02&&p[16].y<p[0].y-.02};
}

export class Mover{
  constructor(cb){this.cb=cb;this.reset()}
  reset(){this.base=null;this.buf=[];this.f=null;this.lane=1;this.air=false;this.low=false;this.landT=-9;this.last=0;this.gone=0;this.msg=''}
  /* stilstaan: meet lengte en midden. Geeft voortgang 0..1, met uitleg in this.msg */
  calibrate(r,t){
    const nee=m=>{this.msg=m;this.buf=[];return 0};
    if(!r)return nee('Ga voor de camera staan');
    if(!r.hips)return nee('Stap iets naar achteren: ik wil je heupen kunnen zien');
    const H=(r.hy-r.sy)/ROMP,rand=r.ar/2-Math.abs(r.sx-r.ar/2);
    if(H<.3)return nee('Kom iets dichterbij');
    if(r.sy-.2*H<0)return nee('Stap iets naar achteren: er is geen ruimte om te springen');
    if(Math.abs(r.sx-r.ar/2)>r.ar*.2)return nee(r.sx>r.ar/2?'Stap iets naar rechts':'Stap iets naar links');
    if((LIM.opzij+.08)*H>rand)return nee('Stap iets naar achteren: er is geen ruimte opzij');
    this.buf.push({...r,t});while(t-this.buf[0].t>1.6)this.buf.shift();
    const b=this.buf,sp=k=>Math.max(...b.map(o=>o[k]))-Math.min(...b.map(o=>o[k]));
    if(sp('sx')>H*.09||sp('sy')>H*.06){this.buf=b.slice(-3);this.msg='Sta even stil';return .05}
    const dur=t-b[0].t;
    if(dur>=1.45&&b.length>6){const md=k=>b.map(o=>o[k]).sort((p,q)=>p-q)[b.length>>1];
      this.base={sx:md('sx'),sy:md('sy'),hx:md('hx'),hy:md('hy'),H:(md('hy')-md('sy'))/ROMP};
      this.f=null;this.lane=1;this.air=this.low=false;this.gone=0;this.msg='';return 1}
    const q=clamp(dur/1.45,.05,.99);this.msg=q>.06?'Blijf stilstaan… '+Math.round(q*100)+'%':'Sta even stil';return q;
  }
  update(r,t){
    const B=this.base;if(!B)return;
    if(!r){if(!this.gone)this.gone=t;return}
    const back=this.gone&&t-this.gone>.4;this.gone=0;
    const dt=clamp(t-this.last,.001,.25);this.last=t;
    if(!this.f||back){this.f={sx:r.sx,sy:r.sy,hx:r.hx,hy:r.hy,v:0};return}
    const f=this.f,k=1-Math.exp(-dt/.035),o=f.sy;
    f.sx+=(r.sx-f.sx)*k;f.sy+=(r.sy-f.sy)*k;
    if(r.hips){f.hx+=(r.hx-f.hx)*k;f.hy+=(r.hy-f.hy)*k}
    f.v=f.v*.4+((o-f.sy)/dt/B.H)*.6;
    /* opzij: van de speler uit gezien. In het ruwe camerabeeld staat links rechts. */
    const ds=(f.sx-B.sx)/B.H,dx=r.hips?(ds+(f.hx-B.hx)/B.H)/2:ds,ups=(B.sy-f.sy)/B.H,up=r.hips?(B.hy-f.hy)/B.H:ups;
    let n=this.lane;
    if(dx>LIM.opzij)n=0;else if(dx<-LIM.opzij)n=2;else if(Math.abs(dx)<LIM.terug)n=1;
    if(n!==this.lane){this.lane=n;this.cb('LMR'[n],t)}
    /* springen: heupen én schouders gaan samen omhoog */
    if(!this.air&&!this.low&&up>LIM.sprong*.8&&ups>LIM.sprong&&(f.v>LIM.snel||ups>LIM.sprongHoog)){this.air=true;this.airT=t;this.cb('U',t)}
    else if(this.air&&(ups<.03||t-this.airT>1.2)){this.air=false;this.landT=t}
    /* bukken: schouders zakken, vooroverbuigen telt dus ook */
    if(!this.low&&!this.air&&-ups>LIM.buk&&t-this.landT>.3){this.low=true;this.cb('D',t)}
    else if(this.low&&-ups<LIM.bukUit)this.low=false;
    /* loop je langzaam naar voren of achteren, dan schuift de nulstand mee */
    if(!this.air&&!this.low&&Math.abs(up)<.05&&Math.abs(ups)<.05){const s=1-Math.exp(-dt/3);B.sy+=(f.sy-B.sy)*s;
      if(r.hips){B.hy+=(f.hy-B.hy)*s;const H=(f.hy-f.sy)/ROMP;if(H>B.H*.75&&H<B.H*1.35)B.H+=(H-B.H)*s*.5}}
  }
}

/* ---------- camera en herkenningsmodel ---------- */
const BONES=[[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28]];
export class Camera{
  constructor(video,onFrame){this.v=video;this.onFrame=onFrame;this.lm=null;this.on=false;this.last=-1;this.p=null}
  /* geeft null als het lukt, anders een uitleg voor de speler */
  async start(stap=()=>{}){
    const md=navigator.mediaDevices,v=this.v;
    if(!md||!md.getUserMedia)return 'De camera werkt alleen als deze pagina online staat. Open hem via de link van GitHub.';
    stap('Camera starten…');
    try{if(!v.srcObject)v.srcObject=await md.getUserMedia({audio:false,video:{facingMode:'user',width:{ideal:640},height:{ideal:480},frameRate:{ideal:30}}});await v.play()}
    catch(e){return e.name==='NotAllowedError'?'Je hebt geen toestemming gegeven voor de camera. Zet die aan in je browser en probeer het opnieuw.':'De camera start niet. Sluit andere apps die de camera gebruiken en probeer het opnieuw.'}
    stap('Herkenning laden. Dat duurt de eerste keer even…');
    try{if(!this.lm){const M=await import(CDN+'vision_bundle.mjs'),fs=await M.FilesetResolver.forVisionTasks(CDN+'wasm');
      const mk=d=>M.PoseLandmarker.createFromOptions(fs,{baseOptions:{modelAssetPath:MODEL,delegate:d},runningMode:'VIDEO',numPoses:1});
      try{this.lm=await mk('GPU')}catch(e){this.lm=await mk('CPU')}}
    }catch(e){console.error(e);this.stop();return 'De herkenning kon niet laden. Controleer je internet en probeer het opnieuw.'}
    if(!v.srcObject)return 'De camera is gestopt.'; /* intussen op terug gedrukt */
    if(!this.on){this.on=true;const loop=()=>{if(!this.on)return;requestAnimationFrame(loop);this.frame()};requestAnimationFrame(loop)}
    return null;
  }
  frame(){
    const v=this.v;if(v.readyState<2||v.currentTime===this.last)return;this.last=v.currentTime;
    let p=null;try{const r=this.lm.detectForVideo(v,performance.now());p=r.landmarks&&r.landmarks[0]||null}catch(e){console.error(e)}
    this.p=p;this.onFrame(p?read(p,v.videoWidth/v.videoHeight):null,performance.now()/1000);
  }
  stop(){this.on=false;const s=this.v.srcObject;if(s)s.getTracks().forEach(t=>t.stop());this.v.srcObject=null;this.p=null}
  draw(cv,mover,banen=true){
    const v=this.v,g=cv.getContext('2d'),W=cv.clientWidth,H=cv.clientHeight,d=Math.min(devicePixelRatio||1,1.5);if(!W||!v.videoWidth)return;
    if(cv.width!==Math.round(W*d)||cv.height!==Math.round(H*d)){cv.width=Math.round(W*d);cv.height=Math.round(H*d)}
    g.setTransform(d,0,0,d,0,0);g.fillStyle='#0b1f40';g.fillRect(0,0,W,H);
    const s=Math.min(W/v.videoWidth,H/v.videoHeight),w=v.videoWidth*s,h=v.videoHeight*s,p=this.p,B=mover.base;
    g.save();g.translate((W-w)/2+w,(H-h)/2);g.scale(-1,1);g.beginPath();g.rect(0,0,w,h);g.clip();g.drawImage(v,0,0,w,h);
    g.fillStyle='rgba(11,31,64,.28)';g.fillRect(0,0,w,h);
    if(B&&banen){const c=B.sx*h,o=LIM.opzij*B.H*h;g.fillStyle='rgba(255,197,61,.26)';
      if(mover.lane===0)g.fillRect(c+o,0,w-c-o,h);else if(mover.lane===2)g.fillRect(0,0,c-o,h);else g.fillRect(c-o,0,o*2,h);
      g.strokeStyle='rgba(217,239,255,.7)';g.lineWidth=Math.max(1.5,h*.005);for(const q of [c-o,c+o]){g.beginPath();g.moveTo(q,0);g.lineTo(q,h);g.stroke()}}
    if(p){g.strokeStyle=mover.air?'#ffa54a':mover.low?'#7fc0ff':'#3ddc97';g.lineWidth=Math.max(3,h*.01);g.lineCap='round';
      for(const [a,b] of BONES){if((p[a].visibility??1)<.4||(p[b].visibility??1)<.4)continue;g.beginPath();g.moveTo(p[a].x*w,p[a].y*h);g.lineTo(p[b].x*w,p[b].y*h);g.stroke()}
      g.beginPath();g.arc(p[0].x*w,p[0].y*h,h*.03,0,7);g.stroke()}
    g.restore();
  }
}

/* ---------- speler volgen tijdens het spel ----------
   zoek  = wachten tot iemand goed staat en stilstaat, dan ready()
   speel = bewegingen doorgeven; is de speler weg, dan lost()
   klaar = wachten op twee armen omhoog, daarna weer zoek
   stil  = niets doen */
export class Volger{
  constructor(video,h){this.h=h;this.phase='stil';this.arms=0;this.canvas=null;this.said='';
    this.mover=new Mover(m=>{if(this.phase==='speel')h.move(m)});
    this.cam=new Camera(video,(r,t)=>{this.tick(r,t);if(this.canvas)this.cam.draw(this.canvas,this.mover,this.phase==='speel')})}
  set(p){if(p===this.phase)return;this.phase=p;this.arms=0;this.said='';if(p==='zoek')this.mover.reset()}
  say(m){if(m!==this.said){this.said=m;this.h.status(m)}}
  tick(r,t){
    const m=this.mover;
    if(this.phase==='zoek'){const q=m.calibrate(r,t);this.say(m.msg);if(q>=1){this.set('speel');this.h.ready()}}
    else if(this.phase==='speel'){m.update(r,t);if(m.gone&&t-m.gone>1.5){this.set('zoek');this.h.lost()}}
    else if(this.phase==='klaar'){if(r&&r.arms){if(!this.arms)this.arms=t;if(t-this.arms>.9){this.set('zoek');if(this.h.again)this.h.again()}}else this.arms=0}
  }
}
