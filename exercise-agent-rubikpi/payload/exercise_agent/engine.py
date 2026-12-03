import copy,json,threading,time,uuid,logging
from pathlib import Path
import cv2,numpy as np
from .framing import target_frame
from .camera import CameraClient
from .stereo import StereoReplay
from .vision import Pose,Detector,EDGES,TRIPLES,angle
from .movement import Movement
from .workout import Workout,feedback,rep_feedback
from .coach import Coach,fallback,intent,KNOWLEDGE
from .avatar import record_pose
from .replay_details import ReplayDetails
from .replay_capture import ReplayCapture
from .replay_prefetch import RestReplay
from . import accelerators

log=logging.getLogger(__name__)
def box_iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap
    return overlap / max(1, union)


def workout_target(boxes, previous, frame_width):
    if not len(boxes):
        return None
    if previous is None:
        # At startup the athlete takes the central position.
        distances = [abs((b[0]+b[2])/2 - frame_width/2) / frame_width for b in boxes]
        order = sorted(range(len(boxes)), key=distances.__getitem__)
        if len(order) > 1 and distances[order[1]] - distances[order[0]] < .08:
            return None
    else:
        overlaps = [box_iou(b, previous) for b in boxes]
        order = sorted(range(len(boxes)), key=overlaps.__getitem__, reverse=True)
        if overlaps[order[0]] < .18:
            return None
        if len(order) > 1 and overlaps[order[0]] - overlaps[order[1]] < .12:
            return None
    chosen = boxes[order[0]]
    if any(box_iou(chosen, boxes[i]) > .35 for i in order[1:]):
        return None
    return chosen


class Engine:
    def __init__(self,root,autostart=True):
        self.root=Path(root);self.lock=threading.RLock();self.camera=CameraClient('http://127.0.0.1:8080/photo.jpg')
        self.stereo=StereoReplay(self.root,self.camera,autostart=autostart)
        self.camera_preview_until=0
        self.coach=Coach(root=self.root);self.mode='home';self.active=False;self.quiet=False;self.epoch=0
        self.motion=Movement('squat');self.quality='balanced';self.models={};self.model_ready=False
        self.busy=False;self.llm_error='';self.error='';self.messages=[];self.observation={};self.people=0
        self.consult_messages=[]
        try:
            saved=json.loads((self.root/'data/assistant_dialogue.json').read_text())
            self.consult_messages=[m for m in saved if isinstance(m,dict) and m.get('role') in ('user','assistant')
                and isinstance(m.get('text'),str) and len(m['text'])<=2400 and all(k in m for k in ('id','at','source'))][-40:]
        except (OSError,ValueError,TypeError):pass
        self.pose_ms=None;self.frame_at=0;self.analysis_jpeg=None;self.pose_seq=0
        self.session_id=None;self.started=None;self.archived=False;self.last_session=None
        self.last_event=None;self.detector=None;self.last_detection=0
        self.framing={};self.framing_at=0;self.framing_epoch=-1
        self.workout=None
        self.hardware=accelerators.configuration(self.root)
        self.model_names=accelerators.quality_models(self.hardware)
        self.available_qualities=list(self.model_names)
        self.replay_recording_error=False;self.last_record_at=0
        self.replay_details=ReplayDetails(self.root,self.stereo,enabled=bool(self.hardware.get('replay_wholebody')),context=self.replay_context)
        self.started_at=None
        checkpoint=self.root/'data/restart_state.json'
        if checkpoint.exists():
            try:
                saved=json.loads(checkpoint.read_text());self.mode=saved['mode'];self.quality=saved['quality'];self.quiet=saved['quiet']
                self.motion=Movement(saved['counter']['rules']['exercise'])
                for key,attr in [('count','total'),('good','good'),('invalid','invalid')]:setattr(self.motion.counter,attr,saved['counter'][key])
                self.motion.counter.events=saved.get('events',[]);self.session_id=saved.get('session_id')
                self.started=saved.get('started') or time.time()-saved.get('elapsed_s',0);self.archived=saved.get('archived',False)
                self.last_session=saved.get('last_session');self.active=saved['active'] and self.mode=='workout'
                if saved.get('workout'):
                    self.workout=Workout.restore(saved['workout'],time.monotonic())
                elif self.mode=='workout':
                    # Legacy sessions have no user-selected goals. Archive their metrics first.
                    self.save();self.mode='setup';self.active=False
                if self.mode=='workout':self.add('assistant','Let’s check your starting position again. Your rep count is saved.')
            except (KeyError,ValueError,OSError):log.exception('Could not restore workout counters')
            checkpoint.unlink(missing_ok=True)
        if self.mode=='consult':self.messages=copy.deepcopy(self.consult_messages)
        if not self.last_session:
            paths=sorted((self.root/'data/sessions').glob('*.json'),key=lambda p:p.stat().st_mtime,reverse=True)
            if paths:
                try:self.last_session=json.loads(paths[0].read_text())
                except (OSError,ValueError):pass
        if self.last_session and (self.last_session.get('feedback') or '').startswith(('완료한 반복이 없어', '총 ')):
            counter = self.last_session['counter']
            self.last_session['feedback'] = rep_feedback(counter['count'], counter['good'], counter['invalid'])
        if self.started:self.started_at=time.monotonic()-(time.time()-self.started)
        if self.quality not in self.available_qualities:self.quality='balanced'
        self.replay_capture=ReplayCapture(self.root,[self.camera,self.stereo.right],self.replay_context,
                                         enabled=self.replay_details.enabled)
        from .avatar import configured_backend
        self.replay_prefetch=RestReplay(self,enabled=self.replay_details.enabled and configured_backend(self.root)=='instanthmr')
        if self.replay_prefetch.enabled:self.replay_details.enabled=False
        if autostart:
            self.replay_prefetch.start()
            self.replay_capture.start()
            threading.Thread(target=self.camera.run,daemon=True).start()
            threading.Thread(target=self.vision_loop,daemon=True).start()
    def request_camera_preview(self, seconds=5):
        self.camera_preview_until=max(self.camera_preview_until,time.monotonic()+seconds)
        self.camera.set_poll_interval(.03)
        if self.stereo.right:self.stereo.right.set_poll_interval(.03)

    def update_camera_demand(self):
        live=self.active or self.mode in ('setup','workout') or time.monotonic()<self.camera_preview_until
        live=live or getattr(self,'camera_work_pending',lambda:False)()
        interval=.03 if live else None
        self.camera.set_poll_interval(interval)
        if self.stereo.right:self.stereo.right.set_poll_interval(interval)

    def replay_context(self):
        with self.lock:
            return {'session_id':self.session_id,'epoch':self.epoch,'active':self.active,'people':self.people,
                    'phase':self.workout.phase if self.workout else None,
                    'set':self.workout.current_set if self.workout else None,
                    'since':self.workout.counting_since if self.workout else float('inf'),
                    'started_at':self.started_at}
    def checkpoint(self):
        self.replay_prefetch.close()
        self.replay_details.wait(self.session_id,timeout=5)
        with self.lock:
            self.persist_dialogue()
            saved={k:getattr(self,k) for k in ['mode','quality','quiet','active','session_id','started','archived','last_session']}
            saved.update(counter=self.motion.counter.snapshot(),events=self.motion.counter.events)
            saved['workout']=self.workout.snapshot(time.monotonic()) if self.workout else None
            folder=self.root/'data';folder.mkdir(exist_ok=True)
            tmp=folder/'restart_state.tmp';tmp.write_text(json.dumps(saved,ensure_ascii=False));tmp.replace(folder/'restart_state.json')
    def snapshot(self):
        capture=self.replay_capture.status()
        with self.lock:
            self.tick_workout()
            data={'mode':self.mode,'active':self.active,'quiet':self.quiet,'quality':self.quality,
              'available_qualities':self.available_qualities,
              'compute':{'vision':self.hardware['vision'],'detector':getattr(self.detector,'backend',None),
                         'pose':{n:getattr(m,'backend','ONNX Runtime CPU') for n,m in self.models.items()},
                         'replay_detail':getattr(self.replay_details.model,'backend',None)},
              'replay_detail':self.replay_details.status(),
              'replay_prefetch':self.replay_prefetch.status(),
              'replay_capture':capture,
              'stereo':self.stereo.status(),
              'workout':self.workout.snapshot(time.monotonic()) if self.workout else None,
              'model_ready':self.model_ready,'model_error':self.error,'llm_busy':self.busy,'llm_error':self.llm_error,
              'assistant':{'model':getattr(self.coach,'model',None),'device':'Rubik Pi','tools':'read-only',
                           'web_search_configured':getattr(self.coach,'web_search_configured',False)},
              'messages':self.messages[-40:],'observation':self.observation,'people':self.people,'pose_ms':self.pose_ms,
              'pose_age_ms':(time.monotonic()-self.frame_at)*1000 if self.frame_at else None,
              'framing':self.framing if self.active and self.framing_epoch==self.epoch and 0<=time.monotonic()-self.framing_at<1.2 else {'status':'searching','box':None},
              'pose_seq':self.pose_seq,'last_event':self.last_event,'counter':self.motion.counter.snapshot(),
              'session_id':self.session_id,'last_session':self.last_session,
              'elapsed_s':round(time.time()-self.started) if self.started else 0,'camera':self.camera.status()}
            return copy.deepcopy(data)
    def add(self,role,text,source='rule',refs=None):
        self.messages.append({'id':uuid.uuid4().hex,'role':role,'text':text,'source':source,'at':time.time(),
                              'refs':[{'title':r['title'],'url':r['url']} for r in (refs or [])]})
        self.messages=self.messages[-60:]
    def workout_feedback(self,text):
        self.add('assistant',text)
        self.speak_workout_cue(text)
    def speak_workout_cue(self,text):
        speaker=getattr(self,'speak_workout_feedback',None)
        if speaker and not self.quiet:
            speaker(text,self.epoch,self.mode,self.workout.phase if self.workout else None)
    def persist_dialogue(self):
        if self.mode!='consult':return
        from .avatar import atomic_json
        self.consult_messages=copy.deepcopy(self.messages[-40:])
        folder=self.root/'data';folder.mkdir(exist_ok=True)
        atomic_json(folder/'assistant_dialogue.json',self.consult_messages)
    def save(self):
        if not self.session_id or self.archived:return
        summary={'id':self.session_id,'started':self.started,'ended':time.time(),'quality':self.quality,
                 'counter':self.motion.counter.snapshot(),'events':self.motion.counter.events,
                 'workout':self.workout.snapshot(time.monotonic()) if self.workout else None,
                 'feedback':feedback(self.motion.counter)}
        summary['replay_available']=(self.root/'data/poses'/f'{self.session_id}.jsonl').exists()
        summary['replay_recording_error']=self.replay_recording_error
        folder=self.root/'data/sessions';folder.mkdir(parents=True,exist_ok=True)
        tmp=folder/(self.session_id+'.tmp');tmp.write_text(json.dumps(summary,ensure_ascii=False,indent=2));tmp.replace(folder/(self.session_id+'.json'))
        self.last_session=summary;self.archived=True
    def action(self,action,data):
        with self.lock:
            if self.mode=='consult':self.persist_dialogue()
            if action=='setup':
                movement=Movement(data.get('exercise',self.motion.counter.rules.exercise))
                quality=data.get('quality',self.quality)
                if quality not in self.available_qualities:raise ValueError('Unsupported tracking mode.')
                self.save();self.epoch+=1;self.active=False;self.mode='setup';self.motion=movement
                self.quality=quality
                self.workout=None;self.observation={};self.analysis_jpeg=None;self.last_event=None;self.messages=[]
            elif action=='start':
                exercise=data.get('exercise');quality=data.get('quality','balanced')
                if quality not in self.available_qualities:raise ValueError('Unsupported tracking mode.')
                movement=Movement(exercise)
                workout=Workout(data.get('sets'),data.get('reps'),data.get('rest_seconds'))
                self.save();self.epoch+=1;self.motion=movement;self.mode='workout';self.quality=quality
                self.workout=workout
                self.active=True;self.observation={};self.last_event=None;self.analysis_jpeg=None;self.frame_at=0
                self.session_id=uuid.uuid4().hex;self.started=time.time();self.started_at=time.monotonic();self.archived=False;self.messages=[]
                self.replay_recording_error=False;self.last_record_at=0
                if self.replay_prefetch.enabled:
                    from .avatar import atomic_json
                    from .replay_observation_cache import POLICY
                    atomic_json(self.root/'data/avatars'/self.session_id/'observation-policy.json',dict(policy=POLICY,exercise=self.motion.counter.rules.exercise))
                self.workout_feedback('Turn sideways so the camera can see your whole body. Hold the starting position.')
            elif action in ('home','consult','finish'):
                self.replay_capture.capture_once()
                self.save();self.epoch+=1;self.active=False;self.mode='consult' if action=='consult' else 'home'
                if action=='finish' and self.session_id:
                    self.mode='summary'
                    self.workout_feedback('Workout finished. Your results are on the screen.')
                self.motion.missing();self.observation={};self.analysis_jpeg=None
                if action=='consult':
                    self.messages=copy.deepcopy(self.consult_messages)
                    if not self.messages:self.add('assistant','Ask me about your workout, or tell me what else you want to discuss.')
            elif action=='new_chat':
                if self.mode!='consult':raise ValueError('Open the coach chat to start a new conversation.')
                self.epoch+=1;self.messages=[];self.persist_dialogue()
                self.add('assistant','This is a new conversation. How can I help?')
            elif action in ('pause','resume'):
                if self.mode!='workout' or self.archived:raise ValueError('No workout is in progress.')
                if action=='pause':self.workout.pause(time.monotonic())
                else:self.workout.resume(time.monotonic())
                self.active=action=='resume';self.epoch+=1;self.motion.missing();self.observation={}
            elif action=='quiet':
                self.quiet=bool(data.get('value',True));self.epoch+=1
            else:raise ValueError('Unsupported action.')
        return self.snapshot()
    def chat(self,text,reply_mode='careful'):
        if reply_mode not in ('normal','careful','voice'):raise ValueError('Unsupported reply mode.')
        if not isinstance(text,str) or not text.strip() or len(text)>600:raise ValueError('Enter a question between 1 and 600 characters.')
        text=text.strip();command=intent(text) if self.mode=='workout' else None
        with self.lock:
            self.add('user',text)
            if command in ('urgent','pain','pause','quiet','speak'):
                if command in ('urgent','pain','pause') and self.mode=='workout':
                    self.workout.pause(time.monotonic());self.active=False;self.motion.missing()
                self.epoch+=1
                if command=='quiet':self.quiet=True;answer='Encouragement is off. The screen still shows your rep count and joint angles.'
                elif command=='speak':self.quiet=False;answer='Encouragement is back on.'
                elif command=='pause':answer='Workout paused. Select Resume when you are ready.'
                elif command=='urgent':answer='Stop exercising and seek help now. Chest pain, severe trouble breathing, or fainting may require emergency assistance.'
                else:answer='Stop and rest if you are in pain. If the pain is severe or persists, contact a healthcare professional.'
                self.add('assistant',answer,refs=[KNOWLEDGE[2]] if command in ('pain','urgent') else None)
                return self.snapshot()
            if self.busy:
                self.messages.pop();raise RuntimeError('The coach is still answering your previous question. Try again shortly.')
            history=[{'role':m['role'],'content':m['text'],'source':m.get('source')} for m in self.messages[:-1] if m['role'] in ('user','assistant')]
            context=dict(mode=self.mode,session_id=self.session_id,active=self.active,reasoning_enabled=reply_mode=='careful',
                voice_reply=reply_mode=='voice',
                counter=copy.deepcopy(self.motion.counter.snapshot()),
                workout=self.workout.snapshot(time.monotonic()) if self.workout else None,
                observation=copy.deepcopy(self.observation) if self.active and 0<=time.monotonic()-self.frame_at<1 else {},
                events=copy.deepcopy(self.motion.counter.events[-8:]),camera=self.camera.status(),
                stereo=self.stereo.status(),compute=copy.deepcopy(self.hardware),assistant_model=getattr(self.coach,'model',None))
            if self.mode=='consult' and self.last_session:
                context.update(session_id=self.last_session['id'],counter=copy.deepcopy(self.last_session['counter']),
                    workout=copy.deepcopy(self.last_session.get('workout')),observation={})
            self.busy=True;epoch=self.epoch;self.llm_error=''
            def generate():
                partial_id=None
                def on_chunk(text,*,speakable=False):
                    nonlocal partial_id
                    with self.lock:
                        if self.epoch!=epoch:return
                        if partial_id is None:
                            self.add('assistant','','llm');partial_id=self.messages[-1]['id']
                        for m in reversed(self.messages):
                            if m['id']==partial_id:
                                m['text']=text[:2400]
                                if speakable:m['speech_stream']=True
                                break
                try:
                    self.replay_prefetch.before_llm()
                    answer,refs=self.coach.reply(text,history,on_chunk=on_chunk,context=context)
                    with self.lock:
                        if self.epoch==epoch:
                            if partial_id is None:self.add('assistant',answer,'llm',refs)
                            else:
                                for m in self.messages:
                                    if m['id']==partial_id:
                                        m['text']=answer;m['refs']=[{'title':r['title'],'url':r['url']} for r in refs]
                            self.persist_dialogue()
                except Exception:
                    log.exception('Local LLM reply failed')
                    with self.lock:
                        if self.epoch==epoch:
                            if partial_id:self.messages=[m for m in self.messages if m['id']!=partial_id]
                            self.llm_error='The local language model did not finish the reply.'
                            self.add('assistant','The coach could not finish the reply. Please try again shortly.','error')
                finally:
                    with self.lock:self.busy=False
            threading.Thread(target=generate,daemon=True).start()
        return self.snapshot()
    def workout_transition(self,previous):
        phase=self.workout.phase
        if phase==previous:return
        self.motion.missing()
        if phase=='announcing':self.add('assistant','Starting position detected. Get ready.')
        elif phase=='countdown':self.workout_feedback('Get ready to begin.')
        elif phase=='exercising':self.workout_feedback('Go. I’m counting your reps now.')
        elif phase=='calibration':self.workout_feedback('Hold your starting position so I can see your joints.')
    def tick_workout(self,now=None):
        if self.mode!='workout' or not self.active or not self.workout:return
        previous=self.workout.phase;self.workout.tick(time.monotonic() if now is None else now)
        self.workout_transition(previous)
    def observe_workout(self,observation,at,now):
        previous=self.workout.phase
        self.workout.observe(observation,at,now,self.motion.counter.rules.up)
        self.workout_transition(previous)
    def process_movement(self,points,scores,at,now,shape,wholebody=None,sequence=None,stereo=None,packet=None,bbox=None,live_observation=None):
        counting=(self.mode=='workout' and self.active and self.workout.phase=='exercising'
                  and at>=self.workout.counting_since)
        observation,event=self.motion.process(points,scores,at,shape,counting=counting)
        if counting and self.session_id and at>self.last_record_at:
            try:
                record=dict(at=at,started=self.started,points=points,scores=scores,shape=shape,
                            set_number=self.workout.current_set,valid=observation.get('valid',False),
                            sequence=sequence,started_at=self.started_at)
                if live_observation is not None:
                    from .live_pose import record as record_live
                    record['live_observation']=record_live(live_observation,packet,self.epoch)
                if stereo is None and self.replay_prefetch.enabled and self.stereo.geometry:
                    stereo=dict(available=False,calibration_id=self.stereo.geometry.identifier,
                                floor_id=self.stereo.floor['id'] if self.stereo.floor else None,
                                reason='deferred_until_rest')
                if not record_pose(self.root,self.session_id,**record,wholebody=wholebody,stereo=stereo):
                    self.replay_recording_error=True
                elif self.workout.current_set==1 and packet is not None and bbox is not None:
                    self.replay_details.submit(self.session_id,packet,bbox,self.detector,record)
            except OSError:
                self.replay_recording_error=True;log.exception('Pose recording failed')
            self.last_record_at=at
        if event:event['replay_time']=round(time.time()-self.started-(time.monotonic()-at),4) if self.started else None
        if self.mode=='workout' and self.active:self.observe_workout(observation,at,now)
        return observation,event
    def on_event(self,event):
        if not self.workout or self.workout.phase!='exercising' or not self.active:return
        self.last_event=event
        now=time.monotonic()
        event['set']=self.workout.current_set
        if event['result']!='invalid':
            if self.workout.set_count+1>=self.workout.reps:self.replay_capture.capture_once()
            finished=self.workout.rep(now)
            if finished:
                self.epoch+=1;self.motion.missing()
                set_complete=f'{self.workout.set_count}. Set {self.workout.completed_sets} complete. '
                if self.workout.phase=='complete':
                    self.active=False;self.mode='summary';self.save()
                    self.workout_feedback(set_complete+'Workout complete. Well done!')
                    self.add('assistant',self.last_session['feedback'])
                else:self.workout_feedback(set_complete+f'Rest for {self.workout.rest_seconds} seconds.')
                return
        else:
            self.workout_feedback(fallback(event));return
        count=f'{self.workout.set_count}.'
        if not self.quiet and event['count']%5==0:
            self.add('assistant',fallback(event))
        self.speak_workout_cue(count)
    def vision_loop(self):
        boxes=[];previous_box=None;target=None;tracked_session=None;last_det=0;last_seq=-1;seen_epoch=-1;last_publish=0
        while True:
            live_gate=None
            try:
                with self.lock:
                    self.tick_workout();self.update_camera_demand();active=self.active;epoch=self.epoch;quality=self.quality;session=self.session_id
                if not active:time.sleep(.15);continue
                if self.replay_prefetch.resting():time.sleep(.02);continue
                live_gate=self.replay_prefetch.live_gate()
                if live_gate is False:time.sleep(.02);continue
                if self.detector is None:self.detector=accelerators.detector(self.root,self.hardware)
                name=self.model_names[quality]
                if name not in self.models:
                    # One pose network at a time keeps the LLM's memory budget stable.
                    for old in self.models.values():
                        if hasattr(old,'close'):old.close()
                    self.models.clear();self.models[name]=accelerators.pose(self.root,name,self.hardware)
                with self.lock:self.model_ready=True
                if epoch!=seen_epoch:last_det=0;boxes=[];target=None;seen_epoch=epoch
                if session!=tracked_session:previous_box=None;tracked_session=session
                frame,at,seq,error=self.camera.read();now=time.monotonic()
                if frame is None or error or now-at>1.5:
                    with self.lock:
                        if epoch!=self.epoch or not self.active:continue
                        self.motion.missing();self.observation={'valid':False,'message':'Waiting for a fresh camera frame.'};self.analysis_jpeg=None
                        self.observe_workout(self.observation,now,now)
                    time.sleep(.1);continue
                if seq==last_seq:time.sleep(.02);continue
                last_seq=seq
                if now-last_det>.6:
                    boxes=self.detector(frame);last_det=now
                    target=workout_target(boxes,previous_box,frame.shape[1])
                    if target is not None:previous_box=tuple(target[:4])
                if target is None:
                    with self.lock:
                        if epoch!=self.epoch:continue
                        self.people=len(boxes);self.motion.missing();self.analysis_jpeg=None
                        self.framing=target_frame(boxes,frame.shape);self.framing_at=at;self.framing_epoch=epoch
                        if not len(boxes):message='Step into view so your whole body is visible.'
                        elif previous_box is None:message='Move to the center and leave some space between you and the other person.'
                        else:message='Return to your tracked position and leave space between you and the other person.'
                        self.observation={'valid':False,'message':message}
                        self.observe_workout(self.observation,now,now)
                    time.sleep(.05);continue
                packet=self.camera.packet(seq)
                points,scores,ms=self.models[name](frame,target[:4])
                finished=time.monotonic()
                with self.lock:
                    if epoch!=self.epoch or not self.active:continue
                    self.people=len(boxes);self.pose_ms=round(ms,1);self.error=''
                    self.framing=target_frame([target],frame.shape,points,scores)
                    self.framing_at=at;self.framing_epoch=epoch
                    # Results older than one second cannot safely represent a current rep.
                    if finished-at>1.0:
                        self.motion.missing();self.observation={'valid':False,'message':'Joint tracking is delayed. Hold the starting position for a moment.'}
                        self.observe_workout(self.observation,at,finished);continue
                    observation,event=self.process_movement(points,scores,at,finished,frame.shape,sequence=seq,packet=packet,bbox=target[:4],
                        live_observation=getattr(self.models[name],'last_replay',None))
                    observation['angle_quality']=getattr(self.models[name],'last_quality',{})
                    observation['angle_space']='camera_2d_projection'
                    observation['all_angles']={k:round(v,1) for k,t in TRIPLES.items()
                        if np.min(scores[list(t)])>=.35 and (v:=angle(*points[list(t)])) is not None}
                    observation['fps']=round(1/max(.001,finished-last_publish),1) if last_publish else None;last_publish=finished
                    self.observation=observation;self.frame_at=at;self.pose_seq+=1
                    canvas=frame.copy();shown=np.array(observation.get('points',points))
                    for a,b in EDGES:
                        if min(scores[a],scores[b])>=.35:cv2.line(canvas,tuple(shown[a].astype(int)),tuple(shown[b].astype(int)),(120,235,70),3,cv2.LINE_AA)
                    for j,p in enumerate(shown):
                        if scores[j]>=.35:cv2.circle(canvas,tuple(p.astype(int)),5,(255,250,240),-1,cv2.LINE_AA)
                    label=f'{self.motion.counter.total} reps | {observation.get("angle","--")} deg'
                    cv2.putText(canvas,label,(20,45),cv2.FONT_HERSHEY_SIMPLEX,1,(20,20,20),5,cv2.LINE_AA)
                    cv2.putText(canvas,label,(20,45),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2,cv2.LINE_AA)
                    self.analysis_jpeg=cv2.imencode('.jpg',canvas,[cv2.IMWRITE_JPEG_QUALITY,80])[1].tobytes()
                    if event:self.on_event(event)
            except Exception as exc:
                log.exception('Vision loop error')
                with self.lock:
                    self.motion.missing();self.error=str(exc);self.observation={'valid':False,'message':'Reconnecting joint tracking.'}
                time.sleep(1)
            finally:
                if live_gate:live_gate.close()
