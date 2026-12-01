import copy,json,threading,time,uuid,logging
from pathlib import Path
import cv2,numpy as np
from .framing import target_frame
from .camera import CameraClient
from .stereo import StereoReplay
from .vision import Pose,Detector,EDGES,TRIPLES,angle
from .movement import Movement
from .workout import Workout,feedback
from .coach import Coach,fallback,intent,KNOWLEDGE
from .avatar import record_pose
from .replay_details import ReplayDetails
from .replay_capture import ReplayCapture
from .replay_prefetch import RestReplay
from . import accelerators

log=logging.getLogger(__name__)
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
        self.pose_ms=None;self.frame_at=0;self.analysis_jpeg=None;self.pose_seq=0;self.last_coach=0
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
                if self.mode=='workout':self.add('assistant','준비 자세부터 다시 확인할게요. 기록된 횟수는 유지됩니다.')
            except (KeyError,ValueError,OSError):log.exception('Could not restore workout counters')
            checkpoint.unlink(missing_ok=True)
        if self.mode=='consult':self.messages=copy.deepcopy(self.consult_messages)
        if not self.last_session:
            paths=sorted((self.root/'data/sessions').glob('*.json'),key=lambda p:p.stat().st_mtime,reverse=True)
            if paths:
                try:self.last_session=json.loads(paths[0].read_text())
                except (OSError,ValueError):pass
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
        interval=.03 if live else .5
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
                if quality not in self.available_qualities:raise ValueError('지원하지 않는 분석 설정입니다.')
                self.save();self.epoch+=1;self.active=False;self.mode='setup';self.motion=movement
                self.quality=quality
                self.workout=None;self.observation={};self.analysis_jpeg=None;self.last_event=None;self.messages=[]
            elif action=='start':
                exercise=data.get('exercise');quality=data.get('quality','balanced')
                if quality not in self.available_qualities:raise ValueError('지원하지 않는 분석 설정입니다.')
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
                self.add('assistant','카메라를 고정한 채 몸을 돌려 측면 전신이 나오게 해 주세요. 먼저 팔이나 다리를 편 준비 자세를 보여 주세요.')
            elif action in ('home','consult','finish'):
                self.replay_capture.capture_once()
                self.save();self.epoch+=1;self.active=False;self.mode='consult' if action=='consult' else 'home'
                if action=='finish' and self.session_id:self.mode='summary'
                self.motion.missing();self.observation={};self.analysis_jpeg=None
                if action=='consult':
                    self.messages=copy.deepcopy(self.consult_messages)
                    if not self.messages:self.add('assistant','궁금한 주제로 편하게 이야기해 주세요. 공부·코딩·일상 질문과 운동 기록을 함께 살펴볼 수 있어요.')
            elif action=='new_chat':
                if self.mode!='consult':raise ValueError('대화 화면에서 새 대화를 시작해 주세요.')
                self.epoch+=1;self.messages=[];self.persist_dialogue()
                self.add('assistant','새 대화를 시작했어요. 무엇을 도와드릴까요?')
            elif action in ('pause','resume'):
                if self.mode!='workout' or self.archived:raise ValueError('진행 중인 운동이 없습니다.')
                if action=='pause':self.workout.pause(time.monotonic())
                else:self.workout.resume(time.monotonic())
                self.active=action=='resume';self.epoch+=1;self.motion.missing();self.observation={}
            elif action=='quiet':
                self.quiet=bool(data.get('value',True));self.epoch+=1
            else:raise ValueError('지원하지 않는 동작입니다.')
        return self.snapshot()
    def chat(self,text,reply_mode='careful'):
        if reply_mode not in ('normal','careful'):raise ValueError('지원하지 않는 답변 방식입니다.')
        if not isinstance(text,str) or not text.strip() or len(text)>600:raise ValueError('질문은 1~600자로 입력해 주세요.')
        text=text.strip();command=intent(text) if self.mode=='workout' else None
        with self.lock:
            self.add('user',text)
            if command in ('urgent','pain','pause','quiet','speak'):
                if command in ('urgent','pain','pause') and self.mode=='workout':
                    self.workout.pause(time.monotonic());self.active=False;self.motion.missing()
                self.epoch+=1
                if command=='quiet':self.quiet=True;answer='자동 응원을 껐어요. 횟수와 각도는 계속 화면에 표시할게요.'
                elif command=='speak':self.quiet=False;answer='자동 응원을 다시 켰어요.'
                elif command=='pause':answer='운동을 일시정지했어요. 준비되면 다시 시작 버튼을 눌러 주세요.'
                elif command=='urgent':answer='지금 이런 증상이 있다면 운동을 멈추고 즉시 도움을 요청하세요. 가슴 통증·심한 호흡곤란·실신 등은 119 등 응급 도움을 받아야 할 수 있어요.'
                else:answer='현재 통증이 있다면 운동을 멈추고 쉬어 주세요. 아픈 부위에 무리하게 깊이를 늘리지 마세요. 통증이 지속되거나 심하면 의료진에게 확인받으세요.'
                self.add('assistant',answer,refs=[KNOWLEDGE[2]] if command in ('pain','urgent') else None)
                return self.snapshot()
            if self.busy:
                self.messages.pop();raise RuntimeError('앞선 답변을 준비하고 있어요. 잠시 뒤 다시 입력해 주세요.')
            history=[{'role':m['role'],'content':m['text']} for m in self.messages[:-1] if m['role'] in ('user','assistant')]
            context=dict(mode=self.mode,session_id=self.session_id,active=self.active,reasoning_enabled=reply_mode=='careful',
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
                def on_chunk(text):
                    nonlocal partial_id
                    with self.lock:
                        if self.epoch!=epoch:return
                        if partial_id is None:
                            self.add('assistant',text,'llm');partial_id=self.messages[-1]['id']
                        else:
                            for m in self.messages:
                                if m['id']==partial_id:m['text']=text[:2400]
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
                            self.llm_error='로컬 언어 모델의 응답이 지연되었어요.'
                            self.add('assistant','답변 연결을 확인하고 있어요. 잠시 후 다시 시도해 주세요.','error')
                finally:
                    with self.lock:self.busy=False
            threading.Thread(target=generate,daemon=True).start()
        return self.snapshot()
    def workout_transition(self,previous):
        phase=self.workout.phase
        if phase==previous:return
        self.motion.missing()
        if phase=='announcing':self.add('assistant','관절각이 안정적으로 잡혔어요. 자, 이제 시작하겠습니다.')
        elif phase=='countdown':self.add('assistant','3, 2, 1 카운트다운 후 시작합니다.')
        elif phase=='exercising':self.add('assistant','시작! 지금부터 횟수를 셉니다.')
        elif phase=='calibration':self.add('assistant','준비 자세와 카메라 각도를 다시 확인할게요. 팔이나 다리를 펴 주세요.')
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
                elif packet is not None and bbox is not None:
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
                self.add('assistant',f'{self.workout.completed_sets}세트 목표 {self.workout.reps}회를 채웠어요. 고생하셨어요!')
                if self.workout.phase=='complete':
                    self.active=False;self.mode='summary';self.save()
                    self.add('assistant',self.last_session['feedback'])
                else:self.add('assistant',f'{self.workout.rest_seconds}초 동안 쉬어 주세요. 휴식 후 다음 세트를 시작합니다.')
                return
        else:
            self.add('assistant',fallback(event));return
        # Routine praise is emitted only at every fifth accepted rep, across sets.
        if self.quiet or event['count']%5 or self.busy:return
        self.busy=True;self.last_coach=now;epoch=self.epoch;event_time=now
        def generate():
            try:
                self.replay_prefetch.before_llm()
                text=self.coach.encouragement(event)
                with self.lock:
                    # Never surface stale praise after another rep, pause or mode change.
                    if (self.epoch==epoch and self.active and self.workout.phase=='exercising' and not self.quiet and
                        self.last_event is event and time.monotonic()-event_time<10):self.add('assistant',text,'llm')
            except Exception:
                log.warning('LLM encouragement unavailable')
                with self.lock:
                    if self.epoch==epoch and self.active and not self.quiet and self.last_event is event and time.monotonic()-event_time<10:
                        self.add('assistant','잘 하고 있어요!')
            finally:
                with self.lock:self.busy=False
        threading.Thread(target=generate,daemon=True).start()
    def vision_loop(self):
        boxes=[];previous_box=None;last_det=0;last_seq=-1;seen_epoch=-1;last_publish=0
        while True:
            live_gate=None
            try:
                with self.lock:
                    self.tick_workout();self.update_camera_demand();active=self.active;epoch=self.epoch;quality=self.quality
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
                if epoch!=seen_epoch:last_det=0;boxes=[];previous_box=None;seen_epoch=epoch
                frame,at,seq,error=self.camera.read();now=time.monotonic()
                if frame is None or error or now-at>1.5:
                    with self.lock:
                        if epoch!=self.epoch or not self.active:continue
                        self.motion.missing();self.observation={'valid':False,'message':'카메라의 새 영상을 기다리고 있어요.'};self.analysis_jpeg=None
                        self.observe_workout(self.observation,now,now)
                    time.sleep(.1);continue
                if seq==last_seq:time.sleep(.02);continue
                last_seq=seq
                if now-last_det>.6:
                    boxes=self.detector(frame);last_det=now
                    if len(boxes)==1 and previous_box is not None:
                        b=boxes[0];p=previous_box
                        overlap=max(0,min(b[2],p[2])-max(b[0],p[0]))*max(0,min(b[3],p[3])-max(b[1],p[1]))
                        area=max(1,min((b[2]-b[0])*(b[3]-b[1]),(p[2]-p[0])*(p[3]-p[1])))
                        if overlap/area<.2:
                            with self.lock:self.motion.missing()
                    previous_box=boxes[0] if len(boxes)==1 else None
                if len(boxes)!=1:
                    with self.lock:
                        if epoch!=self.epoch:continue
                        self.people=len(boxes);self.motion.missing();self.analysis_jpeg=None
                        self.framing=target_frame(boxes,frame.shape);self.framing_at=at;self.framing_epoch=epoch
                        self.observation={'valid':False,'message':'카메라에 한 사람의 전신이 나오도록 해 주세요.'}
                        self.observe_workout(self.observation,now,now)
                    time.sleep(.05);continue
                packet=self.camera.packet(seq)
                points,scores,ms=self.models[name](frame,boxes[0][:4])
                finished=time.monotonic()
                with self.lock:
                    if epoch!=self.epoch or not self.active:continue
                    self.people=1;self.pose_ms=round(ms,1);self.error=''
                    self.framing=target_frame(boxes,frame.shape,points,scores)
                    self.framing_at=at;self.framing_epoch=epoch
                    # Results older than one second cannot safely represent a current rep.
                    if finished-at>1.0:
                        self.motion.missing();self.observation={'valid':False,'message':'관절 분석이 지연되고 있어요. 잠시 준비 자세를 유지해 주세요.'}
                        self.observe_workout(self.observation,at,finished);continue
                    observation,event=self.process_movement(points,scores,at,finished,frame.shape,sequence=seq,packet=packet,bbox=boxes[0][:4],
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
                    self.motion.missing();self.error=str(exc);self.observation={'valid':False,'message':'분석 연결을 복구하고 있어요.'}
                time.sleep(1)
            finally:
                if live_gate:live_gate.close()
