"""Timestamped repetition state machine, independent of model and language model."""
import math
from dataclasses import dataclass
import numpy as np
from .vision import angle, TRIPLES

@dataclass
class Rules:
    exercise: str
    minimum: float
    target: float
    up: float = 160.
    departure: float = 150.

def rules(exercise):
    if exercise not in ('squat','pushup'): raise ValueError('Unsupported exercise.')
    return Rules(exercise,135. if exercise=='squat' else 130.,100.)

class OneEuro:
    def __init__(self,beta=.1): self.x=self.dx=self.at=self.raw=None;self.beta=beta
    def reset(self): self.x=self.dx=self.at=self.raw=None
    def __call__(self,x,at):
        x=np.asarray(x,np.float32)
        if self.at is None or at-self.at>.8:
            self.x=x.copy();self.raw=x.copy();self.dx=np.zeros_like(x);self.at=at;return x.copy()
        dt=max(.001,at-self.at)
        def alpha(c):return 1/(1+1/(2*np.pi*c*dt))
        dx=(x-self.raw)/dt;self.dx=alpha(1.)*dx+(1-alpha(1.))*self.dx
        a=alpha(1.5+self.beta*np.abs(self.dx));self.x=a*x+(1-a)*self.x
        self.raw=x.copy();self.at=at;return self.x.copy()

class Counter:
    def __init__(self,exercise):
        self.rules=rules(exercise);self.total=self.good=self.invalid=0;self.events=[]
        self.last_time=None;self.reset_motion()
    def reset_motion(self):
        self.phase='ready';self.top_since=self.low_since=self.target_since=None
        self.started=None;self.minimum=180.;self.reached_min=self.reached_target=False;self.last_value=None
    def missing(self):
        self.reset_motion();self.last_time=None
    def update(self,value,at,body_ok=True):
        if value is None or not math.isfinite(value) or not body_ok:
            self.missing();return None
        if self.last_time is not None:
            if at<=self.last_time:return None
            if at-self.last_time>.8:self.reset_motion()
        previous_at,previous_value=self.last_time,self.last_value
        self.last_time=at;self.last_value=value;r=self.rules
        if self.phase=='ready':
            if value>=r.up:
                if self.top_since is None:self.top_since=at
                if at-self.top_since>=.25:self.phase='top'
            else:self.top_since=None
            return None
        if self.phase=='top':
            if value<=r.departure:
                self.phase='down';self.started=at;self.minimum=value;self.top_since=None
            return None
        self.minimum=min(self.minimum,value)
        # Estimate crossings only between nearby observed angles.
        for threshold,clock,reached in ((r.minimum,'low_since','reached_min'),(r.target,'target_since','reached_target')):
            since=getattr(self,clock)
            close=previous_at is not None and previous_value is not None and 0<at-previous_at<=.35
            if value<=threshold:
                if since is None:
                    since=at
                    if close and previous_value>threshold:
                        since=previous_at+(at-previous_at)*(previous_value-threshold)/(previous_value-value)
                if at-since>=.12:setattr(self,reached,True)
            else:
                if since is not None and close and previous_value<=threshold:
                    crossing=previous_at+(at-previous_at)*(threshold-previous_value)/(value-previous_value)
                    if crossing-since>=.12:setattr(self,reached,True)
                since=None
            setattr(self,clock,since)
        if value>=r.up:
            if self.top_since is None:self.top_since=at
            if at-self.top_since>=.2:
                duration=at-self.started
                result='target' if self.reached_target else 'shallow' if self.reached_min else 'invalid'
                if duration<.45:result='invalid'
                if result=='invalid':self.invalid+=1
                else:self.total+=1;self.good+=int(result=='target')
                event={'event':'rep_completed','exercise':r.exercise,'result':result,'count':self.total,
                       'good':self.good,'invalid':self.invalid,'min_angle':round(self.minimum,1),
                       'duration_s':round(duration,2),'target_angle':r.target,'timestamp':at}
                self.events.append(event);self.reset_motion();self.phase='top';return event
        else:self.top_since=None
        if at-self.started>30:self.reset_motion()
        return None
    def snapshot(self):
        return {'phase':self.phase,'count':self.total,'good':self.good,'invalid':self.invalid,
                'minimum_angle':None if self.started is None else round(self.minimum,1),
                'rules':vars(self.rules)}

class Movement:
    def __init__(self,exercise):
        self.counter=Counter(exercise);self.filter=OneEuro();self.side=None;self.last_raw=None;self.last_at=None;self.occluded=False
    def missing(self):
        self.counter.missing();self.filter.reset();self.side=None;self.last_raw=self.last_at=None;self.occluded=False
    def briefly_missing(self,at,max_gap):
        if self.last_at is None or not 0<at-self.last_at<=max_gap:
            self.missing();return
        self.occluded=True
        self.counter.low_since=self.counter.target_since=self.counter.top_since=None
        self.counter.last_value=None
    def process(self,points,scores,at,shape,counting=True):
        # Preserve an observed descent across short tracking gaps. Dwell times must
        # restart on fresh measurements. Setup retains the shorter occlusion window.
        max_gap = .8 if counting else .45
        if self.occluded and (self.last_at is None or at-self.last_at>max_gap):self.missing()
        group='knee' if self.counter.rules.exercise=='squat' else 'elbow'
        pushup_setup = group == 'elbow' and not counting
        h,w=shape[:2]

        def visible_arm_or_leg(side):
            ids = list(TRIPLES[side+'_'+group])
            p = points[ids]
            return (np.all(scores[ids] >= .35) and np.isfinite(p).all()
                    and min(np.linalg.norm(p[0]-p[1]), np.linalg.norm(p[2]-p[1])) >= 20
                    and np.all((p[:,0]>=3)&(p[:,0]<w-3)&(p[:,1]>=3)&(p[:,1]<h-3)))

        if pushup_setup:
            candidates = []
            for side, shoulder, hip in [('left',5,11), ('right',6,12)]:
                if not visible_arm_or_leg(side):
                    continue
                arm_score = min(scores[list(TRIPLES[side+'_elbow'])])
                torso = points[hip] - points[shoulder]
                length = np.linalg.norm(torso)
                usable = scores[hip] >= .35 and length >= 35 and abs(torso[0]) >= .55*length
                candidates.append((usable, side == self.side, arm_score, side))
            if candidates:
                side = max(candidates)[-1]
                if self.side != side:
                    self.missing()
                    self.side = side
        if self.side is None:
            self.side=max(('left','right'),key=lambda side:float(np.min(scores[list(TRIPLES[side+'_'+group])])))
        ids=list(TRIPLES[self.side+'_'+group]);p=points[ids]
        if not visible_arm_or_leg(self.side):
            self.briefly_missing(at,max_gap)
            if pushup_setup:
                return {'valid':False,'arm_occluded':True,'message':'Keep one shoulder, elbow and wrist in view, including the hand on the floor. Move closer if your arm looks small.'},None
            return {'valid':False,'message':'I can’t see your joints clearly. Make sure your whole body is visible from the side.'},None
        shoulder,hip=(5,11) if self.side=='left' else (6,12)
        torso=points[hip]-points[shoulder];length=np.linalg.norm(torso)
        posture_ok=min(scores[shoulder],scores[hip])>=.35 and length>=35
        if self.counter.rules.exercise=='pushup':
            posture_ok=posture_ok and abs(torso[0])/max(length,1)>=.55
            instruction='Show your push-up starting position from the side, with your torso parallel to the floor.'
        else:
            posture_ok=posture_ok and torso[1]>20
            instruction='Keep the camera still. Turn sideways and stand upright.'
        if not posture_ok:
            if counting and min(scores[shoulder],scores[hip]) < .35:
                self.briefly_missing(at,max_gap)
            else:
                self.missing()
            return {'valid':False,'message':instruction},None
        raw=angle(*p)
        # Torso foreshortening during a squat can look like a frontal turn.
        # Keep the side view confirmed at the top until the knee straightens.
        squat_in_progress=(counting and self.counter.rules.exercise=='squat'
                           and self.counter.phase=='down' and raw<self.counter.rules.up)
        if not squat_in_progress and min(scores[[5,6,11,12]])>=.6:
            shoulder_width=abs(points[5,0]-points[6,0])/max(length,1)
            hip_width=abs(points[11,0]-points[12,0])/max(length,1)
            if shoulder_width>.65 and hip_width>.4:
                self.missing();return {'valid':False,'message':'Turn sideways so I can measure your joint angle.'},None
        if self.last_at is not None and at-self.last_at<.8 and abs(raw-self.last_raw)>max(35,350*(at-self.last_at)):
            self.missing();return {'valid':False,'message':'Checking your joint position again.'},None
        self.last_raw=raw;self.last_at=at;self.occluded=False
        smooth=self.filter(points,at);value=angle(*smooth[ids])
        if counting:event=self.counter.update(value,at)
        else:self.counter.missing();event=None
        return {'valid':True,'side':self.side,'angle':round(value,1),'raw_angle':round(raw,1),
                'score':round(float(np.min(scores[ids])),3),'points':smooth.tolist(),
                'message':'Straighten your arms or legs in the starting position.' if self.counter.phase=='ready' else 'Lower yourself slowly, then return to the starting position.'},event
