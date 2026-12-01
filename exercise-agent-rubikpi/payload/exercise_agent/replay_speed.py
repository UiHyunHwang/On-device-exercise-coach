"""Bounded sampling and convergence budgets for board replay."""
import numpy as np


def motion_schedule(rows, exercise="squat"):
    schedule = []
    for group in sorted({r['set'] for r in rows}):
        selected = sorted((r for r in rows if r['set']==group),key=lambda r:r['t'])
        if len(selected)<3:
            continue
        t = np.array([r['t'] for r in selected])
        p = np.array([r['points'] for r in selected],float)
        scores = np.array([r['scores'] for r in selected])
        if np.any(np.diff(t)<=0):
            continue
        upper,middle,lower = ([5,6],[7,8],[9,10]) if exercise=='pushup' else ([11,12],[13,14],[15,16])
        a,b = p[:,upper]-p[:,middle],p[:,lower]-p[:,middle]
        angle = np.degrees(np.arccos(np.clip((a*b).sum(-1)/np.maximum(
            np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1),1e-6),-1,1))).mean(1)
        velocity = np.gradient(angle,t)
        feet = np.linalg.norm(np.gradient(p[:,lower],t,axis=0),axis=-1).max(1)
        uncertain = (scores[:,upper+middle+lower]>.55).sum(1)<5
        critical = (feet>40)|(abs(velocity)>65)|uncertain
        for i in range(1,len(t)-1):
            neighbors = abs(t-t[i])<.7
            if velocity[i-1]*velocity[i+1]<0 and np.ptp(angle[neighbors])>8:
                critical |= abs(t-t[i])<.25
        schedule.extend((float(time),group,bool(fast)) for time,fast in zip(t,critical))
    return schedule


def adaptive_pairs(pairs, rows, exercise="squat"):
    schedule = motion_schedule(rows, exercise)
    chosen, previous, key = [],None,None
    for index,(left,right) in enumerate(pairs):
        current = (left['epoch'],left['set'])
        observed = [(abs(t-left['t']),fast) for t,s,fast in schedule if s==left['set']]
        distance,fast = min(observed,default=(1.,True))
        interval = .16 if fast and distance<.5 else .2 if distance>=.5 else .3
        last = index==len(pairs)-1 or (pairs[index+1][0]['epoch'],pairs[index+1][0]['set'])!=current
        if current!=key or previous is None or left['t']-previous>=interval-.015 or last:
            chosen.append((left,right));previous=left['t'];key=current
    return chosen


def inference_entries(entries, fps=None):
    groups, current, previous = [],[],None
    for index,entry in enumerate(entries):
        if previous is not None and ((entry['epoch'],entry['set'])!=(previous['epoch'],previous['set'])
                or not 0<entry['t']-previous['t']<=.2):
            groups.append(current);current=[]
        current.append({**entry,'source_index':index,'source_group':len(groups)})
        previous=entry
    if current:groups.append(current)
    result=[]
    for group in groups:
        if fps is None or len(group)<3:
            result.extend(group);continue
        t=np.array([e['t'] for e in group])
        grid=np.linspace(t[0],t[-1],max(2,round((t[-1]-t[0])*fps)+1))
        ids=np.unique(abs(grid[:,None]-t).argmin(1))
        result.extend(group[i] for i in ids)
    return result


class FitBudget:
    def __init__(self, minimum, maximum, tolerance=.003):
        self.minimum,self.maximum,self.tolerance=minimum,maximum,tolerance
        self.best=float('inf');self.checkpoint=None;self.stale=0;self.steps=0

    def update(self, value):
        if not np.isfinite(value):
            raise ValueError('Non-finite fitting loss')
        self.steps+=1
        improved=value<self.best
        self.best=min(self.best,value)
        if self.steps%5==0:
            if self.checkpoint is not None and self.checkpoint-self.best<=self.tolerance*max(abs(self.checkpoint),1e-4):
                self.stale+=1
            else:self.stale=0
            self.checkpoint=self.best
        return improved,self.steps>=self.minimum and self.stale>=2
