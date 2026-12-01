"""Display interpolation and stance stabilization without changing measured poses."""
import numpy as np

QUALITY_VERSION=3

def vertex_normals(vertices,faces):
    v=np.asarray(vertices,np.float32);f=np.asarray(faces,np.int32)
    tri=v[f];area=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normals=np.stack([np.bincount(f.ravel(),weights=np.repeat(area[:,axis],3),minlength=len(v)) for axis in range(3)],axis=1)
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-8)
    return normals.astype(np.float32)

def sample_plan(times,segments,sets,fps=25):
    times=np.asarray(times,dtype=float)
    if len(times)==0 or not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('Invalid replay times')
    left=[];right=[];weight=[];keys=[]
    for i in range(len(times)):
        keys.append(len(left));left.append(i);right.append(i);weight.append(0.)
        if i+1==len(times) or segments[i]!=segments[i+1] or sets[i]!=sets[i+1]:continue
        dt=times[i+1]-times[i]
        if dt>.7:continue
        count=max(1,int(np.ceil(dt*fps-1e-6)))
        for j in range(1,count):left.append(i);right.append(i+1);weight.append(j/count)
    return np.array(left),np.array(right),np.array(weight),np.array(keys)

def stance_offsets(feet,times,groups,reliable):
    """Only stabilize slow, low feet; reset anchors at gaps and uncertainty."""
    feet=np.asarray(feet,float);offsets=np.zeros((len(feet),2));anchors={};offset=np.zeros(2)
    for i in range(len(feet)):
        if i==0 or groups[i]!=groups[i-1] or times[i]-times[i-1]>.7:
            anchors={};offset=np.zeros(2)
        elif not reliable[i] or not reliable[i-1]:
            anchors={}
        if not reliable[i]:
            offsets[i]=offset
            continue
        dt=times[i]-times[i-1] if i else 0
        speeds=np.linalg.norm(feet[i][:,[0,2]]-feet[i-1][:,[0,2]],axis=1)/max(dt,.001) if i and dt<=.7 else np.full(2,np.inf)
        contact=(feet[i,:,1]-feet[i,:,1].min()<.035)&(speeds<.20)&bool(reliable[i])
        targets=[]
        for foot in range(2):
            position=feet[i,foot,[0,2]]
            if contact[foot]:
                if foot not in anchors:anchors[foot]=position+offset
                targets.append(anchors[foot]-position)
            else:anchors.pop(foot,None)
        if targets:
            desired=np.mean(targets,axis=0)
            offset=offset+np.clip(desired-offset,-.015,.015)
            offset=np.clip(offset,-.12,.12)
        offsets[i]=offset
    return offsets

def curve_samples(values,times,groups,sets,left,right,weight):
    from .motion_continuity import runs
    values=np.asarray(values,float);times=np.asarray(times,float);slopes=np.zeros_like(values)
    for part in runs(times,groups,sets):
        x=values[part];dt=np.diff(times[part])
        if not len(dt):continue
        delta=np.diff(x,axis=0)/dt[:,None];s=np.zeros_like(x);s[0]=delta[0];s[-1]=delta[-1]
        for i in range(1,len(x)-1):
            a,b=delta[i-1],delta[i];same=a*b>0
            w1=2*dt[i]+dt[i-1];w2=dt[i]+2*dt[i-1]
            s[i,same]=(w1+w2)/(w1/a[same]+w2/b[same])
        slopes[part]=s
    u=weight[:,None];dt=(times[right]-times[left])[:,None]
    return ((2*u**3-3*u**2+1)*values[left]+(u**3-2*u**2+u)*dt*slopes[left]
            +(-2*u**3+3*u**2)*values[right]+(u**3-u**2)*dt*slopes[right])

def enhance(model,data,metadata):
    import torch
    if metadata.get('quality_version')==QUALITY_VERSION:return data,metadata
    count=len(data['times'])
    if count<2:return data,metadata
    times=np.asarray(data['times'],float);groups=metadata['segments'];sets=metadata['sets']
    left,right,weight,keys=sample_plan(times,groups,sets)
    params=np.asarray(data['parameters'],np.float32)
    # Unwrap only world orientation; bounded joint angles keep their original limits.
    unfolded=params.copy()
    for start in range(count):
        if start and groups[start]==groups[start-1]:continue
        end=start+1
        while end<count and groups[end]==groups[start] and sets[end]==sets[start]:end+=1
        unfolded[start:end,3:6]=np.unwrap(params[start:end,3:6],axis=0)
    if 'presentation_rotation' in data:
        poses=curve_samples(unfolded,times,groups,sets,left,right,weight).astype(np.float32)
    else:poses=(unfolded[left]*(1-weight[:,None])+unfolded[right]*weight[:,None]).astype(np.float32)
    poses[keys]=params
    identity=torch.from_numpy(np.asarray(data.get('identity',np.zeros((1,45))),np.float32))
    names=model.character_torch.skeleton.joint_names
    foot_ids=[names.index('l_foot'),names.index('r_foot')];root_id=names.index('root')
    vertices=[];feet=[]
    with torch.inference_mode():
        check,_=model(identity,torch.from_numpy(params[:1]),None)
        scale=float(data['body_scale'])/100 if 'body_scale' in data else float(np.ptp(data['vertices'][0,:,1].astype(float))/np.ptp(check[0,:,1].numpy()))
        ground=np.asarray(data.get('ground_supported',np.zeros(count,bool)))
        dense_ground=ground[left]&ground[right]
        roots=np.asarray(data.get('camera_roots_m',np.zeros((count,3))))
        dense_roots=roots[left]*(1-weight[:,None])+roots[right]*weight[:,None]
        presentation='presentation_rotation' in data
        if presentation:
            translations=np.asarray(data['presentation_translation'])
            dense_translation=translations[left]*(1-weight[:,None])+translations[right]*weight[:,None]
        for start in range(0,len(poses),24):
            v,j=model(identity,torch.from_numpy(poses[start:start+24]),None)
            v=v.numpy()*scale;j=j.numpy()[:,:,:3]*scale
            if presentation:
                rotation=np.asarray(data['presentation_rotation'])
                relative=v-j[:,root_id:root_id+1]
                vertices.append((relative@rotation+dense_translation[start:start+len(v),None]).astype(np.float32))
                feet.append(((j[:,foot_ids]-j[:,root_id:root_id+1])@rotation+dense_translation[start:start+len(v),None]).astype(np.float32))
                continue
            actual_ground=None
            if dense_ground[start:start+len(v)].any() and 'floor_rotation' in data:
                from .stereo_fit import ground_vertices
                floor={'camera_to_world':data['floor_rotation'],'offset_m':float(data['floor_offset_m'])}
                actual_ground=ground_vertices(v,j,root_id,1,dense_roots[start:start+len(v)],floor,data['world_origin'])
            v[:,:,0]-=j[:,root_id:root_id+1,0];v[:,:,2]-=j[:,root_id:root_id+1,2]
            foot=j[:,foot_ids].copy();foot[:,:,0]-=j[:,root_id:root_id+1,0];foot[:,:,2]-=j[:,root_id:root_id+1,2]
            floor=v[:,:,1].min(1)
            v[:,:,1]-=floor[:,None];foot[:,:,1]-=floor[:,None]
            if actual_ground is not None:
                supported=dense_ground[start:start+len(v)];v[supported]=actual_ground[supported]
            vertices.append(v.astype(np.float32));feet.append(foot)
    vertices=np.concatenate(vertices);feet=np.concatenate(feet)
    original=np.asarray(data['vertices'],np.float32)
    rebuilt=vertices[keys]
    difference=(original-original.mean(1,keepdims=True))-(rebuilt-rebuilt.mean(1,keepdims=True))
    if np.linalg.norm(difference,axis=2).max()>.004:
        raise ValueError('Stored rig parameters do not reproduce the original body')
    dense_times=times[left]*(1-weight)+times[right]*weight
    reliable=np.asarray(data['reliable'],bool)[left]&np.asarray(data['reliable'],bool)[right]
    dense_groups=np.asarray(groups)[left]
    offsets=np.zeros((len(feet),2)) if presentation else stance_offsets(feet,dense_times,dense_groups,reliable&~dense_ground)
    offsets[dense_ground]=0
    vertices[:,:,0]+=offsets[:,None,0];vertices[:,:,2]+=offsets[:,None,1]
    output={k:v for k,v in data.items()}
    output.update(vertices=vertices.astype(np.float16),parameters=poses,times=dense_times,reliable=reliable,
                  source_keyframes=keys,stance_offsets=offsets.astype(np.float32),identity=identity.numpy())
    output.update(camera_roots_m=dense_roots,ground_supported=dense_ground)
    if presentation:
        output.update(presentation_translation=dense_translation,contact_inferred=data['contact_inferred'][left]&data['contact_inferred'][right])
        inferred_gap=(data['source_tracking_segments'][left]!=data['source_tracking_segments'][right])
        output['interpolated_tracking_gap']=inferred_gap
        reliable[inferred_gap]=False
    for name in ('errors','projection_errors'):
        if name in data:output[name]=np.maximum(data[name][left],data[name][right])
    if 'detail_supported' in data:
        output['detail_supported']=data['detail_supported'][left]&data['detail_supported'][right]
    if 'stereo_landmarks' in data:
        output['stereo_landmarks']=np.minimum(data['stereo_landmarks'][left],data['stereo_landmarks'][right])
    if 'hand_observed' in data:
        output['hand_observed']=np.zeros((len(poses),2),bool)
        output['hand_observed'][keys]=data['hand_observed']
        output['hand_tracked']=np.zeros((len(poses),2),bool)
        if 'hand_tracked' in data:output['hand_tracked'][keys]=data['hand_tracked']
        supported=data['hand_observed']|data['hand_inferred']|data.get('hand_tracked',False)
        output['hand_inferred']=(supported[left]&supported[right])&~output['hand_observed']
        output['hand_inferred']&=~output['hand_tracked']
    result=dict(metadata)
    if 'detail_supported' in output:result['detail_supported']=output['detail_supported'].tolist()
    if 'stereo_landmarks' in output:result['stereo_landmarks']=output['stereo_landmarks'].tolist()
    result.update(quality_version=QUALITY_VERSION,source_frames=count,display_fps=25,frames=len(poses),ground_supported=dense_ground.tolist(),
                  times=dense_times.tolist(),reliable=reliable.tolist(),segments=dense_groups.tolist(),sets=np.asarray(sets)[left].tolist(),
                  interpolation='MHR rig parameters; source poses preserved; no bridging of tracking gaps',
                  source_fit_error_cm=metadata.get('fit_error_cm'))
    if presentation:
        result.update(interpolation='shape-preserving cubic joint angles; short tracking gaps inferred, long gaps preserved',
                      inferred_tracking_gap_frames=int(inferred_gap.sum()))
    return output,result
