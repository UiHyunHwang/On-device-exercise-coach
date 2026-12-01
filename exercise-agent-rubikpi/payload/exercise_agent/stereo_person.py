"""Select a unique right-view person using calibrated left-view observations."""
import numpy as np


def select_right(geometry,wholebody,boxes):
    boxes=np.asarray(boxes,float)
    if boxes.size==0:return None,{'reason':'no_person','candidates':0}
    if boxes.ndim!=2 or boxes.shape[1]<4:return None,{'reason':'invalid_boxes'}
    points=np.asarray(wholebody['points'],np.float32)[:23];scores=np.asarray(wholebody['scores'])[:23]
    valid=(scores>=.55)&np.isfinite(points).all(1)
    width,height=geometry.size
    valid&=(points[:,0]>8)&(points[:,0]<width-8)&(points[:,1]>8)&(points[:,1]<height-8)
    if sum(valid)<4:return None,{'reason':'insufficient_left_landmarks','candidates':len(boxes)}
    left=geometry.rectify_points(points[valid],0)
    disparity=abs(geometry.P1[0,3])/np.array([6.,.4])
    candidates=[]
    for index,box in enumerate(boxes):
        x0,y0,x1,y1=box[:4]
        corners=np.array([[x0,y0],[x1,y0],[x0,y1],[x1,y1]],np.float32)
        rect=geometry.rectify_points(corners,1);lo=rect.min(0);hi=rect.max(0)
        # A joint's epipolar segment must intersect the candidate rectangle.
        fits=(left[:,1]>=lo[1]-12)&(left[:,1]<=hi[1]+12)
        fits&=(left[:,0]-disparity[0]>=lo[0])&(left[:,0]-disparity[1]<=hi[0])
        if fits.mean()>=.8:candidates.append(index)
    info={'candidates':len(boxes),'compatible_indices':candidates,'reason':'selected' if len(candidates)==1 else 'ambiguous' if candidates else 'no_geometric_match'}
    if len(candidates)!=1:return None,info
    return boxes[candidates[0]],info
