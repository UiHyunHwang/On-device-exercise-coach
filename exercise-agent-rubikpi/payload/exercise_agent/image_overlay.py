"""Source-view comparison. Projection is estimated, never ground-truth depth."""
import cv2
import numpy as np
from .vision import EDGES


def draw_overlay(image,data,index,scale,captured_at=None):
    result=image.copy();vertices=np.asarray(data['image_vertices'][index],float)*scale
    mask=np.zeros(image.shape[:2],np.uint8)
    if not np.isfinite(vertices).all():raise ValueError('Invalid comparison projection')
    pixels=np.round(np.clip(vertices,-10000,10000)).astype(np.int32)
    for face in data['faces']:cv2.fillConvexPoly(mask,pixels[face],1)
    result[mask>0]=(result[mask>0]*.78+np.array([190,180,30])*.22).astype(np.uint8)
    if 'image_coco_joints' in data:predicted=np.asarray(data['image_coco_joints'][index])*scale
    else:
        h36m=np.asarray(data['image_joints'][index])*scale
        predicted=np.zeros((17,2));mapping={0:9,5:11,6:14,7:12,8:15,9:13,10:16,11:4,12:1,13:5,14:2,15:6,16:3}
        for coco,h in mapping.items():predicted[coco]=h36m[h]
    observed=np.asarray(data['image_observed'][index])*scale;scores=np.asarray(data['image_scores'][index])
    exact=captured_at is None or abs(float(data['image_observation_times'][index])-captured_at)<.025
    layers=[(predicted,(210,195,20))]
    if exact:layers.insert(0,(observed,(30,215,250)))
    for points,color in layers:
        for a,b in EDGES:
            if min(scores[a],scores[b])>.55:cv2.line(result,tuple(np.round(points[a]).astype(int)),tuple(np.round(points[b]).astype(int)),color,2,cv2.LINE_AA)
        for i in range(5,17):
            if scores[i]>.55:cv2.circle(result,tuple(np.round(points[i]).astype(int)),3,color,-1,cv2.LINE_AA)
    return result
