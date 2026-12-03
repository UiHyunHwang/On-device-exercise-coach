"""FP32 measurement, independent NPU screening, then FP32 confirmation if needed."""
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from .vision import Pose,TRIPLES,FLIP,angle

class PrecisionPose(Pose):
    backend='RTMPose-L FP32 CPU + HRNet QNN HTP v68 validation'
    def __init__(self,root,threads=3,context='pose_hrnet_w8a16.bin'):
        from .npu import NPUPose
        root=Path(root)
        super().__init__(root/'models/rtmpose_l/end2end.onnx',refine=False,threads=threads)
        self.validator=NPUPose(root,context);self.last_quality={}
        from .live_pose import fingerprint
        self.replay_identity=fingerprint(root,context);self.last_replay=None
        self.validation_worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='pose-validator')
    def _flip_points(self,tensor,center,scale):
        p,s=self.decode(self.session.run(None,{self.name:np.ascontiguousarray(tensor[:,:,:,::-1])}))
        p=p[FLIP];p[:,0]=self.size[0]-1-p[:,0]
        return p/np.array(self.size)*scale+center-scale/2,s[FLIP]
    def __call__(self,image,bbox):
        self.last_replay=None
        started=time.monotonic()
        prepared=self.tensor(image,bbox)
        validation_input=prepared if self.validator.size==self.size else self.validator.tensor(image,bbox)
        validation=self.validation_worker.submit(self.validator.predict_tensor,*validation_input)
        try:
            points,scores=self.predict_tensor(*prepared)
        finally:
            # Join this frame even on failure; never queue validation of an older frame.
            check,cs=validation.result()
        original_scores=scores.copy()
        scores=scores.copy();quality={};suspects=[]
        for key,ids in TRIPLES.items():
            ids=list(ids);a,b=angle(*points[ids]),angle(*check[ids]);difference=abs(a-b) if a is not None and b is not None else 180.
            suspect=bool(min(scores[ids])>=.35 and min(cs[ids])>=.35 and difference>15)
            quality[key]={'model_difference_deg':round(difference,2),'consistent':not suspect}
            if suspect:suspects.append(key)
        crop_height=max(bbox[3]-bbox[1],(bbox[2]-bbox[0])*self.size[1]/self.size[0])*1.25
        distance=np.linalg.norm(points-check,axis=-1)/max(crop_height,1)*self.size[1]
        suspect_points=(distance>20)&(scores>=.35)&(cs>=.35)
        if suspects or suspect_points.any():
            # A lower-accuracy validator alone must not suppress an accurate result.
            confirmed,fs=self._flip_points(*prepared)
            for key in suspects:
                ids=list(TRIPLES[key]);a,b=angle(*points[ids]),angle(*confirmed[ids]);difference=abs(a-b) if a is not None and b is not None else 180.
                consistent=bool(difference<=12 and min(fs[ids])>=.35)
                quality[key].update(flip_difference_deg=round(difference,2),consistent=consistent)
                if not consistent:scores[ids[1]]=0
            disagreement=np.linalg.norm(points-confirmed,axis=-1)/max(crop_height,1)*self.size[1]
            scores[suspect_points & ((disagreement>12)|(fs<.35))]=0
        self.last_quality=quality
        if self.replay_identity and np.array_equal(scores,original_scores):
            self.last_replay=dict(model_identity=self.replay_identity,bbox=np.asarray(bbox).tolist(),
                points=points.tolist(),scores=scores.tolist(),fast_points=check.tolist(),fast_scores=cs.tolist())
        return points,scores.astype(np.float32),(time.monotonic()-started)*1000
    def close(self):
        self.validation_worker.shutdown(wait=True)
        self.validator.close()
