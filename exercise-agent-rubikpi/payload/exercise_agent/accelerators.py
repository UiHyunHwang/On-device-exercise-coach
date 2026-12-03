"""Explicit deployment selection. No silent inference or rendering fallback."""
import json
from pathlib import Path

def configuration(root):
    path=Path(root)/'runtime/accelerators.json'
    config=json.loads(path.read_text()) if path.exists() else {'vision':'cpu','renderer':'cpu'}
    if config.get('vision') not in ('cpu','npu','hybrid') or config.get('renderer') not in ('cpu','gpu'):raise ValueError('Invalid accelerator configuration')
    if config['vision'] in ('npu','hybrid'):
        names=quality_models(config)
        if 'balanced' not in names or any(n not in config.get('pose_models',{}) and n not in config.get('cpu_pose_models',[]) for n in names.values()):
            raise ValueError('Validated NPU pose model is required')
    return config

def quality_models(config):
    defaults={'balanced':'rtmpose_l','accurate':'rtmpose_x','realtime':'rtmpose_m'}
    if config['vision']=='cpu':return defaults
    return config.get('quality_models',{q:n for q,n in defaults.items() if n in config.get('pose_models',{})})

def pose(root,name,config):
    if name in config.get('cpu_pose_models',[]):
        from .precision import PrecisionPose
        return PrecisionPose(root,threads=4)
    if config['vision'] in ('npu','hybrid'):
        from .npu import NPUPose
        context=config.get('pose_models',{}).get(name)
        if not context:raise ValueError('This board does not support the selected tracking mode.')
        return NPUPose(root,context)
    from .vision import Pose
    return Pose(Path(root)/f'models/{name}/end2end.onnx',refine=name=='rtmpose_m',threads=3)

def detector(root,config):
    if config['vision'] in ('npu','hybrid'):
        from .npu import NPUDetector
        return NPUDetector(root,config['detector_model'])
    from .vision import Detector
    return Detector(Path(root)/'models/yolox_tiny/end2end.onnx')
