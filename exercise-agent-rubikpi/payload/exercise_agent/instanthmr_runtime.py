"""InstantHMR medium with an HTP backbone and selective INT8 pose head."""
import base64
import sys
from functools import cached_property
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'vendor/InstantHMR'))
from instanthmr.inference import InstantHMR, _normalise, DETECTOR_TO_GT_BOX


def session(path, threads=4):
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    options.add_session_config_entry('session.inter_op.allow_spinning', '0')
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])


class HybridNetwork:
    def __init__(self, root, threads=4):
        from .npu import NPUSession
        folder = Path(root)/'models/instanthmr'
        self.npu = NPUSession(root, folder/'medium-backbone-w8a16.bin')
        self.head = session(folder/'medium-fit-head-selective-int8.onnx',threads)
        self.feature_shape = tuple(next(x.shape for x in self.head.get_inputs() if x.name == 'features'))

    def run(self, names, feeds):
        return self.head.run(names, self.features(feeds))

    def features(self, feeds):
        images = np.stack([_normalise(im) for im in feeds['image']])
        feature = self.npu.run(images.transpose(0, 2, 3, 1))[0]
        if feature.shape != self.feature_shape:
            feature = feature.transpose(0, 3, 1, 2)
        if feature.shape != self.feature_shape:
            raise ValueError('Unexpected InstantHMR backbone output')
        inputs = {k: v for k, v in feeds.items() if k != 'image'}
        # Preserve the feature rounding used in the quality evaluation.
        inputs['features'] = feature.astype(np.float16).astype(np.float32)
        return inputs

    def close(self):
        self.npu.close()


class BoardModel(InstantHMR):
    def __init__(self, root, focal, threads=4):
        self.body_path = Path(root)/'models/instanthmr/mhr-body.onnx'
        self.network = HybridNetwork(root,threads)
        self.input_size, self.cliff_focal, self.n_crops = 288, True, 1
        self.scales = (.9,)
        self.focal, self.max_batch, self.pose_filter, self._binding = focal, 1, None, None

    @cached_property
    def body(self):
        return session(self.body_path)

    @cached_property
    def faces(self):
        return np.frombuffer(base64.b64decode(
            self.body.get_modelmeta().custom_metadata_map['mesh_faces']), '<i4').reshape(-1, 3)

    def close(self):
        self.release_image_network()

    def release_image_network(self):
        if self.network is not None:
            self.network.close()
            self.network = None

    def prepare(self, image_rgb, box, focal):
        h,w=image_rgb.shape[:2]
        center,half=(box[:2]+box[2:])/2,(box[2:]-box[:2])*DETECTOR_TO_GT_BOX/2
        expanded=np.concatenate((center-half,center+half))
        crops,cliffs,squares=zip(*(self._crop(image_rgb,expanded,s,focal) for s in self.scales))
        return self.network.features(dict(image=np.stack(crops),cliff_cond=np.stack(cliffs),
            crop_box=np.asarray(squares,np.float32),cam=np.array([[focal,w/2,h/2]],np.float32)))

    def finish(self, features):
        names=['mhr_params','shape_params','cam_trans','joints_2d']
        return dict(zip(names,self.network.head.run(names,features)))
