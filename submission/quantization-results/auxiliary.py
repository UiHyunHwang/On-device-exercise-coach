"""Run an isolated CPU experiment with one model family."""
import json
import sys
import time
from pathlib import Path

import numpy as np
out = Path(__file__).parent
cache = Path(sys.argv[1])
name = sys.argv[2]
root = Path('exercise-agent-rubikpi')
rows = []


def measure(fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    return result, 1000*(time.perf_counter()-start)


if name == 'humanseg':
    import cv2
    from exercise_agent.vision import session
    files = [root/'models/humanseg/model.onnx', cache/'humanseg-u8.onnx']
    nets = [session(p, 2) for p in files]
    for photo in sorted((cache/'coco8-pose').glob('images/*/*.jpg')):
        img = cv2.imread(str(photo))
        patch = cv2.resize(img[:,:,::-1],(192,192)).astype(np.float32)/127.5-1
        x = np.ascontiguousarray(patch.transpose(2,0,1)[None])
        masks, times = [], []
        for net in nets:
            feed = {net.get_inputs()[0].name:x}
            if not rows:
                net.run(None,feed)
            pred, ms = measure(net.run, None, feed)
            masks.append(cv2.resize(pred[0][0,1],img.shape[1::-1])>.65)
            times.append(ms)
        a,b=masks
        rows.append(dict(image=photo.stem, ms=times, intersection=int((a&b).sum()), union=int((a|b).sum())))
elif name=='motionbert':
    import torch
    from exercise_agent.avatar_worker import segments, normalized_segment
    sys.path.insert(0,str(root/'payload/vendor/MotionBERT'))
    from lib.model.DSTformer import DSTformer
    torch.set_num_threads(2)
    torch.backends.quantized.engine='qnnpack'
    base=DSTformer(dim_in=3,dim_out=3,dim_feat=256,dim_rep=512,depth=5,num_heads=8,maxlen=243)
    ckpt=torch.load(root/'models/motionbert/pose3d_lite.bin',map_location='cpu',weights_only=True)
    base.load_state_dict({k.removeprefix('module.'):v for k,v in ckpt['model_pos'].items()})
    base.eval()
    quant=torch.ao.quantization.quantize_dynamic(base,{torch.nn.Linear},dtype=torch.qint8)
    files=[cache/('motionbert-'+s+'.pt') for s in ['fp','int8']]
    for net,p in zip([base,quant],files):
        torch.save(net.state_dict(),p)
    with torch.inference_mode():
        for prefix in ['d953','7ad8']:
            p=next((root/'state/data/poses').glob(prefix+'*.jsonl'))
            items=[json.loads(s) for s in p.read_text().splitlines()]
            for g in segments(items)[:4]:
                _, motion=normalized_segment(g)
                x=torch.from_numpy(motion[None,:32])
                if not rows:
                    base(x)
                    quant(x)
                a,t=measure(base,x)
                b,u=measure(quant,x)
                rows.append(dict(session=p.stem,frames=x.shape[1],ms=[t,u],
                      joint_delta=float((a-b).norm(dim=-1).mean()),rms=float(a.square().mean().sqrt()),
                      rmse=float((a-b).square().mean().sqrt())))
elif name=='piper':
    import shutil
    import wave
    import onnxruntime as ort
    from piper import SynthesisConfig
    from stt_and_tts.piper_worker import load_voice
    files=[next(Path('stt_and_tts/.runtime/models').glob('vits*/*.onnx')),
           cache/'vits-piper-en_US-ryan-medium-u8.onnx']
    shutil.copyfile(str(files[0])+'.json',str(files[1])+'.json')
    for i,p in enumerate(files):
        ort.set_seed(42)
        voice=load_voice(str(p))
        for j,text in enumerate(['Keep your feet flat.', 'You completed eight repetitions.',
                                 'Rest for thirty seconds before your next set.']):
            wav=cache/f'piper-{i}-{j}.wav'
            with wave.open(str(wav),'wb') as f:
                _,ms=measure(voice.synthesize_wav,text,f,SynthesisConfig(noise_scale=0,noise_w_scale=0))
            with wave.open(str(wav)) as f:
                sec=f.getnframes()/f.getframerate()
            rows.append(dict(variant=i,text=text,wav=wav.name,ms=ms,audio_seconds=sec))
    from stt_and_tts.benchmark_ptt import MODELS, words, word_errors
    from stt_and_tts.config import RUNTIME_DIR
    from stt_and_tts.exercise_voice import transcribe_question
    from stt_and_tts.stt import WhisperCppSTT
    engine = WhisperCppSTT(RUNTIME_DIR/'whisper.cpp/build/bin/whisper-cli', MODELS['base'], threads=2)
    for row in rows:
        row['asr'] = transcribe_question(engine, cache/row['wav'])
        row['errors'] = word_errors(row['text'], row['asr'])
        row['words'] = len(words(row['text']))
else:
    raise ValueError(name)
(out/(name+'.json')).write_text(json.dumps(dict(bytes=[p.stat().st_size for p in files],rows=rows),indent=2))
