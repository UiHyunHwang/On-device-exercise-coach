"""Overlap camera decoding and NPU features with the CPU pose head."""
import os
import queue
import threading
import cv2
import numpy as np


def serial_predictions(archive,entries,maps,detector,model,focal,size,stats):
    box,detected,key=None,-1e9,None
    for index,entry in enumerate(entries):
        if entry['size']!=size:raise ValueError('The video frame size changed during the workout.')
        image=cv2.remap(archive.image(entry),*maps,cv2.INTER_LINEAR)
        current=(entry['set'],entry['epoch'])
        if box is None or key!=current or entry['t']-detected>=.25:
            boxes=detector(image);stats['detector_calls']+=1;detected,key=entry['t'],current
            if len(boxes)!=1:
                box=None;stats['skipped']+=1;continue
            box=np.array(boxes[0][:4],np.float32)
        yield index,entry,model._estimate_fit(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),[box],focal)


def predictions(archive, entries, maps, detector, model, focal, size, stats):
    items=queue.Queue(maxsize=2);stop=threading.Event();sentinel=object()
    def put(item):
        while not stop.is_set():
            try:items.put(item,timeout=.1);return
            except queue.Full:pass
    def produce():
        try:
            if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,{4})
            box,detected,key=None,-1e9,None
            for index,entry in enumerate(entries):
                if stop.is_set():break
                if entry['size']!=size:raise ValueError('The video frame size changed during the workout.')
                image=cv2.remap(archive.image(entry),*maps,cv2.INTER_LINEAR)
                current=(entry['set'],entry['epoch'])
                if box is None or key!=current or entry['t']-detected>=.25:
                    boxes=detector(image);stats['detector_calls']+=1;detected,key=entry['t'],current
                    if len(boxes)!=1:
                        box=None;stats['skipped']+=1;continue
                    box=np.array(boxes[0][:4],np.float32)
                features=model.prepare(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),box,focal)
                put((index,entry,features))
        except Exception as error:put(error)
        finally:put(sentinel)
    worker=threading.Thread(target=produce,name='replay-npu-input',daemon=True);worker.start()
    try:
        while True:
            item=items.get()
            if item is sentinel:break
            if isinstance(item,Exception):raise item
            index,entry,features=item
            yield index,entry,model.finish(features)
    finally:
        stop.set();worker.join()
