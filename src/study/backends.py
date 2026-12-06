"""Ultralytics detector adapter: training with resume, loading and prediction in a common format."""
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from detection_pipeline import rel, resolve, sha256, torch_device, write_json
from training_progress import Progress, attach_ultralytics_progress


# training.ultralytics_augmentation. 'none' keeps library augmentation off, so study arms are the
# only augmentation difference; 'standard' uses Ultralytics' own defaults (flips, HSV, translate,
# scale, mosaic switched off for the last 10 epochs).
ULTRALYTICS_AUGMENTATION={
    'none':dict(hsv_h=0,hsv_s=0,hsv_v=0,degrees=0,translate=0,scale=0,shear=0,perspective=0,
                flipud=0,fliplr=0,mosaic=0,mixup=0,cutmix=0,copy_paste=0,close_mosaic=0),
    'standard':{}}


def seed_all(seed,threads):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True


def synchronize(device):
    if str(device).startswith('cuda'): torch.cuda.synchronize(device)


def loadable(checkpoint):
    """True if a saved checkpoint can be read at all (a truncated file raises on load)."""
    try:
        torch.load(checkpoint,map_location='cpu',weights_only=False)
        return True
    except Exception:
        return False


class Detector:
    def __init__(self,spec,names,settings,device):
        if spec['backend']!='ultralytics': raise ValueError('Only the Ultralytics backend is supported')
        self.spec,self.names,self.settings=spec,names,settings
        self.device=torch_device(device); self.model=None

    def train(self,train_rows,val_rows,data_yaml,output,seed,smoke=False):
        output=Path(output); output.mkdir(parents=True,exist_ok=True)
        timing=output/'timing.json'
        elapsed=json.loads(timing.read_text())['elapsed_sec'] if timing.exists() else 0.0
        tick=time.perf_counter()
        try:
            result=self._train(train_rows,val_rows,data_yaml,output,seed,smoke)
        finally:
            elapsed+=time.perf_counter()-tick
            write_json(timing,{'elapsed_sec':elapsed,'note':'Sum of observed training invocations; abrupt process termination can lose the final segment.'})
        result['train_time_sec']=elapsed
        write_json(output/'train_complete.json',result)
        return result

    def _train(self,train_rows,val_rows,data_yaml,output,seed,smoke=False):
        output=Path(output); output.mkdir(parents=True,exist_ok=True)
        seed_all(seed,self.settings['cpu_threads'])
        started=time.perf_counter()
        if self.device.startswith('cuda'):
            torch.cuda.init()  # resetting the peak counter before CUDA starts raises "Invalid device argument"
            torch.cuda.reset_peak_memory_stats(self.device)
        from ultralytics import YOLO
        checkpoint=output/'weights/last.pt'
        if checkpoint.exists() and not loadable(checkpoint):
            # An interruption during Ultralytics' save leaves a truncated last.pt that can never
            # resume. Keep it for inspection and train this cell again from the start.
            attempt=1
            while output.with_name(f'{output.name}_unreadable_{attempt}').exists(): attempt+=1
            aside=output.with_name(f'{output.name}_unreadable_{attempt}')
            output.rename(aside); output.mkdir(parents=True)
            print(f'Unreadable checkpoint moved to {aside}; restarting this cell',flush=True)
        if checkpoint.exists():
            model=YOLO(str(checkpoint))
            attach_ultralytics_progress(model)
            # Ultralytics strips optimizer/epoch after successful completion.
            # Recover a crash between that operation and our completion marker.
            saved=model.ckpt
            finished=saved.get('epoch') == -1 and saved.get('optimizer') is None
            if not finished: model.train(resume=True,device=self.device)
        else:
            model=YOLO(str(resolve(self.spec['weights'])))
            attach_ultralytics_progress(model)
            model.train(data=str(data_yaml),epochs=self.settings['epochs'],imgsz=self.settings['image_size'],
                batch=self.settings['batch_size'],workers=self.settings['workers'],
                project=str(output.parent),name=output.name,exist_ok=True,device=self.device,
                seed=seed,deterministic=True,optimizer=self.settings['optimizer'],lr0=self.settings['learning_rate'],
                # Mixed precision is requested from the recipe; Ultralytics itself turns it off
                # on the CPU and on GPUs where its check finds it unreliable.
                patience=0,amp=bool(self.settings.get('amp',False)),cache=False,plots=True,save=True,val=True,
                multi_scale=0,**ULTRALYTICS_AUGMENTATION[self.settings.get('ultralytics_augmentation','none')])
        self.model=YOLO(str(checkpoint))
        parameters=sum(p.numel() for p in self.model.model.parameters())
        initial_weights=self.spec['weights']
        init_hash=sha256(resolve(initial_weights)) if resolve(initial_weights).is_file() else None
        metadata={'train_time_sec':time.perf_counter()-started,'parameters':parameters,
            'checkpoint':rel(checkpoint),'checkpoint_sha256':sha256(checkpoint),
            'checkpoint_bytes':checkpoint.stat().st_size,'selection':'last completed epoch, fixed epoch budget',
            'initial_weights_sha256':init_hash,'device':self.device,'smoke':smoke,
            'peak_cuda_allocated_bytes':torch.cuda.max_memory_allocated(self.device) if self.device.startswith('cuda') else None,
            'torch_version':str(torch.__version__),'training_recipe':self.settings,
            'backend':self.spec['backend']}
        write_json(output/'train_complete.json',metadata)
        return metadata

    def load(self,checkpoint):
        from ultralytics import YOLO
        self.model=YOLO(str(checkpoint))
        if [self.model.names[i] for i in range(len(self.names))]!=self.names:
            raise ValueError('Checkpoint class mismatch')

    def predict(self,records,settings):
        if not records: raise ValueError('Empty evaluation split')
        predictions={}; timings=[]
        progress=Progress('Evaluation inference',len(records),unit='images')
        kwargs={'imgsz':self.settings['image_size'],'device':self.device,'conf':settings['confidence_floor'],
                'iou':settings['nms_iou'],'max_det':settings['max_detections'],'verbose':False,'save':False}
        # Do not override YOLO26's native head choice; checkpoint/installed version are recorded.
        self.model.predict(str(resolve(records[0]['image_path'])),**kwargs)
        for row in records:
            synchronize(self.device); started=time.perf_counter()
            result=self.model.predict(str(resolve(row['image_path'])),**kwargs)[0]
            synchronize(self.device); timings.append((time.perf_counter()-started)*1000)
            ps=[[int(c),float(s),*np.clip(box,0,1).tolist()] for c,s,box in zip(
                result.boxes.cls.cpu().tolist(),result.boxes.conf.cpu().tolist(),result.boxes.xyxyn.cpu().numpy())]
            predictions[row['export_stem']]=ps
            progress.update(len(predictions))
        return predictions,timings
