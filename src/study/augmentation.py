"""Offline classical augmentation, labelled image export and Poisson pasting of one patch."""
from pathlib import Path

import cv2
import numpy as np

from detection_pipeline import rel, resolve, sha256, write_json
from .data import identity,target_label


def export_image(output, stem, image, targets, source, provenance):
    output = Path(output)
    (output/'images').mkdir(parents=True,exist_ok=True); (output/'labels').mkdir(exist_ok=True)
    file = output/'images'/(stem+'.png'); label = output/'labels'/(stem+'.txt')
    if not cv2.imwrite(str(file),image): raise OSError(f'Cannot write {file}')
    label.write_text(target_label(targets))
    return {**source,'export_stem':stem,'image_path':rel(file),'label_path':rel(label),
        'image_sha256':sha256(file),'export_label_sha256':sha256(label),'targets':targets,
        'width':image.shape[1],'height':image.shape[0],'augmentation':provenance,'split':'train'}


def classical(records, settings, output, seed):
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)
    rng = np.random.default_rng(seed); result = []
    for row in records:
        image = cv2.imread(str(resolve(row['image_path']))); h,w = image.shape[:2]
        for repetition in range(settings['copies_per_real']):
            angle = float(rng.uniform(-settings['degrees'],settings['degrees']))
            flip = bool(rng.random() < settings['flip_probability'])
            matrix = cv2.getRotationMatrix2D((w/2,h/2),angle,1.0)
            out = cv2.warpAffine(image,matrix,(w,h),borderValue=(114,114,114))
            if flip: out = cv2.flip(out,1)
            targets = []
            for c,x1,y1,x2,y2 in row['targets']:
                corners = np.array([[x1*w,y1*h,1],[x2*w,y1*h,1],[x1*w,y2*h,1],[x2*w,y2*h,1]])@matrix.T
                lower,upper = corners.min(0),corners.max(0)
                box = np.clip([lower[0]/w,lower[1]/h,upper[0]/w,upper[1]/h],0,1)
                if flip: box[[0,2]] = 1-box[[2,0]]
                if box[2]>box[0] and box[3]>box[1]: targets.append([c,*box.tolist()])
            noise = rng.normal(0,settings['noise_std']*255,out.shape)
            out = np.clip(out.astype(float)+noise,0,255).astype(np.uint8)
            stem = 'classical_'+identity([row['export_stem'],seed,repetition,settings])[:24]
            result.append(export_image(output,stem,out,targets,row,{'method':'classical',
                'source_stem':row['export_stem'],'angle':angle,'flip':flip,'seed':seed,'settings':settings}))
    write_json(output/'manifest.json',{'status':'complete','records':result})
    return result


def paste_patch(background, patch, placement):
    """Poisson-blend a generated patch into its rectangle, undoing the crop's quarter turn."""
    x,y,w,h = placement['rectangle_xywh']
    if placement.get('quarter_turn'): patch = np.ascontiguousarray(np.rot90(patch,-1))  # clockwise
    patch = cv2.resize(patch,(w,h))
    mask = np.full((h,w),255,dtype=np.uint8); mask[[0,-1],:]=0; mask[:,[0,-1]]=0
    return cv2.seamlessClone(patch,background,mask,(x+w//2,y+h//2),cv2.NORMAL_CLONE)
