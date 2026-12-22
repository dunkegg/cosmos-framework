#!/usr/bin/env python3
"""Compare RoboFailAtlas FD predictions using exact sample names from JSONL."""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def samples(root):
    rows = {}
    for line in (root / 'samples.jsonl').read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        name = row['name']
        if name in rows:
            raise ValueError(f'Duplicate sample: {name}')
        rows[name] = row
    return rows


def prediction(root, name):
    files = list((root / 'prediction').rglob('*.mp4'))
    matches = [p for p in files if p.stem == name or name in p.relative_to(root / 'prediction').parts[:-1]]
    if len(matches) != 1:
        raise ValueError(f'{name}: expected one prediction in {root}, found {matches}. Inspect prediction filenames.')
    return matches[0]


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    fps = cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    if not frames:
        raise ValueError(f'Cannot decode {path}')
    return frames, fps


def local_path(value, root):
    p = Path(value)
    return p if p.is_absolute() else root / p


def align(frames, width, height, mode):
    result = []
    for frame in frames:
        h, w = frame.shape[:2]
        if mode == 'center-crop':
            ratio = width / height
            if w / h > ratio:
                nw = round(h * ratio); x = (w - nw) // 2
                frame = frame[:, x:x+nw]
            else:
                nh = round(w / ratio); y = (h - nh) // 2
                frame = frame[y:y+nh, :]
        result.append(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA if frame.shape[0] >= height and frame.shape[1] >= width else cv2.INTER_LINEAR))
    return result


def metrics(gt, pred, lpips_model, device):
    mse = float(np.mean((gt.astype(np.float64) - pred.astype(np.float64)) ** 2) / 255**2)
    psnr = -10 * math.log10(max(mse, 1e-12))
    ssim = float(structural_similarity(gt, pred, channel_axis=2, data_range=255))
    lp = None
    if lpips_model is not None:
        import torch
        def tensor(x):
            return torch.from_numpy(cv2.cvtColor(x, cv2.COLOR_BGR2RGB)).permute(2,0,1).unsqueeze(0).float().to(device) / 127.5 - 1
        with torch.inference_mode():
            lp = float(lpips_model(tensor(gt), tensor(pred)).item())
    return dict(mse=mse, psnr=psnr, ssim=ssim, lpips=lp)


def mean_metrics(rows):
    return {k: float(np.mean([r[k] for r in rows if r[k] is not None])) if any(r[k] is not None for r in rows) else None for k in ('mse','psnr','ssim','lpips')}


def write_csv(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def panel(frame, title, detail):
    h,w = frame.shape[:2]
    out = np.full((h+76,w,3), 24, np.uint8)
    out[38:38+h] = frame
    cv2.putText(out,title,(8,25),cv2.FONT_HERSHEY_SIMPLEX,0.58,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(out,detail,(8,h+62),cv2.FONT_HERSHEY_SIMPLEX,0.42,(255,255,255),1,cv2.LINE_AA)
    return out


def label(m):
    if m is None:
        return 'Condition frame (excluded)'
    lp = 'N/A' if m['lpips'] is None else f"{m['lpips']:.3f}"
    return f"PSNR {m['psnr']:.2f} | SSIM {m['ssim']:.3f} | LPIPS {lp}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--split', default='overfit')
    p.add_argument('--baseline', default='baseline')
    p.add_argument('--model', default='overfit500')
    p.add_argument('--output-dir', type=Path)
    p.add_argument('--width', type=int, default=480)
    p.add_argument('--height', type=int, default=360)
    p.add_argument('--align', choices=['resize','center-crop'], default='resize')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--skip-lpips', action='store_true')
    p.add_argument('--prediction-offset', type=int, choices=[0,1], default=0, help='0: prediction includes condition frame; 1: prediction starts at first future frame')
    a = p.parse_args()
    if min(a.width,a.height)<32 or a.width%2 or a.height%2:
        p.error('width and height must be even and >=32')
    bdir, mdir = a.root/a.baseline/a.split, a.root/a.model/a.split
    out = a.output_dir or a.root/'comparison'/a.split
    out.mkdir(parents=True,exist_ok=True)
    bs, ms = samples(bdir), samples(mdir)
    
    # Only compare real-action samples
    bs = {k: v for k, v in bs.items() if k.endswith("_real")}
    ms = {k: v for k, v in ms.items() if k.endswith("_real")}
    names = sorted(set(bs)&set(ms))
    
    if set(bs) != set(ms):
        raise ValueError(
            f'Sample sets differ: '
            f'baseline-only={set(bs)-set(ms)}, '
            f'model-only={set(ms)-set(bs)}'
        )

    if not bs:
        raise ValueError("No real-action samples found")

    if not names:
        raise ValueError('No matching samples')
    lp = None
    if not a.skip_lpips:
        import lpips
        lp = lpips.LPIPS(net='alex').eval().to(a.device)
    rows, frame_rows, errors = [], [], []
    for name in names:
        try:
            b,m = bs[name],ms[name]
            for key in ('prompt','seed','fps','action_chunk_size','domain_name','model_mode','view_point','image_size'):
                if b.get(key)!=m.get(key):
                    raise ValueError(f'Input mismatch: {key}')
            for key in ('vision_path','action_path'):
                if local_path(b[key],bdir).read_bytes()!=local_path(m[key],mdir).read_bytes():
                    raise ValueError(f'Input bytes differ: {key}')
            gtpath = local_path(m['vision_path'],mdir).parent/'ground_truth.mp4'
            gt,gfps = read_video(gtpath)
            bp,bfps = read_video(prediction(bdir,name))
            mp,mfps = read_video(prediction(mdir,name))
            expected = int(m['action_chunk_size'])+1
            if len(gt)!=expected or len(bp)!=expected-a.prediction_offset or len(mp)!=expected-a.prediction_offset:
                raise ValueError(f'Frame counts GT/baseline/model={len(gt)}/{len(bp)}/{len(mp)}; expected {expected}/{expected-a.prediction_offset}/{expected-a.prediction_offset}. Check temporal alignment.')
            fps = float(m['fps'])
            if any(abs(f-fps)>0.15 for f in (gfps,bfps,mfps)):
                raise ValueError(f'FPS mismatch GT/baseline/model={gfps}/{bfps}/{mfps}; expected {fps}')
            gt,bp,mp = [align(x,a.width,a.height,a.align) for x in (gt,bp,mp)]
            if a.prediction_offset:
                bp.insert(0,gt[0]); mp.insert(0,gt[0])
            bm,mm = [],[]
            for i in range(1,expected):
                bm.append(metrics(gt[i],bp[i],lp,a.device)); mm.append(metrics(gt[i],mp[i],lp,a.device))
            path = out/f'{name}_comparison.mp4'
            writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(a.width*3,a.height+76))
            if not writer.isOpened():
                raise RuntimeError(f'Cannot create {path}')
            try:
                for i in range(expected):
                    writer.write(np.concatenate([panel(gt[i],'Ground Truth',f'Frame {i}/{expected-1}'),panel(bp[i],a.baseline,label(bm[i-1] if i else None)),panel(mp[i],a.model,label(mm[i-1] if i else None))],axis=1))
            finally:
                writer.release()
            bmean,mmean=mean_metrics(bm),mean_metrics(mm)
            row=dict(sample=name, evaluated_frames=expected-1)
            for k in bmean:
                row[f'baseline_{k}']=bmean[k]; row[f'model_{k}']=mmean[k]
                row[f'delta_{k}']=None if bmean[k] is None else mmean[k]-bmean[k]
            rows.append(row)
            for i,(x,y) in enumerate(zip(bm,mm),1):
                frame_rows.append(dict(sample=name,frame=i,**{f'baseline_{k}':v for k,v in x.items()},**{f'model_{k}':v for k,v in y.items()}))
            print(f'[OK] {name}: {path}',flush=True)
        except Exception as e:
            errors.append(dict(sample=name,error=str(e)))
            print(f'[ERROR] {name}: {e}',flush=True)
    write_csv(out/'metrics_per_sample.csv',rows)
    write_csv(out/'metrics_per_frame.csv',frame_rows)
    overall={k:float(np.mean([r[k] for r in rows if r[k] is not None])) if any(r[k] is not None for r in rows) else None for k in rows[0] if k not in ('sample','evaluated_frames')} if rows else {}
    summary=dict(split=a.split,baseline=a.baseline,model=a.model,matched=len(names),evaluated=len(rows),failed=errors,alignment=a.align,resolution=[a.width,a.height],prediction_offset=a.prediction_offset,aggregation='mean of frame metrics per sample, then equal-weight sample mean; delta=model-baseline; PSNR capped at 120 dB',overall=overall)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    print(json.dumps(summary,indent=2))
    if errors:
        raise SystemExit(1)

if __name__=='__main__':
    main()