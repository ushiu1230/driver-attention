"""Render a complete prepared recording with saliency and unchanged CSV gaze.

Local audit utility; outputs and this audit script remain outside Git's allowlist.
"""
import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def images_by_frame(folder):
    files = {}
    for path in folder.iterdir():
        if path.suffix.lower() not in ('.jpg', '.jpeg'):
            continue
        frame = int(path.stem)
        if frame in files:
            raise ValueError(f'Duplicate frame {frame} in {folder}')
        files[frame] = path
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fps', type=float, default=30)
    args = parser.parse_args()
    if args.fps <= 0:
        parser.error('fps must be positive')
    cv2.setNumThreads(1)
    csv_path = args.record / 'sim_gaze_df.csv'
    csv_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    table = pd.read_csv(csv_path)
    frame_values = pd.to_numeric(table['Frame'], errors='raise').to_numpy(dtype=float)
    if not np.isfinite(frame_values).all() or not (frame_values == np.floor(frame_values)).all():
        raise ValueError('CSV Frame IDs must be finite integers')
    ids = frame_values.astype(np.int64).tolist()
    if not ids or ids != sorted(set(ids)) or ids[0] < 1:
        raise ValueError('CSV Frame IDs must be positive, unique and increasing')
    rgb_files = images_by_frame(args.record / 'rgb')
    sal_files = images_by_frame(args.record / 'saliency')
    if set(ids) != set(rgb_files) or set(ids) != set(sal_files):
        raise ValueError('RGB/saliency frame IDs do not exactly match CSV')
    geometry = json.loads((args.record / 'preprocessing.json').read_text())
    if geometry['version'] != 1 or geometry['resize_mode'] != 'stretch' or geometry['csv_coordinates'] != 'unchanged':
        raise ValueError('Unsupported coordinate geometry')
    height, width = geometry['image_size']
    gaze_height, gaze_width = geometry['gaze_source_size']
    if min(height, width, gaze_height, gaze_width) < 1:
        raise ValueError('Invalid geometry dimensions')
    # Labels live outside the image canvas; markers use the exact training scale.
    label_height = 48
    video_height = 2 * (height + label_height)
    video_width = width + width % 2
    video_height += video_height % 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.stem + '.partial.mp4')
    log_path = args.output.with_suffix('.ffmpeg.log')
    command = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
               '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{video_width}x{video_height}',
               '-r', str(args.fps), '-i', 'pipe:0', '-an', '-c:v', 'libx264',
               '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(partial)]
    rows = []
    x_axis, y_axis = np.arange(width), np.arange(height)
    start = time.perf_counter()
    with log_path.open('wb') as log:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log)
        try:
            for index, frame_id in enumerate(ids):
                rgb = cv2.imread(str(rgb_files[frame_id]), cv2.IMREAD_COLOR)
                sal = cv2.imread(str(sal_files[frame_id]), cv2.IMREAD_GRAYSCALE)
                if rgb is None or sal is None or rgb.shape[:2] != (height, width) or sal.shape != (height, width):
                    raise ValueError(f'Unreadable or incorrectly sized images at frame {frame_id}')
                raw_x, raw_y = float(table.iloc[index].gaze_x), float(table.iloc[index].gaze_y)
                finite = math.isfinite(raw_x) and math.isfinite(raw_y)
                source_valid = finite and 0 <= raw_x < gaze_width and 0 <= raw_y < gaze_height
                px = round(raw_x * width / gaze_width) if finite else None
                py = round(raw_y * height / gaze_height) if finite else None
                mapped_valid = finite and 0 <= px < width and 0 <= py < height
                mass = float(sal.sum(dtype=np.float64))
                cx = float(sal.sum(axis=0, dtype=np.float64) @ x_axis / mass) if mass else None
                cy = float(sal.sum(axis=1, dtype=np.float64) @ y_axis / mass) if mass else None
                distance = math.hypot(cx-px, cy-py) if mass and mapped_valid else None
                color = cv2.applyColorMap(sal, cv2.COLORMAP_JET)
                alpha = (sal.astype(np.float32) / 255 * 0.65)[..., None]
                overlay = np.clip(rgb * (1-alpha) + color * alpha, 0, 255).astype(np.uint8)
                if mass:
                    cv2.drawMarker(overlay, (round(cx), round(cy)), (255,255,255), cv2.MARKER_TILTED_CROSS, 10, 1)
                if mapped_valid:
                    for panel in (rgb, overlay):
                        cv2.circle(panel, (px,py), 9, (0,0,0), 3, cv2.LINE_AA)
                        cv2.drawMarker(panel, (px,py), (255,255,0), cv2.MARKER_CROSS, 17, 2, cv2.LINE_AA)
                canvas = np.zeros((video_height, video_width, 3), np.uint8)
                second = label_height + height
                canvas[label_height:label_height+height, :width] = rgb
                canvas[second+label_height:second+label_height+height, :width] = overlay
                seconds = index / args.fps
                title = f'Frame {frame_id:06d} | {index+1}/{len(ids)} | {seconds:.2f}s | RGB + CSV gaze (cyan +)'
                coords = f'CSV ({raw_x:.2f}, {raw_y:.2f}) -> pixel ({px}, {py}) | source canvas {gaze_width}x{gaze_height}'
                for text, top in [(title,18), (coords,38),
                                  ('RGB + saliency heatmap | cyan +: CSV gaze | white x: saliency centroid',second+18),
                                  (f'Gaze in source: {source_valid} | mapped in image: {mapped_valid} | centroid distance: {distance if distance is not None else float("nan"):.2f}px',second+38)]:
                    cv2.putText(canvas, text, (8,top), cv2.FONT_HERSHEY_SIMPLEX, .48, (240,240,240), 1, cv2.LINE_AA)
                process.stdin.write(canvas.tobytes())
                rows.append({'Frame':frame_id,'time_seconds':seconds,'gaze_x_csv':raw_x,'gaze_y_csv':raw_y,
                             'gaze_x_image':px,'gaze_y_image':py,'gaze_source_valid':source_valid,
                             'gaze_mapped_valid':mapped_valid,'saliency_nonzero':mass>0,
                             'saliency_centroid_x':cx,'saliency_centroid_y':cy,'centroid_distance_px':distance})
                if (index+1) % 500 == 0:
                    print(f'Rendered {index+1}/{len(ids)} ({time.perf_counter()-start:.1f}s)', flush=True)
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError(f'ffmpeg failed; see {log_path}')
        except BaseException:
            if process.stdin and not process.stdin.closed:
                process.stdin.close()
            process.wait()
            raise
    probe = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0',
                       '-show_entries','stream=nb_frames,width,height,codec_name:format=duration','-of','json',str(partial)]))
    if int(probe['streams'][0]['nb_frames']) != len(ids):
        raise ValueError('Encoded video frame count mismatch')
    partial.replace(args.output)
    audit = pd.DataFrame(rows)
    audit.to_csv(args.output.with_suffix('.frames.csv'), index=False)
    report = {'record':str(args.record.resolve()),'video':str(args.output.resolve()),
              'frames':len(ids),'fps':args.fps,'duration_seconds':float(probe['format']['duration']),
              'video_bytes':args.output.stat().st_size,'image_size_hw':[height,width],
              'gaze_canvas_hw':[gaze_height,gaze_width], 'frame_ids_match_csv':True,
              'csv_sha256':csv_hash,'csv_unchanged':csv_hash==hashlib.sha256(csv_path.read_bytes()).hexdigest(),
              'source_invalid_gaze':int((~audit.gaze_source_valid).sum()),
              'mapped_invalid_gaze':int((~audit.gaze_mapped_valid).sum()),
              'zero_saliency_frames':int((~audit.saliency_nonzero).sum()),
              'centroid_distance_median_px':float(audit.centroid_distance_px.median()),
              'centroid_distance_p95_px':float(audit.centroid_distance_px.quantile(.95)),
              'render_seconds':time.perf_counter()-start,
              'note':'Centroid distance is diagnostic; a difference alone does not establish corruption. Video is a lossy visualization, not training data.'}
    args.output.with_suffix('.audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
