import os
import requests
from tqdm import tqdm
import cv2
from ultralytics import YOLO
import torch
import numpy as np
import json
import shutil
from ultralytics.data.annotator import auto_annotate

# Read URLs from the file
urls_file_path = "urls.txt" # Make sure this file exists in your Colab environment
if os.path.exists(urls_file_path):
    with open(urls_file_path, 'r') as f:
        urls = f.readlines()

    for idx, url in enumerate(urls):
        url = url.strip() # Remove leading/trailing whitespace and newlines
        if not url: # Skip empty lines
            continue

        video_filename = f"video_{idx}.mp4"
        if os.path.exists(video_filename):
            print(f"{video_filename} already exists. Skipping download.")
        else:
            print(f"Downloading {url} to {video_filename}")
            response = requests.get(url, stream=True)
            response.raise_for_status() # Raise an exception for bad status codes

            # Get the total file size from headers if available
            total_size_in_bytes = int(response.headers.get('content-length', 0))
            block_size = 8192 # 8 Kibibytes

            with open(video_filename, 'wb') as f:
                with tqdm(total=total_size_in_bytes, unit='iB', unit_scale=True, desc=video_filename) as progress_bar:
                    for chunk in response.iter_content(chunk_size=block_size):
                        progress_bar.update(len(chunk))
                        f.write(chunk)
            print(f"Downloaded {video_filename}")

        video_name = os.path.splitext(video_filename)[0]
        VIDEO_OUTPUT_DIR = os.path.join(BASE_OUTPUT_DIR, video_name)
        IMAGES_DIR = os.path.join(VIDEO_OUTPUT_DIR, "images", "train")
        LABELS_DIR = os.path.join(VIDEO_OUTPUT_DIR, "labels", "train")

        os.makedirs(IMAGES_DIR, exist_ok=True)
        os.makedirs(LABELS_DIR, exist_ok=True)

        # Crear data.yaml
        yaml_path = os.path.join(VIDEO_OUTPUT_DIR, "data.yaml")
        data_yaml = {
            "path": ".",
            "train": "images/train",
            "names": {0: "person", 32: "sports ball"}
        }
        with open(yaml_path, "w") as f:
            import yaml
            yaml.dump(data_yaml, f, default_flow_style=False, allow_unicode=True)


        def slice_frame(frame, rows=3, cols=4, overlap_h=OVERLAP_H, overlap_w=OVERLAP_W):
            h, w, _ = frame.shape
            slice_h = int(h / (rows - (rows - 1) * overlap_h))
            slice_w = int(w / (cols - (cols - 1) * overlap_w))
            slices = []
            coords = []
            for i in range(rows):
                for j in range(cols):
                    y1 = int(i * slice_h * (1 - overlap_h))
                    x1 = int(j * slice_w * (1 - overlap_w))
                    y2 = min(y1 + slice_h, h)
                    x2 = min(x1 + slice_w, w)
                    slices.append(frame[y1:y2, x1:x2])
                    coords.append((x1, y1, x2, y2))
            return slices, coords

        # --- Combined Video Processing and Slicing ---
        cap = cv2.VideoCapture(video_filename)
        fps_video = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_interval = int(round(fps_video / FPS))

        frame_idx = 0
        saved_idx = 0

        SLICE_DIR = os.path.join(VIDEO_OUTPUT_DIR, "slices")
        SLICE_LABELS_DIR = os.path.join(VIDEO_OUTPUT_DIR, "slice_labels")
        os.makedirs(SLICE_DIR, exist_ok=True)
        os.makedirs(SLICE_LABELS_DIR, exist_ok=True)

        slice_map = {}

        print(f"Processing and slicing video: {video_filename}")
        with tqdm(total=total_frames // frame_interval, desc="Processing frames") as progress_bar:
            while frame_idx < total_frames:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret:
                    break

                # Save frame
                img_name = f"frame_{saved_idx:05d}.png"
                img_path = os.path.join(IMAGES_DIR, img_name)
                cv2.imwrite(img_path, frame)

                # Slice frame
                slices, coords = slice_frame(frame, rows=3, cols=4)
                slice_names = []
                for idx, (sl, (x1, y1, x2, y2)) in enumerate(zip(slices, coords)):
                    slice_name = f"{img_name.replace('.png', '')}_slice_{idx:02d}.png"
                    slice_path = os.path.join(SLICE_DIR, slice_name)
                    cv2.imwrite(slice_path, sl)
                    slice_names.append((slice_name, (x1, y1, x2, y2)))
                slice_map[img_name] = slice_names

                saved_idx += 1
                frame_idx += frame_interval
                progress_bar.update(1)

        cap.release()
        cv2.destroyAllWindows()


        # --- Anotación automática de slices ---
        from pathlib import Path
        from ultralytics.data.annotator import auto_annotate

        print(f"Annotating slices for {video_filename}")
        auto_annotate(
            data=SLICE_DIR,
            det_model=YOLO_MODEL_PATH,
            sam_model=SAM_MODEL_PATH,
            device="",
            conf=0.1,
            iou=0.45,
            imgsz=640,
            max_det=20,
            classes=CLASSES_TO_TRACK,
            output_dir=SLICE_LABELS_DIR
        )

        # --- Recomposición de anotaciones ---
        def adjust_yolo_segmentation_line(line, x_offset, y_offset, orig_w, orig_h, slice_w, slice_h):
            parts = line.strip().split()
            if len(parts) < 2:
                return line
            cls = parts[0]
            segs = parts[1:]
            new_segs = []
            for i in range(0, len(segs), 2):
                x = float(segs[i]) * slice_w + x_offset
                y = float(segs[i+1]) * slice_h + y_offset
                new_x = x / orig_w
                new_y = y / orig_h
                # Limitar a [0,1] por si el solapamiento genera valores fuera de rango
                new_x = min(max(new_x, 0.0), 1.0)
                new_y = min(max(new_y, 0.0), 1.0)
                new_segs.extend([str(new_x), str(new_y)])
            return f"{cls} {' '.join(new_segs)}"

        print(f"Recomposing annotations for {video_filename}")
        for frame_name, slices in tqdm(slice_map.items(), desc="Recomposing annotations"):
            frame_path = os.path.join(IMAGES_DIR, frame_name)
            frame = cv2.imread(frame_path)
            h, w, _ = frame.shape
            all_lines = []
            for idx, (slice_name, (x1, y1, x2, y2)) in enumerate(slices):
                label_file = os.path.join(SLICE_LABELS_DIR, slice_name.replace('.png', '.txt'))
                if not os.path.exists(label_file):
                    continue
                with open(label_file, 'r') as f:
                    for line in f:
                        adj_line = adjust_yolo_segmentation_line(
                            line, x1, y1, w, h, x2-x1, y2-y1
                        )
                        all_lines.append(adj_line)
            # Guardar anotación combinada
            out_label_file = os.path.join(LABELS_DIR, frame_name.replace('.png', '.txt'))
            with open(out_label_file, 'w') as f:
                for l in all_lines:
                    f.write(l + '\n')

        # --- Limpieza de slices y anotaciones de slices ---
        print(f"Cleaning up temporary files for {video_filename}")
        shutil.rmtree(SLICE_DIR)
        shutil.rmtree(SLICE_LABELS_DIR)

        print(f"Anotación completada. Etiquetas en: {LABELS_DIR}")

        # Zip the annotations directory for the test video without including the intermediate directories
        import os
        import zipfile

        output_filename = video_name + '.zip'

        print(f"Creating zip file: {output_filename}")
        with zipfile.ZipFile(output_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(VIDEO_OUTPUT_DIR):
                # Determine the relative path within the zip archive
                relative_dir = os.path.relpath(root, VIDEO_OUTPUT_DIR)
                for file in files:
                    file_path = os.path.join(root, file)
                    # Write the file to the zip, keeping the relative path
                    zipf.write(file_path, os.path.join(relative_dir, file))

        print(f'Successfully created {output_filename}')
        shutil.rmtree(VIDEO_OUTPUT_DIR)
        print(f"Deleting {video_filename}")
        os.remove(video_filename)
        print(f"Deleted {video_filename}")


else:
    print(f"Error: The file {urls_file_path} was not found.")