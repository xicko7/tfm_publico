from video_utils import get_video_properties
import threading
import numpy as np
import cv2
import torch
from ultralytics import YOLO
from dotenv import load_dotenv
from ultralytics.utils import ThreadingLocked
import os

load_dotenv()

class KeypointProcessor:
    def __init__(self, model_path, confidence, img_size, device, verbose):
        self.model = YOLO(model_path)
        self.model.eval()
        self.model.fuse()
        self.model.to(device)
        self.confidence_threshold = confidence
        self.img_size = img_size
        self.device = device
        self.verbose = verbose
        self.skeleton_path = os.getenv("SKELETON_PATH")
        self.last_H = None
        self.last_idx = None
        self.next_H = None
        self.next_idx = None
        self.lost_indices = []
        self.lost_frames = []
        self.img_skel = cv2.imread(self.skeleton_path)
        self.h_skel, self.w_skel = self.img_skel.shape[:2]
        self.outlier_limits = {
            'H00': (-1.8150175537518494, 3.236413080159728),
            'H01': (-3.2130317158638317, 5.3550528597736555),
            'H02': (-4351.5885818891575, 3836.8020944947443),
            'H10': (-0.8695730973473719, 0.8258271011360132),
            'H11': (-4.228316953816402, 8.949378856904161),
            'H12': (-3412.9918924343856, -100.9137219697495),
            'H20': (-0.0016877287843758376, 0.0020457181055774628),
            'H21': (-0.0074998717523658, 0.0106130863052856),
            'H22': (1.0, 1.0)
        }
        self.ref_points = [
            [0, 0],
            [0, self.h_skel//8],
            [0, int(17/40*self.h_skel)],
            [0, int(23/40*self.h_skel)],
            [0, int(7/8*self.h_skel)],
            [0, self.h_skel],

            [156, self.h_skel//2],
            [self.w_skel//4, self.h_skel//2],

            [self.w_skel//2, 0],
            [self.w_skel//2, int(7/20*self.h_skel)],
            [self.w_skel//2, self.h_skel//2],
            [self.w_skel//2, int(13/20*self.h_skel)],
            [self.w_skel//2, self.h_skel],

            [self.w_skel, 0],
            [self.w_skel, self.h_skel//8],
            [self.w_skel, int(17/40*self.h_skel)],
            [self.w_skel, int(23/40*self.h_skel)],
            [self.w_skel, int(7/8*self.h_skel)],
            [self.w_skel, self.h_skel],
            
            [int(3/4*self.w_skel), self.h_skel//2],
            [int(3/4*self.w_skel), self.h_skel//2],
        
        ]

        self.keys = ['H00','H01','H02','H10','H11','H12','H20','H21','H22']
        video_props = get_video_properties()
        self.filename = os.path.join(os.getenv("OUTPUT_DIR"), video_props['path'].replace("\\", "/").split('/')[-1].split('.')[0] + "_homography.csv")
        self._file_lock = threading.Lock()
        with open(self.filename, "w") as f:
            f.write(f"frame,")
            for k in self.keys:
                f.write(f"{k},")


    def check_inlier(self, H):
        H_flat = H.flatten()
        for i, k in enumerate(self.keys):
            low, high = self.outlier_limits[k]
            if not (low <= H_flat[i] <= high):
                return False
        return True

    def compute_homography(self, keypoints):
        valid_indices = [i for i, kp in enumerate(keypoints) if kp[2] != 0]
        ref_pts = np.array([self.ref_points[i] for i in valid_indices], dtype=np.float32)
        img_pts = np.array([[x, y] for (x, y, v) in keypoints if v != 0], dtype=np.float32)
        if len(ref_pts) == len(img_pts) and len(ref_pts) >= 4:
            H, mask = cv2.findHomography(img_pts, ref_pts, cv2.RANSAC)
            if H is not None and self.check_inlier(H):
                return H
        return None

    def warp_and_overlay(self, frame, H):
        try:
            warped = cv2.warpPerspective(frame, H, (self.w_skel, self.h_skel))
        except cv2.error:
            return None
        overlay = self.img_skel.copy()
        alpha = 0.8
        mask_warped = (warped.sum(axis=2) > 0).astype(np.uint8) * 255
        warped_masked = cv2.bitwise_and(warped, warped, mask=mask_warped)
        overlay = cv2.addWeighted(overlay, alpha, warped_masked, 1-alpha, 0)
        return overlay

    def interpolate_H(self, H1, H2, t):
        # Interpolación lineal simple en el espacio de matrices
        return (1-t)*H1 + t*H2

    def kp_callback(self, frames, indexes):
        dict = self.infer_keypoints(frames, indexes)
        for frame, index in zip(frames, indexes):
            keypoints = dict[index]
            H = self.compute_homography(keypoints) if keypoints is not None else None
            if H is not None:
                # Si había frames perdidos, interpolar y procesar
                if self.lost_indices:
                    self.next_H = H
                    self.next_idx = index
                    self.interpolate_and_write()
                    self.lost_indices = []
                    self.lost_frames = []
                    self.last_H = H
                    self.last_idx = index
                else:
                    with self._file_lock:
                        with open(self.filename, "a") as f:
                            f.write(f"{index},")
                            H_flat = H.flatten()
                            for val in H_flat:
                                f.write(f"{val},")
                            f.write("\n")
                    self.last_H = H
                    self.last_idx = index
            else:
                # Guardar frame e índice para interpolar después
                self.lost_indices.append(index)
                self.lost_frames.append(frame.copy())

    @ThreadingLocked()
    def infer_keypoints(self, frames, indexes):
        kp_dict = {}
        with torch.no_grad():
            results = self.model.predict(frames,
                                conf=self.confidence_threshold,
                                imgsz=self.img_size,
                                verbose=self.verbose,
                                batch=len(frames),
                                max_det=1,
                                device=self.device,
                                half=self.device == 'cuda:0',
                                # int8=self.device == 'cuda:0',
                                stream=False)
        for i, result in enumerate(results):
            kp_dict[indexes[i]] = None
            kpts = result.keypoints.xy
            kpts_conf = result.keypoints.conf
            if kpts.shape[0] == 0:
                continue
            det_kpts = kpts[0]
            det_conf = kpts_conf[0]
            keypoints = []
            for (x, y), conf in zip(det_kpts, det_conf):
                if conf >= self.confidence_threshold:
                    keypoints.append((x, y, conf))
                else:
                    keypoints.append((0, 0, 0))
            num_valid = sum(1 for kp in keypoints if kp[2] > 0)
            del results
            if num_valid >= 4:
                kp_dict[indexes[i]] = keypoints
        return kp_dict
                

    def interpolate_and_write(self):
        if self.last_H is None or self.next_H is None:
            return
        n = len(self.lost_indices)
        for i, (idx, frame) in enumerate(zip(self.lost_indices, self.lost_frames), 1):
            t = i / (n+1)
            H_interp = self.interpolate_H(self.last_H, self.next_H, t)
            # Valid, save in disk
            with self._file_lock:
                with open(self.filename, "a") as f:
                    f.write(f"{idx},")
                    H_flat = H_interp.flatten()
                    for val in H_flat:
                        f.write(f"{val},")
                    f.write("\n")