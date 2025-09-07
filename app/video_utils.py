import cv2
import threading
import os


def get_middle_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    middle_frame_idx = total_frames // 2
    cap.set(cv2.CAP_PROP_POS_FRAMES, middle_frame_idx)
    ret, frame = cap.read()
    cap.release()
    if not ret or frame is None:
        return None
    return frame

def video_processing(video_path, callback, stride=100):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        exit(1)
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if stride > 50:
        for frame_idx in range(0, total_frames, stride):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                if frame_idx >= total_frames:
                    break
                else:
                    continue
            yield callback(frame)
    else:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                if frame_idx >= total_frames:
                    break
                else:
                    continue
            if frame_idx % stride == 0:
                yield callback(frame)
            frame_idx += 1
    cap.release()


def get_video_frames_by_idx(video_path, frame_indices):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {idx: None for idx in frame_indices}
    frames = []
    for frame_idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            frames.append(None)
        else:
            frames.append(frame_idx)
    cap.release()
    return frames

get_video_properties = lambda video_path :  {
    "fps": cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FPS),
    "total_frames": int(cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FRAME_COUNT)),
    "width": int(cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FRAME_WIDTH)),
    "height": int(cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FRAME_HEIGHT)),
    "fourcc": int(cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FOURCC)),
    "duration_sec": float(
        cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FRAME_COUNT) /
        max(cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FPS), 1)
    ),
    "bitrate": int(cv2.VideoCapture(video_path).get(cv2.CAP_PROP_BITRATE)) if hasattr(cv2, 'CAP_PROP_BITRATE') else None,
    "codec": "".join([chr((int(cv2.VideoCapture(video_path).get(cv2.CAP_PROP_FOURCC)) >> 8 * i) & 0xFF) for i in range(4)])
}


