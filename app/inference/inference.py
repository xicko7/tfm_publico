from video_utils import read_video, get_video_properties
import cv2
import time
from inference.segmentation import SegmentationProcessor
from inference.homography import HomographyProcessor
import threading

VERBOSE = False

class InferenceManager:
    def __init__(self, args):
        '''
            args : {seg_model_path, seg_classes, seg_confidences_threshold,\
                  seg_img_size, iou_threshold, kp_model_path, kp_confidence, \
                  kp_img_size, stride, batch, device
                }
        '''
        self.args = args
        self.segmentation_processor: SegmentationProcessor = \
                SegmentationProcessor(model_path=args.seg_model_path,
                                        classes=args.seg_classes,
                                        confidences_threshold=args.seg_confidences_threshold,
                                        img_size=args.seg_img_size,
                                        iou_threshold=args.iou_threshold,
                                        verbose=VERBOSE,
                                        device=args.device)
        
        self.homography_processor:  HomographyProcessor = \
                HomographyProcessor(model_path=args.kp_model_path,
                                    confidence=args.kp_confidence,
                                    img_size=args.kp_img_size,
                                    verbose=VERBOSE,
                                    device=args.device)
        self.processed_frames = []
        self.out = None
        self.next_write_idx = 0


    def process_frame(self, frame, idx):
        # Procesar homografía (si es necesario)
        self.homography_processor.process_frame(frame, idx)
        # Obtener resultados de segmentación y tracking

        seg_result = self.segmentation_processor.seg_callback(frame, idx)
        if self.out is not None:
            # Esperar hasta que sea el turno de este frame para escribir
            while self.next_write_idx < idx:
                pass
            try:
                self.out.write(seg_result.plot())
            except Exception as e:
                print(f"Error al escribir el frame {idx}: {e}")
            self.pbar.update(1)
            self.next_write_idx = idx + 1

    def get_estimated_seconds_remaining(self):
        WARMUP_FRAMES = 5
        ESTIMATED_TIME_FRAMES = 15
        total_frames = get_video_properties()["total_frames"]

        # Warmup
        warmup_stride = total_frames // WARMUP_FRAMES
        read_video(callback=self.process_frame, stride=warmup_stride)
        
        # Compute estimated time remaining
        etr_stride = total_frames // ESTIMATED_TIME_FRAMES
        start_time = time.time()
        read_video(callback=self.process_frame, stride=etr_stride)
        end_time = time.time()
        self.write_buffer = {}
        self.next_write_idx = 0
        return (end_time - start_time) / ESTIMATED_TIME_FRAMES * (total_frames/self.args.stride)

    def run_and_save_segmented_video(self, output_path='output_segmented.mp4'):
        from tqdm import tqdm

        props = get_video_properties()
        fps = props['fps']
        width = props['width']
        height = props['height']
        total_frames = props['total_frames']//self.args.stride

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.out = cv2.VideoWriter(output_path, fourcc,  fps//self.args.stride, (width, height))
        self.pbar = tqdm(total=total_frames, desc="Procesando frames", unit="frame")
        threads = read_video(callback=self.process_frame,
                                    stride=self.args.stride,
                                    offset_secs=0,
                                    max_threads=8)
        for thread in threads: thread.join()
        print(f"Vídeo guardado en {output_path}")
        self.out.release()