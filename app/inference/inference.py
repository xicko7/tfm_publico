import traceback
import os
import cv2
import time
from video_utils import read_video, get_video_properties
from inference.segmentation import SegmentationProcessor
from inference.keypoint import KeypointProcessor
from inference.customization import CustomPredictor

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
                                        device=args.device,
                                        stride=args.stride)
        
        self.homography_processor:  KeypointProcessor = \
                KeypointProcessor(model_path=args.kp_model_path,
                                    confidence=args.kp_confidence,
                                    img_size=args.kp_img_size,
                                    verbose=VERBOSE,
                                    device=args.device)
        self.seg_results = {}
        


    def process_frame(self, tuples):
        try:
            frames = [t[0] for t in tuples]
            indexes = [t[1] for t in tuples]
            # Procesar homografía
            self.homography_processor.kp_callback(frames, indexes)    
            # Obtener resultados de segmentación y tracking
            results = self.segmentation_processor.seg_callback(frames, indexes)
            for i, result in enumerate(results):
                self.seg_results[indexes[i]] = result
        
        except Exception as e:
            traceback.print_exc()
        finally:
            for i in indexes:
                if i not in self.seg_results.keys():
                    self.seg_results[i] = None

    def get_estimated_seconds_remaining(self):
        WARMUP_FRAMES = 2
        ESTIMATED_TIME_FRAMES = 10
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

    def postprocess_frame(self, result, out = None):
        tracking = self.segmentation_processor.tracker.update(result.boxes.cpu())
        if out is not None:
            # Usa los resultados de tracking de ultralytics para dibujar sobre el frame original
            frame = result.orig_img  # ultralytics guarda el frame original aquí
            for track in tracking:
                box = track[:4].astype(int)  # x1, y1, x2, y2
                track_id = int(track[4])
                # Dibuja el bounding box
                cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0,255,0), 2)
                # Dibuja el ID
                cv2.putText(frame, f'ID {track_id}', (box[0], box[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            out.write(frame)

    def run_and_save_segmented_video(self, duration_sec=None, max_threads=1):
        from tqdm import tqdm
        import torch
        props = get_video_properties()

        if duration_sec is None:
            duration_sec = props['duration_sec']
        else:
            duration_sec = min(duration_sec, props['duration_sec'])

        fps = props['fps']
        width = props['width']
        height = props['height']
        total_frames = int(fps*duration_sec//self.args.stride)
        output_path = os.path.join(os.getenv("OUTPUT_DIR"), props['path'].replace("\\", "/").split('/')[-1].split('.')[0] + "_segmented.mp4")


        print("Starting video processing...")
        threads, stop_event = read_video(callback=self.process_frame,
                                         stride=self.args.stride,
                                         offset_secs=0,
                                         max_duration_sec=duration_sec,
                                         batch_size=self.args.batch,
                                         max_threads=max_threads)

        try:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc,  fps//self.args.stride, (width, height))
            TIMEOUT_SECONDS = 10  # Tiempo máximo de espera por frame
            for i in tqdm(range(total_frames), unit="frame"):
                start_wait = time.time()
                while i not in self.seg_results.keys():
                    if time.time() - start_wait > TIMEOUT_SECONDS:
                        print(f"Timeout esperando el frame {i}. Se omite.")
                        self.seg_results[i] = None
                        break
                    time.sleep(1)
                    torch.cuda.empty_cache()
                if self.seg_results[i] is not None:
                    self.postprocess_frame(self.seg_results[i], out=out)
                del self.seg_results[i]
            out.release()
        except Exception as e:
            import traceback
            traceback.print_exc()
            stop_event.set()
        finally:
            for thread in threads:
                thread.join()

def pre_stream_callback(predictor: CustomPredictor):
    frames = predictor.batch
    idxs = predictor.relative_frame_idx
    predictor.homography_processor.kp_callback(frames, idxs)    

    # model.add_callback("on_predict_batch_start", my_callback)
    # results = model.predict(source="image.jpg", my_custom_arg="hello")