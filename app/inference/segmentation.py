from inference.customization import CustomModel
from ultralytics.trackers.byte_tracker import BYTETracker
from types import SimpleNamespace
from video_utils import get_video_properties

class SegmentationProcessor:

    def __init__(self, model_path, classes, confidences_threshold, img_size, iou_threshold, device, verbose):
        self.model = CustomModel(model_path)
        self.model.to(device)
        self.classes = classes
        self.verbose = verbose
        self.confidences_threshold = confidences_threshold
        self.img_size = img_size
        self.iou_threshold = iou_threshold
        self.device = device

        # Configuración del tracker ByteTrack
        video_props = get_video_properties()
        stride = video_props.get("stride", 1)  # Asume stride=1 si no está definido
        frame_rate = video_props["fps"] // stride if stride > 1 else video_props["fps"]
        
        tracker_args = SimpleNamespace(
            tracker_type="bytetrack", # Indica el tipo de tracker a usar.
            track_high_thresh=0.1, # Si la confianza de la detección es mayor que este valor, se asocia con una pista.
            track_low_thresh=0.1, # Permite que el tracker sea más tolerante y no descarte objetos con baja confianza inmediatamente.
            new_track_thresh=0.5, # Si una detección supera este valor y no coincide con ninguna pista existente, se crea una nueva pista.
            match_thresh=0.01, # Umbral más permisivo para decidir si una detección coincide con una pista existente.
            track_buffer=int(1*frame_rate), # Mayor persistencia para recuperar objetos ocultos temporalmente.
            fuse_score=False, # Indica si se debe combinar la puntuación de la detección con la puntuación de la pista.
        )
        self.tracker = BYTETracker(tracker_args, frame_rate=frame_rate)

    def seg_callback(self, frame, idx):
        results = self.model.track(
            frame,
            classes=self.classes,
            conf=min(self.confidences_threshold.values()),
            confidences=self.confidences_threshold,
            device=self.device,
            imgsz=self.img_size,
            iou=self.iou_threshold,
            batch=1,
            stream=False,
            retina_masks=False,
            verbose=self.verbose,
            half=self.device == 'cuda:0',
            int8=self.device == 'cuda:0',
            tracker="bytetrack.yaml",
            persist=True,
        )
        # Visualize the results
        return results[0]
            

