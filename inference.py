# Import libraries
import argparse
import time
import cv2
import numpy as np
import supervision as sv
from tqdm import tqdm
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction, get_prediction
from trackers import ByteTrackTracker
# Import self-made scripts and classes
from src.sahi_to_detections import sahi_to_detections
from src.movement_analyzer import MovementAnalyzer

VISDRONE_CLASSES = [
    "pedestrian", "people", "bicycle", "car", "van",
    "truck", "tricycle", "awning-tricycle", "bus", "motor"
]

def parse_args():
    examples = """Örnek Kullanımlar:
    # 1. TensorRT FP16 motoru ile varsayılan video işleme:
    python inference.py --weights models/trained_yolo26s.engine --source drone_sample.mp4 --output out.mp4

    # 2. PyTorch (.pt) modeli ve özel güven/alan eşiği ile çalıştırma:
    python inference.py --weights models/trained_yolo26s.pt --source test.mp4 --conf 0.30 --area-thresh 6000
    """
    parser = argparse.ArgumentParser(
        description="İHA Görüntülerinde Gerçek Zamanlı Küçük Hedef Tespiti ve Takibi",
        epilog=examples,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--weights", type=str, default="models/trained_yolo26s.engine", help=".pt veya .engine ağırlık yolu")
    parser.add_argument("--source", type=str, default="drone_sample.mp4", help="Giriş video yolu")
    parser.add_argument("--output", type=str, default="out.mp4", help="Çıkış video yolu")
    parser.add_argument("--conf", type=float, default=0.25, help="Tespit güven eşiği")
    parser.add_argument("--slice-size", type=int, default=512, help="SAHI dilim boyutu")
    parser.add_argument("--area-thresh", type=float, default=5000.0, help="Adaptif SAHI/Full-Frame geçiş alan eşiği (px^2)")
    parser.add_argument("--device", type=str, default="cuda:0", help="Çıkarım cihazı")
    return parser.parse_args()

def main():
    # Load args
    args = parse_args()

    # Load detection model
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=args.weights,
        confidence_threshold=args.conf,
        device=args.device
    )

    # Load source video
    cap = cv2.VideoCapture(args.source)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Load video writer
    out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    # Load byte tracker
    byte_tracker = ByteTrackTracker(
        lost_track_buffer=30,
        frame_rate=int(fps),
        track_activation_threshold=0.35,
        minimum_iou_threshold=0.6,
        minimum_consecutive_frames=3
    )

    # Load Movement Analyzer
    move_analyzer = MovementAnalyzer(fps=fps, max_history=30, track_window=10, motion_treshold=0.75)

    # Initialize Median Area and Latencies variables
    median_area = 0.0
    latencies = []

    # Process each frame
    for frame_num in tqdm(range(total_frames), desc="İşleniyor"):
        # Read frame
        ret, frame = cap.read()
        if not ret:
            break

        # Start counter and get predictions
        t0 = time.perf_counter()
        # If median area is less than threshold area, use sliced inference
        use_sahi = median_area < args.area_thresh
        if use_sahi:
            result = get_sliced_prediction(
                frame,
                detection_model,
                slice_height=args.slice_size,
                slice_width=args.slice_size,
                overlap_height_ratio=0.2,
                overlap_width_ratio=0.2,
                verbose=0
            )
        else:
            result = get_prediction(frame, detection_model, verbose=0)

        detections = sahi_to_detections(result).with_nms(threshold=0.5, class_agnostic=True)
        detections = byte_tracker.update(detections)
        if detections.tracker_id is not None:
            detections = detections[detections.tracker_id != -1]
        else:
            detections = sv.Detections.empty()

        if len(detections) > 0:
            # Calculate median area for SAHI usage decision 
            widths = detections.xyxy[:, 2] - detections.xyxy[:, 0]
            heights = detections.xyxy[:, 3] - detections.xyxy[:, 1]
            median_area = float(np.median(widths * heights))
            for xyxy, confidence, class_id, tracker_id in zip(
                detections.xyxy, detections.confidence, detections.class_id, detections.tracker_id
            ):
                # Get state from movement analyzer
                state = move_analyzer.comp_update(tracker_id, xyxy)
                x1, y1, x2, y2 = state["bbox"]
                cx, cy = state["center"]
                # Draw track box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                # Draw trajectory
                speed_text = ""
                if state["is_moving"]:
                    speed_text = f" {state['speed']:.1f}L/s"
                    cv2.arrowedLine(frame, (cx, cy), state["trajectory"], (0, 0, 255), 2, tipLength=0.3)
                    cv2.polylines(frame, [state["points"]], isClosed=False, color=(0, 255, 255), thickness=2)
                # Put tracker information on track box    
                class_name = VISDRONE_CLASSES[int(class_id)]
                # Make label just ID for dense detections
                if len(detections) > 50:
                    label = f"ID:{tracker_id}"
                else:
                    label = f"ID:{tracker_id} {class_name} {confidence:.2f}{speed_text}"
                cv2.putText(
                    frame, label, (x1, max(y1 - 5, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA
                )
        else:
            median_area = 0.0
        # Add latency to history and Write Video Frame
        latencies.append((time.perf_counter() - t0) * 1000.0)
        mode_tag = "SAHI" if use_sahi else "FULL-FRAME"
        cv2.putText(frame, f"Mode: {mode_tag} | Targets: {len(detections)}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        out.write(frame)

    # Release Video Capture and Writer
    cap.release()
    out.release()

    # Output Message
    avg_ms = float(np.mean(latencies))
    print(f"\nTamamlandı -> Ortalama Gecikme: {avg_ms:.1f} ms/frame | Ortalama FPS: {1000.0 / avg_ms:.2f}")

if __name__ == "__main__":
    main()
