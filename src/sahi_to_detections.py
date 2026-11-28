import numpy as np
import supervision as sv

# Converts SAHI Results to Supervision Detections
def sahi_to_detections(sahi_result) -> sv.Detections:
    preds = sahi_result.object_prediction_list
    if not preds:
        return sv.Detections.empty()

    xyxy = np.array([p.bbox.to_xyxy() for p in preds], dtype=np.float32)
    confidence = np.array([p.score.value for p in preds], dtype=np.float32)
    class_id = np.array([p.category.id for p in preds], dtype=int)

    return sv.Detections(
        xyxy=xyxy,
        confidence=confidence,
        class_id=class_id
    )
