from pathlib import Path
import cv2
from .detect import CrackDetector, CrackConfig

def process_image(source: str | Path, destination: str | Path, config=None):
    image = cv2.imread(str(source))
    if image is None:
        raise ValueError(f"Cannot read image: {source}")
    result = CrackDetector(config or CrackConfig()).detect(image, skeleton=True)
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), result["overlay"]):
        raise IOError(f"Could not write: {destination}")
    return {"crack_regions": result["count"], "components": result["components"]}

def process_video(source: str | Path, destination: str | Path, config=None, sample_every=1):
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid video dimensions")
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    detector = CrackDetector(config or CrackConfig())
    frame_no = 0
    max_regions = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_no % max(1, int(sample_every)) == 0:
                result = detector.detect(frame)
                frame = result["overlay"]
                max_regions = max(max_regions, result["count"])
                cv2.putText(frame, f"Crack regions: {result['count']}",
                            (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
            writer.write(frame)
            frame_no += 1
    finally:
        cap.release()
        writer.release()
    return {"frames": frame_no, "duration_seconds": round(frame_no / fps, 2),
            "max_regions_in_frame": max_regions}
