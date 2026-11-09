from dataclasses import dataclass
import cv2
import numpy as np

@dataclass
class CrackConfig:
    clahe_clip: float = 2.0
    blackhat_size: int = 21
    wall_min: int = 40
    threshold: int = 50
    threshold_k: float = 2.5
    close_size: int = 3
    min_area: int = 250
    min_length: float = 200.0
    max_width: float = 20.0
    min_elongation: float = 4.0
    max_fill: float = 0.20

def _odd_ksize(value: int, minimum: int = 3) -> int:
    size = max(minimum, int(value))
    return size if size % 2 else size + 1

def _skeletonize(mask: np.ndarray) -> np.ndarray:
    """Morphological skeletonization; returns a one-pixel-wide binary image."""
    skeleton = np.zeros_like(mask)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    remaining = mask.copy()
    while cv2.countNonZero(remaining):
        opened = cv2.morphologyEx(remaining, cv2.MORPH_OPEN, element)
        residue = cv2.subtract(remaining, opened)
        skeleton = cv2.bitwise_or(skeleton, residue)
        remaining = cv2.erode(remaining, element)
    return skeleton

class CrackDetector:
    """Detect dark, linear crack-like structures on concrete using classical CV."""
    def __init__(self, config: CrackConfig | None = None):
        self.cfg = config or CrackConfig()
        self.blackhat_size = _odd_ksize(self.cfg.blackhat_size)
        self.close_size = _odd_ksize(self.cfg.close_size)

    def detect(self, image: np.ndarray, skeleton: bool = False):
        if image is None or image.size == 0:
            raise ValueError("Input image is empty")
        original = image.copy()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()

        clahe = cv2.createCLAHE(clipLimit=float(self.cfg.clahe_clip), tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (self.blackhat_size, self.blackhat_size)
        )
        blackhat = cv2.morphologyEx(enhanced, cv2.MORPH_BLACKHAT, kernel)

        # Normalize local response before combining global and adaptive thresholds.
        response = cv2.normalize(blackhat, None, 0, 255, cv2.NORM_MINMAX)
        _, otsu = cv2.threshold(response, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        adaptive = cv2.adaptiveThreshold(
            response, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, -float(self.cfg.threshold_k)
        )
        # Restrict weak adaptive responses; combine with Otsu for robustness.
        _, floor_mask = cv2.threshold(response, self.cfg.threshold, 255, cv2.THRESH_BINARY)
        mask = cv2.bitwise_and(adaptive, cv2.bitwise_or(otsu, floor_mask))

        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (self.close_size, self.close_size)
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)

        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
        filtered = np.zeros_like(mask)
        components = []
        for label in range(1, count):
            x, y, w, h, area = map(int, stats[label])
            length = float(max(w, h))
            width = float(min(w, h))
            elongation = length / max(width, 1.0)
            fill = float(area / max(w * h, 1))
            if area < self.cfg.min_area or length < self.cfg.min_length:
                continue
            if width > self.cfg.max_width or elongation < self.cfg.min_elongation:
                continue
            if fill > self.cfg.max_fill:
                continue
            filtered[labels == label] = 255
            components.append({
                "x": x, "y": y, "width": w, "height": h,
                "area": area, "length_px": round(length, 1),
                "elongation": round(elongation, 2)
            })

        skeleton_img = _skeletonize(filtered) if skeleton else None
        overlay = original.copy()
        # Blend red pixels over detected crack mask.
        red = np.zeros_like(overlay)
        red[:, :] = (0, 0, 255)
        alpha = 0.72
        active = filtered > 0
        overlay[active] = (
            overlay[active].astype(np.float32) * (1-alpha) +
            red[active].astype(np.float32) * alpha
        ).astype(np.uint8)

        contours, _ = cv2.findContours(filtered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 0, 255), 1)
        return {
            "mask": filtered, "overlay": overlay, "enhanced": enhanced,
            "blackhat": response, "skeleton": skeleton_img,
            "components": components, "count": len(components)
        }
