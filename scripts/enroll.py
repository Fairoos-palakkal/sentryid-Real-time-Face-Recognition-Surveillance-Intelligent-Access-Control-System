#!/usr/bin/env python3
"""
SentryID Enrollment CLI
=========================
Interactive tool to enroll a new person into the face recognition gallery.

Workflow:
    1. Prompt for Name and Employee/Student ID
    2. Open webcam with live preview
    3. Auto-capture 5 best frames (ranked by sharpness via Laplacian variance)
    4. Detect face, align to 112×112, generate ArcFace embedding
    5. Average 5 embeddings, save to gallery via EmbeddingGallery
    6. Confirm enrollment

Usage:
    python scripts/enroll.py
    python scripts/enroll.py --name "Alice" --id "EMP001"
    python scripts/enroll.py --source 0 --num-captures 10
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sentryid.enroll")


# ── Sharpness Scoring ───────────────────────────────────────────────────────
def compute_sharpness(image: np.ndarray) -> float:
    """
    Compute face sharpness using Laplacian variance.

    Higher values indicate sharper (less blurry) images.

    Parameters
    ----------
    image : np.ndarray
        Grayscale or BGR image.

    Returns
    -------
    float
        Laplacian variance score.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    return float(laplacian.var())


def compute_face_quality(
    face_crop: np.ndarray,
    confidence: float,
) -> float:
    """
    Composite quality score: sharpness × detection confidence.

    Parameters
    ----------
    face_crop : np.ndarray
        Aligned face crop (112×112).
    confidence : float
        Face detection confidence.

    Returns
    -------
    float
        Combined quality score.
    """
    sharpness = compute_sharpness(face_crop)
    # Normalize sharpness (typical range 0–500+)
    sharpness_norm = min(sharpness / 200.0, 1.0)
    return sharpness_norm * confidence


# ── Capture Frame with Overlay ───────────────────────────────────────────────
def draw_enrollment_overlay(
    frame: np.ndarray,
    name: str,
    captured: int,
    total: int,
    bbox: Optional[np.ndarray] = None,
    quality: float = 0.0,
    status: str = "Scanning...",
) -> np.ndarray:
    """Draw enrollment UI overlay on the frame."""
    overlay = frame.copy()
    h, w = overlay.shape[:2]

    # Semi-transparent header bar
    cv2.rectangle(overlay, (0, 0), (w, 60), (20, 20, 20), -1)
    frame_out = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

    # Title
    cv2.putText(
        frame_out, f"SentryID Enrollment: {name}",
        (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 200), 2,
    )

    # Progress
    progress_text = f"Captured: {captured}/{total}"
    cv2.putText(
        frame_out, progress_text,
        (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1,
    )

    # Quality meter
    quality_color = (
        (0, 255, 0) if quality > 0.6 else
        (0, 200, 255) if quality > 0.3 else
        (0, 0, 255)
    )
    bar_w = int(200 * quality)
    cv2.rectangle(frame_out, (w - 220, 15), (w - 220 + bar_w, 30), quality_color, -1)
    cv2.rectangle(frame_out, (w - 220, 15), (w - 20, 30), (100, 100, 100), 1)
    cv2.putText(
        frame_out, f"Quality: {quality:.2f}",
        (w - 220, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
    )

    # Bounding box
    if bbox is not None:
        x1, y1, x2, y2 = bbox.astype(int)
        cv2.rectangle(frame_out, (x1, y1), (x2, y2), quality_color, 2)

        # Corner accents
        corner_len = 15
        cv2.line(frame_out, (x1, y1), (x1 + corner_len, y1), quality_color, 3)
        cv2.line(frame_out, (x1, y1), (x1, y1 + corner_len), quality_color, 3)
        cv2.line(frame_out, (x2, y1), (x2 - corner_len, y1), quality_color, 3)
        cv2.line(frame_out, (x2, y1), (x2, y1 + corner_len), quality_color, 3)
        cv2.line(frame_out, (x1, y2), (x1 + corner_len, y2), quality_color, 3)
        cv2.line(frame_out, (x1, y2), (x1, y2 - corner_len), quality_color, 3)
        cv2.line(frame_out, (x2, y2), (x2 - corner_len, y2), quality_color, 3)
        cv2.line(frame_out, (x2, y2), (x2, y2 - corner_len), quality_color, 3)

    # Status bar at bottom
    cv2.rectangle(frame_out, (0, h - 35), (w, h), (20, 20, 20), -1)
    cv2.putText(
        frame_out, status,
        (15, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 1,
    )

    # Instructions
    cv2.putText(
        frame_out, "Press 'q' to cancel | Auto-capture when face quality is high",
        (w // 2 - 250, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1,
    )

    return frame_out


# ── Main Enrollment Function ────────────────────────────────────────────────
def run_enrollment(
    name: str,
    person_id: str = "",
    source: int = 0,
    num_captures: int = 5,
    min_quality: float = 0.4,
    capture_interval: float = 0.8,
    gallery_dir: str = "data/gallery",
    show_preview: bool = True,
) -> bool:
    """
    Run the interactive enrollment process.

    Parameters
    ----------
    name : str
        Person's display name.
    person_id : str
        Employee/Student ID.
    source : int
        Camera index.
    num_captures : int
        Number of face captures to take.
    min_quality : float
        Minimum quality score for auto-capture.
    capture_interval : float
        Minimum seconds between captures.
    gallery_dir : str
        Path to gallery directory.
    show_preview : bool
        Whether to show the live preview window.

    Returns
    -------
    bool
        True if enrollment was successful.
    """
    from core.detector import FaceDetector
    from core.recognizer import ArcFaceRecognizer
    from core.gallery import EmbeddingGallery

    logger.info("=" * 50)
    logger.info("SentryID Enrollment")
    logger.info("Name: %s | ID: %s", name, person_id)
    logger.info("Captures: %d | Min Quality: %.2f", num_captures, min_quality)
    logger.info("=" * 50)

    # Initialize components
    try:
        detector = FaceDetector()
        recognizer = ArcFaceRecognizer()
        gallery = EmbeddingGallery(gallery_dir=gallery_dir)
    except Exception as e:
        logger.error("Failed to initialize models: %s", e)
        return False

    # Open camera
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        logger.error("Failed to open camera %d", source)
        return False

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    logger.info("Camera opened. Starting capture...")

    # Capture state
    captured_embeddings: List[np.ndarray] = []
    captured_crops: List[np.ndarray] = []
    last_capture_time = 0.0
    status = "Position your face in the frame..."

    try:
        while len(captured_embeddings) < num_captures:
            ret, frame = cap.read()
            if not ret:
                logger.warning("Frame read failed")
                continue

            # Detect faces
            detections = detector.detect(frame, align=True)
            quality = 0.0
            best_det = None

            if detections:
                # Use the largest face (closest to camera)
                best_det = max(detections, key=lambda d: d.area)
                quality = compute_face_quality(
                    best_det.aligned_face, best_det.confidence
                )

                # Auto-capture if quality is sufficient
                now = time.time()
                if (
                    quality >= min_quality
                    and (now - last_capture_time) >= capture_interval
                    and best_det.aligned_face is not None
                ):
                    # Generate embedding
                    result = recognizer.get_embedding(best_det.aligned_face)
                    captured_embeddings.append(result.embedding)
                    captured_crops.append(best_det.aligned_face.copy())
                    last_capture_time = now

                    count = len(captured_embeddings)
                    status = (
                        f"✓ Captured {count}/{num_captures} "
                        f"(quality={quality:.2f}, infer={result.inference_ms:.0f}ms)"
                    )
                    logger.info(status)

                    # Brief flash effect
                    if show_preview:
                        flash = np.full_like(frame, 255)
                        cv2.imshow("SentryID Enrollment", flash)
                        cv2.waitKey(100)

            # Show preview
            if show_preview:
                display = draw_enrollment_overlay(
                    frame,
                    name=name,
                    captured=len(captured_embeddings),
                    total=num_captures,
                    bbox=best_det.bbox if best_det else None,
                    quality=quality,
                    status=status,
                )
                cv2.imshow("SentryID Enrollment", display)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    logger.info("Enrollment cancelled by user")
                    return False

    finally:
        cap.release()
        if show_preview:
            cv2.destroyAllWindows()

    # ── Verify captures ──────────────────────────────────────────────────
    if len(captured_embeddings) < num_captures:
        logger.error(
            "Only captured %d/%d embeddings. Enrollment incomplete.",
            len(captured_embeddings), num_captures,
        )
        return False

    # ── Enroll in gallery ────────────────────────────────────────────────
    entry = gallery.add_person(
        name=name,
        embeddings=captured_embeddings,
        person_id=person_id,
    )

    logger.info("=" * 50)
    logger.info(
        "✓ %s enrolled successfully!",
        name,
    )
    logger.info(
        "  ID: %s | Samples: %d | Gallery: %d persons",
        person_id, entry.num_samples, gallery.num_persons,
    )
    logger.info("=" * 50)

    print(f"\n✓ {name} enrolled. {num_captures} embeddings stored.\n")
    return True


# ── CLI Entry Point ──────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="SentryID Face Enrollment CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python scripts/enroll.py
    python scripts/enroll.py --name "Alice" --id "EMP001"
    python scripts/enroll.py --name "Bob" --source 1 --captures 10
    python scripts/enroll.py --name "Charlie" --no-preview
        """,
    )
    parser.add_argument("--name", type=str, default=None, help="Person's name")
    parser.add_argument("--id", type=str, default="", help="Employee/Student ID")
    parser.add_argument("--source", type=int, default=0, help="Camera index")
    parser.add_argument("--captures", type=int, default=5, help="Number of captures")
    parser.add_argument("--min-quality", type=float, default=0.4, help="Min quality threshold")
    parser.add_argument("--gallery-dir", type=str, default="data/gallery", help="Gallery path")
    parser.add_argument("--no-preview", action="store_true", help="Disable live preview")

    args = parser.parse_args()

    # Interactive prompts if name not provided
    name = args.name
    person_id = args.id

    if name is None:
        print("\n" + "=" * 50)
        print("  SentryID — Face Enrollment")
        print("=" * 50)
        name = input("\n  Enter Name: ").strip()
        if not name:
            print("  ✗ Name is required.")
            sys.exit(1)

    if not person_id:
        person_id = input("  Enter Employee/Student ID (optional): ").strip()

    print()

    success = run_enrollment(
        name=name,
        person_id=person_id,
        source=args.source,
        num_captures=args.captures,
        min_quality=args.min_quality,
        gallery_dir=args.gallery_dir,
        show_preview=not args.no_preview,
    )

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
