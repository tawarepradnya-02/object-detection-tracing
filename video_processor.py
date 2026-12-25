
import cv2
import os
import tempfile
import subprocess
import imageio_ffmpeg

from ultralytics import YOLO


# Load YOLO model
model = YOLO("yolo11s.pt")


# Road object classes
ROAD_CLASSES = {
    0: "Person",
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck"
}


def process_video(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise ValueError("Unable to open video file.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 30

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    raw_file = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".mp4"
    )

    raw_path = raw_file.name
    raw_file.close()

    output_file = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".mp4"
    )

    output_path = output_file.name
    output_file.close()

    writer = cv2.VideoWriter(
        raw_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        max(fps / 3, 1),
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise ValueError("Unable to create processed video.")

    unique_tracks = {}
    processed_frames = 0
    written_frames = 0

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            processed_frames += 1

            # Analyze every third frame
            if processed_frames % 3 != 0:
                continue

            results = model.track(
                source=frame,
                persist=True,
                conf=0.35,
                imgsz=640,
                verbose=False
            )

            for result in results:

                # Count unique tracking IDs when available
                if result.boxes.id is not None:

                    track_ids = (
                        result.boxes.id.int().cpu().tolist()
                    )

                    class_ids = (
                        result.boxes.cls.int().cpu().tolist()
                    )

                    for track_id, class_id in zip(
                        track_ids,
                        class_ids
                    ):

                        if class_id in ROAD_CLASSES:

                            class_name = ROAD_CLASSES[class_id]

                            if class_name not in unique_tracks:
                                unique_tracks[class_name] = set()

                            unique_tracks[class_name].add(track_id)

                # Always write the annotated frame,
                # even when no tracking IDs are available.
                annotated_frame = result.plot()

                writer.write(annotated_frame)
                written_frames += 1

    finally:

        cap.release()
        writer.release()

    if written_frames == 0:
        if os.path.exists(raw_path):
            os.remove(raw_path)

        if os.path.exists(output_path):
            os.remove(output_path)

        raise ValueError("No processed frames were generated.")

    # Convert video to browser-compatible H.264
    try:

        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

        subprocess.run(
            [
                ffmpeg_path,
                "-y",
                "-i", raw_path,
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                output_path
            ],
            check=True,
            capture_output=True,
            text=True
        )

    except Exception as e:

        if os.path.exists(output_path):
            os.remove(output_path)

        raise RuntimeError(
            f"Video conversion failed: {e}"
        )

    finally:

        if os.path.exists(raw_path):
            os.remove(raw_path)

    vehicle_counts = {
        name: len(track_ids)
        for name, track_ids in unique_tracks.items()
    }

    return vehicle_counts, processed_frames, output_path
