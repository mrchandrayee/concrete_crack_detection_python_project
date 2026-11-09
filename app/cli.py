import argparse
from pathlib import Path
from .processing import process_image, process_video

def main():
    parser = argparse.ArgumentParser(description="Concrete crack detection")
    parser.add_argument("input", help="Input image or video")
    parser.add_argument("--output", default="outputs/annotated.jpg")
    parser.add_argument("--sample-every", type=int, default=1, help="Analyze every Nth video frame")
    args = parser.parse_args()
    ext = Path(args.input).suffix.lower()
    if ext in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
        result = process_image(args.input, args.output)
    elif ext in {".mp4", ".avi", ".mov", ".mkv"}:
        result = process_video(args.input, args.output, sample_every=args.sample_every)
    else:
        parser.error("Unsupported input file type")
    print(result)

if __name__ == "__main__":
    main()
