"""Persistent JSON-lines YOLO worker; keeps Torch out of the Paddle process."""
from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import sys
import time

from app.visa_form_fields import FIELD_CODES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--device', type=int, required=True)
    parser.add_argument('--image-size', type=int, default=1280)
    parser.add_argument('--confidence', type=float, default=0.25)
    args = parser.parse_args()
    protocol = sys.stdout

    def emit(value):
        protocol.write(json.dumps(value) + '\n')
        protocol.flush()

    with contextlib.redirect_stdout(sys.stderr):
        import torch
        from PIL import Image
        from ultralytics import YOLO

        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is required for visa-form YOLO')
        model = YOLO(args.model)
        if tuple(model.names[index] for index in range(len(model.names))) != FIELD_CODES:
            raise RuntimeError('YOLO class order does not match the 19 canonical fields')
        probe = Image.new('RGB', (args.image_size, args.image_size), 'white')
        model.predict(probe, device=str(args.device), imgsz=args.image_size, verbose=False)
        probe.close()
    emit({'ready': True, 'device': f'cuda:{args.device}', 'model': args.model})
    for line in sys.stdin:
        images = []
        try:
            payload = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                for page in payload['pages']:
                    with Image.open(io.BytesIO(base64.b64decode(page['image_base64'], validate=True))) as source:
                        images.append(source.convert('RGB'))
                started = time.perf_counter()
                predictions = []
                for offset in range(0, len(images), 4):
                    predictions.extend(model.predict(
                        images[offset:offset + 4], device=str(args.device), imgsz=args.image_size,
                        conf=args.confidence, iou=0.45, rect=False, verbose=False,
                    ))
                pages = []
                for page, prediction in zip(payload['pages'], predictions, strict=True):
                    fields = [
                        {'field_code': FIELD_CODES[int(box.cls.item())],
                         'bbox': [float(value) for value in box.xyxy[0].tolist()],
                         'confidence': float(box.conf.item())}
                        for box in prediction.boxes
                    ]
                    pages.append({'page_number': page['page_number'], 'fields': fields})
            emit({'pages': pages, 'yolo_ms': (time.perf_counter() - started) * 1000})
        except Exception as error:
            emit({'error': str(error)})
        finally:
            for image in images:
                image.close()


if __name__ == '__main__':
    main()
