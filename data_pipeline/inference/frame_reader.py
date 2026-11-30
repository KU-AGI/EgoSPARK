"""Frame decoding and JPEG encoding of the video payloads (data_pipeline/inference/utils.py).

FrameReader decodes single native frames from the source video (decord, else OpenCV) without cutting a clip;
_encode_jpeg_base64 turns one PIL image into the base64 JPEG of a data:video/jpeg frame sequence.
"""
import base64
import io
import threading

from PIL import Image


class FrameReader:
    """Decode single frames from the source video, without cutting any clip.

    Neither the decord reader nor a cv2.VideoCapture is thread-safe (a shared
    decoder segfaults under concurrent reads), so decoding is serialized while the
    much slower generation requests still run concurrently.
    """

    def __init__(self, video_path, backend='auto'):
        self.video_path = video_path
        self._lock = threading.Lock()
        self._vr = None
        self._cap = None
        if backend in ('auto', 'decord'):
            try:
                from decord import VideoReader, cpu
                self._vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
            except Exception as e:
                if backend == 'decord':
                    raise
                print('WARNING: decord failed on {} ({}: {}), falling back to OpenCV'.format(
                    video_path, type(e).__name__, e), flush=True)
        if self._vr is None:
            import cv2
            self._cv2 = cv2
            self._cap = cv2.VideoCapture(video_path)
            if not self._cap.isOpened():
                raise RuntimeError('{} not successfully loaded'.format(video_path))

    def read(self, indices):
        """-> list of PIL images, in the order of `indices`."""
        with self._lock:
            if self._vr is not None:
                frames = self._vr.get_batch([int(i) for i in indices]).asnumpy()
                return [Image.fromarray(f) for f in frames]

            images = []
            for i in indices:
                self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, frame = self._cap.read()
                if not ok:
                    raise RuntimeError('failed to decode frame {} of {}'.format(i, self.video_path))
                images.append(Image.fromarray(self._cv2.cvtColor(frame, self._cv2.COLOR_BGR2RGB)))
            return images

    def close(self):
        if self._cap is not None:
            self._cap.release()


def _encode_jpeg_base64(image, quality):
    buf = io.BytesIO()
    image.convert('RGB').save(buf, format='JPEG', quality=quality)
    return base64.b64encode(buf.getvalue()).decode('utf-8')
