"""Exchange the latest confirmation preview with OneDragon without writing an image to disk."""
from hashlib import sha256
import cv2
import numpy as np
from PySide6.QtCore import QSharedMemory


class MatchPreview:
    capacity = 1024*1024

    def __init__(self,folder):
        key=sha256(str(folder.resolve()).casefold().encode()).hexdigest()[:24]
        self.buffer=QSharedMemory("auction-preview-"+key)

    def put(self,image):
        if not self.buffer.isAttached() and not self.buffer.create(self.capacity):
            return
        ok,jpg=cv2.imencode(".jpg",cv2.resize(image,(1280,720)),[cv2.IMWRITE_JPEG_QUALITY,90])
        if not ok or jpg.nbytes>self.capacity-4 or not self.buffer.lock():return
        try:
            dst=self.buffer.data()
            dst[:4]=jpg.nbytes.to_bytes(4,"little")
            dst[4:4+jpg.nbytes]=jpg.tobytes()
        finally:self.buffer.unlock()

    def get(self):
        if not self.buffer.attach(QSharedMemory.AccessMode.ReadOnly):return None
        try:
            if not self.buffer.lock():return None
            try:
                src=self.buffer.constData()
                size=int.from_bytes(src[:4],"little")
                data=bytes(src[4:4+size]) if 0<size<=self.buffer.size()-4 else None
            finally:self.buffer.unlock()
        finally:self.buffer.detach()
        return cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR) if data else None
