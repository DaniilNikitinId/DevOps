"""Обёртка над ONNX-моделью сегментации."""
import numpy as np
import onnxruntime as ort

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255   # нормировка ImageNet, как при обучении
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


class Segmenter:
    """Снимок → маска классов 0 нет, 1 лёгкая, 2 глубокая. Работает на процессоре."""

    def __init__(self, path: str):
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        ph, pw = (-h) % 32, (-w) % 32                       # сети нужны стороны, кратные 32
        padded = np.pad(image, ((0, ph), (0, pw), (0, 0)), mode="reflect")
        x = ((padded.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
        logits = self.session.run(None, {self.input_name: x})[0][0]
        return logits.argmax(0)[:h, :w].astype(np.uint8)
