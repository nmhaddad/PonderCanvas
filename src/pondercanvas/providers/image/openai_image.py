import base64
from io import BytesIO
from typing import Any

import requests
from PIL import Image

from pondercanvas.providers.image.base import ImageProvider, ImageResult

_API = "https://api.openai.com/v1/images"
_SIZES = {"1:1": "1024x1024", "3:2": "1536x1024", "2:3": "1024x1536"}


def _image_format(data: bytes) -> str:
    with Image.open(BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as image:
        image.verify()
        return str(image.format).lower()


class OpenAIImageProvider(ImageProvider):
    """Generate a single GPT Image result, using the edits endpoint for reference images."""

    def __init__(self, model_id: str, api_key: str | None, aspect_ratio: str = "1:1", **kwargs: Any):
        self.model_id = model_id
        self._api_key = api_key
        self.aspect_ratio = aspect_ratio

    def generate(self, prompt: str, reference_images: list[bytes], **params: Any) -> ImageResult:
        if not self._api_key:
            raise ValueError("An OpenAI API key is required for image generation.")
        ratio = params.get("aspect_ratio", self.aspect_ratio)
        if ratio not in _SIZES:
            raise ValueError(f"Unsupported OpenAI image aspect ratio {ratio!r}. Choose 1:1, 3:2 or 2:3.")

        headers = {"Authorization": f"Bearer {self._api_key}"}
        fields = {"model": self.model_id, "prompt": prompt, "size": _SIZES[ratio]}
        if reference_images:
            files = []
            for index, data in enumerate(reference_images):
                try:
                    fmt = _image_format(data)
                except (OSError, ValueError, SyntaxError) as exc:
                    raise ValueError(f"Invalid reference image {index + 1}. Expected PNG, JPEG or WebP.") from exc
                files.append(("image[]", (f"reference-{index}.{fmt}", data, f"image/{fmt}")))
            response = requests.post(f"{_API}/edits", headers=headers, data=fields, files=files, timeout=300)
        else:
            response = requests.post(f"{_API}/generations", headers=headers, json=fields, timeout=300)
        response.raise_for_status()

        try:
            encoded = response.json()["data"][0]["b64_json"]
            image = base64.b64decode(encoded, validate=True)
            output_format = _image_format(image)
        except (KeyError, IndexError, TypeError, ValueError, OSError, SyntaxError) as exc:
            raise RuntimeError("OpenAI returned no usable output image.") from exc

        return ImageResult(
            image_bytes=image,
            mime_type=f"image/{output_format}",
            provider="openai",
            model_id=self.model_id,
        )
