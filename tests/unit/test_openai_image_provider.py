import base64
import json
from io import BytesIO

import pytest
import requests
import responses
from PIL import Image

from pondercanvas.providers.image.openai_image import OpenAIImageProvider

API = "https://api.openai.com/v1/images"


def image_bytes(fmt: str) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (2, 2)).save(buf, format=fmt)
    return buf.getvalue()


@responses.activate
def test_generate_returns_actual_format_and_preserves_prompt():
    image = image_bytes("JPEG")
    responses.post(f"{API}/generations", json={"data": [{"b64_json": base64.b64encode(image).decode()}]})
    provider = OpenAIImageProvider("gpt-image-2", "test", aspect_ratio="2:3")
    prompt = "花园 🪷 " * 500
    result = provider.generate(prompt, [])
    request = responses.calls[0].request
    assert request.headers["Authorization"] == "Bearer test"
    assert json.loads(request.body) == {"model": "gpt-image-2", "prompt": prompt, "size": "1024x1536"}
    assert result.image_bytes == image
    assert result.mime_type == "image/jpeg"
    assert result.provider == "openai"
    assert result.model_id == "gpt-image-2"
    assert result.interaction_id is None


@responses.activate
def test_edit_sends_every_reference_once():
    png, jpeg = image_bytes("PNG"), image_bytes("JPEG")
    responses.post(f"{API}/edits", json={"data": [{"b64_json": base64.b64encode(png).decode()}]})
    provider = OpenAIImageProvider("gpt-image-2", "test")
    assert provider.generate("garden", [png, jpeg], aspect_ratio="3:2").image_bytes == png
    body = responses.calls[0].request.body
    assert body.count(b'name="image[]"') == 2
    assert png in body and jpeg in body and b"1536x1024" in body
    assert len(responses.calls) == 1


@responses.activate
@pytest.mark.parametrize("data", [[], [{}], [{"b64_json": "!"}], [{"b64_json": "YWJj"}]])
def test_missing_or_invalid_image_is_not_saved(data):
    responses.post(f"{API}/generations", json={"data": data})
    with pytest.raises(RuntimeError, match="image"):
        OpenAIImageProvider("gpt-image-2", "test").generate("garden", [])
    assert len(responses.calls) == 1


@responses.activate
def test_rejected_edit_never_falls_back_to_generation():
    responses.post(f"{API}/edits", status=429)
    with pytest.raises(requests.HTTPError):
        OpenAIImageProvider("gpt-image-2", "test").generate("garden", [image_bytes("PNG")])
    assert len(responses.calls) == 1


@responses.activate
def test_missing_key_and_invalid_inputs_fail_before_post():
    with pytest.raises(ValueError, match="API key"):
        OpenAIImageProvider("gpt-image-2", None).generate("garden", [])
    provider = OpenAIImageProvider("gpt-image-2", "test")
    with pytest.raises(ValueError, match="reference"):
        provider.generate("garden", [b"bad"])
    with pytest.raises(ValueError, match="aspect"):
        provider.generate("garden", [], aspect_ratio="bad")
    assert not responses.calls
