import cv2
import numpy as np
import pytest
from PIL import Image

from hw.notebook.page import PageError, deskew, find_ruled_lines, load_pages
from tests.notebook import synth


def test_finds_ruled_lines_and_pitch():
    r = find_ruled_lines(synth.page(pitch=60, n_lines=8), "p")
    assert len(r.ys) == 8
    assert abs(r.pitch - 60) < 1


def test_tilted_page_is_deskewed():
    img = synth.page(angle=3)
    r = find_ruled_lines(img, "p")
    assert abs(r.angle - 3) < 0.3
    assert abs(find_ruled_lines(deskew(img, r.angle), "p").angle) < 0.2


def test_no_ruled_lines_names_file():
    with pytest.raises(PageError, match="blank.png"):
        find_ruled_lines(np.full((500, 700, 3), 255, np.uint8), "blank.png")


def test_load_pages_reads_png_and_pdf(tmp_path):
    rgb = Image.fromarray(cv2.cvtColor(synth.page(), cv2.COLOR_BGR2RGB))
    rgb.save(tmp_path / "a.png")
    rgb.save(tmp_path / "b.pdf", save_all=True, append_images=[rgb])
    a, b = list(load_pages(tmp_path / "a.png")), list(load_pages(tmp_path / "b.pdf"))
    assert [n for n, _ in a] == ["a"] and [n for n, _ in b] == ["b-p1", "b-p2"]
    assert all(img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8 for _, img in a + b)


def test_iphone_jpeg_is_turned_upright(tmp_path):
    rgb = Image.fromarray(cv2.cvtColor(synth.page(), cv2.COLOR_BGR2RGB)).rotate(90, expand=True)  # stored sideways
    exif = Image.Exif()
    exif[0x0112] = 8  # Orientation: the viewer must turn it 90° clockwise
    rgb.save(tmp_path / "photo.jpg", exif=exif)
    (_, img), = load_pages(tmp_path / "photo.jpg")
    assert img.shape[1] > img.shape[0]  # upright: the synthetic page is wider than tall
    assert len(find_ruled_lines(img, "photo").ys) == 8


def test_pdf_pages_load_one_at_a_time(tmp_path):
    import inspect
    rgb = Image.fromarray(cv2.cvtColor(synth.page(), cv2.COLOR_BGR2RGB))
    rgb.save(tmp_path / "b.pdf", save_all=True, append_images=[rgb])
    assert inspect.isgenerator(load_pages(tmp_path / "b.pdf"))


def test_curled_photo_is_flattened():
    from hw.notebook.page import flatten, trace_lines
    img = synth.curl(synth.page(), amp=15)
    flat = flatten(img, "curl")
    lines, pitch, (x0, x1) = trace_lines(flat, "curl")
    xs = np.linspace(x0, x1, 20)
    assert len(lines) == 8 and abs(pitch - 60) < 2
    assert max(np.ptp(np.polyval(c, xs)) for c in lines) < 3  # every ruled line is straight now


def test_wooden_desk_is_not_a_ruled_line():
    img = synth.on_desk(synth.page())
    r = find_ruled_lines(img, "desk")
    assert len(r.ys) == 8 and abs(r.pitch - 60) < 1
