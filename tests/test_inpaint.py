"""The hole inpainter with a stand-in for the diffusion model (the real one needs a download)."""
import numpy as np
import pytest

from car_render.compose import TemporalBlender
from car_render.geometry import ChaseCamera, make_pose
from car_render.pipeline import ViewComposer
from car_render.repaint import make_repainter
from car_render.repaint.inpaint import HoleInpainter
from car_render.splat.client import SplatRender

CHASE = ChaseCamera()
W, H = CHASE.width, CHASE.height
GREEN = (0, 255, 0)


class Painted(HoleInpainter):
    """Paints everything it is given one colour per run and records what it was asked."""

    COLOURS = [GREEN, (255, 0, 0), (0, 0, 255), (255, 255, 0)]

    def __init__(self, **kwargs):
        super().__init__(pipe=object(), **kwargs)
        self.calls = []

    def _run(self, image, mask):
        self.calls.append({"image": image.copy(), "mask": mask.copy()})
        return np.full_like(image, self.COLOURS[(len(self.calls) - 1) % len(self.COLOURS)])


def _scene():
    image = np.full((H, W, 3), 90, np.uint8)
    hole = np.zeros((H, W), bool)
    hole[40:120, 60:200] = True
    return image, hole


def _shift(pixels):
    """Flow for a picture that slid ``pixels`` to the left since the previous frame."""
    u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    map_x = u + pixels
    return map_x, v, map_x <= W - 0.5


def test_only_holes_and_their_rim_change():
    image, hole = _scene()
    inpainter = Painted(grow=3)
    out = inpainter(image, hole)
    assert (out[hole] == GREEN).all()                             # holes are taken from the model outright
    far = np.ones((H, W), bool)
    far[24:136, 44:216] = False
    assert (out[far] == image[far]).all()                         # the rest comes back untouched
    rim = out[38, 100]                                            # two pixels outside: partly blended
    assert 90 < rim[1] < 255
    assert inpainter.calls[0]["mask"].sum() > hole.sum()          # the mask was widened
    assert inpainter.runs == 1 and (image == 90).all()            # and the input was not modified


def test_nothing_to_do_and_protected_pixels():
    image, hole = _scene()
    inpainter = Painted()
    assert inpainter(image, np.zeros((H, W), bool)) is image
    assert inpainter.calls == []

    protect = np.zeros((H, W), bool)
    protect[100:160, 150:260] = True                              # overlaps the hole and its rim
    out = inpainter(image, hole, protect=protect)
    assert (out[protect] == image[protect]).all()
    assert (inpainter.calls[0]["mask"][protect] == 0).all()
    assert (out[hole & ~protect] == GREEN).all()
    assert inpainter(image, protect.copy(), protect=protect) is image          # hole entirely protected
    assert len(inpainter.calls) == 1


def test_invention_is_kept_and_only_new_areas_are_invented():
    image, _ = _scene()
    hole = np.zeros((H, W), bool)
    hole[40:120, 60:] = True                                      # reaches the right edge of the picture
    inpainter = Painted(overlap=0, min_new=0.0)
    first = inpainter(image, hole)
    still = inpainter(image, hole, _shift(0))
    assert inpainter.runs == 1 and (still == first).all()         # nothing moved: nothing to invent
    assert (inpainter(image, hole, _shift(0)) == first).all()     # and the rim does not wash out

    # The whole picture slides 20 pixels left: a strip of the hole at the right edge is new.
    moved_hole = np.roll(hole, -20, axis=1)
    moved_hole[:, W - 20:] = hole[:, W - 20:]
    out = inpainter(image, moved_hole, _shift(20))
    assert inpainter.runs == 2
    assert (out[40:120, 40:W - 24] == GREEN).all()                # the first invention, moved along
    seam = out[80, W - 22].astype(int)                            # with a soft seam to the new strip
    assert 0 < seam[0] < 255 and 0 < seam[1] < 255
    assert (out[40:120, W - 20:] == (255, 0, 0)).all()            # the new strip, from the second run
    asked = inpainter.calls[1]
    assert (asked["image"][40:120, 40:W - 20] == GREEN).all()     # the model saw the kept part as context
    assert asked["mask"][:, :W - 24].sum() == 0                   # and was not asked to paint it again
    assert (out[far_rows()] == 90).all()

    # A hole that opens where the previous frame had seen pixels keeps those pixels.
    wider = moved_hole.copy()
    wider[150:200, 100:300] = True
    out = inpainter(image, wider, _shift(0))
    assert inpainter.runs == 2 and (out[150:200, 100:300] == 90).all()


def far_rows():
    rows = np.zeros((H, W), bool)
    rows[:30] = rows[130:] = True
    return rows


def test_overlap_reinvents_a_band_next_to_new_areas():
    image, _ = _scene()
    hole = np.zeros((H, W), bool)
    hole[40:120] = True                                           # a band across the whole picture
    inpainter = Painted(overlap=16, min_new=0.0)
    inpainter(image, hole)
    out = inpainter(image, hole, _shift(20))                      # 20 new columns on the right
    mask = inpainter.calls[1]["mask"]
    assert mask[60:100, W - 20:].all() and mask[60:100, W - 34:W - 20].all()   # new strip and the band beside it
    assert not mask[60:100, :W - 40].any()
    assert (out[60:100, W - 20:] == (255, 0, 0)).all()            # second run's colour
    assert (out[60:100, :W - 40] == GREEN).all()                  # first run's, untouched


def test_small_new_areas_wait_until_they_are_worth_a_run():
    image, _ = _scene()
    hole = np.zeros((H, W), bool)
    hole[40:120] = True
    inpainter = Painted(overlap=0, min_new=0.01)                  # 1% of the frame: 1475 pixels
    inpainter(image, hole)
    out = inpainter(image, hole, _shift(10))                      # 800 new pixels: not yet
    assert inpainter.runs == 1
    assert (out[60:100, W - 10:] == 90).all()                     # they show the plain fill meanwhile
    out = inpainter(image, hole, _shift(10))                      # 1600 waiting now
    assert inpainter.runs == 2
    assert (out[60:100, W - 20:] == (255, 0, 0)).all()            # both strips were invented together
    assert (out[60:100, :W - 24] == GREEN).all()
    inpainter.reset()
    inpainter(image, hole, _shift(10))                            # after a reset everything is new
    assert inpainter.runs == 3 and inpainter.calls[2]["mask"][60:100].all()


def test_kept_invention_stays_sharp_over_many_frames():
    """Moving the picture a fraction of a pixel per frame must not wear it down a little each time."""
    import cv2

    texture = np.random.RandomState(0).randint(0, 256, (H, W, 3)).astype(np.uint8)
    texture = cv2.GaussianBlur(texture, (0, 0), 1.0)              # fine detail, but not pure pixel noise

    class Textured(HoleInpainter):
        def _run(self, image, mask):
            return texture

    image = np.full((H, W, 3), 90, np.uint8)
    hole = np.zeros((H, W), bool)
    hole[40:120] = True
    middle = (slice(50, 110), slice(40, W - 60))

    def detail_after(frames, **options):
        inpainter = Textured(pipe=object(), min_new=0.5, **options)    # new slivers at the edge just wait
        out = inpainter(image, hole)
        for _ in range(frames):
            out = inpainter(image, hole, _shift(0.37))
        assert inpainter.runs == 1
        return cv2.Laplacian(out[middle].astype(np.float32), cv2.CV_32F).std(), out

    start, _ = detail_after(0)
    kept, out = detail_after(30)
    assert kept > 0.8 * start                                     # still as detailed as when invented
    moved = cv2.warpAffine(texture, np.array([[1, 0, -30 * 0.37], [0, 1, 0]], np.float32), (W, H),
                           flags=cv2.INTER_CUBIC)
    error = np.abs(out[middle].astype(int) - moved[middle].astype(int)).mean()
    assert error < 2.0                                            # and it is the same picture, moved
    _, worn = detail_after(30, max_layers=0)                      # without the layers: resampled 30 times
    assert np.abs(worn[middle].astype(int) - moved[middle].astype(int)).mean() > 4 * max(error, 0.5)


def test_protected_pixels_are_not_carried_over():
    """Road that comes out from under the drawn car is new, not a smear of the car."""
    image = np.full((H, W, 3), 90, np.uint8)
    hole = np.zeros((H, W), bool)
    hole[40:120] = True
    car = np.zeros((H, W), bool)
    car[60:100, 200:260] = True
    image[car] = 10
    inpainter = Painted(overlap=0, min_new=0.0)
    inpainter(image, hole, protect=car)
    out = inpainter(image, hole, _shift(20), protect=car)         # pixels left of the car were under it
    assert (out[car] == 10).all()
    assert (out[64:96, 182:198] == (255, 0, 0)).all()             # invented anew
    assert not (out[hole & ~car] == 10).all(axis=-1).any()        # no car colour outside the car


def test_fresh_mode_and_settings():
    image, hole = _scene()
    fresh = Painted(keep=False)
    fresh(image, hole)
    out = fresh(image, hole, _shift(0))
    assert fresh.runs == 2 and (out[hole] == (255, 0, 0)).all()   # invented again although nothing moved
    with pytest.raises(ValueError, match="divisible by 8"):
        Painted()(np.zeros((90, 160, 3), np.uint8), np.ones((90, 160), bool))
    assert Painted(model="sdxl").strength == 0.99                 # SDXL inpainting goes grey at exactly 1
    assert Painted(model="sd15").strength == 1.0
    assert Painted(model="someone/some-inpainting-model").name == "some-inpainting-model"


def test_pipeline_call():
    """What is handed to the diffusers pipeline, with a recording stand-in for it."""
    pytest.importorskip("torch")

    class Pipe:
        def __call__(self, **kwargs):
            self.kwargs = kwargs
            picture = np.zeros((kwargs["height"], kwargs["width"], 3), np.float32)
            picture[..., 2] = 1.0

            class Result:
                images = [picture]
            return Result()

    image, hole = _scene()
    pipe = Pipe()
    inpainter = HoleInpainter(pipe=pipe, steps=20, seed=3, grow=0)
    out = inpainter(image, hole)
    assert (out[hole] == (0, 0, 255)).all()
    assert (out[far_rows()] == 90).all()
    sent = pipe.kwargs
    assert sent["image"].size == (W, H) and sent["mask_image"].size == (W, H)
    mask = np.asarray(sent["mask_image"])
    assert mask.dtype == np.uint8 and set(np.unique(mask)) == {0, 255} and ((mask == 255) == hole).all()
    assert sent["strength"] == 1.0 and sent["num_inference_steps"] == 20 and sent["guidance_scale"] == 6.0
    assert sent["generator"].initial_seed() == 3


def test_flow_from_previous_moves_the_last_frame():
    import cv2

    pose0 = CHASE.cam2global(np.eye(4))
    pose1 = CHASE.cam2global(make_pose(np.eye(3), (0.0, 0.5, 0.0)))   # car moved half a metre sideways
    depth = np.full((H, W), 10.0, np.float32)
    frame = np.zeros((H, W, 3), np.uint8)
    frame[:, W // 2:] = 255                                            # an edge down the middle

    for keep in (0.65, 0.0):                                           # also with blending switched off
        blender = TemporalBlender(CHASE.K, W, H, keep=keep)
        assert blender.flow_from_previous(depth, pose0) is None        # nothing before the first frame
        blender.step(frame, frame, depth, pose0)
        map_x, map_y, usable = blender.flow_from_previous(depth, pose0)
        assert usable.all() and (cv2.remap(frame, map_x, map_y, cv2.INTER_CUBIC) == frame).all()
        map_x, map_y, usable = blender.flow_from_previous(depth, pose1)
        moved = cv2.remap(frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        shift = CHASE.K[0, 0] * 0.5 / 10.0                             # pixels the edge should move by
        edge = int(np.argmax(moved[H // 2, :, 0] > 127))
        assert abs(abs(edge - W // 2) - shift) <= 1.5 and edge != W // 2
        assert not usable.all() and usable.mean() > 0.8                # a strip at one side is new


def test_composer_invents_only_what_the_cameras_missed():
    inpainter = Painted(min_new=0.0)
    composer = ViewComposer(CHASE, make_repainter("none"), temporal_keep=0.0, inpainter=inpainter)
    rgb = np.full((H, W, 3), 90, np.uint8)
    alpha = np.ones((H, W), np.float32)
    alpha[:60] = 0.0                                                   # the cameras saw nothing up here
    depth = np.full((H, W), 20.0, np.float32)
    render = SplatRender(rgb=rgb, alpha=alpha, depth=depth, seq=0, stamp_us=0, oldest_us=0,
                         build_ms=0.0, render_ms=0.0, dropped=0)
    car = composer.car.mask
    assert car.any() and not car[:60].any()

    first = composer.compose(render, CHASE.cam2global(np.eye(4)))
    assert inpainter.runs == 1
    assert (first.filled[:60] == GREEN).all()
    plain = ViewComposer(CHASE, make_repainter("none"), temporal_keep=0.0).compose(
        render, CHASE.cam2global(np.eye(4)))
    assert (first.filled[80:] == plain.filled[80:]).all()              # seen pixels and the car: as without
    assert (first.filled[car] == plain.filled[car]).all()
    assert abs(first.coverage - plain.coverage) < 1e-9                 # coverage still means "seen"

    # The car drives on: what was invented is kept, not invented again.
    second = composer.compose(render, CHASE.cam2global(make_pose(np.eye(3), (0.5, 0.0, 0.0))))
    assert (second.filled[:50] == GREEN).mean() > 0.95
    assert (second.filled[:50] == (255, 0, 0)).all(axis=-1).mean() < 0.05

    composer.reset()                                                   # the camera jumped: start over
    runs = inpainter.runs
    third = composer.compose(render, CHASE.cam2global(np.eye(4)))
    assert inpainter.runs == runs + 1 and not (third.filled[:60] == GREEN).all(axis=-1).any()
