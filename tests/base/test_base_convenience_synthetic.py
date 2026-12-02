import contextlib
from collections.abc import Iterator

import numpy as np
import pytest
from libertem.api import Context
from libertem.utils.devices import detect

from libertem_holo.base import convenience
from libertem_holo.base._registration import REFERENCE_NODE
from libertem_holo.base.align import (
    AmplitudeCorrelator,
    AnchoredRegistration,
    ImageCorrelator,
    StarRegistration,
    WaveCorrelator,
)
from libertem_holo.base.convenience import (
    _align_waves,
    _reconstruct_stack,
    reconstruct_hologram,
    reconstruct_stack,
)
from libertem_holo.base.io import InputData, Results
from libertem_holo.base.reconstr import reconstruct_frame
from libertem_holo.base.utils import HoloParams

try:
    import cupy as cp
except ImportError:
    cp = None


def _params(holo: np.ndarray, xp) -> HoloParams:
    return HoloParams.from_hologram(
        holo[0],
        out_shape=(64, 64),
        central_band_mask_radius=10,
        xp=xp,
    )


def _assert_results_close(a: Results, b: Results) -> None:
    scale = np.max(np.abs(a.complex_wave))
    np.testing.assert_allclose(a.complex_wave, b.complex_wave, atol=1e-6 * scale)
    np.testing.assert_allclose(
        a.brightfield, b.brightfield,
        atol=1e-5 * np.max(np.abs(a.brightfield)),
    )
    np.testing.assert_allclose(
        a.metadata["drifts_x"], b.metadata["drifts_x"], atol=1e-6,
    )
    np.testing.assert_allclose(
        a.metadata["drifts_y"], b.metadata["drifts_y"], atol=1e-6,
    )


def _assert_results_similar(a: Results, b: Results) -> None:
    # GPU and CPU FFTs differ in rounding, which can move the maximum of the
    # upsampled cross-correlation by one step (1/10 px, times binning 2):
    np.testing.assert_allclose(
        a.metadata["drifts_x"], b.metadata["drifts_x"], atol=0.21,
    )
    np.testing.assert_allclose(
        a.metadata["drifts_y"], b.metadata["drifts_y"], atol=0.21,
    )
    for x, y in [(a.complex_wave, b.complex_wave), (a.brightfield, b.brightfield)]:
        assert np.linalg.norm(x - y) / np.linalg.norm(x) < 1e-2


@pytest.mark.parametrize("with_ref", [False, True])
def test_reconstruct_stack_libertem_vs_numpy(holo_stack, lt_ctx: Context, with_ref):
    holo, ref, _, _ = holo_stack
    stack = InputData.from_array(holo.astype(np.float32), exposure_time=1.0)
    stack_ref = None
    if with_ref:
        stack_ref = InputData.from_array(ref.astype(np.float32), exposure_time=1.0)

    res_lt = reconstruct_stack(
        stack, stack_ref, holoparams=_params(holo, np),
        backend="libertem", ctx=lt_ctx, progress=False,
    )
    # the frame-by-frame implementation, executed on the CPU:
    res_np = _reconstruct_stack(
        stack, stack_ref, _params(holo, np), None,
        xp=np, ctx=None, progress=False,
    )
    assert res_lt.complex_wave.shape == (64, 64)
    assert res_lt.brightfield.shape == (64, 64)
    assert res_lt.unwrapped_phase.shape == (64, 64)
    assert len(res_lt.metadata["drifts_x"]) == holo.shape[0]
    # the object moves, so there should be drift:
    assert np.max(np.abs(res_lt.metadata["drifts_x"])) > 1
    _assert_results_close(res_np, res_lt)


@pytest.mark.parametrize("backend", ["numpy", "libertem"])
@pytest.mark.parametrize("ref_shape", ["stack_of_one", "frame_2d"])
def test_reconstruct_stack_single_frame_ref(
    holo_stack, lt_ctx: Context, backend: str, ref_shape: str,
):
    """A reference with a single hologram works (issue #173)."""
    holo, ref, _, _ = holo_stack
    stack = InputData.from_array(holo.astype(np.float32), exposure_time=1.0)
    ref = ref.astype(np.float32)
    single_ref = ref[:1] if ref_shape == "stack_of_one" else ref[0]

    def _run(stack_ref: InputData) -> Results:
        if backend == "libertem":
            return reconstruct_stack(
                stack, stack_ref, holoparams=_params(holo, np),
                backend="libertem", ctx=lt_ctx, progress=False,
            )
        return _reconstruct_stack(
            stack, stack_ref, _params(holo, np), None,
            xp=np, ctx=None, progress=False,
        )

    res_single = _run(InputData.from_array(single_ref, exposure_time=1.0))
    assert res_single.complex_wave.shape == (64, 64)
    assert np.all(np.isfinite(res_single.complex_wave))
    # all reference holograms of `holo_stack` are the same, so a single one
    # gives the same result as the whole reference stack:
    res_all = _run(InputData.from_array(ref, exposure_time=1.0))
    _assert_results_close(res_all, res_single)


def test_reconstruct_stack_single_frame_stack(holo_stack):
    """An object "stack" with a single hologram works, too."""
    holo, ref, _, _ = holo_stack
    stack = InputData.from_array(holo[0].astype(np.float32), exposure_time=1.0)
    stack_ref = InputData.from_array(ref[0].astype(np.float32), exposure_time=1.0)
    res = _reconstruct_stack(
        stack, stack_ref, _params(holo, np), None,
        xp=np, ctx=None, progress=False,
    )
    assert res.complex_wave.shape == (64, 64)
    assert np.all(np.isfinite(res.complex_wave))
    # a single frame is aligned against itself:
    np.testing.assert_allclose(res.metadata["drifts_x"], [0.0], atol=1e-6)
    np.testing.assert_allclose(res.metadata["drifts_y"], [0.0], atol=1e-6)


def test_reconstruct_stack_cupy_vs_libertem(holo_stack, lt_ctx: Context):
    if cp is None:
        pytest.skip("no cupy")
    holo, ref, _, _ = holo_stack
    stack = InputData.from_array(holo.astype(np.float32), exposure_time=1.0)
    stack_ref = InputData.from_array(ref.astype(np.float32), exposure_time=1.0)

    res_lt = reconstruct_stack(
        stack, stack_ref, holoparams=_params(holo, np),
        backend="libertem", ctx=lt_ctx, progress=False,
    )
    res_cp = reconstruct_stack(
        stack, stack_ref, holoparams=_params(holo, cp),
        # the context is ignored by the cupy backend:
        backend="cupy", ctx=lt_ctx, progress=False,
    )
    _assert_results_similar(res_cp, res_lt)


def test_reconstruct_stack_backend_args(holo_stack, lt_ctx: Context):
    holo, _, _, _ = holo_stack
    stack = InputData.from_array(holo)
    with pytest.raises(ValueError, match="needs a `Context`"):
        reconstruct_stack(stack, backend="libertem")
    with pytest.raises(ValueError, match="unknown backend"):
        reconstruct_stack(stack, backend="foo", ctx=lt_ctx)


def test_into_libertem_dataset_from_array(lt_ctx: Context):
    data = np.random.default_rng(42).random((3, 16, 16), dtype=np.float32)
    input_data = InputData.from_array(data)
    ds = input_data.into_libertem_dataset(ctx=lt_ctx)
    assert tuple(ds.shape) == (3, 16, 16)


@pytest.mark.parametrize("n_threads", [1, 4])
def test_align_waves_threads_identical(n_threads: int) -> None:
    """Threaded alignment gives the same result as the sequential loop."""
    n, sy, sx = 6, 96, 80
    yy, xx = np.mgrid[:sy, :sx]
    disk = (np.sqrt((yy - sy / 2) ** 2 + (xx - sx / 2) ** 2) < 12).astype(np.float32)
    rng = np.random.default_rng(3)
    shifts_true = [(0, 0), (2, -3), (-4, 1), (5, 5), (-1, -6), (3, 0)]
    noise = 0.05 * rng.random((n, sy, sx)).astype(np.float32)
    bfs = np.stack([np.roll(disk, s, axis=(0, 1)) for s in shifts_true]) + noise
    waves = rng.random((n, sy, sx)) + 1j * rng.random((n, sy, sx))
    correlator = ImageCorrelator(hanning=True, binning=1, upsample_factor=10)

    expected = _align_waves(
        waves.copy(), bfs.copy(), correlator, progress=False, n_threads=1,
    )
    result = _align_waves(
        waves.copy(), bfs.copy(), correlator, progress=False, n_threads=n_threads,
    )
    for a, b in zip(result, expected, strict=True):
        assert np.array_equal(a, b)
    drifts = result[2]
    assert np.allclose(drifts, -np.asarray(shifts_true, dtype=float), atol=0.11)


@pytest.mark.parametrize(("n_threads", "expected_calls"), [(1, []), (4, [1])])
def test_align_waves_old_libertem(monkeypatch, n_threads: int, expected_calls):
    """Alignment works with LiberTEM < 0.16, where `set_num_threads(None)` fails."""
    calls = []

    @contextlib.contextmanager
    def set_num_threads_old(n: int) -> Iterator[None]:
        if n is None:
            msg = "'>' not supported between instances of 'NoneType' and 'int'"
            raise TypeError(msg)
        calls.append(n)
        yield

    monkeypatch.setattr(convenience, "set_num_threads", set_num_threads_old)
    rng = np.random.default_rng(3)
    bfs = rng.random((3, 32, 32)).astype(np.float32)
    waves = rng.random((3, 32, 32)) + 1j * rng.random((3, 32, 32))
    correlator = ImageCorrelator(hanning=True, binning=1, upsample_factor=10)
    _align_waves(waves, bfs, correlator, progress=False, n_threads=n_threads)
    assert calls == expected_calls


def test_reconstruct_stack_registration_star_is_default(holo_stack, lt_ctx: Context):
    """`StarRegistration()` on brightfield images is the untouched default."""
    holo, _, _, _ = holo_stack
    stack = InputData.from_array(holo.astype(np.float32), exposure_time=1.0)
    default = reconstruct_stack(stack, backend="libertem", ctx=lt_ctx, progress=False)
    star = reconstruct_stack(
        stack, backend="libertem", ctx=lt_ctx, progress=False,
        registration=StarRegistration(),
    )
    # (the averaged wave of two identical runs differs by roundoff, ~1e-15)
    np.testing.assert_allclose(
        default.complex_wave, star.complex_wave, rtol=0,
        atol=1e-12 * np.abs(default.complex_wave).max(),
    )
    assert np.array_equal(default.brightfield, star.brightfield)
    assert default.metadata["drifts_x"] == star.metadata["drifts_x"]
    assert default.metadata["drifts_y"] == star.metadata["drifts_y"]
    assert "registration" not in default.metadata
    assert "registration" not in star.metadata


@pytest.mark.parametrize("correlator", ["bf", "wave"])
def test_reconstruct_stack_anchored(holo_stack, lt_ctx: Context, correlator, tmp_path):
    holo, _, _, _ = holo_stack
    n = holo.shape[0]
    stack = InputData.from_array(holo.astype(np.float32), exposure_time=1.0)
    star = reconstruct_stack(stack, backend="libertem", ctx=lt_ctx, progress=False)
    kwargs = {} if correlator == "bf" else {"correlator": WaveCorrelator()}
    res = reconstruct_stack(
        stack, backend="libertem", ctx=lt_ctx, progress=False,
        registration=AnchoredRegistration(batch_size=4), **kwargs,
    )
    drifts = np.vstack([res.metadata["drifts_x"], res.metadata["drifts_y"]]).T
    drifts_star = np.vstack([star.metadata["drifts_x"], star.metadata["drifts_y"]]).T
    assert drifts.shape == (n, 2)
    assert np.all(np.isfinite(drifts))
    if correlator == "bf":
        # the fixture is not physically sound (hard edges, amplitude > 1), so
        # only rough consistency with the star alignment is asserted here;
        # the wave correlator is not meaningful on it at all
        assert np.allclose(drifts, drifts_star, atol=1.0)
        assert np.corrcoef(drifts.ravel(), drifts_star.ravel())[0, 1] > 0.95

    meta = res.metadata["registration"]
    assert meta["topology"] == "anchored"
    assert meta["batch_size"] == 4
    n_edges = 6 + (4 + 6) + (2 + 1)  # batches of 4, 4, 2 frames
    for key in ("first", "second", "psr", "weight", "residual", "shift"):
        assert len(meta[key]) == n_edges, key
    assert all(isinstance(x, int) for x in meta["first"])
    assert all(isinstance(x, float) for x in meta["psr"])
    assert np.all(np.asarray(meta["psr"]) > 0)
    assert np.asarray(meta["first"]).min() == REFERENCE_NODE
    # JSON round trip through save/load:
    path = tmp_path / "anchored.npz"
    res.save(path)
    assert Results.load(path).metadata["registration"] == meta


def test_reconstruct_stack_wave_correlator_default_registration(holo_stack, lt_ctx: Context):
    """A correlator that doesn't register brightfield images never takes the legacy path."""
    holo, _, _, _ = holo_stack
    stack = InputData.from_array(holo.astype(np.float32), exposure_time=1.0)
    implicit = reconstruct_stack(
        stack, backend="libertem", ctx=lt_ctx, progress=False, correlator=WaveCorrelator(),
    )
    explicit = reconstruct_stack(
        stack, backend="libertem", ctx=lt_ctx, progress=False, correlator=WaveCorrelator(),
        registration=StarRegistration(),
    )
    assert implicit.metadata["registration"]["topology"] == "star"
    assert implicit.metadata["drifts_x"] == explicit.metadata["drifts_x"]
    assert implicit.metadata["drifts_y"] == explicit.metadata["drifts_y"]
    assert implicit.metadata["registration"] == explicit.metadata["registration"]
    # and it is not what the brightfield images give:
    bf = reconstruct_stack(stack, backend="libertem", ctx=lt_ctx, progress=False)
    assert implicit.metadata["drifts_x"] != bf.metadata["drifts_x"]


def test_reconstruct_stack_registration_strings(holo_stack, lt_ctx: Context):
    """The topology names stand for the option classes with their defaults."""
    holo, _, _, _ = holo_stack
    stack = InputData.from_array(holo.astype(np.float32), exposure_time=1.0)
    default = reconstruct_stack(stack, backend="libertem", ctx=lt_ctx, progress=False)
    star = reconstruct_stack(
        stack, backend="libertem", ctx=lt_ctx, progress=False, registration="star",
    )
    assert star.metadata["drifts_x"] == default.metadata["drifts_x"]
    assert "registration" not in star.metadata
    anchored = reconstruct_stack(
        stack, backend="libertem", ctx=lt_ctx, progress=False, registration="anchored",
    )
    explicit = reconstruct_stack(
        stack, backend="libertem", ctx=lt_ctx, progress=False,
        registration=AnchoredRegistration(),
    )
    assert anchored.metadata["registration"] == explicit.metadata["registration"]
    assert anchored.metadata["registration"]["batch_size"] == 16
    with pytest.raises(ValueError, match="unknown registration"):
        reconstruct_stack(
            stack, backend="libertem", ctx=lt_ctx, progress=False, registration="ring",
        )


def test_reconstruct_stack_image_correlator_on_waves(holo_stack, lt_ctx: Context):
    """`ImageCorrelator(correlate_on="wave")` with the WaveCorrelator's settings is one."""
    holo, _, _, _ = holo_stack
    stack = InputData.from_array(holo.astype(np.float32), exposure_time=1.0)
    on_waves = ImageCorrelator(
        upsample_factor=10, normalization=None, hanning=True, binning=1, correlate_on="wave",
    )
    a = reconstruct_stack(
        stack, backend="libertem", ctx=lt_ctx, progress=False, correlator=on_waves,
        registration="anchored",
    )
    b = reconstruct_stack(
        stack, backend="libertem", ctx=lt_ctx, progress=False, correlator=WaveCorrelator(),
        registration="anchored",
    )
    assert a.metadata["drifts_x"] == b.metadata["drifts_x"]
    assert a.metadata["drifts_y"] == b.metadata["drifts_y"]
    assert a.metadata["registration"] == b.metadata["registration"]


def test_reconstruct_stack_registration_errors(holo_stack, lt_ctx: Context):
    holo, _, _, _ = holo_stack
    stack = InputData.from_array(holo.astype(np.float32), exposure_time=1.0)
    params = HoloParams.from_hologram(holo[0], out_shape=(32, 32), central_band_mask_radius=10)
    with pytest.raises(ValueError, match="anchored topology"):
        reconstruct_stack(
            stack, backend="libertem", ctx=lt_ctx, progress=False,
            holoparams=params, correlator=AmplitudeCorrelator(holoparams=params),
            registration=AnchoredRegistration(),
        )


@pytest.mark.parametrize("correlator", ["bf", "wave"])
def test_reconstruct_stack_anchored_cupy(holo_stack, lt_ctx: Context, correlator):
    if cp is None:
        pytest.skip("no cupy")
    holo, _, _, _ = holo_stack
    stack = InputData.from_array(holo.astype(np.float32), exposure_time=1.0)
    options = AnchoredRegistration(batch_size=4)
    kwargs = {} if correlator == "bf" else {"correlator": WaveCorrelator()}
    expected = reconstruct_stack(
        stack, backend="libertem", ctx=lt_ctx, progress=False, registration=options, **kwargs,
    )
    kwargs = {} if correlator == "bf" else {"correlator": WaveCorrelator(xp=cp)}
    res = reconstruct_stack(stack, backend="cupy", progress=False, registration=options, **kwargs)
    _assert_results_similar(res, expected)
    assert len(res.metadata["registration"]["psr"]) == len(expected.metadata["registration"]["psr"])


def _skip_without_gpu() -> None:
    d = detect()
    if not d["cudas"] or not d["has_cupy"]:
        pytest.skip("No CUDA device or no CuPy, skipping CuPy test")


def test_reconstruct_hologram_holoparams(holo_stack) -> None:
    holo, _, _, _ = holo_stack
    p = _params(holo, np)
    wave = reconstruct_hologram(holo[0], p)
    expected = reconstruct_frame(holo[0], p.sb_position, p.aperture, p.slice_fft)
    assert np.array_equal(wave, expected)
    assert wave.shape == (64, 64)


def test_reconstruct_hologram_estimate_params(holo_stack) -> None:
    """Without `holoparams`, they are estimated with `from_hologram`'s defaults."""
    holo, _, _, _ = holo_stack
    frame = holo[0]
    p = HoloParams.from_hologram(frame)
    wave = reconstruct_hologram(frame)
    assert np.array_equal(
        wave, reconstruct_frame(frame, p.sb_position, p.aperture, p.slice_fft),
    )
    assert wave.shape == (frame.shape[0] // 4, frame.shape[1] // 4)


def test_reconstruct_hologram_precision(holo_stack) -> None:
    holo, _, _, _ = holo_stack
    p = _params(holo, np)
    assert reconstruct_hologram(holo[0], p).dtype == np.complex128
    assert reconstruct_hologram(holo[0], p, precision=False).dtype == np.complex64


def test_reconstruct_hologram_shape_mismatch(holo_stack) -> None:
    holo, _, _, _ = holo_stack
    p = _params(holo, np)
    with pytest.raises(ValueError, match="shape"):
        reconstruct_hologram(holo[0, :128, :128], p)


def test_reconstruct_hologram_cupy(holo_stack) -> None:
    """The array module follows `holoparams`, or the hologram without them."""
    _skip_without_gpu()
    holo, _, _, _ = holo_stack
    frame = holo[0]
    expected = reconstruct_hologram(frame, _params(holo, np))

    wave = reconstruct_hologram(frame, _params(holo, cp))
    assert isinstance(wave, cp.ndarray)
    assert np.allclose(cp.asnumpy(wave), expected)

    assert isinstance(reconstruct_hologram(cp.asarray(frame)), cp.ndarray)
    # a cupy hologram with numpy parameters is reconstructed with numpy:
    wave = reconstruct_hologram(cp.asarray(frame), _params(holo, np))
    assert isinstance(wave, np.ndarray)
    assert np.array_equal(wave, expected)
