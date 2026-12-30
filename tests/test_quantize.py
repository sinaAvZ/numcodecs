import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
from numpy.testing import assert_array_almost_equal, assert_array_equal

from numcodecs.quantize import Quantize
from tests.common import (
    check_backwards_compatibility,
    check_config,
    check_encode_decode,
    check_repr,
)

arrays = [
    np.linspace(100, 200, 1000, dtype='<f8'),
    np.random.normal(loc=0, scale=1, size=1000).astype('<f8'),
    np.linspace(100, 200, 1000, dtype='<f8').reshape(100, 10),
    np.linspace(100, 200, 1000, dtype='<f8').reshape(100, 10, order='F'),
    np.linspace(100, 200, 1000, dtype='<f8').reshape(10, 10, 10),
]


codecs = [
    Quantize(digits=-1, dtype='<f8', astype='<f2'),
    Quantize(digits=0, dtype='<f8', astype='<f2'),
    Quantize(digits=1, dtype='<f8', astype='<f2'),
    Quantize(digits=5, dtype='<f8', astype='<f4'),
    Quantize(digits=12, dtype='<f8', astype='<f8'),
]


def test_encode_decode():
    for arr, codec in itertools.product(arrays, codecs):
        check_encode_decode(arr, codec, precision=codec.digits)


def test_encode():
    for arr, codec in itertools.product(arrays, codecs):
        if arr.flags.f_contiguous:
            order = 'F'
        else:
            order = 'C'
        enc = codec.encode(arr).reshape(arr.shape, order=order)
        assert_array_almost_equal(arr, enc, decimal=codec.digits)


def test_decode():
    # decode is a no-op
    for arr, codec in itertools.product(arrays, codecs):
        enc = codec.encode(arr)
        dec = codec.decode(enc)
        assert_array_equal(enc, dec)


def test_config():
    for codec in codecs:
        check_config(codec)


def test_repr():
    check_repr("Quantize(digits=2, dtype='<f8', astype='<f2')")


def test_errors():
    with pytest.raises(ValueError):
        Quantize(digits=2, dtype='i4')
    with pytest.raises(ValueError):
        Quantize(digits=2, dtype=object)
    with pytest.raises(ValueError):
        Quantize(digits=2, dtype='f8', astype=object)


def test_backwards_compatibility():
    precision = [codec.digits for codec in codecs]
    check_backwards_compatibility(Quantize.codec_id, arrays, codecs, precision=precision)


@pytest.mark.parametrize("digits", [1, 5])
def test_encode_float16_large_values(digits):
    # Regression test for https://github.com/zarr-developers/numcodecs/issues/935
    arr = np.array([0, 1, 4096, 5000, -4096, -5000, 65504], dtype=np.float16)
    codec = Quantize(digits=digits, dtype="f2")
    enc = codec.encode(arr)
    assert enc.dtype == arr.dtype
    assert_array_equal(enc, arr)


@pytest.mark.parametrize("dtype", ["f2", "f4", "f8"])
@pytest.mark.parametrize("digits", [0, 1, 2, 5, 12, 40])
def test_encode_full_range(dtype, digits):
    dt = np.dtype(dtype)
    info = np.finfo(dt)
    values = np.concatenate(
        [
            np.array([0, -0.0, info.max, info.tiny, info.smallest_subnormal], dtype=dt),
            np.array([0.5, 1, 1.5, 3.14159, 100, 1000, 10000], dtype=dt),
        ]
    )
    arr = np.concatenate([values, -values])
    codec = Quantize(digits=digits, dtype=dt)

    with np.errstate(all="raise"):
        enc = codec.encode(arr)

    assert enc.dtype == dt
    assert np.all(np.isfinite(enc))

    # Compute the reference using exact rational arithmetic.
    precision = 10.0**-digits
    exp = math.log10(precision)
    exp = math.floor(exp) if exp < 0 else math.ceil(exp)
    bits = math.ceil(math.log2(10.0**-exp))
    expected = []
    for value in arr:
        rounded = round(Fraction(float(value)) * Fraction(2) ** bits)
        expected.append(float(Fraction(rounded) / Fraction(2) ** bits))
    assert_array_equal(enc, np.array(expected, dtype=dt))
    assert_array_equal(codec.decode(enc), enc)


@pytest.mark.parametrize("dtype", ["f2", "f4", "f8"])
@pytest.mark.parametrize("digits", [-30, -3, 0, 3, 30])
def test_encode_nonfinite_and_empty(dtype, digits):
    arr = np.array([np.inf, -np.inf, np.nan, 0.0, -0.0], dtype=dtype)
    codec = Quantize(digits=digits, dtype=dtype)
    # Multiplying infinity or NaN by the scale factor can raise invalid warnings.
    with np.errstate(invalid="ignore"):
        enc = codec.encode(arr)
    assert_array_equal(enc, arr)
    assert np.signbit(enc[-1])

    empty = codec.encode(np.array([], dtype=dtype))
    assert empty.shape == (0,)
    assert empty.dtype == np.dtype(dtype)


@pytest.mark.parametrize(
    ("dtype", "digits", "value", "expected"),
    [
        ("f2", -5, 100.0, 0.0),
        ("f2", -5, 40000.0, np.inf),
        ("f2", -8, 100.0, 0.0),
        ("f4", -40, 100.0, 0.0),
        ("f8", -100, 100.0, 0.0),
        ("f2", -4, 3000.0, 0.0),
        ("f2", -4, 5000.0, 8192.0),
    ],
)
def test_encode_negative_digits(dtype, digits, value, expected):
    codec = Quantize(digits=digits, dtype=dtype)
    arr = np.array([value, -value], dtype=dtype)
    with np.errstate(over="ignore"):
        enc = codec.encode(arr)
    assert_array_equal(enc, np.array([expected, -expected], dtype=dtype))


def test_encode_exhaustive_float16():
    arr = np.arange(2**16, dtype=np.uint16).view(np.float16)
    arr = arr[np.isfinite(arr)]
    for digits in [1, 2, 5]:
        enc = Quantize(digits=digits, dtype="f2").encode(arr)
        bits = math.ceil(math.log2(10.0**digits))
        scale = 2.0**bits
        expected = (np.around(arr.astype(np.float64) * scale) / scale).astype(np.float16)
        assert_array_equal(enc, expected)
