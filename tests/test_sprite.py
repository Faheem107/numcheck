"""Tests for the SPRITE reconstruction.

The decisive test is the round trip: take a sample that exists, report
its mean and SD the way a paper would, and require SPRITE to find at
least one sample back. Anything it fails to reconstruct is a sample it
would wrongly have called impossible.
"""

import numpy as np
import pytest

from numcheck import possible, sprite


def test_round_trip_on_samples_that_exist():
    rng = np.random.default_rng(0)
    misses = 0
    trials = 40
    for _ in range(trials):
        n = int(rng.integers(8, 30))
        sample = rng.integers(1, 8, n)
        mean = round(float(sample.mean()), 2)
        sd = round(float(sample.std(ddof=1)), 2)
        if not sprite(mean, sd, n, 1, 7, decimals=2, n_samples=1,
                      seed=1).any_found:
            misses += 1
    # The search is a hill climb, so the odd miss is expected. It must be
    # rare, or a "not found" would carry no information at all.
    assert misses <= trials * 0.1, f"{misses} of {trials} not reconstructed"


def test_every_returned_sample_matches_the_targets():
    result = sprite(4.25, 2.02, 20, 1, 7, decimals=2, seed=1)
    assert result.any_found
    for sample in result.found:
        assert len(sample) == 20
        assert sample.min() >= 1 and sample.max() <= 7
        assert round(float(sample.mean()), 2) == 4.25
        assert round(float(sample.std(ddof=1)), 2) == 2.02


def test_returned_samples_are_distinct():
    result = sprite(4.25, 2.02, 20, 1, 7, decimals=2, n_samples=5, seed=1)
    keys = {tuple(np.bincount(s, minlength=8)) for s in result.found}
    assert len(keys) == len(result.found)


def test_an_sd_too_large_for_the_scale_is_not_found():
    # Mean at the floor forces every value to the floor, so the SD is 0.
    assert not possible(1.0, 2.0, 20, 1, 7)


def test_a_mean_outside_the_scale_is_not_found():
    assert not possible(9.0, 1.0, 20, 1, 7)


def test_a_mean_failing_grim_short_circuits():
    # 3.47 is unreachable from 25 integers, so there is nothing to search.
    result = sprite(3.47, 1.0, 25, 1, 7, decimals=2)
    assert not result.any_found
    assert result.attempts == 0


def test_zero_sd_forces_a_constant_sample():
    result = sprite(4.0, 0.0, 10, 1, 7, decimals=1, n_samples=1, seed=0)
    assert result.any_found
    assert np.all(result.found[0] == 4)


def test_sprite_is_deterministic_for_a_given_seed():
    a = sprite(4.25, 2.02, 20, 1, 7, decimals=2, seed=3)
    b = sprite(4.25, 2.02, 20, 1, 7, decimals=2, seed=3)
    assert [s.tolist() for s in a.found] == [s.tolist() for s in b.found]


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError):
        sprite(4.0, 1.0, 20, 7, 1)
    with pytest.raises(ValueError):
        sprite(4.0, 1.0, 1, 1, 7)
    with pytest.raises(ValueError):
        sprite(4.0, -1.0, 20, 1, 7)


def test_the_summary_says_which_way_it_went():
    assert "no sample" in sprite(1.0, 2.0, 20, 1, 7).summary()
    assert "found" in sprite(4.25, 2.02, 20, 1, 7, decimals=2,
                             seed=1).summary()
