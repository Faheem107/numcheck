"""Tests for the individual checks.

Where possible these are checked against ground truth rather than against
my own implementation: means computed from integers that actually exist,
and standard deviations computed from samples that actually exist. A check
that only agrees with itself is not evidence of anything.
"""

import itertools
import math
import random

import pytest

from numcheck.checks import (
    decimal_places,
    grim,
    grimmer,
    interval_contains_mean,
    max_sd,
    mean_bound,
    sd_bound,
)


# ------------------------------------------------------------ decimals


def test_decimal_places_reads_the_string_not_the_number():
    assert decimal_places("0.50") == 2
    assert decimal_places("0.5") == 1
    assert decimal_places("3") == 0
    assert decimal_places("  2.100  ") == 3


def test_scientific_notation_is_refused_rather_than_guessed():
    with pytest.raises(ValueError):
        decimal_places("1.5e-3")


# ---------------------------------------------------------------- GRIM


def test_every_mean_of_real_integers_passes_grim():
    """The check must never fail a mean that genuinely exists.

    A false positive here would be much worse than a missed error, since
    the whole point is to accuse a number of being impossible.
    """
    rng = random.Random(0)
    for _ in range(2000):
        n = rng.randint(3, 60)
        values = [rng.randint(0, 7) for _ in range(n)]
        mean = sum(values) / n
        for decimals in (1, 2, 3):
            reported = round(mean, decimals)
            assert grim(reported, n, decimals).passed, (values, decimals)


def test_an_unreachable_mean_is_caught():
    # With n = 25 every possible mean is a multiple of 0.04, so a mean of
    # 3.47 to 2 dp cannot have come from 25 whole numbers.
    result = grim(3.47, 25, 2)
    assert not result.passed
    assert "3.48" in result.reason or "3.46" in result.reason


def test_grim_catches_the_right_fraction_at_small_n():
    """At n = 20 only n distinct 2 dp means are reachable per unit.

    Counting them is a check on the arithmetic rather than on the code
    path: 100 candidate values per unit interval, 20 of them reachable.
    """
    n = 20
    reachable = sum(
        1 for i in range(100) if grim(round(3 + i / 100, 2), n, 2).passed
    )
    assert reachable == 20


def test_grim_is_uninformative_once_n_reaches_the_precision():
    result = grim(3.47, 100, 2)
    assert result.passed
    assert result.detail["informative"] is False

    result = grim(3.47, 25, 2)
    assert result.detail["informative"] is True


def test_items_change_the_granularity():
    # A 10 item scale averaged over 20 people has granularity 1/200, so a
    # mean that fails with 1 item can pass with 10.
    assert not grim(3.47, 20, 2, items=1).passed
    assert grim(3.47, 20, 2, items=10).passed


def test_a_whole_number_mean_is_always_reachable():
    for n in range(2, 50):
        assert grim(4.0, n, 1).passed


def test_grim_rejects_nonsense_arguments():
    with pytest.raises(ValueError):
        grim(3.0, 0, 2)
    with pytest.raises(ValueError):
        grim(3.0, 10, -1)
    with pytest.raises(ValueError):
        grim(3.0, 10, 2, items=0)


# -------------------------------------------------------------- GRIMMER


def test_every_sd_of_real_integers_passes_grimmer():
    rng = random.Random(1)
    checked = 0
    for _ in range(600):
        n = rng.randint(4, 30)
        values = [rng.randint(0, 6) for _ in range(n)]
        mean = sum(values) / n
        variance = sum((v - mean) ** 2 for v in values) / (n - 1)
        sd = math.sqrt(variance)
        for decimals in (1, 2):
            result = grimmer(
                round(mean, decimals), round(sd, decimals), n, decimals, decimals
            )
            assert result.passed, (values, decimals, result.reason)
            checked += 1
    assert checked > 1000


def test_a_negative_sd_is_impossible():
    assert not grimmer(3.0, -1.0, 10, 1, 1).passed


def test_grimmer_fails_when_the_mean_already_fails():
    result = grimmer(3.47, 1.0, 25, 2, 1)
    assert not result.passed
    assert "GRIM" in result.reason


def test_grimmer_catches_an_unreachable_sd():
    """An SD far too precise for the sum of squares to be whole.

    Search for one by brute force rather than hard coding a value, so the
    test states the property instead of a remembered answer.
    """
    n = 7
    mean = 4.0
    found = [
        sd / 1000
        for sd in range(1, 3000)
        if not grimmer(mean, sd / 1000, n, 1, 3).passed
    ]
    assert found, "expected some 3 dp standard deviations to be unreachable"


# --------------------------------------------------------- bound checks


def test_max_sd_matches_the_extreme_arrangement():
    """The bound should be attained by piling the data at the two ends."""
    lower, upper = 0.0, 100.0
    for mean in (10.0, 25.0, 50.0, 90.0):
        # Fraction p at the top, 1 - p at the bottom, gives this mean.
        p = (mean - lower) / (upper - lower)
        variance = p * (upper - mean) ** 2 + (1 - p) * (mean - lower) ** 2
        assert math.isclose(max_sd(mean, lower, upper), math.sqrt(variance))


def test_no_real_bounded_sample_exceeds_the_bound():
    rng = random.Random(2)
    for _ in range(3000):
        n = rng.randint(2, 40)
        values = [rng.uniform(0, 100) for _ in range(n)]
        mean = sum(values) / n
        variance = sum((v - mean) ** 2 for v in values) / (n - 1)
        sd = math.sqrt(variance)
        assert sd_bound(mean, sd, 0, 100, n).passed


def test_the_bound_is_tight_for_a_two_point_sample():
    """Half at 0 and half at 100 should sit right on the sample bound."""
    n = 10
    values = [0.0] * 5 + [100.0] * 5
    mean = 50.0
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(variance)
    assert sd_bound(mean, sd, 0, 100, n).passed
    assert not sd_bound(mean, sd * 1.001, 0, 100, n).passed


def test_an_impossible_sd_for_a_percentage_is_caught():
    # The bound at a mean of 5 on [0, 100] is sqrt(5 * 95) = 21.8, a little
    # higher once the n/(n-1) correction is applied. So an SD of 20 is
    # perfectly possible here, with 5 percent of the sample at 100 and the
    # rest at 0, and only something well above the bound is impossible.
    assert sd_bound(mean=5.0, sd=20.0, lower=0, upper=100, n=30).passed
    result = sd_bound(mean=5.0, sd=30.0, lower=0, upper=100, n=30)
    assert not result.passed
    assert "impossible" in result.reason


def test_the_sample_correction_is_applied():
    assert max_sd(50, 0, 100, n=10) > max_sd(50, 0, 100)
    assert math.isclose(max_sd(50, 0, 100), 50.0)


def test_mean_bound():
    assert mean_bound(50, 0, 100).passed
    assert not mean_bound(105, 0, 100).passed
    assert not mean_bound(-1, 0, 100).passed
    assert mean_bound(0, 0, 100).passed


def test_max_sd_rejects_a_degenerate_range():
    with pytest.raises(ValueError):
        max_sd(5, 10, 10)


# ------------------------------------------------------------- interval


def test_an_interval_must_contain_its_mean():
    assert interval_contains_mean(5, 1, 10).passed
    assert interval_contains_mean(5, 5, 5).passed
    assert not interval_contains_mean(50, 1, 10).passed


def test_an_inverted_interval_is_caught_separately():
    result = interval_contains_mean(5, 10, 1)
    assert not result.passed
    assert "inverted" in result.reason
