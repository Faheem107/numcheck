# numcheck

**Some combinations of mean, standard deviation and sample size cannot
come from any dataset. This finds them.**

If 25 people each answered a question with a whole number, the mean has to
be a whole number divided by 25, so it cannot be 3.47. If a measure is a
percentage, the standard deviation cannot exceed
`sqrt(mean * (100 - mean))`, because the most spread-out arrangement puts
everyone at 0 or 100. Neither of these depends on knowing anything about
the study. They are arithmetic.

```bash
pip install -e .

numcheck one --mean 3.47 --n 25 --integer
# grim      FAIL  a mean of 3.47 to 2 dp is not reachable from 25 whole
#                 numbers; the nearest reachable value is 3.48

numcheck one --mean 5 --sd 30 --n 30 --lower 0 --upper 100
# max sd    22.1671 for a mean of 5.0 on [0, 100]
# sd_bound  FAIL  an SD of 30.0 is impossible for a mean of 5.0 on
#                 [0, 100]; the largest possible is 22.1671
```

No dependencies. Python 3.9 or later.

## What I found, and what I got wrong

I ran this over **31,459 reported means from 898 trials** on
ClinicalTrials.gov, where sponsors are required to post results. The
dataset is committed, so the numbers below can be checked.

![checks](results/checks.png)

The first run reported **453** violations of the bounded-variance check.
That looked like a result. It was not.

Nearly all of them were a bug in this package. The unit field said
`percentage of blood pumped from LV`, so I treated the measure as bounded
by 0 and 100. The *title* said `Change from Baseline in ...`, and a change
in a percentage can be negative and is not bounded at all. The word that
settles it lives in the title, and I had only been reading the unit.
Reading both took 453 down to **56**.

Then I read all 56 by hand. They are in
[`results/manual_review.csv`](results/manual_review.csv):

| Verdict | Trials | What it means |
|---|---:|---|
| Arithmetic error | 3 | A mean of exactly 0 with a non-zero SD. Impossible: a mean of 0 on a scale starting at 0 forces every value to 0. |
| Marginal | 1 | An SD 0.9% above the bound, on a measure called an "index" whose unit may not mean what it says. |
| Mislabelled unit | 3 | A negative HbA1c, a negative sleep efficiency, an SD above the mean on a proportion. Real reporting defects, but the unit is wrong rather than the arithmetic. |
| Still my error | 5 | Assay inhibition above 100%, strain that is negative by convention, adherence above 100% because people practised more than assigned. |

So out of 31,459 reported means, the checks that assume nothing find
**about three real arithmetic errors**, and the registry's internal
consistency comes out looking good. The `interval` check, which asks only
whether a reported confidence interval contains the mean it sits beside,
failed **0 times out of 1,897**.

That is a negative result, and it is the honest one. The thing I would
take from the exercise is the other number: **eight of my twelve original
findings were the checker misunderstanding the measure, not the registry
getting the arithmetic wrong.** On data you did not collect, an automated
consistency checker spends most of its time being wrong about what the
numbers are, and the only way I found that out was reading every failure.

## The GRIM numbers, and why they are in a separate section

GRIM flagged **1,340 of 3,922** scale-score means (34%), and GRIMMER
**1,582 of 3,716** (43%).

I do not believe that means 34% of trial scale scores are wrong, and
neither should you. GRIM requires that every underlying value was a whole
number. I applied it to measures whose unit was `score on a scale` or
similar, and that unit covers:

- questionnaires totalled over integer items, where GRIM is valid
- questionnaires **averaged** over items, where the per-person value is a
  fraction and GRIM does not apply at all
- subscales already rescaled to 0 to 100
- measures where some participants have missing items and the denominator
  is not the `n` that was posted

Any one of those produces a GRIM failure on perfectly correct data. The
registry does not record which applies. So the 34% is an upper bound on
something, and mostly it is a measure of how often that unit label is
used for non-integer data.

This is the general problem with GRIM outside the setting it was built
for. Applied to a paper whose methods section you have read, it is sharp.
Applied in bulk to a field of a database, the assumption fails silently
and quietly inflates the result. The checks are kept apart in the code
and in the output for exactly this reason:

| Check | Assumes |
|---|---|
| `interval_contains_mean` | nothing |
| `mean_bound`, `sd_bound` | the data lie between known limits |
| `grim` | every raw value was a whole number |
| `grimmer` | the same, plus a whole sum of squares |

## SPRITE: showing the data instead of a verdict

GRIM says yes or no. SPRITE searches for integer samples that actually
reproduce a reported mean and standard deviation on a bounded scale.

```bash
numcheck sprite --mean 4.25 --sd 2.02 --n 20 --lo 1 --hi 7
# 5 distinct samples found in 6 attempts
#   1x2, 2x2, 3x5, 4x1, 5x4, 6x2, 7x4
#   1x2, 2x3, 3x3, 4x3, 6x7, 7x2
#   ...

numcheck sprite --mean 1.0 --sd 2.0 --n 20 --lo 1 --hi 7
# no sample of 20 integers reproduces a mean of 1.0 and an SD of 2.0
# after 200 attempts
```

This is worth having for two reasons. It is stronger than GRIMMER on a
bounded scale, because GRIMMER only asks whether a whole sum of squares
exists and not whether one exists using values that fit between the
floor and the ceiling. And when samples are found you can look at them:
sometimes every reconstruction of a questionnaire described as mildly
positive puts half the respondents at each extreme, which is a different
study from the one that was written up.

The search is a hill climb that holds the sum fixed and steers only the
standard deviation, so a failure to find a sample is strong evidence and
not a proof. The code and the output both say "not found" rather than
"impossible". On 60 samples drawn at random from a 1 to 7 scale and
reported to 2 decimal places, it reconstructed **60 of 60**.

## Terminal digits

**21.5% of reported means end in 0**, against the 10% you would expect if
the last digit were uniform (chi-square 4973 on 9 df).

This is not misconduct. It is rounding and heaping: people report 50 and
not 49.7, measurements come off instruments in steps, and plenty of
quantities are genuinely recorded as whole numbers. It is in here because
the test is cheap and occasionally informative, and in the README because
a 21.5% spike looks alarming until you think about it for a minute. That
is roughly how much weight the test deserves.

## Reproducing

```bash
python data/fetch_trials.py --studies 1500   # about 10 minutes
python examples/run_audit.py                 # seconds
python -m pytest tests/                      # 22 tests
```

[`data/outcomes.csv`](data/outcomes.csv) is committed (5 MB), so the audit
runs without the fetch. ClinicalTrials.gov is a US National Library of
Medicine service and its content is public domain.

## Tests

The important ones generate data rather than asserting remembered answers.
`test_every_mean_of_real_integers_passes_grim` builds 2,000 random integer
samples, computes their means, and requires GRIM to pass every one: a
false positive would mean the package calls real data impossible, which is
much worse than missing an error. `test_no_real_bounded_sample_exceeds_the_bound`
does the same for the variance bound over 3,000 samples, and
`test_the_bound_is_tight_for_a_two_point_sample` checks the bound is
actually attained rather than merely safe.

One test caught me assuming an SD of 20 was impossible for a mean of 5 on
a percentage. It is not: put 5% of the sample at 100 and the rest at 0 and
you get an SD of 21.8. The test now says so.

## References

Brown NJL, Heathers JAJ (2017). The GRIM test: a simple technique detects
numerous anomalies in the reporting of results in psychology. *Social
Psychological and Personality Science* 8(4):363-369.

Anaya J (2016). The GRIMMER test: a method for testing the validity of
reported measures of variability. *PeerJ Preprints* 4:e2400v1.

Heathers JAJ, Anaya J, van der Zee T, Brown NJL (2018). Recovering data
from summary statistics: Sample Parameter Reconstruction via Iterative
TEchniques (SPRITE). *PeerJ Preprints* 6:e26968v1.

## Licence

MIT.
