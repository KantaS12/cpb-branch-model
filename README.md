# Hawaii branch deposit model

This project predicts how much money (deposits) each bank branch in Hawaii holds from what surrounds it. Central Pacific Bank (CPB) asked whether its Mōʻiliʻili branch (the McCully branch, 2002 S King St) sits in a good location, and a model like this gives a fair yardstick for that. This repository holds only the code needed to rebuild the model and its tests from public data.

## The question and the hypothesis

The question: does a branch's location tell us how much it holds in deposits, beyond which bank owns it, which county it is in and how long it has been open?

The hypothesis: **office jobs nearby predict deposits.** Office jobs are jobs in information, finance and insurance, real estate, professional and technical services, and company management. We count those within a 10 minute drive of each branch.

We measure accuracy with R2: the share of the differences in deposits between branches that the model explains. 0 means no better than guessing the average for every branch, 1 means perfect. Every score comes from testing on neighborhoods the model never saw (explained below).

Before running the test we wrote down five checks it has to pass:

1. Adding office jobs to bank, county and age raises R2, and the gain stays above 0 across its 95% range. We get that range by re-drawing the 201 branches at random 2,000 times and keeping the middle 95% of the gains.
2. The gain in R2 is at least 0.05.
3. The model also puts more pairs of branches in the right order (which of the two holds more), again with a 95% range above 0.
4. The gain is positive in each of the 5 repeats of the test.
5. Check 3 also passes with a different kind of model, LightGBM, which is built from decision trees.

## The data

All of it is public and free. No API keys are needed.

| Dataset | Who publishes it | What we use it for |
|---|---|---|
| Summary of Deposits, Hawaii, June 2026 | Federal Deposit Insurance Corporation (FDIC) | Each branch's deposits (what we predict), its bank, location, opening date and type of office |
| LODES workplace jobs, 2022 | U.S. Census Bureau | Jobs in each census tract for each of 20 industry sectors |
| Census tract centers (gazetteer) and tract boundaries, 2023 | U.S. Census Bureau | Where each tract is, each branch's county, and the map in the preprocessing figures |
| OpenStreetMap road network for Hawaii | OpenStreetMap contributors, through Geofabrik | Drive times from each branch to each tract |

A census tract is a small area of a few thousand residents that the Census Bureau uses to report its numbers. Hawaii has 461 of them.

## From raw data to model

**1. Preprocessing.** We clean the raw tables so the model learns from comparable branches.

- Keep only full-service branches that are not a bank's head office and hold deposits: 201 of the 217 offices. Head offices book deposits for the whole bank, and in-store or limited-service offices are a different business.
- Use the logarithm of deposits instead of dollars, so that a few very large branches do not dominate. On this scale, doubling deposits is the same step up for a small branch as for a large one.
- Measure distance as drive time on the road network, because in Hawaii mountains and coastlines make straight-line distance misleading. Speeds are typical free-flow speeds for each road type.
- Use the logarithm of the office job count too, so the few downtown branches with tens of thousands of office jobs nearby do not dominate.
- Put every input on the same scale (average 0, spread 1), so the model treats years and job counts alike.

**2. Features.** These are the inputs the model sees for each branch.

- The baseline: bank (one yes or no input per bank with at least 3 branches), county (taken from the nearest tract), and branch age in years.
- The model adds one input to the baseline: the number of office jobs in the census tracts within a 10 minute drive of the branch.

**3. Training and testing.** We test on neighborhoods the model never saw, because nearby branches are alike and testing on a neighbor of a training branch would make the model look better than it is.

- Group the 201 branches into 24 neighborhoods by location (k-means clustering, which puts nearby points in the same group).
- Split the neighborhoods into 8 parts. Train on 7 parts, predict the 8th, and rotate until every branch has a prediction it was not trained on.
- Repeat with 5 different neighborhood maps and average the predictions.
- Score the predictions with R2 against the real deposits.
- A second test, the back-test, trains on branches opened before 2010 and predicts the 30 opened since. This is closest to the real use, predicting a branch that does not exist yet.

**4. Model choice and settings search.** We compared several kinds of model on the same inputs and the same test, so the choice rests on accuracy and not on habit.

- Models tried: plain linear regression, ridge, lasso and elastic net (straight-line models, the last three shrink the weights so no input dominates), random forest, XGBoost and CatBoost (models built from many decision trees), and k-nearest neighbors (predicts from the most similar branches).
- Settings are chosen inside each training part only, never on the neighborhoods being tested. Ridge tries 30 penalty strengths and keeps the best. Each tree model tries 40 random combinations of settings, each scored on 4 smaller neighborhood splits of the training part, and keeps the best.
- A more complex model would replace ridge only if it clearly beat the best straight-line model on unseen neighborhoods and did at least as well on the back-test. None did, so the model is a ridge regression.

**5. Checking the fixed choices.** Some numbers in the setup are choices we made, so we changed each one at a time and reran the test: the number of neighborhoods (12 to 48), the number of parts (5 to 10), how many branches a bank needs to get its own input (1 to 5), log or raw office job counts, and the back-test cutoff year (2005, 2010 or 2015). The office jobs gain has to stay at least 0.05 with its 95% range above 0.

## Results

| Model | R2 on unseen neighborhoods |
|---|---|
| Baseline: bank, county and age | 0.305 |
| Baseline plus office jobs within a 10 minute drive | 0.498 |

- **The hypothesis holds.** Office jobs raise R2 by 0.19 (95% range 0.10 to 0.30), and all five checks pass.
- **Office jobs are among the best kind of job to count, but not clearly the best.** Out of 21 single job types, office jobs rank 5th. Education, professional services, information and other services score a little higher, but none of them is clearly better once we allow for testing 20 sectors at once.
- **10 minutes is the right drive time.** Office jobs fit best within 10 minutes (0.498). 5 minutes is close (0.491), and the fit falls steadily for longer drives, down to 0.384 at 30 minutes.
- **Ridge is as good as any model we tried.** Every other straight-line model and every tuned tree model ties with ridge within the noise, and k-nearest neighbors is clearly worse. The table below has each model's score.
- **The gain holds when we change the fixed choices.** Under every change to the neighborhoods, parts, bank cutoff and log or raw counts, office jobs still add 0.10 to 0.26 to R2, with the 95% range above 0. The back-test is the exception (see Limits).

| Model type | R2 on unseen neighborhoods (95% range) | R2 on the 30 branches opened since 2010 |
|---|---|---|
| Ridge (the model) | 0.498 (0.366 to 0.605) | 0.119 |
| Elastic net | 0.491 | 0.135 |
| Linear regression | 0.488 | 0.139 |
| Lasso | 0.487 | 0.135 |
| Random forest, settings searched | 0.457 | 0.068 |
| CatBoost, settings searched | 0.436 | 0.052 |
| XGBoost, settings searched | 0.432 | 0.139 |
| K-nearest neighbors | 0.389 | -0.085 |
| Baseline: bank, county and age | 0.305 | 0.088 |

![R2 for the baseline plus one kind of nearby job](results/office_sectors/sectors.png)

![R2 for office jobs counted within 5 to 30 minutes of driving](results/drive_time/radii.png)

![R2 by model type on unseen neighborhoods and on new branches](results/office_only/model_comparison.png)

![Office jobs gain with each fixed choice changed one at a time](results/office_only/sensitivity.png)

The full tables are in results/. The preprocessing and settings search figures are in results/deck_figures/.

## How to run it

You need Python 3.11 and about 1 GB of disk space.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-dev.txt

.venv/bin/python src/fetch_data.py       # download the public data into data/raw (about 1 minute)
.venv/bin/python src/model.py            # the office model and the baseline (about 1 minute)
.venv/bin/python src/office_sectors.py   # office jobs against each of the 20 job sectors (about 3 minutes)
.venv/bin/python src/drive_time.py       # office jobs counted within 5 to 30 minutes (about 1 minute)
.venv/bin/python src/office_only.py      # model comparison and fixed-choice checks (slow, see below)
.venv/bin/python src/deck_figures.py     # preprocessing and settings search figures (about 2 minutes)

.venv/bin/python -m pytest               # tests
.venv/bin/python -m pylint src tests     # code style check
```

Everything goes into results/. The whole run took 18 minutes on 16 cores. Most of it is office_only.py's settings search for the tree models, which takes about 12 minutes on 16 cores and roughly an hour on a 4-core laptop. It uses as many cores as the SLURM_CPUS_PER_TASK environment variable says, or 4 if it is not set.

The data folder is not in git. fetch_data.py downloads it fresh. The other downloads matched the files behind the committed results when we checked on 26 November 2026, but the OpenStreetMap file is updated daily, so drive times shift a little. With that day's map, office jobs scored 0.502 instead of 0.498 and all five checks still passed.

## What each file does

- src/fetch_data.py: downloads every public dataset into data/raw.
- src/roads.py: drive times on the OpenStreetMap road network.
- src/features.py: jobs by tract, and each branch's bank, county, age and jobs within a 10 minute drive.
- src/model.py: the office model and the baseline, tested on unseen neighborhoods.
- src/h1_test.py: the five checks for the hypothesis and the verdict rule.
- src/office_sectors.py: office jobs against each of the 20 job sectors, one at a time.
- src/drive_time.py: office jobs counted within 5, 10, 15, 20, 25 and 30 minutes.
- src/tuning.py: the settings search for the tree models.
- src/model_compare.py: the model types, scores and back-test used in the comparison.
- src/office_only.py: compares model types on the office model's inputs, and reruns the office test with each fixed choice changed.
- src/deck_figures.py: figures for the preprocessing and settings search steps.
- tests/: unit tests, plus checks that the saved results hold the numbers above.
- docs/office_only_plan.md: the plan for the model comparison and the fixed-choice checks, written before running them, with their results.
- results/: the result tables and figures, small enough to keep in git.

## Limits

- **Office jobs were picked after looking at the same branches.** The first plan used finance jobs. We switched to office jobs after seeing results on these same 201 branches, and there is no fresh set of Hawaii branches to confirm it on. The 0.498 is therefore a little optimistic.
- **5 and 10 minutes are a tie.** 0.491 against 0.498 is well inside the noise. We keep 10 minutes because it was the setting chosen before this test.
- **Office jobs clearly help on neighborhoods the model never saw, but not clearly on brand-new branches.** On the 30 branches opened since 2010 the back-test R2 is only 0.12, against 0.09 for the baseline. With cutoffs of 2005, 2010 and 2015 the gain from office jobs is 0.03 to 0.11, and every 95% range reaches below 0. New branches are few (18 to 43 depending on the cutoff) and still growing, so treat a prediction for a brand-new site as a rough guide.
