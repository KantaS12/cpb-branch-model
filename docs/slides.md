# Slides and the code behind them

This page maps each of the 16 slides of the final deck to the script and function that make its pictures or numbers, and to the results file those numbers come from. Every output of the deck scripts goes into results/deck. All paths are relative to the repository root, and every script runs as python src/NAME.py.

| Slide | Title | Made by | Numbers come from |
|---|---|---|---|
| 1 | Title | deck_theme.main (background, gold lattice, marble corners) | none |
| 2 | Business goal | deck_theme.main | none |
| 3 | Research question and measures of success | deck_slides.slide3 (table rows) | h1_test.MIN_R2_GAIN and office_sectors.SECTORS, with the outcomes in results/office_sectors/criteria.csv |
| 4 | Hypothesis | no code | none |
| 5 | Data sources | deck_slides.slide5 (table rows) | fetch_data.py and model.YEAR |
| 6 | Preprocessing | deck_visuals.slide6, which calls deck_figures.fig_filter, fig_log and fig_office | data/raw through model.load_inputs |
| 7 | Every neighborhood takes a turn as the test set | deck_visuals.fig_groups | model.area_groups and model.spatial_folds on the 201 branches |
| 8 | Train, validation and test sets | deck_slides.slide8 | model.N_FOLDS and model.N_SEEDS, results/branch_actual_vs_predicted.csv and results/office_only/model_comparison.csv |
| 9 | Model selection | deck_visuals.fig_models (sketch_linear, sketch_tree, sketch_knn) and deck_slides.slide9 (table rows) | data/raw through model.load_inputs, and the settings in model, model_compare and tuning |
| 10 | Linear models tie for best | deck_slides.slide10 | results/office_only/model_comparison.csv |
| 11 | Office jobs lift R² from 0.30 to 0.50 | deck_slides.slide11 | results/model_summary.csv and results/office_sectors/criteria.csv |
| 12 | A 5 to 10 minute drive fits best | deck_slides.slide12 | results/drive_time/radii.csv |
| 13 | Most job types predict deposits about equally well | deck_slides.slide13 | results/office_sectors/sectors.csv |
| 14 | Identifying potential areas for further evaluation | no code | none |
| 15 | Demonstration | no code | none |
| 16 | Thank you | deck_theme.main | none |

Slides 1, 2 and 16 are title and text slides on the background, lattice and marble that deck_theme.py draws. The photo and the CPB logo on slides 1 and 2 are not in this repository. Slide 4 is a diagram placed by hand in Google Slides, so no code makes it. Slide 14 is a teammate's slide and has no code here. Slide 15 is a link to a teammate's demonstration and has no code here.

## What each deck script writes

deck_theme.py writes the background (bg_linen.png), the two lattice strips (lattice_side.png and lattice_title.png) and the three marble corners (marble_tr.png, marble_bl.png and marble_edge.png).

deck_visuals.py writes the slide 6 charts (pp1_filter.png, pp2_log.png and pp3_office.png), the slide 7 map of test sets (cv_groups.png) and the slide 9 model sketches (model_sketches.png). These pictures have transparent backgrounds and white text, because they sit on the dark slide. They need the raw data in data/raw, which src/fetch_data.py downloads.

deck_slides.py rebuilds the slides that the deck holds as native Google Slides charts, diagrams and tables. It draws slides 8, 10, 11, 12 and 13 as full 16:9 pictures on the deck background (slide08_train_validation_test.png, slide10_models.png, slide11_office_lift.png, slide12_drive_time.png and slide13_job_types.png), and it writes the table rows of slides 3, 5 and 9 as CSV files (slide03_measures.csv, slide05_sources.csv and slide09_models.csv). It reads only the committed results and the model settings, so it runs without the raw data. Running it also prints every table and every value shown.

## How the numbers are checked

tests/test_deck_slides.py holds every number and table row exactly as the final deck shows it and checks that each one equals the value the script computes from the results files, rounded to two decimals as on the slide. The slide 13 split follows the 95% interval of office jobs minus each job type in results/office_sectors/sectors.csv. A job type whose interval includes 0 counts as tied with office jobs, and one whose interval lies above 0 counts as clearly below. This plain 95% interval is narrower than the Bonferroni interval behind the verdict in results/office_sectors/criteria.csv, which allows for testing 20 sectors at once and finds office jobs clearly ahead of only agriculture and mining. The slide 12 bars are gold for the drive times that fit best on at least one of the 5 neighborhood maps, and each line is the 10 minute R² plus the Bonferroni interval of the gap to 10 minutes.

## Slides 3, 5 and 9

The slide 3 thresholds come from the code. The gain bar of +0.05 is h1_test.MIN_R2_GAIN, and the 20 sectors and 21 job types come from office_sectors.SECTORS. The slide 9 settings are read from the model objects, so the ridge penalties, the lasso and elastic net grids, the k-nearest neighbors grid and the 40 random tries on 4 neighborhood folds always match what the models ran with. The slide 5 table lists every source the team used. Four of them (FDIC branch deposits, LODES jobs, the Census tract centers and the OpenStreetMap roads) are downloaded by this repository, and the column In this repository marks them. The CPB deposits, the ACS estimates and the credit union branches were used elsewhere in the project and are not part of this repository.

## Fonts

The deck uses Barlow for text and DM Serif Display for titles. Both are under the SIL Open Font License, and src/fetch_data.py downloads the four font files from the google/fonts repository at a fixed commit into data/fonts, checking each file's SHA-256. When the fonts are missing, the deck scripts print a warning and draw with matplotlib's default font, DejaVu Sans, so the pictures still build but look slightly different from the deck.
