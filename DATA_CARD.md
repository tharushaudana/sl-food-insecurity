# Data Card: Sri Lanka Household Food Insecurity (BRIGHT 2024–25)

## Summary

| | |
|---|---|
| **File** | `data/processed/sl_household_food_insecurity.csv` |
| **Records** | 6,808 households (one row each) |
| **Columns** | 45 (1 id, 1 survey weight, 40 household features, 3 label columns) |
| **Coverage** | All 25 districts of Sri Lanka; urban, rural and estate sectors |
| **Time** | Interviews from November 2024 to March 2025 (after the 2022–23 economic crisis) |
| **Task** | Binary classification: is the household moderately or severely food insecure? |
| **Positive rate** | 34.1% of households (32.8% using survey weights) |
| **Licence** | CC BY 4.0, adapted from IFPRI data (see Source and credit) |

## Source and credit

Built from the **BRIGHT Integrated Household Survey of Sri Lanka, 2024–2025**:

> International Food Policy Research Institute (IFPRI). 2026. *BRIGHT Integrated Household Survey of Sri Lanka,
> 2024-2025.* Harvard Dataverse. https://doi.org/10.7910/DVN/FH0DSN

*This data was provided by the International Food Policy Research Institute (IFPRI). IFPRI bears no responsibility
for the analyses or interpretations of the data presented here.*

The original survey has 133 files (68 modules). This dataset combines 14 of them into one clean table with
readable values. It is the first machine-learning-ready version of this survey.

## How it was built

Script: `src/build_dataset.py`.

1. **Label:**
   - The FAO **Food Insecurity Experience Scale (FIES)**: 8 yes/no questions about the last 12 months (worried
     about food, ate less, skipped meals, ran out of food, went hungry, went a whole day without eating, and so on).
   - The questions were answered by a woman in the household (4,162 homes) or a man (2,689 homes).
   - The score is the number of "yes" answers (0–8). A score of 4 or more means moderate or severe food
     insecurity, the usual raw-score cut-off.
   - Households without all 8 answers (39) were dropped.
2. **Features:**
   - Household details someone can observe or ask quickly.
   - Survey codes were replaced with text labels.
   - Rare categories were merged (for example, all piped-water types became "Tap water").
   - "Don't know" and "Other (specify)" codes were treated as missing.
3. **Deliberately left out:**
   - **Leakage:** food spending, coping strategies, and energy/water insecurity. They describe the same hardship
     as the label.
   - **Fairness:** ethnicity, religion and language.

## Columns

| Column | Type | Description |
|---|---|---|
| `household_id` | text | Survey household code |
| `district` | category | District (25) |
| `sector` | category | Urban / Rural / Estate |
| `survey_weight` | number | Household survey weight (use for national estimates, not as a model input) |
| `household_size` | int | Number of household members |
| `children_under_15` | int | Members younger than 15 |
| `elderly_60_plus` | int | Members aged 60 or older |
| `chronically_ill_members` | int | Members with a chronic illness or severe disability |
| `head_gender` | category | Gender of the household head |
| `head_age` | number | Age of the household head |
| `head_education` | category | Highest education of the head (No schooling … Degree or higher) |
| `employed_members` | int | Members who are working |
| `daily_wage_workers` | int | Members working as daily-wage workers |
| `salaried_workers` | int | Members with a monthly salary |
| `house_type` | category | Single house, line room, flat, slum/temporary … |
| `bedrooms` | int | Number of bedrooms |
| `wall_material` | category | Main wall material |
| `floor_material` | category | Main floor material |
| `toilet_type` | category | Type of toilet facility |
| `has_grid_electricity` | 0/1 | Connected to the national grid |
| `drinking_water` | category | Main source of drinking water |
| `has_fridge`, `has_washing_machine` | 0/1 | Owns a working refrigerator / washing machine |
| `tv_count`, `smartphone_count`, `computer_count` | int | Number of TVs, smartphones, computers |
| `motorbike_count`, `three_wheeler_count`, `car_van_count` | int | Number of vehicles of each type |
| `owns_livestock` | 0/1 | Owns any livestock or poultry |
| `asset_types_owned` | int | How many of the 9 asset types above the household has (0–9) |
| `has_debt` | 0/1 | Owes money to any lender |
| `has_informal_loan` | 0/1 | Has a loan from a money lender, pawn broker, village collector or relatives |
| `has_bank_account` | 0/1 | Anyone in the household has a bank account |
| `shock_food_prices` … `shock_crop_pests` | 0/1 | Shocks in the last 12 months: food prices, job/income loss, death/illness, floods, drought, crop pests |
| `number_of_shocks` | int | Total number of shock types experienced (out of 19) |
| `receives_aswesuma` | 0/1 | Receives the Aswesuma welfare cash transfer |
| `fies_score` | int | FIES raw score, 0–8 (number of "yes" answers) |
| `food_insecure` | 0/1 | **Target**: 1 if `fies_score` ≥ 4 (moderate or severe) |
| `severely_food_insecure` | 0/1 | 1 if `fies_score` ≥ 7 (severe), 10.0% of households |

Missing values: `head_education` (207), `head_gender` and `head_age` (45 households with no head recorded).

## Known limitations

- **Self-reported:** FIES answers are what people said and may be under- or over-reported.
- **Approximate cut-off:** the raw-score threshold (≥ 4) approximates FAO's official Rasch-model method. The
  weighted rate (32.8%) matches the official 2024 FIES figure of about 33%.
- **One point in time:** it is a single survey (late 2024 – early 2025). Patterns may change after new shocks
  such as Cyclone Ditwah (November 2025).
- **Sample, not census:** use `survey_weight` for national or district estimates. Some districts have fewer than
  100 households.
- **Asset counts:** these are counts of working items, not their value or quality.
