# Exploratory analysis notes

These are early hypotheses and possible analysis directions, recorded during project exploration. They are not established findings; consult the final presentation for the competition results.

## Fast high-signal checks

- Visit volume over time: daily or monthly counts from `encounters.csv` to spot seasonality, outages, or structural breaks.
- Repeat-patient intensity: how many encounters per patient, and what the long tail looks like.
- Gap structure: days between encounters for the same patient.
- Provider or department concentration: which providers or departments account for most encounters.
- Diagnosis concentration: top diagnosis groups and whether a few dominate volume.
- SDOH missingness and distribution: which social determinant fields are populated and whether they vary enough to use.
- Geography concentration: ZIP or county frequencies if present.
- Encounter type mix: inpatient, outpatient, ED, urgent care, and similar categories if available.
- New versus returning patients: first observed encounter by patient over time.
- Bounceback behavior: patients returning within 7, 30, or 90 days.

## Fastest useful plots

- Histogram of encounters per patient.
- Histogram of gap days between visits.
- Top 20 departments, providers, or diagnoses bar charts.
- Monthly encounter trend line.
- Boxplots of gap days by encounter type or diagnosis group.

## Story patterns that emerge quickly

- A small subset of patients drives a large share of encounters.
- Certain diagnosis groups have much longer follow-up gaps.
- Some departments show heavier repeat utilization than others.
- SDOH or geography lines up with longer gaps or lower follow-up.

## Practical first-pass order

1. `encounters.csv`
   - Counts, dates, patient frequency, and gap analysis.

2. `patients.csv`
   - Age, geography, and demographics completeness.

3. `social_determinants.csv`
   - Coverage and usable fields.

4. Focused join
   - Join only the few columns needed for one specific question.

## Strong first-pass questions

1. Where do journeys stall?
   - Measure time from first observed diagnosis-related visit to next related visit.
   - Flag long gaps by condition, age group, payer, geography, or SDOH segment.
   - Compare first-time patients versus patients with prior system history in the window.

2. Which journeys are high-friction?
   - Count appointments, departments, providers, and tests per journey.
   - Identify journeys with many touchpoints but weak follow-up continuity.
   - Look for repeated imaging, lab, or screening events in short windows.

3. Which communities have different journey shapes?
   - Cluster journeys by length, intensity, visit mix, and handoff count.
   - Compare cluster membership across county, ZIP, rural corridor, and SDOH indicators.
   - Separate clinical differences from access differences where possible.

4. What predicts a return visit after the first encounter?
   - Model whether a patient has another relevant visit within 30, 60, or 90 days.
   - Candidate predictors: diagnosis family, visit setting, provider continuity, home distance proxy, SDOH indicators, payer.
   - This can reveal where outreach or scheduling support may matter most.

5. Which conditions have the most fragmented care?
   - Define fragmentation as many providers or departments per journey, or repeated gaps and re-entries.
   - Rank condition groups by fragmentation metrics.
   - Pair this with volume so you prioritize important areas, not just noisy rare ones.

## Story directions that tend to present well

1. Access story
   - Patients with transportation or housing strain show longer time-to-follow-up, more no-shows, or more urgent care substitution.

2. Coordination story
   - Certain diagnosis groups bounce across specialties with longer handoff delays than others.

3. Repetition story
   - A subset of journeys accumulates repeated tests in short windows, suggesting care duplication or slow resolution.

4. Geography story
   - Rural patients have fewer visits but longer gaps and more concentrated care days.

5. Journey archetypes story
   - Most journeys fall into a small number of types such as "single-touch", "rapid resolution", "chronic management", "acute bounceback", or "fragmented multi-site".

## Useful metrics to engineer

- Journey start date and end date
- Total observed journey days
- Total visits
- Visit density: visits per 30 days
- Median and maximum gap between visits
- Number of gaps above 30, 60, and 90 days
- Unique departments
- Unique providers
- Provider continuity index
- Share of acute versus ambulatory visits
- Repeated test count within 7, 14, or 30 days
- Return visit within 30, 60, or 90 days
- First setting and last setting
- Distance or corridor proxy if geography exists

## Practical cautions

- Some journeys begin before 2022 and some continue after the window ends.
- Long observed gaps can mean true access barriers or just off-window care.
- Repeated tests are not automatically bad; some conditions require monitoring.
- Different diagnosis families should usually be analyzed separately before making broad claims.
