\## Escape Reflex — Final Decision Prompt (run after the 25-min test finishes)



Claude's cutoff on/off (8 trials) + legacy 45° jump (5+5) + default dash (5+5) 

test is done. Make the following decisions. Do NOT start new experiments.



\### Step 1: Read the Cutoff Results

Find and report these four numbers:

1\. Cutoff ON mean tilt (8 trials): \_\_\_°

2\. Cutoff OFF mean tilt (8 trials): \_\_\_°

3\. Cutoff ON mean clearance: \_\_\_

4\. Cutoff OFF mean clearance: \_\_\_



\### Step 2: Decision Rule (apply the logic below)



\*\*IF\*\* cutoff ON tilt is at least 5° lower than OFF AND clearance drops by 

less than 0.2:

&#x20;  → ADD the cutoff to sim\_hybrid.py (as an optional safety flag, 

&#x20;    default OFF).

&#x20;  → Document: "Tumble safety cutoff: reduces tilt by X° at 0.3 m/s 

&#x20;    (8 trials). Off by default; enable for high-speed jump experiments."



\*\*IF\*\* cutoff ON tilt is less than 5° lower than OFF OR clearance drops by 

more than 0.2:

&#x20;  → DO NOT add the cutoff to the code. Drop it entirely.

&#x20;  → Add to PROJECT\_STATE.md section 5 (What was dropped):

&#x20;    "Tumble safety cutoff: tested at 0.3 m/s (8 trials), tilt X° vs Y° 

&#x20;     without, clearance Z vs W. No significant improvement / made it worse. 

&#x20;     Dropped. The 0.15 m/s default dash (tilt 15.5°) is stable without it."



\### Step 3: Legacy 45° Jump Decision

\- Keep jump\_legacy as an OPTION in sim\_hybrid.py (escape="jump\_legacy").

\- Document: "jump\_legacy (45°, 0.3 m/s): historically used but visually 

&#x20; unstable (tilt 36-40°). Kept for comparison only; NOT the default."



\### Step 4: KEEP the Default Behavior Unchanged

\- escape="jump" = 0.15 m/s, 15°, angular velocity zeroed (unchanged).

\- This does not tumble, lands upright, and phototaxis resumes.



\### Step 5: Update the Docs (all three files must stay in sync)

1\. README.md — jump parameters + cutoff decision + legacy note

2\. PROJECT\_STATE.md — update section 2 (status table), section 5 (dropped), 

&#x20;  section 11 (escape reflex)

3\. PROJECT\_STATE\_tr.md — the Turkish version of the same changes



\### Step 6: Final Report

Summarize in a single table and finish:

\- Cutoff decision (added / dropped) + rationale

\- jump\_legacy status (kept as an option)

\- Default jump parameters (0.15 m/s, 15°)

\- List of updated files

\- Confirmation: "Escape reflex chapter CLOSED"



Do not start new tests after this. Remaining project work:

(1) phototaxis light detector (real video), (2) mecanum car integration.

