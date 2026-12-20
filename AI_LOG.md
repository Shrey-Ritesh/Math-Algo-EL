# AI-use log

Mathematical Algorithms for AI (AI255TBC) · Experiential Learning · Topic 13: Inverse kinematics for a robot arm

Required by the brief's AI-tool policy: one row per AI use, submitted at Review 1 and Review 2.

**How to log**
- Add a row every time you use an AI tool (ChatGPT, Claude, Copilot, Gemini, autocomplete you accepted, etc.), and commit it yourself.
- "What was kept" should be specific: the file/function you changed, or "nothing kept".
- Allowed: debugging, explaining errors and library behaviour, clarifying concepts, suggesting code you then read, test and understand.
- Not allowed: writing the report, slides or derivations; interpreting results; generating or altering any number, plot or table.

| Date | Member | Tool | What was asked | What was kept |
|------|--------|------|----------------|---------------|
| 2026-11-23 | Aditya | Gemini | Compared available EL topics and asked how to approach robot-arm IK | Topic choice and background. |
| 2026-11-24 | Aditya | Gemini | Explored the maths, optimisation questions and options for visualising the arm | Understanding of the maths involved and possible ways to visualise the arm. |
| 2026-12-02 | Aditya | Gemini | Asked for a maths-first introduction to inverse kinematics | Conceptual understanding of how joint angles determine tip position. |
| 2026-12-11 | Shrey | Claude | Reviewed the team work split against the EL brief| List of gaps in the split (report, repo/README, demo, comparison table, Review 1 baseline) for the team to assign; this AI_LOG.md file created.|
| 2026-12-11 | Aditya | ChatGPT | Planned the four-member division of work | Team plan for dividing the work. |
| 2026-12-12 | Shrey | Claude | Explained the concepts behind the Jacobian transpose method: forward kinematics, the Jacobian, the gradient-descent view of the update, step size, stopping criteria and singularities | Conceptual understanding only; all derivations to be worked out by me |
| 2026-12-14 | Shrey | Claude | Checked my hand-derived Jacobian; asked why column 1 seemed to depend only on θ₁ | Pointed to the error (θ₁ appears in all three FK terms); corrected the derivation myself |
| 2026-12-14 | Shrey | Claude | Asked for a visual explanation of why Jacobian column i is perpendicular to the line from joint i to the tip | Understanding only |
| 2026-12-14 | Shrey | Claude | Checked my hand derivation of ∇E for ½‖e‖² | Pointed to sign/sin–cos slips; corrected by me |
| 2026-12-17 | Shrey | Claude | Set up the repo skeleton: folders, requirements.txt, .gitignore, README setup and layout sections | Folder layout, requirements.txt, .gitignore and README edits, reviewed by me |
| 2026-12-17 | Shrey | Claude | Suggested code for fk and jacobian (matching my derivation) and tests against finite differences | ik/arm.py, typed, tested and understood by me |
| 2026-12-17 | Shrey | Claude | Suggested a Matplotlib dashboard (arm drawing, solver selector, λ slider, readouts) that calls the team's solvers, and explained it line by line | dashboard.py, read, tested and understood by me |
| 2026-12-17 | Shrey | Claude | Explained what np.linalg is, which of its functions the project uses, and why @ is used for matrix multiplication | Understanding only |
| 2026-12-17 | Shrey | Claude | Suggested code for the Jacobian transpose solver implementing my derived update θ ← θ + αJᵀe, and explained it line by line | ik/transpose.py, typed, tested and understood by me |
| 2026-12-17 | Aditya | ChatGPT | Requested a study guide on planar IK and the solver methods | Study guide for understanding the three IK methods. |
| 2026-12-17 | Aditya | ChatGPT | Explored joint changes and solver updates in an interactive arm model | Local browser demo to understand how joint turns move the tip. |
| 2026-12-19 | Shrey | Claude | Converted my handwritten derivations (forward kinematics, Jacobian, ∇E, update rule) into LaTeX for the report and slides | report/derivation_jt.tex and slides/jt_math.tex; LaTeX formatting and the requested fixes only, content mine |
| 2026-12-19 | Suhas | Gemini | Reviewed the team plan and EL brief to list Member 3's required files, allowed libraries, and study topics | Task checklist and study plan; nothing pasted into code |
| 2026-12-19 | Suhas | Gemini | Asked for conceptual explanations of null space, SVD, Moore–Penrose pseudoinverse, minimum-norm property, singularities, and O(n) complexity | Conceptual understanding only; all derivations to be written by me |
| 2026-12-19 | Suhas | Gemini | Reviewed my ik/pseudoinverse.py and pointed out bugs (swapped tol values, backwards stopping check, missing lengths and lam=None arguments) | Fixed those bugs myself in ik/pseudoinverse.py |
| 2026-12-19 | Suhas | Gemini | Reviewed tests/test_pseudoinverse.py and spotted an import syntax error in dashboard.py | Fixed import statement in dashboard.py |
| 2026-12-19 | Suhas | Gemini | Suggested the code for  null-space demo,singularity behaviour and  timing benchmark sections | experiments/pseudoinverse_experiments.py, reviewed, tested, and understood by me |
| 2026-12-19 | Shrey | Claude | Suggested a timing script for the Jacobian transpose, matching Suhas's timing setup | experiments/transpose_experiments.py typed, run and understood by me; results/transpose_timings.csv from my run |
| 2026-12-19 | Aditya | ChatGPT / Codex | Typeset my handwritten forward kinematics, reach and Jacobian derivations and geometric interpretation | I derived forward kinematics, the workspace bounds and the Jacobian myself, including the geometric interpretation. |
| 2026-12-19 | Aditya | ChatGPT / Codex | Developed the motion ellipse derivation using Pythagoras, spectral decomposition and SVD | I worked through the derivation with some AI help connecting SVD and Pythagoras to the ellipse equation.|
| 2026-12-19 | Aditya | ChatGPT / Codex | Asked how rank, column space, null space and least squares relate to a 2 × 3 Jacobian | Understanding of why the same tip motion can have infinitely many joint solutions and how the pseudoinverse picks one. |
| 2026-12-19 | Aditya | ChatGPT / Codex | Asked how the three updates scale with each singular value and why an inward target stalls at full extension | Understanding of how small singular values affect each method. |
| 2026-12-19 | Samarth | ChatGPT | Asked for explanations of the Damped Least Squares objective, vector differentiation, the Hessian and positive-definiteness test, the equivalent task-space form, and invertibility | Understanding of the DLS derivation and stability arguments; AI also assisted with the LaTeX write-up in report/damped_least_squares_ik.tex, which I reviewed. |
| 2026-12-20 | Samarth | ChatGPT | Asked for coding help implementing DLS while reusing the team's existing arm and Jacobian functions | ik/damped_least_squares.py, based on the existing project structure and reviewed before use. |
| 2026-12-20 | Samarth | ChatGPT | Asked for help setting up and debugging a DLS timing experiment consistent with the team's benchmarking approach | experiments/damped_least_squares_experiments.py; results/damped_least_squares_timings.csv generated from my experiment run. |
| 2026-12-20 | Samarth | ChatGPT | Asked for help understanding the timing measurements, fixed-overhead effects, and the difference between the all-size and large-input log-log slopes | Understanding of the empirical timing results and how they compare with the theoretical O(n) update complexity. |
| 2026-12-20 | Samarth | ChatGPT | Asked for help preparing two DLS derivation slides and matching the existing Beamer presentation style | slides/dls_math.tex and the corresponding inclusion in slides/main.tex; reviewed before use. |
| 2026-12-20 | Samarth | ChatGPT | Asked for general guidance on Git branches, commits, pull requests, and sharing the DLS code, experiment, results, and slides with the team | Understanding of the repository workflow; used to manage my own project branches and contributions. |
