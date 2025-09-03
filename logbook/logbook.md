# Logbook


After each meeting with any of your supervisors, you are expected to update your `logbook.md` file in your IRP repository. This should be committed and pushed shortly after the meeting to the main branch. Each logbook entry normally should include, for each meeting:

1. **Date**
2. **Who attended**
3. **Key points discussed**
4. **Feedback received**
5. **What you plan to do before the next meeting**

There should be one entry per meeting in `logbook.md`. Please do not include anything personal or confidential that is not directly related to your IRP — such information should not be stored in the repository.

If your supervisor is unavailable for a meeting, you could still add a logbook entry as a personal reflection. Use this to:

- Summarise what you have worked on
- Outline any concerns or open questions
- Set out your plan for the coming days

This is a good way to demonstrate ownership of your project and to build a clear, time-stamped record of how your thinking and progress have evolved. Also, writing things down, even informally, can often help you clarify your ideas.

While the primary purpose of the logbook is to document meetings with your supervisors, you are also encouraged to record relevant discussions with anyone who has inspired your project — this might include informal chats with peers, external collaborators, or even reflections from solo brainstorming sessions.

We do not monitor your logbook during the IRP, but we may review it at any point to understand how your project evolved, particularly if any concerns arise. A clear and consistent meeting record, alongside your commit history, can help demonstrate that your work is your own and that you were actively engaged throughout the project.

---

## Example Logbook Entry

### Meeting (17 June 2025)

**Present:** Susan Zhang (SZ, student), Marijan Beg (MB, main supervisor)

**Key points discussed:**
- Reviewed the current progress on implementing the numerical solver for the Landau-Lifshitz-Gilbert (LLG) equation with adaptive time-stepping.
- MB provided clarification on the penalty term in the dynamics equation to preserve the norm of the field.

**Feedback received:**
- MB advised checking the stability of the time integration by running convergence tests with smaller time steps.
- Supervisor suggested implementing a minimal test case (e.g., skyrmion, meron, or trivial texture) before applying to hopfions.
- Emphasised the importance of attending the meetings regularly and how to use generative AI responsibly.
- MB thinks I am not writing enough tests and should take advantage of GitHub Actions. He pointed me to a YouTube video tutorial about test-driven development and a webpage about pytest fixtures.

**Work plan before next meeting:**
- Accept and address the first two points from the feedback – run convergence tests with varying time steps and run a minimal test case.
- Run basic validation tests using known solutions.
- Now that the penalty term in the LLG equation is clear, I will complete the Methods section in my final report draft.

---

### Meeting Logbook Entry – 18 June 2025

**Present:** Benedikt Pilgrim, Dr. Michael Rosenthal (Supervisor)

**Key Points Discussed:**
- Reviewed current progress:
  - Individual Z-score normalization
  - Feature selection pipeline: univariate p-value filtering, correlation filtering, LASSO
  - Baseline model results:
    - Logistic Regression (7 features): AUC = 0.69
    - XGBoost (30 features): AUC = 0.71
    - Random Forest (30 features): AUC = 0.74
- Aim: Generalize population-level biomarker detection via distribution shift analysis

**Feedback Received:**
- Consider implications of population-fitted normalization on shift detection
- DICOM-derived features may be more relevant to preprocessing than shift detection
- Focus on clinically stable, interpretable features for final selection
- Suggested exploring advanced normalization (quantile, Box-Cox) and transformations (e.g., PLS)

**Open Questions Raised:**
- Who is point of contact while supervisor is away?
- Are matrix transformations meaningful for modeling distribution shifts?
- When should deep learning data pipeline be initiated?

**Planned Actions Before Next Meeting:**
- Finalize top 10 selected features considering shift behavior
- Apply population-fitted normalization to case/control set and evaluate model performance
- Test alternative normalization techniques (quantile, Box-Cox)
- Begin planning deep learning approach on image-level data
