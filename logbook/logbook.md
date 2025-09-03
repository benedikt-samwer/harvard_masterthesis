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

# Logbook

---

### Meeting (18 June 2025)

**Present:** Benedikt Pilgrim, Dr. Michael Rosenthal  

**Key Points Discussed:**
- Implemented individual Z-score normalization.  
- Initial feature selection completed: univariate filtering, correlation pruning, and LASSO.  
- Baseline models trained:  
  - Logistic Regression (7 features): AUC = 0.69  
  - XGBoost (30 features): AUC = 0.71  
  - Random Forest (30 features): AUC = 0.74  
- Distribution shift analysis highlighted as next focus.  

**Feedback Received:**
- Use population distributions to identify extreme values in case-control data.  
- Precision-recall AUC should be tracked to emphasize high-specificity operation.  
- Consider partial least squares as alternative feature reduction.  

**Planned Actions Before Next Meeting:**
- Finalize top 10 stable features with shift relevance.  
- Fit normalization on population dataset, then reapply to case-control set.  
- Test normalization strategies (Z-score, quantile, Box-Cox/Yeo-Johnson).  
- Clarify DICOM metadata role in preprocessing vs. shift analysis.  

---

### Meeting (30 June 2025)

**Present:** Benedikt Pilgrim, Dr. Michael Rosenthal  

**Key Points Discussed:**
- Designed new cross-validation pipeline with independent normalization per fold.  
- Scaling based on case-control vs. population distributions not statistically significant so far.  
- Reviewed approaches to prediagnostic risk stratification:  
  - Handcrafted radiomics (Mukherjee)  
  - Deep learning embeddings  
  - Morphological biomarkers (Babic)  
  - Deep CNN classifiers (Korfiatis).  

**Feedback Received:**
- Supervisor emphasized interpretability for CNN models.  
- Results don’t need to be entirely novel — adaptation to new dataset is acceptable.  

**Planned Actions Before Next Meeting:**
- Explore subgroup-specific normalization (sex, age at scan).  
- Consider multitask learning with population metadata (age, sex, BMI, CA19-9).  
- Investigate unsupervised 3D autoencoders and pretrained CNNs for population embeddings.  

---

### Meeting (14 July 2025)

**Present:** Benedikt Pilgrim, Dr. Michael Rosenthal, Alexander (co-supervisor)  

**Key Points Discussed:**
- Radiomics baseline (SVM with handcrafted features) achieved AUC ≈ 0.77.  
- Deep learning pipeline under development: 3D ResNet with multitask training (age, sex).  
- Current preprocessing: target spacing 0.8×0.8×5.0, shape 224×128×32.  
- T-test showed no significant performance increase for subgroup normalization.  

**Feedback Received:**
- Zero padding should be avoided; use median padding.  
- Apply isotropic resampling.  
- Use Total Segmentator as organ segmentation baseline.  
- Explore non-parametric ANOVA/Kruskal–Wallis for age/sex feature differences.  

**Planned Actions Before Next Meeting:**
- Refine preprocessing pipeline with better padding and segmentation.  
- Document age- and sex-specific differences in population radiomics features.  
- Compare against high AUC results in literature (e.g., Mukherjee 2022, Korfiatis 2023).  

---

### Meeting (21 July 2025)

**Present:** Benedikt Pilgrim, Dr. Michael Rosenthal  

**Key Points Discussed:**
- ResNet-18 training on case-control dataset yielded no predictive effect (accuracy ≈ 0.5).  
- Experimented with preprocessing variations: embedding concatenation vs. two-channel input, binary vs. voxel-value mask, attention mechanisms.  
- Awaiting delivery of new diagnostic scans.  

**Feedback Received:**
- Consider mask dilation and embedding concatenation.  
- Review Korfiatis 3D CNN architecture (bounding box + segmentation mask, SE + attention).  

**Planned Actions Before Next Meeting:**
- Retry training with adjusted preprocessing.  
- Evaluate Korfiatis-style preprocessing pipeline (resampling, HU windowing, SE/attention).  
- Prepare simulation of low-prevalence settings (1:10 case-control ratio).  

---

### Meeting (28 July 2025)

**Present:** Benedikt Pilgrim, Dr. Michael Rosenthal  

**Key Points Discussed:**
- Normalization strategy impact remains small.  
- Segmentation ongoing (expected 7–8 days turnaround); working in parallel with nnUNet.  
- Prediagnostic-only training unsuccessful.  
- Discussion on IP/licensing for Imperial submission, model architecture options (attention, transformers, SE).  

**Feedback Received:**
- Low resolution of prediagnostic scans is a key limitation.  
- Sampling tails of population distributions could make differences more significant.  
- Simulations (bootstrapping, Monte Carlo) recommended to mimic real-world prevalence.  

**Planned Actions Before Next Meeting:**
- Request higher-resolution matched controls.  
- Hold out part of population dataset to simulate realistic 1:10 case-control ratio.  
- Implement bootstrapping and distribution-fitting (Gaussian, log-normal, chi-squared tests).  
- Explore publication strategies (normalization vs. deep learning vs. hybrid).  



---

### Meeting (6 August 2025)

**Present:** Benedikt Pilgrim, Dr. Michael Rosenthal  

**Key Points Discussed:**
- Compared current 3D ResNet performance to Korfiatis et al. benchmarks.  
- Discussed external test evaluation and retraining strategy (retrain head and selected layers on prediagnostic scans).  
- Importance of explainability (Grad-CAM visualizations).  
- Considered integrating radiomics features.  
- Plan to run model on BC2012 body composition dataset without pancreas ICD codes to confirm specificity.  
- Licensing questions: code may fall under GPL2, requires clarification with DFCI IP office.  

**Feedback Received:**
- Ensure external dataset validation before publication claims.  
- Document explainability results to strengthen clinical credibility.  

**Planned Actions Before Next Meeting:**
- Retrain model head on prediagnostic scans.  
- Generate Grad-CAM explanations.  
- Test model on BC2012 dataset for false-positive rate assessment.  
- Clarify code licensing with DFCI IP office.  
- Investigate C99 tumor biomarker and diabetes-related biomarkers for prospective trial integration.  

---

### Meeting (11 August 2025)

**Present:** Benedikt Pilgrim, Dr. Michael Rosenthal  

**Key Points Discussed:**
- Reviewed pancreas-specific CT protocols: multiphase acquisition (25s, 45s, 70s) with water/oral contrast.  
- Decided to use pancreas-specific protocols for pretraining, evaluation restricted to 70s (portal venous) or non-contrast phases.  
- Evaluated importance of distinct axial series for preprocessing.  
- Discussed final evaluation strategy:  
  - Lower bound: 6 months prediagnosis  
  - Upper bound: 60 months prediagnosis  
  - Stratify by time to diagnosis in bins (30–180 days).  
- Competitive analysis with Korfiatis’ 3–36 month prediagnostic window.  

**Feedback Received:**
- Need clear evaluation plan covering both near- and long-term prediagnostic scans.  
- Comparison against Korfiatis benchmarks will strengthen positioning.  

**Planned Actions Before Next Meeting:**
- Implement final evaluation pipeline with stratified prediagnostic windows (6–60 months, 30–180 days bins).  
- Restrict evaluation to venous-phase and non-contrast protocols.  
- Conduct Korfiatis-style competitive analysis.  

---

### Dr. Rosenthal is on Vacation the last two weeks of august.