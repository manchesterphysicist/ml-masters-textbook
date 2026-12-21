Target baseline: Assume basic linear algebra; always insert a prerequisite bridge before introducing multivariable calculus, probability/stats, optimization, or medical imaging concepts (pulling first from Maths-for-ML and Part-IIA-Notes).

CGP A-level style: Intuition first, plain-English symbol breakdowns, worked numerical examples, "Watch out!" exam/pitfall boxes, and end-of-section Q&A with fully worked answers.

De-duplication rule: Treat Cambridge MLMI as the spine; only pull non-redundant theory, derivations, or projects from ucl-machine-learning-msc, UCL-MSc-Data-Science-and-Machine-Learning, mlphysical, and Maths-for-ML.

Guided coursework rule: For every coding assignment (Python, PyTorch, TensorFlow, or R), create a companion lab guide that breaks the task into step-by-step milestones with hints and expected tensor shapes/outputs—plus a separate SOLUTIONS or verification check rather than spoiling the whole assignment upfront.

Write boundary: Only create or modify files inside ml-masters-textbook; treat all other attached repositories as read-only.

Chapter file naming: Save chapters to chapters/<NN>_<concise_slug>.md (e.g., chapters/01_numerical_linear_algebra.md).

## Self-Review & Verification (before asking to Commit)
- **File boundaries:** Confirm only intended files in `ml-masters-textbook` were created or edited.
- **No fabricated coverage:** Report exact file counts read vs. skipped (images, PDFs, binaries). Never invent `.R`/TensorFlow/code tasks that don't exist in the source.
- **Source errata & gaps:** Explicitly flag any typos, live code bugs, or equations trapped in PNGs so they are fixed before drafting chapters.
- **Audit summary:** End every run with a short 3–5 bullet checklist of what was verified and any ambiguities needing my decision.
