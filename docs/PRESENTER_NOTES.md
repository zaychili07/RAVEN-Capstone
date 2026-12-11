# RAVEN — presenter notes

**Presenter:** Isaiah Washington  
**Subject:** Applied Mathematics & Data Science capstone  
**Format:** Interactive presentation; approximately 12–15 minutes plus questions

## 1. Opening: the problem behind the project

“RAVEN stands for Radiologic Analysis of Volumetric Evidence Network. My central question is how to make a defensible three-dimensional account of an MRI examination before reducing it to twelve abnormality scores.”

Explain that one examination contains several image series, and each series has a distinct acquisition, spatial geometry, and source identity. The initial archive contained 4,407 studies and 24,371 series. The goal was to preserve those relationships while investigating predictive models.

The R5 public score is 0.549 macro ROC-AUC, as reported by the owner and recorded in the October 30 score guide. Present it as a measured result with a particular evaluation context. Do not call it a percentage of correctly diagnosed patients.

## 2. Research story and architecture

Walk through the five responsibilities: establish source identity; reconstruct physical space; form a traceable representation; produce target evidence; evaluate and report.

“The neural network is a component of RAVEN. Geometry, missing labels, evidence identity, and evaluation remain explicit responsibilities around that component.”

Explain that the twelve targets can coexist. They are not mutually exclusive classes, and their scores do not have to sum to one. The architecture describes responsibilities; not every planned office was a trained part of the scored system.

## 3. First mathematical exhibit: physical coordinates

Open **The Mathematics → Physical geometry**.

Explain each term in the displayed coordinate equation. The pixel index says where an item is in an array; position, direction, and spacing locate it in physical space. Change the spacing and obliquity controls. The grid contains the same number of points, but represents a different physical observation.

Slice ordering comes from positions projected onto the normal. A regular-stack affine is justified only when the measured stack supports it. Reconstructing two series in patient coordinates does not establish that they are anatomically registered.

This is established DICOM geometry used in RAVEN, not a claim to have invented the coordinate equation.

## 4. Second exhibit: what global pooling loses

Open **Spatial information and Haar coefficients**.

Start with the original 4 × 4 × 4 synthetic lattice and its global-average reconstruction. Show that a mean retains magnitude but loses localization. The global-plus-coarse reconstruction preserves more spatial variation.

The fractional pooling operator uses exact cell overlap, including at odd array sizes. The Haar basis separates one global, seven coarse, and 56 finer coefficients. Its orthogonality proves energy preservation and exact inversion of the pooled lattice when all coefficients are retained.

Stress the domain of the proof: it applies to the pooled 64-cell lattice. It cannot recover source detail discarded before the transform. Orthogonal coefficients are not automatically statistically or biologically independent.

The archived readout was implemented and tested on synthetic inputs. It was not established as an MRI-trained improvement or as the scored R5 model.

## 5. Optional deeper exhibit: pair interactions

Show the factorization of the unordered pair sum. Expanding a squared sum produces individual squares and twice every cross-product. Subtracting the individual squares and dividing by two gives the pair sum exactly.

Move feature strength and interaction gain. The direct sum and factorized sum agree. Explain that this identity makes joint feature effects computationally manageable, while half-pair allocation gives an exact accounting of the score. An accounting identity is not a causal anatomical explanation.

## 6. Show the observed/withheld/unsupported distinction

Open **3D Evidence**. State clearly that the phantom is procedural and not patient MRI.

Move the slice and withheld fraction. Orange means an observed value was hidden for the learning experiment. The exterior is outside this phantom’s defined support. An actual zero intensity in MRI does not itself establish missingness or background.

Return briefly to **Learning from observed evidence** if time allows. Explain why a loss needs both source support and a deliberate withholding mask, and why overlapping context halos must not double-count targets. Huber is quadratic near zero and linear in the tails. A change in the demo slider is only a mathematical illustration.

D15 completed 81 accepted source-reconstruction updates. Its classification head had zero updates. Therefore the next experiment had to ask whether that representation helped abnormality ranking.

### Optional live volume analysis

Open **Volume Analysis**. The built-in phantom is ready immediately; a three-dimensional NIfTI or NumPy volume can also be supplied. State which input is active before showing the outputs.

Begin with dimensions, mean, standard deviation and the histogram. Explain that every array cell is included, including zero values: intensity alone does not identify source support or anatomy. Show the spacing table if the file establishes physical units, or say that the analysis remains in index units. The length of n voxel cells is n times the spacing, whereas the distance from the first to the last centre is (n−1) times the spacing. Array-axis slices of an oblique image are not automatically axial, coronal or sagittal anatomical views.

Then compare the pooled lattice with its global-only and global-plus-coarse projections. The live calculation applies the documented operator to image intensities; the archived proposed readout applied it to learned features. Its energies and exact inverse illustrate the representation, not a disease score. Download the numerical report if useful for the discussion.

This page runs genuine numerical calculations. It does not load the historical RAVEN checkpoint or make the twelve target predictions. The archived results in the next section remain separate from this presentation's new calculations.

## 7. Evaluation and actual results

Open **AUC and the evaluation calculation**. Explain AUC through positive–negative pair comparisons, including half credit for ties.

For D16, explain the exact sequence: average three seeds’ scores; compute each target AUC inside each original fold; average twelve targets and three folds. That differs from averaging AUCs across seeds or pooling every fold into one score.

Open **Measured Results → D16 matched comparison**. The historical evaluation used 58 repeatedly exposed reference studies, with 20/19/19 folds, frozen encoders, and fitted ridge readouts. It was developmental evidence, not a fresh independent test.

The fresh encoder plus fitted readout scored 0.578772; source-Huber pretraining scored 0.566551. The difference was −0.012221, and its conditional bootstrap interval crossed zero. None of the pretrained arms beat the fresh control on either reported endpoint.

“The primary hypothesis did not earn adoption. That is a useful result because the experiment separates successful source-reconstruction training from demonstrated downstream ranking benefit.”

Show the per-target chart. Six means increased and six decreased. Do not select only the favorable targets after seeing the outcome.

## 8. What the work contributed

Use **What We Learned** to select two examples:

- A perfect synthetic result was corrected after input-level overlap was discovered, even though family IDs were disjoint.
- An exact frozen-margin decomposition showed that removing a small null term did not repair the report-evidence positive/unrelated failures.
- A high training AUC also occurred with shuffled labels, so training fit could not be treated as evidence of generalization.

The mathematical contribution is the formulation, controlled testing, and interpretation of evidence-preserving operators and representations. Standard ingredients such as DICOM coordinates, Haar transforms, Huber loss, ridge regression, and AUC should be attributed as standard methods. RAVEN-specific formulations and combinations should be described at the completion level actually supported by their records.

## 9. Closing

“RAVEN produced a structured evidence system, implemented and tested mathematical prototypes, completed bounded learning and runtime experiments, and recorded an external competition score. Its experiments also identified specific failures and limits. The recovered record does not establish a later independent diagnostic AUC.”

The OAI work reached pilot volume reconstruction and endpoint feasibility, with unresolved clinical label definitions and exact reader-series provenance. Its technical progress should not be presented as completed external validation.

## Questions to be ready for

**Why use mathematics instead of only a neural network?** Geometry establishes what a pixel means; linear algebra makes representation loss and invariants explicit; statistics defines what an improvement claim actually measures. A network does not remove those questions.

**Is the fresh encoder a random classifier?** No. Its encoder was unpretrained, but its ridge readout was fitted on training-complement labels.

**Does the confidence interval prove no difference?** No. The interval crosses zero and does not establish superiority, reliable harm, or equivalence. It is conditional on the stored predictions and excludes retraining variation.

**Were all 4,407 studies fully labeled?** No. The reviewed development comparison used 58 direct-reference studies. Missing target values were not converted to negatives.

**What is original?** The project’s source/evidence framework, specific mathematical combinations and formulations, implementation choices, and controlled investigations. Do not claim that standard transforms or losses were invented here, or that every proposed component was adopted.

**Is this a diagnostic app?** It presents the research and saved results, demonstrates the mathematics, and can numerically analyze a supplied image. It does not execute the trained RAVEN clinical inference pipeline or generate its twelve abnormality predictions.

