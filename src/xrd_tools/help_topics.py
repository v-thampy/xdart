"""Finite offline scientific instructions; no GUI or scientific imports.

Topic IDs are presentation identifiers, independent of settings or readiness.
Diagnostic prose supplements the original strings; it never classifies a result.
"""
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True, slots=True)
class HelpTopic:
    identifier: str
    title: str
    text: str
    figures: tuple[str, ...] = ()
    run_key: str | None = None
    guide: str | None = None


#: The multi-step calibration's seven steps, declared once as (label, text), each text starting with its label:
#: Calibrate's checklist lists them and the "calibration.multi-step" topic numbers them under Steps.
CALIBRATION_STEPS = tuple((label, label + rest) for label, rest in (
    ("Describe the instrument first", ": geometry, motor names, signed axes and zeros, detector, camera mounting "
     "and first-pixel corner."),
    ("Start from a rough geometry", ": direct-beam scan, typed distance, or Skip. The guess predicts rings; it does "
     "not replace ring calibration."),
    ("Read calibrant-scan metadata, inspect the suggested frames and prepare the selected images",
     ". Prefer varied arm angles and useful ring coverage."),
    ("Calibrate each selected image in pyFAI, saving its PONI and control points",
     ". Import existing files only when they match that exact frame and image."),
    ("Fit at least three Complete frames together", ". Shared detector geometry is fitted across the arm positions; "
     "enabled free parameters move within their bounds, while fixed parameters stay fixed. Read model-selection "
     "reasons."),
    ("Inspect the summary and Show the fit", ". Refine with further scan observations when appropriate; check "
     "residuals and the held-out comparison rather than accepting more points merely because there are more of "
     "them."),
    ("Validate the informative frames, then Save geometry and use it in Stitch or RSM", ". Read the existing "
     "overwrite confirmation before replacing a file."),
))


def _numbered(steps):
    """A topic's numbered list, wrapped as the hand-written topics are."""
    import textwrap
    return "\n".join(textwrap.fill(text, 79, initial_indent=f"{number}. ", subsequent_indent="   ",
                                    break_on_hyphens=False, break_long_words=False)
                      for number, (_label, text) in enumerate(steps, 1))


TOPICS = (
    HelpTopic("calibration.multi-step", "Multi-step detector calibration", """Purpose
Build one detector geometry from powder-ring control points across a calibrant
scan, then save and use it in Stitch or RSM. Int's Calibrate action instead opens
the external single-image pyFAI calibration tool.

Required inputs
Detector and instrument settings; calibrant images with detector-arm motor
angles; the matching calibrant; recorded energy/wavelength or an Energy override;
matching PONI and control-point files for each calibrated frame.

Steps
""" + _numbered(CALIBRATION_STEPS) + """

Units and conventions
Motor angles are degrees; displayed sample–detector distance is millimetres;
Energy is keV; wavelength in geometry records is metres. Ring residuals are
reciprocal-space magnitude errors in Å⁻¹. Keep detector configuration and image
orientation consistent across frames. A single arm holds the other detector
circle at zero; two moving arms require both matching motor columns.

Assumptions
Frames share a detector configuration, image shape, calibrant and wavelength.
The global model describes the selected arm. A successful fit is not an
independent validation of sample orientation or azimuthal direction.

Expected observations
Rows become Complete after matched PONI and control points are available. The
fit summary reports residuals, conditioning, parameters and bounds. Saving
selects the geometry for the calling page. A refused xrayutilities partner is
reported separately; read the message rather than assuming both assets exist.

Diagnostics
Missing energy, mismatched files, insufficient Complete frames, convergence,
physical plausibility, poor conditioning and excessive RMS can prevent fitting.
Use Calibration diagnostics for interpreting the actual summary and errors.

Common mistakes and corrective actions
Do not pair files from neighbouring frames. Reprepare/refit after changes to
source, instrument, camera or fit settings. Nearly identical frames may add
little information; seek broader angles and rings. Never compensate a pixel
flip by changing a physical motor sign.

Worked example
Conceptual workflow: a prepared frame reads Needs PONI + points. Its own matched
files make it Complete. Three to five Complete frames spanning useful angles
supply a global fit. Inspect its summary and an informative frame before saving;
this example supplies no measured geometry or guaranteed fit outcome.

References
xdart/gui/tabs/calibration/dialog.py — guided controls, fit summary and save.
xrd_tools/integrate/stitch_calibration.py — frame matching and global fit.
xrd_tools/integrate/stitch_autocalibration.py — refinement and validation.
"""),
    HelpTopic("calibration.frame-choice", "Choosing calibrant frames", """Purpose
Choose observations that constrain the detector geometry through angular and
ring coverage, rather than through frame count alone.

Required inputs
A readable calibrant scan, its motor-angle metadata, accessible raw images,
correct calibrant and energy, and matching per-image calibration files.

Steps
1. Read metadata and inspect the suggested frames. Three to five is a starting
   suggestion, not proof of sufficiency.
2. Inspect Delta and Nu values and choose coverage across the fitted motors.
3. Prepare the selected images and inspect whether usable rings are present.
4. Calibrate each image or import its matched PONI and control points.
5. Fit the Complete frames; use conditioning, correlations and residuals to
   decide whether more angular or ring coverage is needed.

Units and conventions
Delta and Nu are degrees. Frame identity follows the source records, not an
assumed consecutive filename sequence. Control points belong to their matching
image and must lie within its shape.

Assumptions
Three Complete frames are the minimum for the global fit. Metadata readiness,
completed preparation and scientific identifiability are separate questions.
An extended mount/sample-offset model needs appropriate Nu coverage; single-arm
scans use the simpler model. Read the model's stated coverage requirements.

Expected observations
Suggestions spread across normalized angular coverage. Complete means the
matched files are present, not that the geometry is uniquely determined.
Automatic refinement reports its selected/available rows and exclusions.

Diagnostics
Poor conditioning calls for observations spanning the fitted motors. Large or
patterned per-frame/ring residuals call for checking matching, angles and ring
assignment. Additional nearly identical frames do not establish identifiability.

Common mistakes and corrective actions
Do not select only neighbouring images because they look clean. Compare their
angles and include wider useful coverage. Do not borrow another frame's PONI or
control-point file merely because its rings look similar.

Worked example
Conceptual case: several Complete frames occupy one narrow angular region. The
fit may still be poorly conditioned. Frame completion answers whether files are
available; angle coverage answers whether they constrain the model.

References
xrd_tools/integrate/stitch_calibration.py — suggestions, matching and requirements.
xrd_tools/integrate/stitch_autocalibration.py — automatic coverage validation.
xdart/gui/tabs/calibration/dialog.py — Frames and fit controls.
"""),
    HelpTopic("geometry.orientation", "Geometry and detector orientation", """Purpose
Keep physical instrument rotations, detector-camera mounting, array transforms
and the first-pixel corner consistent with the geometry used for reduction.

Required inputs
Actual circle/motor names, signed rotation axes and known zero offsets; detector
dimensions and mounting; matching calibration; an explicitly known beam pixel
when a rough/direct-beam method requires it.

Steps
1. Describe the physical instrument. For fourc/twoc, vertical 2θ plays psic del;
   horizontal 2θ plays nu. Check the actual motor column names and angle zeros.
2. Set the camera mounting rotation and flips from the real detector mounting.
   Reset returns the upright setting; it cannot discover an unknown mounting.
3. Keep array coordinates (row, column) distinct from public image coordinates
   (x, y): x is column and y is row, with zero-based pixel indices.
4. Apply ImageOrientation once on the scientific path. Its quarter-turns or
   transpose swap dimensions; do not rotate both the data and its interpretation
   a second time to make a display look familiar.
5. Set the first-pixel corner separately. pyFAI's corners 1/2/3/4 are top-left,
   top-right, bottom-right, bottom-left, viewed from behind towards the sample.
   Use the corner recorded for the calibration and detector configuration.
6. Check beam position, image/mask shape, rings and azimuthal direction on an
   informative frame before saving or reducing other arm positions.

Units and conventions
Angles/zeros are degrees: the physical angle is motor readback minus its zero.
Positive rotation is right-handed about the signed axis. The psic lab frame is
x up, y along the beam, z left looking downstream. Raw rows/columns follow the
camera's signed x/z axes; pyFAI's native camera is rows x+, columns z−.
ImageOrientation rotation is counterclockwise in array space; the mounting
editor describes physical mounting. These are related settings, not synonyms.
Detector-frame q/χ and sample/beam coordinates are different. Backend χ
conventions require matching camera, first-pixel corner and geometry; an
apparently similar radial profile does not establish the same azimuth.

Assumptions
The saved calibration describes the same mounted detector and transformed image
frame. Powder rings constrain radial geometry but do not determine sample
orientation or the sign of every azimuthal coordinate.

Expected observations
Array shape, beam pixel, static mask and predicted rings align consistently at
different arm positions. A quarter-turn of a non-square image changes its shape.

Diagnostics
Displaced/mirrored rings or a wrong azimuth can indicate a camera/corner mismatch,
wrong motor sign/name or wrong zero. Read the exact refusal before changing fields.

Common mistakes and corrective actions
Do not fix a pixel flip with a motor sign. Restore the calibration's camera or
recalibrate with an explicitly chosen mounting. Fix malformed angle zeros rather
than clearing them to hide the error. Do not use radial agreement to certify χ.

Worked example
Conceptual inputs: readback 12° and zero 2° give physical angle 10°. Independently,
a 180° array rotation changes [[1,2,3],[4,5,6]] to [[6,5,4],[3,2,1]]. The angle
offset and pixel transform solve different parts of the geometry.

References
xrd_tools/core/geometry/camera.py — raw camera and pyFAI frame mapping.
xrd_tools/core/geometry/diffractometer.py — ImageOrientation and physical geometry.
xrd_tools/session/instrument.py — circles, motor names and signed axes.
"""),
    HelpTopic("calibration.diagnostics", "Interpreting calibration diagnostics", """Purpose
Understand why a Stitch/RSM calibration is usable, refused or insufficiently
constrained; preserve the actual summary and uncoded messages as the evidence.

Required inputs
A fit attempt and its calibrated frames, or a whole-scan refinement result.

Steps
1. Read the fit message, RMS |q|, control-point count and Jacobian condition.
2. Compare fitted parameters with starting values and allowed bounds.
3. Open Show the fit: inspect residuals against motor angle and expected rings,
   including an informative frame/arm/ring rather than only the pooled RMS.
4. Inspect uncertainty, strong parameter correlation, model-selection reasons,
   rejected points and excluded frames. Read the held-out comparison if present.
5. Correct mismatched inputs or improve coverage before another Fit/Refine.

Units and conventions
RMS and ring residuals measure reciprocal-space magnitude errors in Å⁻¹;
residual plots display 10⁻³ Å⁻¹. Condition number is dimensionless. Parameter
uncertainty uses the parameter's displayed units.

Assumptions
Small RMS alone does not establish a usable geometry. Convergence, physical
plausibility and conditioning are also checked. Uncertainty belongs to the
selected observations and fitted model; readiness/success is not scientific
quality or independent validation of sample/azimuth orientation.

Expected observations
The summary identifies parameters at bounds and strong correlations. Refinement
explains its model choice and held-out comparison. The fit view marks rejected
control points. Original messages and summary/provenance remain readable.

Diagnostics
Unconverged, nonphysical, poorly conditioned or excessive-RMS fits are refused.
Source or calibration-file changes can invalidate prepared inputs. A refused
xrayutilities transfer is reported separately from a saved pyFAI geometry.
No diagnostic code is inferred from the words in an uncoded failure message.

Common mistakes and corrective actions
Do not interpret low RMS as proof that all parameters are determined. Do not
repeatedly widen bounds without checking angles, detector settings and matched
files. Add useful coverage when conditioning/correlation exposes ambiguity.

Worked example
Conceptual case: small ring residuals coexist with two strongly correlated
parameters. The summary exposes uncertainty that a visually close ring fit can
conceal. No numerical fit result is claimed by this example.

References
xdart/gui/tabs/calibration/dialog.py — summary, bounds and literal messages.
xdart/gui/tabs/calibration/fit_windows.py — residual display.
xrd_tools/integrate/refine.py — fit success requirements and refusals.
"""),
    HelpTopic("corrections.existing", "Existing intensity and detector corrections", """Purpose
Apply the admitted intensity corrections and normalization with explicit inputs.
Keep sensor parallax, a position model, separate from intensity scaling.

Required inputs
Detector/wavelength and calibration; detector-shaped 2D dark/flat images when
selected; normalization metadata; recorded sensor material/thickness for an
enabled, supported PONI v3 parallax path.

Steps
1. Choose appropriate dark and flat files and inspect their file-check messages.
   Dark is subtracted as given; flat divides as given and is not rescaled.
2. Choose the flat cutoff. The default masks values below 10% of the positive,
   finite flat median; zero cutoff still masks nonpositive/nonfinite flat pixels.
3. Set solid angle and polarization where exposed for the selected backend.
   A polarization factor is dimensionless and ranges from −1 to 1.
4. Select the beam divisor that matches acquisition. A monitor after foils
   already includes attenuation. A monitor before foils uses monitor × foil
   transmission; counting time without a monitor uses exposure × transmission.
   Never divide by both exposure and a monitor that already counts over it.
   Under either foil choice, a scan that records transm is divided by it in
   place of its foil codes; the Foil and Foil abs rows apply only to scans
   without transm. The filters, corrdet and maxpix columns are not read.
5. Keep the selected PONI sensor authoritative unless the exposed override is
   explicitly enabled. Check material, thickness and positive wavelength before
   enabling a supported parallax path. Read backend refusals; support is not universal.
6. Inspect corrected profiles and masks against the acquisition assumptions.

Units and conventions
Exposure is seconds; monitor values are counts. Signal is divided by the finite,
positive per-frame divisor. Foil transmission depends on energy and absorption
lengths. Sensor thickness is metres: 450 µm = 0.00045 m. Dark/flat ordering is
subtraction then flat-field division, with geometric corrections and the
normalization denominator handled by the selected reduction owner.

Assumptions
Detector geometric masks (gaps/nonpixels) are independent of opt-in value or
saturation masks. Choosing corrections does not prove their scientific validity.
Sample optical and refraction controls are unavailable in these GUI settings.
Existing headless GI correction paths require their own scientific qualification.

Expected observations
Dark shifts intensity; flat, solid angle, polarization and normalization scale
intensity. A flat median far from one changes the overall scale. Parallax models
positions, rather than correcting an intensity denominator or camera mismatch.

Diagnostics
Not usable file checks, shape mismatch and nonfinite/nonpositive divisors require
matching input files/metadata before recomputing. Read the original backend
refusal for unsupported sensor/parallax settings.

Common mistakes and corrective actions
Avoid double exposure normalization. Do not treat counts as seconds. Do not
assume a flat is normalized automatically. Correct positional misalignment with
the geometry/camera model rather than by changing intensity corrections.

Worked example
Conceptual intensity arithmetic: raw 100 minus dark 10 gives 90; dividing by flat
2 gives 45; dividing by beam divisor 5 gives 9 before solid angle/polarization.
These explicit inputs illustrate ordering, not a calibration or validation result.

References
xrd_tools/corrections/detector.py — dark/flat preparation.
xrd_tools/corrections/normalization.py — beam divisors and foil transmission.
xrd_tools/integrate/calibration.py — admitted PONI sensor/parallax settings.
"""),
    HelpTopic("analysis.plot-roi", "Combined Plot ROI and scan statistics", """Purpose
Plot rectangular raw-image statistics against scan metadata and inspect the exact
corresponding frame in the combined image/statistics window.

Required inputs
A scan with accessible full raw frames, numeric metadata for plot axes, and one
to five rectangular signal ROIs with independent optional background definitions.

Steps
1. Open the scan plot and choose X. Open Plot ROI and position the rectangles.
   A stack without metadata (frame index only) opens in Plot ROI at once.
2. For each signal choose mean, sum, max, min or std. For mean/sum, optionally
   add its own background rectangle and choose subtract or divide.
3. Choose the existing saturation-mask policy, then explicitly Compute/Update.
   Edits latch the retained result as stale until a new computation is adopted.
4. Select ROI columns on the left or right axis; optionally divide Y by a metadata
   column. Left Log affects the left plot axis; image Log affects the image only.
5. Click an unambiguous plotted point to inspect its raw frame. Repeated X values
   retain original row identities; ambiguous points require an explicit choice.
6. Cancel to stop current computation; Close retires this tool and its context.

Units and conventions
Arrays use (row, column); displayed image X is column and Y is row. ROI values
follow raw signal units; background division is a ratio. Mean uses background
density directly; Sum scales density by the signal ROI's valid-pixel count.
Signal/background rectangles may have different support and valid counts.

Assumptions
ROI statistics use raw pixels, not inherited dark/flat/solid angle/polarization
or normalization corrections from reduction. This combined path does not supply
the reduction's static mask. Nonfinite pixels are excluded; recorded detector
saturation masking is optional. Preview admission charges the whole frame;
choosing a smaller rectangle does not reduce the existing 64 MiB preview cap.

Expected observations
Each signal contributes a series with valid-pixel counts retained in its result.
Missing raw frames produce unavailable values, not covered zeros. Cursor movement
does not recompute statistics. Stale definitions retain the old series and its
warnings, labelled as belonging to the retained result.

Diagnostics
ROI_IDENTITY_MISMATCH requires matching source/table/labels/series identities.
Unavailable/non-2D raw data or preview/result caps can stop calculation. Zero or
nonfinite plot normalization gives unavailable points; Log excludes nonpositive
left-axis values. The help action's ! cue exposes literal result/refusal codes
and details even after the status text has been redrawn.

Common mistakes and corrective actions
Background is supported only for mean/sum. With no usable background pixels,
subtraction is a no-op and division unavailable; zero background density also
makes division unavailable. Choose suitable support and inspect valid counts.
Do not confuse selecting a new frame with recomputing a changed ROI definition.
Check raw access for missing points; do not shrink the rectangle to evade a
whole-frame preview limit.

Worked example
Conceptual Sum subtraction: signal valid count 4, raw sum 40; background valid
count 2, raw sum 6. Background density is 3, so adjusted sum is 40 − 3 × 4 = 28.
No equal-area assumption is needed. This example does not execute a scan.

References
xdart/gui/tabs/scattering/roi_selection_view.py — shared ROI controls.
xrd_tools/core/roi.py — valid support and reducer behavior.
xrd_tools/analysis/plans.py — raw scan reduction and background handling.
xrd_tools/analysis/scan_operations.py — identity, normalization and admission.
"""),
    HelpTopic("phase-analysis.phases", "Phase Analysis: the phase list", """Purpose
One list of phases serves both the reference overlays on the plots and the fit. A
checked (include) phase is drawn as a reference and is fitted; an unchecked one is
neither. Built-in calibrants are listed apart, under Reference lines (not fitted):
they are drawn but never fitted.

Required inputs
CIF files, lattice parameters (cell lengths, angles and space group), a built-in
calibrant, or an entry already kept in the phase library. Fitting also needs one
displayed radial trace in q (Int) or Q/2θ with a recorded wavelength (Stitch).

Steps
1. Add CIF… parses the files on a worker and keeps their bytes in the phase library.
2. Add lattice… predicts positions only; Add from library… lists kept entries; Add
   calibrant… lists the built-in calibrants, which join Reference lines (not fitted).
   Remove takes only the selected row, in either list.
3. Check a row to include it: a phase is drawn and fitted, a reference line drawn only.
4. Same minimum for all phases applies one minimum intensity to every CIF phase; turn
   it off to give each CIF row its own minimum.

Units and conventions
Minimum intensity is a percent of a phase's strongest reachable reflection. Each phase
keeps the colour slot it joined with, and its legend entry; clicking a legend entry
flips the include check. The top-bar Phases toggle hides the overlays only.

Assumptions
At most eight phases and reference lines together. Lattice and calibrant phases carry
no structural intensities, so no minimum applies to them and their positions are all
listed.

Expected observations
The list is saved with the session's plot options; closing and reopening the window
lists the same rows. After a fit, a CIF row's tooltip shows the receipt of the bytes
that were fitted.

Diagnostics
The rings notice under the lists says why detector rings are unavailable. A missing
library entry is named in the status line. With only reference lines (calibrants)
checked, Fit refuses.

Common mistakes and corrective actions
An unchecked phase is not fitted: check it. A calibrant is never fitted: to fit an
internal standard, add its CIF. A legend click also changes what the next Fit uses.

Worked example
List HfO2 (CIF) and a TiN lattice under the phases, and LaB6 (calibrant) under
Reference lines (not fitted); uncheck TiN. Fit uses HfO2 only, LaB6 stays a reference
line, and TiN is neither drawn nor fitted.

References
xdart/gui/analysis/phase_source.py — the shared phase list.
xrd_tools/analysis/phase_references.py — the phase library and calibrant entries.
"""),
    HelpTopic("phase-analysis.peak-shape", "Phase Analysis: peak shape", """Purpose
Choose the profile every reflection is fitted with, how its width varies with q, and
how relative intensities within a phase may depart from the structure (texture).

Required inputs
At least one included CIF or lattice phase and a displayed radial trace.

Steps
1. Profile: pseudo-Voigt, Gaussian, Lorentzian, Voigt, Lorentzian², Pearson VII,
   Pearson IV, split Lorentzian, Moffat, Student's t or skewed Gaussian.
2. Width model: Caglioti U, V, W (σ² = U·q² + V·q + W), Scherrer size and strain
   (crystallite size D and microstrain ε), or one fixed width per phase.
3. Texture: None, March-Dollase (one ratio r along the axis h₀ k₀ l₀ in Advanced), or
   free per-peak heights within the free-height range in Advanced.
4. σ min and σ max in Advanced bound the width; blank uses automatic limits.

Units and conventions
q in Å⁻¹; σ in Å⁻¹; D in Å; ε dimensionless. Extra shape parameters (fraction,
exponent, skew) are fitted for the profiles that have them.

Assumptions
Texture applies to CIF phases. A lattice phase always fits free heights, because it
has no structural intensities.

Expected observations
The table lists each phase's lattice and fraction; Scherrer adds D and ε, Caglioti U,
V and W. A March-Dollase r near 1 means little preferred orientation.

Diagnostics
FIT_PARAMETER_LIMIT_EXCEEDED: free heights over many reflections can exceed the
512-parameter limit; raise the minimum intensity or narrow the fit range.

Common mistakes and corrective actions
Free texture with fractions: free heights trade off with the phase scale, so fractions
become less reliable. Prefer March-Dollase when one orientation dominates.

Worked example
A thin film with (111) preferred orientation: Texture March-Dollase, axis 1 1 1. If r
fits near 0.7, intensities along (111) are enhanced.

References
xrd_tools/analysis/fitting/phase_fitting.py — profiles, width models and texture.
"""),
    HelpTopic("phase-analysis.background", "Phase Analysis: background", """Purpose
Model what is not crystalline: a baseline removed before the fit, a background fitted
with the phases, a measured substrate template, and an amorphous peak.

Required inputs
A displayed radial trace. A substrate template also needs the bare substrate's pattern,
processed with the same calibration and displayed (for example an Average result).

Steps
1. Pre-fit background: None, SNIP (width in points in Advanced; blank is 5 % of the
   trace) or Chebyshev; it is subtracted before the fit and has no free parameters.
2. Fitted background: Polynomial or Chebyshev of the degree in the box beside it (0 to
   15; Polynomial 1 is a straight line, the earlier Linear), or Spline of the knots in
   that box (4 to 15), refined with the phases. The box shows only for these choices.
3. Substrate: in the template row, Use displayed captures the displayed pattern
   (named by its file, frame and mode once a fit confirms that file holds it), or
   Choose file… takes a NeXus result or an .xye file. Then choose Substrate (one free
   amplitude) or Substrate plus polynomial or Chebyshev, of the degree beside it.
   Clear forgets it.
4. Amorphous peak: Gaussian, pseudo-Voigt, Lorentzian, Voigt or Lorentzian², with a
   starting centre and σ.

Units and conventions
A captured substrate is in q (Å⁻¹), through the same input path as the fit; a file's
unit must convert to Å⁻¹ (nm⁻¹ does, 2θ does not). Centre and σ are in Å⁻¹. Outside
the template's q range its value is held flat. A settings file from an earlier version
names Linear or Substrate plus linear: it loads as Polynomial 1 or Substrate plus
polynomial 1, the same fit; its spline of two or three knots loads as the four it used.

Assumptions
The substrate pattern scales as a whole; its shape does not change between samples.

Expected observations
The fitted background and the amorphous peak are drawn as their own curves. A template
amplitude near the substrate's share of the scattering is expected.

Diagnostics
A substrate choice without a template refuses Fit by name. A template needs at least
two distinct finite points; BACKGROUND_TEMPLATE_ codes name a file that is missing,
changed or in another unit.

Common mistakes and corrective actions
An amorphous peak can absorb broad crystalline intensity: start its centre on the
hump and keep σ broad. Do not combine SNIP with a fitted background of high degree.

Worked example
Fused silica under a thin film: an amorphous Gaussian near 1.55 Å⁻¹ with σ 0.3 Å⁻¹, or
the bare substrate captured as a template with one free amplitude.

References
xrd_tools/analysis/fitting/phase_fitting.py — template, fitted background, amorphous.
xrd_tools/analysis/fitting/background.py — SNIP and Chebyshev baselines.
"""),
    HelpTopic("phase-analysis.constraints", "Phase Analysis: constraints and solver", """Purpose
Bound how far the fit may move each lattice and the whole pattern, keep lattice axes in
order, choose the fitted q interval and set the solver's budget and weighting.

Required inputs
Included CIF or lattice phases with starting cells.

Steps
1. Lattice ±%: each cell length may move within this percent of its start.
2. q-shift bound: one global shift of every reflection, within ± this value.
3. Cross-phase lock keeps the same axis letter ordered across phases.
4. Fit range: Full, on by default, fits the whole trace and shows its ends greyed;
   turn it off to type a range, or drag it on the plot. Only these points enter the
   solve, while the whole trace is drawn.
5. In Advanced, Max iterations caps solver evaluations (blank is automatic) and Use
   uncertainties weights points by their measured σ.

Units and conventions
The q-shift bound is in Å⁻¹ and must be positive. The fit range is in the displayed
axis; a 2θ range is converted with the recorded wavelength.

Assumptions
Cell angles are not refined; symmetry-equal axes stay tied.

Expected observations
A refined lattice parameter well inside its bound. A q-shift pinned at its bound means
the bound is too tight or the calibration is off.

Diagnostics
INSUFFICIENT_FIT_POINTS: fewer than ten finite points inside the fit range.

Common mistakes and corrective actions
A tight lattice tolerance stops a strained film from fitting: widen it. Use
uncertainties only when the trace carries measured uncertainties.

Worked example
Lattice ±2 %, q-shift bound 0.02 Å⁻¹, fit range 1.0 to 5.8 Å⁻¹, 4000 iterations, as
in the HZO batch fitting notebook.

References
xrd_tools/analysis/fitting/phase_fitting.py — bounds, ordering and q-shift.
xrd_tools/analysis/display_fit_operations.py — the displayed fit's validation.
"""),
    HelpTopic("phase-analysis.batch", "Phase Analysis: batch, settings and export", """Purpose
Fit many results with the same settings, seed each fit from the previous one, save and
reload the window's settings, and export a notebook that repeats the fit.

Required inputs
Results for Fit all (Int's frames, a chosen NeXus result's frames, or Stitch
results), and a writable folder for saved settings.

Steps
1. Fit all fits the results as one batch and plots the trend; the Batch card holds
   its options. On Stitch it fits every listed result, and its button says how
   many: Fit all (12), or Fit 3 selected while two or more are highlighted.
   One highlighted result counts as none, so Fit all fits every listed result.
   A result not drawn in the Overlay, with a slice or a display background on,
   is skipped and named. Pause and Stop work as in the source's help (Stop keeps
   the results fitted).
2. Sequential seeds each fit from the previous fit's values; a fit whose reflections
   differ starts fresh, and a refused fit leaves the seed as it was.
3. The Trend column plots a scan column instead of the result order.
4. Save settings… writes every option, the phase list and the substrate's file once a
   fit has named it; Load settings… restores them. A substrate captured but not named
   by its file, and Sequential's seeds, are not saved.

Units and conventions
Saved settings are a versioned JSON document. The trend's x is the result order or
the chosen scan column.

Assumptions
Neighbouring results are similar when Sequential is on.

Expected observations
With Sequential on, each fit starts near its neighbour's answer and converges faster.

Diagnostics
A foreign or newer settings file is refused and nothing changes; missing phases are
named. BACKGROUND_TEMPLATE_NOTEBOOK_UNAVAILABLE: export waits for a substrate named by
its file and recorded by a fit.

Common mistakes and corrective actions
Sequential across a phase change carries the old values: turn it off there. After
Load settings, a substrate whose file has moved says so: choose it again.

Worked example
A composition series: fit the first result, check it, then Fit all with Sequential
on; save the settings to repeat the series later or in a notebook.

References
xdart/gui/analysis/snapshot_fit_host.py — Fit all and the trend.
xrd_tools/notebooks/recipe.py — exported fit recipes.
"""),
    HelpTopic("peak-fit.model", "Peak Fitter: peak model", """Purpose
Choose the profile fitted to every peak: Gaussian, Lorentzian, pseudo-Voigt, Voigt,
Pearson VII or split pseudo-Voigt.

Required inputs
A displayed 1-D trace with resolved peaks.

Steps
1. Model: Pseudo-Voigt (the default), Gaussian, Lorentzian, Voigt, Pearson VII or
   Split pseudo-Voigt.
2. PV fraction (Peak parameters) starts the Lorentzian fraction of a pseudo-Voigt or split
   pseudo-Voigt, from 0 to 1; it is fitted within those bounds.
3. Fit, then read each peak's centre, width and area in the table.

Units and conventions
Centres and widths are in the displayed axis unit. A split pseudo-Voigt fits a left
width σ and a right width σ_r.

Assumptions
One profile describes every peak in the fit range.

Expected observations
Pearson VII and split pseudo-Voigt follow heavy-tailed or asymmetric peaks that a
Gaussian or Lorentzian cannot; without a σ start they start from the data's half
maximum.

Diagnostics
A fit that does not converge says so in the status line; its values are the best
effort reached.

Common mistakes and corrective actions
A Lorentzian on a Gaussian peak overestimates the tails and the area: compare the
residuals. Use split pseudo-Voigt only for visibly asymmetric peaks.

Worked example
A strained film reflection with a low-q tail: Split pseudo-Voigt, then compare σ
with σ_r.

References
xrd_tools/analysis/fitting/fit.py — fit_peaks and its profiles.
xrd_tools/analysis/fitting/models.py — the split pseudo-Voigt model.
"""),
    HelpTopic("peak-fit.background", "Peak Fitter: background and templates", """Purpose
Model the intensity under the peaks: a polynomial (a constant, linear or of higher
degree) or Chebyshev background, or a measured template (a substrate's or an empty
holder's pattern) scaled by one amplitude, alone or plus a polynomial or Chebyshev
correction.

Required inputs
For a template: the bare background's displayed trace, or its file: a NeXus result
(a frame and a 1-D mode) or an .xye file with its x unit.

Steps
1. Background: None, Polynomial or Chebyshev; or Template, Template plus polynomial,
   or Template plus Chebyshev. A polynomial or Chebyshev takes the degree in the box
   beside the choice, shown only for them: Polynomial 0 to 7 (0 a constant, 1 linear,
   the default), Chebyshev 0 to 15 (3 to start). Each keeps its own degree.
2. Template row (it waits until a Template background is chosen): Use displayed
   captures the displayed trace and names it by its file, frame and mode; Choose
   file… takes a NeXus file (a popup asks its frame and mode unless the display shows
   that file) or an .xye file (a popup asks its x unit). Clear forgets it. A problem
   with the file opens in a popup; the row keeps a short status.
3. Fit. The first fit reads the file and records its content; the row then names
   the template, which is saved with the settings and exported to notebooks.

Units and conventions
A template's x must be in the fit's unit or convert to it without other data: Å⁻¹
and nm⁻¹ of the same axis, or degrees and radians; 2θ never converts to q here.
Outside its range the template is held flat. Its amplitude bg_A is at least 0, and a
correction is fitted under bgx_ names. A polynomial's coefficients are bg_c0 (the
constant) to bg_cN in the fit's x; a Chebyshev's map the fit range onto −1 to 1. A
settings file from an earlier version names Linear, Constant or Template plus linear:
it loads as Polynomial 1, Polynomial 0 or Template plus polynomial 1, the same fit
under the polynomial's names: bg_c0 and bg_c1 for bg_intercept and bg_slope, bg_c0 for
a constant's bg_c, and bgx_ likewise.

Assumptions
The template has the background's shape; only its scale changes. Uncertainties are
conditional on the template: its own noise (an .xye σ column) is not propagated.

Expected observations
bg_A near the background's share of the scattering, and a flat residual away from
the peaks.

Diagnostics
BACKGROUND_TEMPLATE_UNIT_UNSUPPORTED: the template's unit does not convert to the
fit's. BACKGROUND_TEMPLATE_CHANGED: the file changed since its content was recorded;
choose it again. BACKGROUND_TEMPLATE_UNREPRODUCIBLE: the displayed trace's file does
not hold that curve, so the capture stays unnamed (usable, not saved or exported).
BACKGROUND_TEMPLATE_NOTEBOOK_UNAVAILABLE: export waits for a named, recorded file.

Common mistakes and corrective actions
A template processed with another calibration or mask does not match the sample:
process it with the same settings. A missing .xye unit is never guessed: choose it.
A high degree can bend under broad peaks and take their intensity: keep it low
(Polynomial 1 or 2, Chebyshev 3) unless the background visibly curves.

Worked example
A film on silicon: process the bare wafer, choose its NeXus result (frame 0, mode
default), choose Template plus polynomial at degree 1, Fit, then export a notebook that
reads the same file.

References
xrd_tools/analysis/background_template.py — sources, reading and units.
xrd_tools/analysis/fitting/models.py — the scaled template model.
"""),
    HelpTopic("peak-fit.peaks", "Peak Fitter: peaks and starting values", """Purpose
Choose which peaks are fitted and where each fit starts: automatic detection, a peak
count or typed centers, with optional width starts and bounds.

Required inputs
A displayed 1-D trace and a fit range that holds the peaks.

Steps
1. Auto, beside No. of peaks, finds up to twelve peaks in the fit range; turn it
   off to fit the count, 1 to 12 peaks spread across the range.
2. Peak centers (Peak parameters), comma-separated, seed the fit and override Auto and the
   count.
3. σ initial starts every width; σ min / max bound it.
4. Center ± delta keeps each centre within that distance of its start.
5. Max iterations caps the solver's evaluations; blank or 0 is lmfit's default.

Units and conventions
Centers, σ and the delta are in the displayed axis unit.

Assumptions
Each detected or typed centre is one peak of the chosen profile.

Expected observations
One fitted marker per peak; with a delta, each centre stays near its start.

Diagnostics
PEAKS_NOT_FOUND: Auto found no peak in the range. INSUFFICIENT_FIT_POINTS: fewer
than five points, or three per peak, in the range.

Common mistakes and corrective actions
For overlapping peaks, type both centers rather than relying on Auto. A tight σ
bound can pin a width at its bound: widen it.

Worked example
Two overlapping reflections near 2.10 and 2.15 Å⁻¹: centers 2.10, 2.15, σ initial
0.01 and center ± 0.02.

References
xrd_tools/analysis/display_fit_operations.py — peak selection and validation.
xrd_tools/analysis/fitting/fit.py — starting values and bounds.
"""),
    HelpTopic("peak-fit.range", "Peak Fitter: fit range", """Purpose
Choose the interval of the displayed trace that is fitted.

Required inputs
A displayed 1-D trace.

Steps
1. Full is on by default: the whole trace is fitted, and the range shows its ends
   greyed.
2. Turn Full off to type a low or high value over them (a blank one is the trace's
   end), or drag the shaded range on the plot, which turns Full off.
3. Turn Full on again to fit the whole trace again.
4. A typed or dragged range is kept across Reload and clamped to each new trace;
   with Full on, each new trace is fitted whole.

Units and conventions
The range is in the displayed axis unit; only finite points inside it are fitted.

Assumptions
The range holds every peak and enough background on both sides to define it.

Expected observations
The fit, background and residual are drawn over the range; the data outside it stay
visible.

Diagnostics
INVALID_PEAK_PLAN (invalid fit bounds): the range lies outside the trace or its low
is not below its high.

Common mistakes and corrective actions
A range that cuts a peak's tail biases its width and area: include the tails. A
Chebyshev background over a wide range can follow broad peaks: narrow the range.

Worked example
One reflection near 2.2 Å⁻¹: drag from 2.0 to 2.4 Å⁻¹, then Fit.

References
xdart/gui/analysis/peak_fit_dialog.py — the range row and the dragged range.
xrd_tools/analysis/display_fit_operations.py — the fitted points.
"""),
    HelpTopic("peak-fit.weighting", "Peak Fitter: weighting", """Purpose
Choose whether points are weighted by their measured uncertainties.

Required inputs
A trace that carries measured uncertainties (σ); otherwise the option is off.

Steps
1. In Peak parameters ▸ Solver, Use uncertainties weights each point by 1/σ.
2. Leave it off for an unweighted least-squares fit.

Units and conventions
σ is in intensity units and the weights are 1/σ. No uncertainties are inferred from
the counts.

Assumptions
The measured σ are correct and independent between points.

Expected observations
A weighted fit follows the low-noise points more closely, and its parameter errors
scale with σ.

Diagnostics
FIT_UNCERTAINTIES_REQUIRED: the trace has no measured σ. INVALID_FIT_UNCERTAINTIES:
a σ in the range is not finite and positive.

Common mistakes and corrective actions
Turn it on only when σ was measured or propagated; an assumed σ makes the weights
and the errors meaningless.

Worked example
A trace processed with error propagation: Use uncertainties on, Fit, then compare
the errors with an unweighted fit.

References
xrd_tools/analysis/display_fit_operations.py — measured σ admission.
"""),
    HelpTopic("strain.sin2psi", "Strain Analysis: the sin²ψ method", """Purpose
Measure the in-plane residual stress of a film or surface layer from how one
reflection's plane spacing d changes with the tilt ψ of its planes, in a
grazing-incidence fiber map. The illustrated guide explains the physics.

Required inputs
A GI q–χ (fiber) 2-D result from Int; one reflection's q range; its stress-free
spacing d0 (typed, a phase-library line, a stress-free reference result, or ψ*);
the reflection's diffraction elastic constants s1 and ½s2, or E and ν for the
isotropic assumption. Refraction needs the incidence angle, energy and material.

Steps
1. Cut the map into χ sectors (centres and width) on one or both χ branches.
2. Fit the reflection in each sector (pseudo-Voigt, Pearson VII or split
   pseudo-Voigt) for its d. A sector with too little finite data, a peak under
   five times its noise, or a failed fit is left out, with its reason.
3. Fit d against sin²ψ, with ψ = |χ|: with three usable points carrying finite
   positive errors, use those points with weights 1/σ² and name any others
   left out. Otherwise fit all usable points unweighted, with a notice.
4. With d0 and the elastic constants, read the equibiaxial stress from the
   slope m: σ = m/(½s2·d0).
In a notebook, run_strain(StrainPlan(...), result2d) runs these steps.

Units and conventions
ψ and χ in degrees, χ measured from the surface normal (0°) toward the in-plane
direction (90°); d and d0 in Å; stress in Pa; s1 and ½s2 in 1/Pa. A sector's ψ
is the mean |χ| of its bins. Positive stress is tensile.

Assumptions
Equibiaxial in-plane stress with none normal to the free surface; one
reflection's elastic constants; d linear in sin²ψ. Uniaxial stress and shear
are refused: they need each point's in-plane direction, and the +χ and −χ
branches of a fiber map are mirror images, not two in-plane directions.

Expected observations
A straight line of d against sin²ψ: a positive slope is tensile, a negative
one compressive. The line crosses d0 at the strain-free direction ψ*, where
sin²ψ* = −2s1/½s2 (2ν/(1+ν) for isotropic constants). Each branch's own fit
is descriptive only.

Diagnostics
A fit needs three usable points at two distinct ψ. A weighted χ²_red above 1 is
named in the notice: the points scatter more than their errors, and the formal
error leaves that scatter out. Refraction is estimated, never corrected: near
the critical angle, or with no material chosen, the stress is apparent.

Common mistakes and corrective actions
Taking the intercept as d0: it is d at ψ = 0, which the strain already shifts.
Treating a phase-library d0 as stress-free: it is a chosen reference, so the
absolute stress inherits its error. Reading the branch difference as shear.

Worked example
Pt 111 under 1 GPa of equibiaxial tension (E = 168 GPa, ν = 0.38,
d0 = 2.2650 Å): the slope is d0·½s2·σ ≈ 0.0186 Å and ψ* ≈ 47.9°, as the
illustrated guide's figure shows.

References
xrd_tools/analysis/strain.py — sectors, the sin²ψ regression, d0 and elastic
constants, the refraction estimate.
xrd_tools/analysis/plans.py — StrainPlan and run_strain.
"""),
    # NEXT-128-WINDOW-POLISH item 11 (2026-11-03): the fit windows' Source card, shared by both windows, appended.
    HelpTopic("fit.source", "Fit windows: the source", """Purpose
Choose what the Peak Fitter and Phase Analysis read: the trace Int shows, or a
file of its own, so a window can fit another result than Int's, and Fit all can
fit every frame of a processed NeXus result.

Required inputs
Int's display (the default) or a file: a processed NeXus result, with the frame
and 1-D mode to read, or (Peak Fitter only) an .xye file and its x unit.

Steps
1. Int's display: Reload and Fit current take the trace Int shows, as it shows
   it (its frame, 1-D mode, axis, χ slice, normalization and Set BG).
2. Choose file…: pick the file; a popup asks a NeXus result's frame and 1-D mode,
   or an .xye file's x unit (a file name's prefix only suggests it). The chosen
   frame is read and shown at once; step the Frame row or change the 1-D mode row
   to read another.
3. The Frame row is the main window's < frame >: step with < and > or pick a frame
   from its list. Frames are numbered as Int numbers them, from 1, here, in the
   title and in the trend. Following Int's display it lists Int's frames, and a
   step moves the main window to that frame; this window then shows that frame's
   trace. With a NeXus file it lists that file's frames and Int stays where it is.
   A running Fit all holds it.
4. Fit all fits every frame of the source's NeXus result as one batch (Int's
   display: the file and 1-D mode it shows) from each frame's stored 1-D curve;
   the plot and the table follow each frame as it is fitted, and the trend plots
   the results against the frame number. Pause holds the run after the frame
   being fitted (Resume goes on); Stop ends it there and keeps every frame fitted
   so far. While it runs, its options, the fit range on the plot and Reload are
   locked.
   Stepping through the frames afterwards keeps the trend; Fit current on one of
   them shows that frame's fit and leaves the run's rows (run Fit all again to
   refresh them). A run stays on the file it started on: Browsing another result
   in Int keeps its rows until Fit current, Reload or Fit all follows Int.
5. Export Jupyter… or Export marimo… with a NeXus source names the file and its
   frames in the notebook, which reads them again; nothing is copied.

Units and conventions
A file's frame is fitted on its stored axis. With Int's display, Fit all places
each stored curve on the axis Int shows: q (Å⁻¹) and 2θ (°) convert at the
file's recorded wavelength, as Int's plot converts them.

Assumptions
Fit all fits stored curves as saved: Int's χ slice, normalization and Set BG are
display-only and are not applied, so remove a substrate with the template
(substrate) background, which a notebook also replays. The source is the input,
not a fit setting: it is not saved with the settings.

Expected observations
The Source card names the source; its tooltip gives the file's full path. A
running Fit all counts its frames in the status ("Fitting all frames…
312/651"), fills the trend and shows each fitted frame; at its end it shows the
last frame and says how many were fitted ("Done: 651 of 651 frames fitted", or
"Stopped: 312 of 651 frames fitted").

Diagnostics
FIT_SOURCE_FRAME_MISSING or FIT_SOURCE_MODE_MISSING: the file holds no such
frame or 1-D mode (the message lists its modes). FIT_SOURCE_AXIS_MISMATCH: the
stored curves do not convert to the axis Int shows. FIT_SOURCE_UNREADABLE: the
file is missing or not an xdart NeXus result. Phase Analysis refuses an .xye
file when it is chosen: it records no wavelength.

Common mistakes and corrective actions
Expecting Fit all to fit Int's χ slice or Set BG-subtracted traces: it fits the
stored curves; use the template background for a substrate. A changed file is
reported in an exported notebook as INPUT_CHANGED: export it again.

Worked example
A 651-frame temperature series: choose its _int1d.nexus file, frame 0, mode
default; set the range around one reflection; press Fit all, then follow the
center and FWHM against the frame number in the trend.

References
xrd_tools/analysis/fit_sources.py — IntResultRows, int_frame_snapshot and
xye_fit_snapshot.
xrd_tools/notebooks/inputs.py — the int_1d notebook source.
"""),
    HelpTopic("gi_corrections.optics", "Grazing incidence: the film's optics and critical angle", """Purpose
Describe the film (and, optionally, its substrate) by its refractive index
n = 1 − δ + iβ, which sets the critical angle, the depth the beam reaches and
the optical intensity corrections. The illustrated guide explains the physics.

Required inputs
Either a chemical formula with a density (δ and β then come from
xrayutilities' tables at each frame's energy), or δ and β typed with the
energy they hold at. A thickness is optional; a substrate needs one.

Steps
1. Turn Grazing on, open Advanced, and choose Film optics under
   Grazing-incidence corrections.
2. Enter the formula and density, or δ and β with the energy they hold at
   (blank: the Run's acquisition energy, bound once for each output).
3. For a substrate, give the film thickness and the substrate's optics.
4. Read the Critical angle αc row; in a corrected result's Metadata window,
   the GI film αc and GI energy columns (the record keeps each frame's
   optical constants).

Units and conventions
Density in g/cm³, energy in eV, δ and β dimensionless. The small-angle
critical angle √(2δ) is in radians and is recorded in degrees. The linear
absorption coefficient is μ = 4πβ/λ.

Assumptions
Flat, sharp interfaces and a homogeneous film. Treat tabulated values near
absorption edges as estimates.

Expected observations
αc of a few tenths of a degree at 10 keV (Si 0.18°, HfO2 0.31°), shrinking as
the energy rises.

Diagnostics
A formula without xrayutilities refuses (install xdart[rsm], or type δ and β).
Typed values refuse a frame more than 1 eV from their reference energy.

Common mistakes and corrective actions
Typing δ and β taken at another energy: they hold only within 1 eV of it.
Trusting tabulated values on an absorption edge (HfO2 at 11.27 keV sits on
hafnium's L1 edge): use measured δ and β there. Entering a crystal's name
instead of its formula: xdart looks nothing up by name.

Worked example
Si, 2.33 g/cm³, at 10 keV (xrayutilities): δ ≈ 4.89 × 10⁻⁶ and β ≈ 7.6 × 10⁻⁸,
so the critical angle is 0.179° and μ ≈ 77 cm⁻¹ (CXRO's tables give β 3 % lower).

References
xrd_tools/corrections/optics.py — OpticalMaterial, optical_constants and the
near-edge check.
xrd_tools/corrections/grazing.py — the field in a film on a substrate.
"""),
    HelpTopic("gi_corrections.depth", "Grazing incidence: how deep the beam reaches", """Purpose
Estimate the depth a grazing-incidence measurement probes: the 1/e intensity
depth of the transmitted beam, measured along the surface normal.

Required inputs
The film's optics (formula and density, or typed δ and β) and the incidence.
With a tilted sample the physical incidence asin(sin θ · cos tilt) is used.

Steps
1. Set the film optics in Advanced, under Grazing-incidence corrections.
2. Read the 1/e depth row at a Manual incidence (per frame when a motor
   gives it), or open a corrected result's Metadata window: the
   GI depth 1/e (nm) column sits beside GI θ and GI incidence for each
   frame (the record's depth_1e column), and
   Plot Metadata draws depth against θ.

Units and conventions
Depth in nm (recorded in m). Single interface, the film's own material.

Assumptions
A flat, sharp, single interface in the film material. Near and below the
critical angle the value is a model-dependent estimate. Comparing it with the
film thickness only compares a 1/e depth with the position of the substrate.

Expected observations
Far below αc, the evanescent depth approaches λ/(4παc) for weak absorption
(Si at 10 keV: 3.2 nm). The depth rises rapidly near αc and approaches
sin αi/μ well above it.

Diagnostics
A lossless leg above αc has no 1/e depth in this model: it is reported as
unbounded.

Common mistakes and corrective actions
Reading the depth of the recorded θ for a tilted sample: the physical
incidence is smaller. Taking a depth larger than the film as the substrate's
contribution: the depth is a 1/e comparison, not a signal model.

Worked example
Si at 10 keV with CXRO's δ and β: 3.8 nm at 0.1° (the floor is 3.2 nm), about
34 nm at αc = 0.179°, and 0.56 µm at 0.3°, as the illustrated guide shows.

References
xrd_tools/corrections/grazing.py — penetration_depth_1e and scattering_depth.
"""),
    HelpTopic("gi_corrections.factors", "Grazing incidence: the corrections Int applies", """Purpose
Set the grazing-incidence corrections Int divides out of each frame and pixel:
the footprint, Fresnel transmission and absorption, from the film's optics and
optionally a substrate, and the refraction that moves each pixel's q (Stitch's
Advanced shows the same group in Grazing and applies it to each frame from its
own sample circles; the specular check is Int's). The
illustrated guide explains the physics.

Required inputs
Grazing on. The film's optics: a formula with its density, or δ and β with the
energy they hold at. A film thickness for a finite film, and for a substrate,
whose optics are then needed too.

Steps
1. Turn Grazing on and open Advanced.
2. Under Grazing-incidence corrections choose Film optics and fill the formula
   and density, or δ and β (a blank energy is the Run's acquisition energy,
   bound once for each output).
3. Give the film thickness in nm for a finite film; leave it blank for a thick
   film. A substrate needs it.
4. Choose the Footprint: Unbounded (1/sin αi; spillover ignored) or Finite,
   with the beam height at the sample (µm; the FWHM for a Gaussian), the
   sample length along the beam (mm) and the profile. Turn on Fresnel
   transmission and Absorption as needed. With a substrate, Absorption
   follows Fresnel.
5. Turn on Refraction to bin q_oop, |q| and χ_GI where the film refracts each
   pixel; q_ip and the exit angles stay measured.
6. Optionally check the incidence angle on the specular spot: each frame
   records the incidence its specular spot implies (advisory).
7. Read the critical angle and depth rows, then press OK. The summary under
   Grazing names what is on.

Units and conventions
Thickness in nm, beam height in µm and sample length in mm (each recorded in
m), density in g/cm³, energy in eV, δ and β dimensionless. The footprint
factor is per frame: 1/sin αi unbounded, min(1/sin αi, L/h) for a top-hat
beam, erf(L sin αi √ln2 / h)/sin αi for a Gaussian. With absorption on, G is
a length in nm. Refraction moves q_oop by k0 [Re q1(αi) − sin αi +
Re q1(αf) − sin αf], q1 = √(sin²α − 2δ + 2iβ), k0 from the Run's wavelength.

Assumptions
Flat, sharp interfaces; a film and an optional substrate; the beam centred on
a flat sample and uniform across its width. A slit gap such as v1gap is not
the beam height.

Expected observations
The corrected intensity changes absolute scale. With Fresnel or absorption on,
pixels at or below the sample horizon are left out, and the record counts them
for each frame; with refraction, so are they in each refracted output. Peaks
move to lower q_oop, most near the critical angles. A refracted total-q
profile has no uncertainty and no angular coverage. With the specular check,
each frame records the implied incidence and its offset from the recorded
one (or why no spot was accepted), and the Run's status line sums them up.

Diagnostics
OK names a missing input (a formula without its density, a substrate without a
thickness) and keeps the dialog open. A formula needs xrayutilities. The
specular check names why it accepted no spot: off detector, an empty window, a
zero background, below the 10× threshold, an invalid, masked or saturated core,
or an unsupported centroid (fewer than two core pixels at the threshold: a lone
hot pixel is not a spot). With a distortion map, a curved sensor or parallax,
the edge test is approximate: a spot found at the detector's edge is provisional.

Common mistakes and corrective actions
Correcting counts that hold much substrate or background scattering: subtract
them with the Run's Background first. Typing δ and β taken at another energy:
they hold only within 1 eV of it.

Worked example
20 nm of HfO2 on Si (CXRO's δ and β at 10 keV) at αi = 0.2°: the footprint
factor is 286.5, and G peaks where the exit angle passes the film's critical
angle, 0.315°.

References
xdart/gui/tools/gi_correction_values.py — the rows, their states and readouts.
xrd_tools/corrections/grazing.py — the footprint, the film field factor and
the refraction kernel.
"""),
    # NEXT-1212-RSM-FITTING H1 (his "'?' option help"): the 2-D and 3-D region fit windows, one topic per group of options
    HelpTopic("region-fit.start", "Region fit: where the fit starts", """Purpose
Choose where the box and the first peak's seed start: at the RSM page's main
view, or at the result's brightest spot.

Required inputs
A recorded RSM result shown on the RSM page.

Steps
1. Start at: Main view (the 2-D default) fits the recorded linear data in the
   map the RSM page draws. Display options such as Set BG and Log do not change
   the fit input. In Mean over range, that is the mean of the finite voxels along the
   plane normal over the page's range on it; with the page's RSM maps option on
   Single plane, the plane at the page's slice index. It takes the page's
   displayed ranges and follows the page while it is chosen, and p1 sits at the
   brightest spot of that map. Before the page has drawn a view, it fits the mean
   over the whole normal and says so.
2. Start at: Brightest spot (the 3-D default) centres the box on the brightest
   spot, the voxel whose 3×3×3 neighbourhood has the highest mean, and seeds p1
   there; a 2-D fit takes the plane through it.
3. Either start trims the box to the data: a side whose outer bin holds no data
   moves in to the last bin centre that does; a side whose outer bin holds data
   stays exactly where it was, and the normal's range stays as set.
4. A change re-centres the box and clears the shown fit; held Fit all rows stay.

Units and conventions
Coordinates are the result's native axes (h, k, l in r.l.u., or Q in Å⁻¹). A 2-D
fit's plane normal is the axis averaged (a mean) or held fixed (a plane); on
Brightest spot it is the last axis, with its slice through the spot.

Assumptions
The page's view, or the brightest spot, is on the reflection of interest, not a
hot pixel or a neighbour.

Expected observations
A 3-D Brightest spot box starts from a cube of up to 100,000 points (46³) before
trimming. A 2-D fit and a 3-D Main view fit trim first, then shrink to the same
limit if needed. A capped 3-D Main view box is trimmed again. A mean's status
names it, for example, the mean over l [a, b].

Diagnostics
FIT_INPUT_EMPTY: the result, or the box, has no finite voxel.
FIT_REGION_POINT_LIMIT: a Main view box over the limit is shrunk about its
centre, and the status says so. FIT_REGION_EMPTY: no bin of the normal lies in
the range averaged.

Common mistakes and corrective actions
Fitting the mean when one plane was meant: set the RSM page's RSM maps option to
Single plane, or choose Brightest spot. A brighter neighbour wins the spot: use
Main view, or type the box and a seed.

Worked example
A scan with one reflection: show its hk map on the RSM page, open the 2-D region
fit and Fit; the box and seed are on the map the page draws.

References
xrd_tools/analysis/fit_sources.py — brightest_spot, and rsm_region_snapshot's
mean map, which is the RSM viewer's own.
xdart/gui/analysis/region_fit_window.py — the Start row.
"""),
    HelpTopic("region-fit.box", "Region fit: box and plane", """Purpose
Choose the voxels the fit uses with a range along each native axis. In 2-D,
choose a plane normal and, for a plane, the slice index.

Required inputs
A recorded RSM result; for 2-D, a mean or a slice through the reflection.

Steps
1. Type each axis's low and high; or, with Follow view on (the default), zoom or
   pan a panel, which sets the two axes it draws. With Follow view off the 2-D
   window's rectangle edits the box: drag it on the data. Fit uses exactly the
   bins inside the box. A box edit keeps the fit shown until Fit current, and the
   status adds "Next fit: …" until then.
2. 2-D: Plane normal picks the axis averaged or held fixed. In a mean (Main view
   on the page's Mean over range) its range is the range averaged: the bins whose
   centres lie in it, at least one. In a plane, Slice index picks the plane.
   3-D: Slices normal to picks the slices the panels show; it shows with the
   slices and does not change the fit.
3. Fit. The comparison panels show data, model and residual in the box.

Units and conventions
Bounds are bin centres on the native axes, shown to six significant figures; the
fit reads the exact values, not the rounded text. Fit all applies this one box
by coordinate to every result, so another result's data outside it is left out.

Assumptions
The box holds the whole peak and enough background around it to fit the plane.

Expected observations
A box that cuts the peak's tails biases the widths and S/B; one far larger than
the peak only costs time.

Diagnostics
FIT_REGION_POINT_LIMIT: more than 100,000 points. FIT_REGION_EMPTY: fewer than
two bins along a fitted axis, or no bin of the normal in a mean's range.
FIT_SLICE_INDEX_INVALID: the slice is outside the axis.

Common mistakes and corrective actions
A centre on the box edge means the peak is not inside: move or widen the box.

Worked example
A reflection near h = 0.6: set h from 0.5 to 0.7, keep k and l around the
spot, Fit.

References
xrd_tools/analysis/fit_sources.py — rsm_region_snapshot.
xdart/gui/widgets/controls_panel.py — the range rows.
"""),
    HelpTopic("region-fit.components", "Region fit: components and seeds", """Purpose
Fit one to three peaks in the box, each from a seed.

Required inputs
A box holding the peaks; optional seeds under Advanced.

Steps
1. Components: 1 to 3.
2. Advanced…: per component, a native centre, an initial FWHM and an initial
   height. A typed seed replaces the default seed at the brightest spot.
3. Fit, then read each component's rows (p1, p2, p3) in the table.

Units and conventions
Seeds are in native axis units, in the axes' order. Without an initial FWHM the
fit measures the half width at the seed.

Assumptions
Each component is one peak with its own centre, height and shape matrix.

Expected observations
Overlapping peaks need seeds near each centre; components with the same centre
are not told apart.

Diagnostics
SEED_OUTSIDE_REGION: a seed centre lies outside the box. TOO_MANY_COMPONENTS and
TOO_MANY_PARAMETERS: at most 3 components and 34 parameters.

Common mistakes and corrective actions
A second component on noise takes a tiny height with large errors: fit one fewer.

Worked example
A split reflection: Components 2, seed p1 and p2 at the two maxima, Fit.

References
xrd_tools/analysis/fitting/region.py — PeakSeed and fit_3d_region.
"""),
    HelpTopic("region-fit.profile", "Region fit: profile", """Purpose
Choose the peak shape: Gaussian, Lorentzian² or pseudo-Voigt, each a function
of one quadratic form, so every contour is an ellipse or ellipsoid.

Required inputs
A box holding the peak.

Steps
1. Profile: Gaussian (the default), Lorentzian² (a squared Lorentzian) or
   pseudo-Voigt (Gaussian and Lorentzian² sharing one half width, mixed by a
   fitted fraction).
2. Fit, then compare the residual panels between profiles.

Units and conventions
The shape matrix Σ is in native units; through the result's UB matrix it gives
principal widths in Å⁻¹. ξ = 1/κ for Lorentzian² and 1/HWHM for the others.

Assumptions
One profile describes every component in the box.

Expected observations
Lorentzian² is the shape of exponentially decaying correlations in 3-D, and has
heavier tails than a Gaussian at the same half width.

Diagnostics
A profile whose residual keeps the peak's shape does not describe the peak.

Common mistakes and corrective actions
Compare ξ only between fits with the same profile: at the same half width,
Lorentzian²'s 1/κ is 0.64 of the others' 1/HWHM.

Worked example
Diffuse scattering above an ordering temperature: Lorentzian², then read ξ.

References
xrd_tools/analysis/fitting/region.py — the profiles and their half-height radii.
"""),
    HelpTopic("region-fit.background", "Region fit: background", """Purpose
Model the intensity under the peaks as a plane (linear), a constant, or none.

Required inputs
A box with background around the peak.

Steps
1. Background: linear (the default), constant or none.
2. Fit, then read bg.offset and bg.slope_* in the table.

Units and conventions
The offset is at the box centre, in intensity units; slopes are per native unit.

Assumptions
The background varies at most linearly across the box.

Expected observations
S/B, each peak's height over the background at its centre, needs a background
that is positive there; with none, S/B is not reported.

Diagnostics
FIT_EVALUATION_LIMIT: bright features beside the peak, or a background the data
cannot fix, can stop the solver: narrow the box about the peak, leaving out
bright features beside it. With no centre under Advanced the fit starts at the
brightest spot in the box, and the status says where that is. A simpler
background often converges.

Common mistakes and corrective actions
A box with no background around the peak leaves the plane undetermined: widen it.

Worked example
A peak on a fluorescence slope: linear, Fit, then read the peak's S/B.

References
xrd_tools/analysis/fitting/region.py — the background and S/B.
"""),
    HelpTopic("region-fit.weighting", "Region fit: weighting", """Purpose
Choose whether voxels are weighted by their admitted uncertainties.

Required inputs
A result that carries uncertainties σ; otherwise the option has no effect.

Steps
1. Use admitted uncertainties weights each voxel by 1/σ.
2. Leave it off for an unweighted least-squares fit.

Units and conventions
σ is in intensity units; no σ is inferred from the counts.

Assumptions
The σ are correct and independent between voxels.

Expected observations
A weighted fit follows the low-noise voxels more closely, and its errors scale
with σ.

Diagnostics
WEIGHTS_UNUSABLE: a σ in the box is not finite and positive.

Common mistakes and corrective actions
An assumed σ makes the weights and the errors meaningless; weight only with
measured or propagated σ.

Worked example
A result processed with error propagation: weighted on, Fit, compare the errors.

References
xrd_tools/analysis/fitting/region_analyzers.py — weight admission.
"""),
    HelpTopic("region-fit.batch", "Region fit: Fit all and the trend", """Purpose
Fit every listed RSM result, or the two or more highlighted, and follow a value
against a scan column or a typed value, such as temperature.

Required inputs
The RSM page's results and a valid box.

Steps
1. Fit all (12) fits every result the RSM page lists; Fit 3 selected fits the
   two or more highlighted, in the list's order. In Single and in Overlay,
   one highlighted result counts as none, so Fit all fits every listed result.
   Each is fitted with the same box, and the same plane or mean, by coordinate,
   seeded from the shown fit when it matches the current result and box.
   Otherwise the box's own seeds are used. A result's data outside the box is
   left out.
   Pause, Resume and Stop control the run; while it runs, as while Fit current
   runs, a zoom changes only the view.
2. Trend column: a scan column, or Typed values; Edit typed values… sets one x per
   result and its label, such as Temperature (K).
3. Read the trend; CSV and the notebook export the run as it was admitted.

Units and conventions
Typed values are saved with the RSM page's settings, by result.

Assumptions
Every result holds the same reflection inside the same box.

Expected observations
The rows and the export stay with the run until Fit current, Reload or the next
Fit all; option edits change neither. A result whose box misses its data is
refused and the run goes on.

Diagnostics
Fit all with Typed values refuses to start while a result has no value, and names it.

Common mistakes and corrective actions
A reflection that moves out of the box between results: widen the box first.

Worked example
One reflection at five temperatures, with and without the analyzer: type the
temperatures, Fit all, then plot S/B and ξ against temperature.

References
xdart/gui/analysis/snapshot_fit_host.py — Fit all, the trend and Export.
"""),
    HelpTopic("region-fit.results", "Region fit: results, S/B and ξ", """Purpose
Read each component's centre, widths, S/B and correlation lengths, compare the
model with the data, and export the fit to CSV or a notebook.

Required inputs
A finished fit; for widths in Å⁻¹ and ξ, the result's UB matrix.

Steps
1. Read the table: p1.center_*, p1.fwhm_major and p1.fwhm_minor (2-D), p1.angle_deg,
   p1.q_fwhm_i and p1.q_hwhm_i (Å⁻¹), p1.xi_i (Å), p1.signal_to_background.
2. Compare data, model and residual in the panels. Surface, in the top bar, draws
   the data as a 3-D surface coloured as the 3D Viewer colours it, the model as a
   light wire mesh just above its heights: left-drag to rotate, the mouse wheel to zoom,
   ⌘-drag (Ctrl+drag) or middle-drag to pan. It steps a 3-D fit's slice as the
   panels do; off brings the panels back. The 3-D window opens on a 3-D view, the
   data in the box in the rows above the fitted model in the same box, on one
   colour map, Log, intensity and camera, following the box and the fit
   (without OpenGL, on the slices); Slices brings the panels back. 3D Viewer
   shows the same side by side in their own window.
3. Export: CSV of the rows, or a Jupyter and marimo notebook that replays the fit.

Units and conventions
Principal values are in descending width order. ξ is 1/κ for Lorentzian² and
1/HWHM for the others, with no resolution correction. S/B is unitless. For a
mean map, with the normal and range the status names (here L): Widths and ξ are
effective in-plane values fitted to the finite-bin mean over L [low, high]. A
slice or a 3-D fit can give different widths. The normal has no fitted width or
ξ in a mean map.

Assumptions
Widths well above the instrument's resolution; near it, ξ is a lower bound.

Expected observations
A plane or a mean gives two principal widths and no Q centre; a volume gives
three, its Q centre and its integral. On Surface, the surface rises through the
wire where the data is above the model.

Diagnostics
RECIPROCAL_TRANSFORM_REQUIRED: no UB matrix, so no Q widths or ξ; the native fit
still ran. RECIPROCAL_TRANSFORM_INVALID: the recorded UB is not usable.

Common mistakes and corrective actions
Reading ξ from a width at the resolution limit: compare with a sharp reference.
Comparing a mean's widths with a slice's: the mean averages the peak along its
normal, so fit the same kind of map for both.

Worked example
A reflection with and without the analyzer: compare p1.signal_to_background.

References
xrd_tools/analysis/fitting/region.py — physical widths, ξ and S/B.
xdart/gui/tabs/scattering/surface_view.py — Surface.
xdart/gui/tabs/rsm/tool_windows.py — the 3D Viewer.
"""),
    # RSM-FIT-WINDOWS-UI-1229 A3 (2026-12-06): Peak Fit's Fit all card (Stitch and the RSM lineout), appended.
    HelpTopic("peak-fit.batch", "Peak Fitter: Fit all and the trend", """Purpose
Fit every listed result, or the two or more highlighted, with the shown fit's
settings, and follow a fitted value against a scan column or a typed value, such as
temperature.

Required inputs
A window whose page lists results (Stitch's Peak Fit or the RSM lineout).

Steps
1. Fit all fits every result the page lists, and its button says how many:
   Fit all (12). Highlight two or more to fit just those, in the list's order:
   Fit 3 selected. In Single and in Overlay alike,
   one highlighted result counts as none, so Fit all fits every listed result.
   Pause, Resume and Stop control the run, and the options are locked until it
   ends.
2. Trend column: Result order, a scan column, or Typed values; Edit typed values…
   sets one x per result and its label, such as Temperature (K).
3. Read the trend; CSV and the notebook export the run as it was admitted.

Units and conventions
With Full on, each result is fitted over its own finite extent: the span of its
points with a finite x and intensity, as a single fit is. A typed or dragged
range is applied by coordinate to each result.

Assumptions
Every result holds the same peaks inside the fitted range.

Expected observations
The rows and the export stay with the run until Fit current, Reload or the next
Fit all. A result that cannot be fitted is refused and the run goes on. On Stitch,
with a slice or a display background on, a result not drawn in the Overlay is
skipped: the status names it, and the notebook records it skipped with its reason.

Diagnostics
Fit all with Typed values refuses to start while a result has no value, and names
it. INVALID_PEAK_PLAN (invalid fit bounds): the admitted range reaches past a
result's native axis. FIT_BATCH_SELECTION_UNAVAILABLE: a Stitch result not drawn
in the Overlay has no displayed slice or background to fit; draw it, or fit
without the slice and background.

Common mistakes and corrective actions
A typed range that misses a later result's peak: use Full, or widen the range.

Worked example
One reflection at five temperatures: type the temperatures, Fit all, then plot the
center and FWHM against temperature.

References
xdart/gui/analysis/snapshot_fit_host.py — Fit all, the trend and Export.
xdart/gui/analysis/peak_fit_dialog.py — the Fit all card and Full.
"""),
    # RSM-RANGES-FROM-VIEW-1229 (2026-12-07): the plots' Follow view switch, in the shared family, appended.
    HelpTopic("fit.follow-view", "Follow view: ranges from the plot's view", """Purpose
Set the ranges from what a plot shows: zoom or pan, and once the view settles the
ranges take it, so the next fit uses the region you are looking at.

Required inputs
A plot with the Follow view switch: the RSM page's maps and lineouts and the 2-D
and 3-D region fit windows, where it starts on, and Peak Fit and Phase Fit, where
it starts off. Int's and Stitch's main pages have no switch.

Steps
1. Switch Follow view on.
2. Zoom with the wheel or a zoom box, or pan with Shift+drag or the middle button.
   Nothing changes during the gesture: when the view settles (a short pause after
   the last wheel step, or the release of a drag), the ranges take what the plot
   shows.
3. View all (the plot's "A" button, a middle-click, or right-click > View All)
   sets the ranges to the whole data: the whole axes on the RSM page and in the
   region windows, Full in Peak Fit and Phase Fit.
4. Fit current fits the new ranges.

Units and conventions
The ranges are in the plot's own axes. On the RSM page and in the region windows
each axis takes the bins whose bin centres lie in the view. On the page an axis
whose view holds no bin centre keeps its range; in a region window an axis whose
view holds fewer than two keeps its row, as a fit needs two. A zoom of a 3-D
window's slice sets its two axes, and the plane normal keeps its row. In Peak Fit and Phase Fit
a view inside the trace sets Range and turns Full off, and a view of the whole
trace turns Full on. A vertical zoom of a 1-D plot changes no range.

Assumptions
The view shows the region to fit. A region window's box from a view is trimmed to
the bins holding data and capped at 100,000 points, as Main view's box is.

Expected observations
The fit on screen stays until the next Fit current: its table, model and residual
keep the fitted box or range, and while the two differ the status adds
"Next fit: …; the fit shown used …". Export records the range of the fit shown.
While Follow view is on, the 2-D window's rectangle and the 1-D range band are
hidden (the view is the range); off, they edit it again. While Fit all runs, a
zoom changes only the view. A typed range, a slider or Main view moves the view,
and that move sets nothing. Follow view is not saved: each window opens at its
default.

Diagnostics
A view that changes no bin changes nothing. Past the 100,000-point cap the box
shrinks about its centre, and the status says so.

Common mistakes and corrective actions
Zooming in to look closer moves the ranges: switch Follow view off first, and a
zoom changes only the view. A bright feature beside the peak inside the view:
zoom further in, or type the range.

Worked example
In the 2-D region fit window, zoom the data panel onto one peak and pause: the
box rows take the bins in view. Fit current. Zoom out a little: the fit stays on
screen with Next fit: in the status until the next Fit current.

References
xdart/gui/gui_utils.py — the settled gesture (FollowGestures).
xdart/gui/tabs/scattering/scientific_view.py — the maps' Follow view.
xdart/gui/tabs/scattering/fit_view.py — the 1-D fit plots' Follow view.
xdart/gui/tabs/rsm/page.py — the RSM page's ranges.
xdart/gui/analysis/region_fit_window.py — the region windows' box.
xdart/gui/analysis/peak_fit_dialog.py — Peak Fit's Range and Full.
"""),
)


# Finite presentation references, resolved lazily by the help consumer. The
# original scientific topic text remains unchanged and import-light.
_FIGURES = {
    'geometry.orientation': ('coordinates', 'mountings', 'first-pixel', 'off-centre',
                             'centred', 'arm-motion', 'mirror-tie', 'tilt', 'psic', 'fourc'),
    'calibration.multi-step': ('psic', 'off-centre'),
    'calibration.frame-choice': ('arm-motion', 'centred'),
    'calibration.diagnostics': ('residuals',),
}
#: Each tool's illustrated physics guide (NEXT-128-HELP-GUIDES), by topic family: an offline page under assets/help
#: that the Help window's Illustrated guide opens in the system browser, from any of the tool's topics (a section's
#: "?" or F1; NEXT-128-WINDOW-POLISH retired the tool windows' top "?"). Its figures are drawn by
#: xrd_tools.guide_figures from xdart's own models.
_GUIDES = {"peak-fit": "peak-fit.html", "phase-analysis": "phase-analysis.html", "strain": "strain.html",
           # GI-CORRECTIONS-1222: the grazing-incidence corrections (optics, depth, intensity, footprint, refraction)
           "gi_corrections": "gi_corrections.html",
           # NEXT-1212-RSM-FITTING: the RSM 2-D and 3-D region fit windows
           "region-fit": "region-fit.html"}
#: The family of the topics the fit windows share (the Source card's "fit.source"): no one tool owns them, so they name
#: no guide, and the Help window offers the guide of the tool window it was opened from (NEXT-129-SOURCE-GUIDE).
SHARED_FAMILY = "fit"
GUIDE_DIR = Path(__file__).resolve().parent / "assets" / "help"
TOPICS = tuple(replace(t, figures=_FIGURES.get(t.identifier, ()),
                      run_key='orientation-check' if t.identifier == 'geometry.orientation' else None,
                      guide=_GUIDES.get(t.identifier.split(".", 1)[0]))
               for t in TOPICS)


def get_topic(identifier: str) -> HelpTopic | None:
    return next((topic for topic in TOPICS if topic.identifier == identifier), None)


def guide_path(identifier: str) -> Path | None:
    """Where the topic's guide ships, or None when the topic has no guide; the caller reports a missing file."""
    topic = get_topic(identifier)
    return None if topic is None or topic.guide is None else GUIDE_DIR / topic.guide


def search_topics(query: str) -> tuple[HelpTopic, ...]:
    terms = str(query).casefold().split()
    return tuple(topic for topic in TOPICS if all(term in
        f"{topic.identifier} {topic.title} {topic.text}".casefold() for term in terms))


_GUIDANCE = {
    "SOURCE_CANDIDATE_LIMIT_EXCEEDED": "At most 256 source candidates and 1 MiB of canonical candidate storage.\nNext action: select an exact source or narrow the discovery request.",
    "INVALID_SOURCE_SELECTION": "The source-selection options do not form a supported, consistent request.\nNext action: check the source, selection mode and accompanying options, then request metadata again.",
    "SOURCE_NOT_FOUND": "Required source content could not be found or accessed.\nNext action: check the source and member paths, file availability and access permissions, then reopen the source.",
    "SOURCE_SELECTION_REQUIRED": "One exact source, scan or entry must be selected.\nNext action: choose an available source, scan or entry, then request metadata again.",
    "SOURCE_KIND_UNSUPPORTED": "This analysis path does not accept the selected source kind.\nNext action: choose a supported file-based source.",
    "SOURCE_IDENTITY_MISMATCH": "The requested or retained source or frame identity could not be confirmed.\nNext action: reload the intended source and metadata, then recompute the current analysis.",
    "INVALID_CANONICAL_VALUE": "The input or metadata does not satisfy the operation’s supported value format.\nNext action: check the source-selection values and metadata for malformed or unsupported values, then reload.",
    "METADATA_COLUMN_PROJECTION_UNSUPPORTED": "This source cannot provide the requested occurrence-aware metadata-column projection.\nNext action: remove the explicit projection or choose a source that supports it.",
    "METADATA_COLUMN_PROJECTION_INVALID": "A requested column name or occurrence is absent from the available metadata columns.\nNext action: select existing column names and occurrences, then reload metadata.",
    "METADATA_COLUMN_LIMIT_EXCEEDED": "At most 256 table columns, including the generated frame-index column.\nNext action: request fewer metadata columns or choose a source with a smaller table.",
    "METADATA_TABLE_LIMIT_EXCEEDED": "The canonical metadata-table payload must fit within 64 MiB.\nNext action: reduce the requested table or source payload, or choose a smaller source.",
    "SOURCE_REVISION_CHANGED": "A source or dependency no longer matches the file state recorded for this operation.\nNext action: let file changes finish, then reload metadata and repeat the analysis.",
    "METADATA_ROW_LIMIT_EXCEEDED": "At most 100,000 metadata rows.\nNext action: choose a source with fewer frames or rows.",
    "CANCELLED": "The operation ended with cancellation rather than a completed result.\nNext action: start the analysis again when ready.",
    "SCAN_PLOT_NONNUMERIC_COLUMN": "A requested plot column is absent, ambiguous, or lacks numeric data.\nNext action: choose a uniquely available numeric column from the current metadata table.",
    "METADATA_TABLE_REQUIRED": "Plotting requires a completed metadata table.\nNext action: load metadata successfully, then request the plot again.",
    "SCAN_PLOT_Y_REQUIRED": "No Y series could be selected for the plot.\nNext action: select an available numeric Y column or compute an ROI series.",
    "SCAN_PLOT_TRACE_LIMIT_EXCEEDED": "At most 16 requested or emitted plot traces.\nNext action: select fewer Y series and account for names that produce both metadata and ROI traces.",
    "SCAN_PLOT_COLUMN_NOT_FOUND": "A requested Y column is available in neither the metadata table nor the supplied ROI result.\nNext action: select a current available column or recompute the intended ROI series.",
    "SCAN_PLOT_LIMIT_EXCEEDED": "The canonical plot payload must fit within 64 MiB.\nNext action: plot fewer series or choose a source with fewer rows.",
    "P3_7_LIVE_FITTING_UNAVAILABLE": "Live fitting is unavailable in this analysis path.\nNext action: use an available fitting action; this live action remains disabled.",
    "P3_7_BATCH_DISPLAY_PROJECTION_UNAVAILABLE": "Batch fitting through this display-projection path is unavailable.\nNext action: use an available fitting action; this batch action remains disabled.",
    "P3_7_PHASE_TEXTURE_UNAVAILABLE": "Texture selection is unavailable in this phase-fitting path.\nNext action: continue with the available phase-fitting settings.",
    "P3_7_EXPORT_UNAVAILABLE": "This export action is unavailable in the current analysis path.\nNext action: continue inspecting the current result; this export action remains disabled.",
    "P3_7_ANALYSIS_TERMINAL_INVALID": "No valid terminal update is available for adoption.\nNext action: wait for the operation to finish or request it again; report the literal code if it repeats.",
    "P3_7_ANALYSIS_STALE": "The result no longer belongs to the current analysis request.\nNext action: request analysis again for the current source and settings.",
    "P3_7_ANALYSIS_REFUSED": "The outcome is not eligible for adoption as a completed result.\nNext action: review the original code and details, then retry a supported request.",
    "P3_7_GUI_RETENTION_LIMIT": "Admission requires a valid nonnegative integer byte charge and no more than 128 MiB of combined retained analysis data.\nNext action: reduce requested data and retry; report this code if a small valid request still refuses.",
    "P3_7_ANALYSIS_RESULT_IDENTITY_MISMATCH": "The returned result or its qualification does not match the current request.\nNext action: reload the current source and metadata, then request analysis again.",
    "ROI_RAW_UNAVAILABLE": "The selected full raw preview could not load.\nNext action: check source/raw accessibility and request preview again. No discarded exception detail is inferred.",
    "ROI_RAW_SHAPE_INVALID": "The preview is not one 2D detector image.\nNext action: select a source providing a 2D detector frame and request preview again.",
    "ROI_PREVIEW_LIMIT_EXCEEDED": "The whole-frame preview exceeds the existing 64 MiB canonical admission cap.\nNext action: select a smaller source frame; a smaller rectangle cannot lower the whole-frame charge.",
    "ROI_IDENTITY_MISMATCH": "ROI/table/source/labels or plotted series do not agree.\nNext action: reload the current table and recompute current ROI statistics; the failed comparison is not inferred.",
    "ROI_SIGNAL_COUNT_INVALID": "The existing reducer accepts 1–5 signal ROIs.\nNext action: keep one to five signal definitions, then Compute again.",
    "ROI_RAW_UNAVAILABLE_ALL": "Every completed raw frame was unavailable in the completed result.\nNext action: check raw access before recomputing; absent points are not covered zeros.",
    "ROI_INVALID_MASK_IGNORED": "Static-mask resolution was attempted and failed; that mask was not applied.\nNext action: supply a mask resolving to detector shape and recompute through the path that accepts it.",
    "ROI_RESULT_LIMIT_EXCEEDED": "The result exceeds the existing 64 MiB canonical admission cap.\nNext action: reduce requested frames or signal count; the cap is not a pixel-dimension limit.",
    # NEXT-1212-RSM-FITTING item 9: the region fit windows' refusals, each with its next step
    "PEAK_UNDERSAMPLED": "The peak is narrower than the fit can resolve: under a quarter of a bin along an axis.\nNext action: use finer measured sampling or a finer RSM grid, down to the instrument's resolution floor; or seed a FWHM under Advanced, which may change the solution.",
    "FIT_REGION_POINT_LIMIT": "A region fit takes at most 100,000 points.\nNext action: narrow the box to the size the status suggests, about its centre.",
    "FIT_REGION_EMPTY": "The box holds fewer than two bins along an axis, or no finite data.\nNext action: widen the box so that each axis spans at least two bins of recorded data.",
    "FIT_SLICE_INDEX_INVALID": "The slice index or coordinate lies outside the recorded axis.\nNext action: choose a slice index within the axis, or Start at Brightest spot.",
    "RECIPROCAL_TRANSFORM_REQUIRED": "The native fit ran. Widths in inverse angstroms and correlation lengths require a reciprocal metric.\nNext action: process the RSM with its UB matrix, or in Q, then fit again for xi and the widths in inverse angstroms.",
    "RECIPROCAL_TRANSFORM_INVALID": "The recorded UB matrix is not a usable reciprocal metric; the native fit still ran.\nNext action: check the lattice and orientation recorded with the RSM, reprocess it, then fit again.",
    # RSM-RANGES-FROM-VIEW-1229: a bright feature beside the peak is the usual cause, so the step leads with the box
    "FIT_EVALUATION_LIMIT": "The solver stopped at its evaluation limit before converging. No fitted values were adopted.\nNext action: narrow the box about the peak, leaving out bright features beside it; or seed the centre and FWHM under Advanced, or choose a simpler background, then fit again.",
    "FIT_CENTRE_AT_BOX_EDGE": "A component's fitted centre rests on the edge of the box, so the peak is not inside it and that component's values are not reliable.\nNext action: move the box onto the peak or widen it, then fit again.",
}


def diagnostic_words(code: str) -> str:
    """A known diagnostic code as its sentence and next action, for a status line; any other text unchanged
    (NEXT-1217-EIGER-SOURCES: the ROI Statistics window showed bare codes)."""
    return _GUIDANCE.get(code, code)


def next_step(code: str) -> str:
    """A known code's "Next action: ..." line, for a status that leads with the code (NEXT-1212-RSM-FITTING item 9);
    "" for any other code."""
    return next((line for line in _GUIDANCE.get(code, "").splitlines() if line.startswith("Next action:")), "")


def diagnostic_text(code: str, details: tuple[str, ...] = ()) -> str:
    """Keep every literal string first, then append guidance for exact known codes."""
    originals = (code, *details)
    guidance = tuple(f"{value}\n{_GUIDANCE[value]}" for value in dict.fromkeys(originals) if value in _GUIDANCE)
    return "\n".join(originals) + ("\n\nGuidance\n" + "\n\n".join(guidance) if guidance else "")
