# PsychoV30: maths review for SDR → HDR formation and Loupe

## Verdict and scope

**Borrow the coordinates and explicit constraints, not the complete tonemapper.** PsychoV30 offers useful adaptation-relative colour diagnostics, a clean fixed-Yf purity operation, and an exact *restricted* gamut projection. Its finite cone response and Mean-A2 bisector are rendering choices, not a demonstrated inverse of SDR mastering, a perceptually uniform appearance model, or an isolated set of damage controls. Our task is selective expansion while retaining grading, not compression of scene-linear radiance.

This is a source/algebra review, not a measured rendering comparison. No builds, image experiments, or preference validation were run. Proposed recipes below are labelled as proposals; their perceptual effectiveness remains untested.

**Reviewed source:** Carlos Lopez, MIT, RenoDX [`test30.hlsl`](https://github.com/clshortfuse/renodx/blob/main/src/shaders/tonemap/psychov/test30.hlsl), local snapshot `C:/tmp/psychov30.hlsl` (1,461 lines), plus [`color/rgb.hlsl`](https://github.com/clshortfuse/renodx/blob/main/src/shaders/color/rgb.hlsl) and [`math/sign.hlsl`](https://github.com/clshortfuse/renodx/blob/main/src/shaders/math/sign.hlsl). These upstream links are mutable, not pinned revisions. The parent review compared the user's pasted version with the snapshot: **matched on the highlight/shadow grades, purity, finite response, Mean-A2, the inspected start of YfCeilingSolve, and the public signature/defaults**. This is not a claim of a complete bytewise comparison of the remaining entrypoint or solver.

Project context: [model catalog](../MODEL_CATALOG.md), [observed v4 issues](../v4-issues-for-maths.md), and `halide-onnx-lib/ext/maths/docs/PATH_TO_WHITE.md`, `docs/v4/02_NEAR_WHITE_DOMINANT_PULL.md`, `05_SKY_PASTEL_PROTECT.md`, `08_CONSTRAINTS_TO_KEEP.md`. The issue numbers #26/#29 below are the requested skin/hue topics; the local maths docs do not establish their tracker status.

## 1. Pipeline and invariants

### 1.1 Transport, source boundary, and physiological coordinate

The shader accepts and returns **direct linear BT.709, D65**, including extended-range values. Selecting a BT.2020 target does **not** change the output representation. Our BT.2020 working pixels therefore need a basis conversion before/after this shader, or an equivalent direct BT.2020→XYZ→LMS implementation. Never feed PQ, gamma-coded SDR, or BT.2020 triplets directly to its BT.709 matrix.

Let `M` be the Stockman/CVRL two-degree XYZ→LMS fit, `B709` the BT.709→XYZ matrix, and `E` exposure. Without source-boundary modification:

\[
\ell=M B_{709}(E x),\qquad
Y_f(\ell)=c_L L+c_M M_c,
\quad(c_L,c_M)=(0.68990272,0.34832189).
\]

Here `M_c` denotes the M-cone value, not the matrix. The fit is

\[
M=\begin{pmatrix}
.2670502843&.8471990148&-.0347041661\\
-.3870688241&1.1654299359&.1030228670\\
.0267277940&-.0272913167&.5333267258
\end{pmatrix}.
\]

**Yf is linear physiological luminosity, not perceptual lightness and not exactly CIE XYZ Y.** Its raw D65-white value is not defined to equal one by these constants. Preserve that distinction when translating thresholds or claiming luminance/budget preservation.

The default source boundary is BT.709 (`source_boundary=1`; 0=NONE, 2=BT.2020, 3=AP1). It is a **lower-bound operation, not a [0,1] clamp**. Nonnegative source RGB passes unchanged. Otherwise, with positive normalized source-Yf weights `w`, it forms

\[
b=w^T\max(x,0),\quad v=x-b\mathbf1,\quad
\lambda=\min\left(1,\min_{v_i<-\epsilon}\frac{b}{-v_i}\right),
\]

then rescales `b1+λv` to Yf=`b·Yf(D65)`. Thus it preserves a *positive-part surrogate*, not the original signed Yf. All-finite, all-nonpositive RGB returns black. NONE instead retains signed transport. A default BT.709 boundary would wrongly suppress legitimate wide-gamut content represented by negative BT.709 channels. Use the actual source-domain policy, not the target-gamut switch, to decide this stage. [Shader 514–541, 1279–1352.]

### 1.2 Scalar grades, adaptation, and purity

The scalar grades below precede cone response. For positive LMS they uniformly scale LMS, preserving cone ratios and chromaticity. For signed LMS the grade is evaluated on `abs(LMS)` and signs are restored afterward; this is not grading the original signed Yf.

Let input/output LMS anchors be `a,b`, `q_i=ℓ_i/a_i`, and

\[
r=\frac{Y_f(\ell)}{Y_f(a)},\qquad
\delta=\frac{\text{purity_scale}}{\text{contrast}}.
\]

Purity returns

\[
q'=r\mathbf1+\delta(q-r\mathbf1),\qquad \ell'=a\odot q'.
\]

Consequently **Yf(ℓ′)=Yf(ℓ)**, exactly in real arithmetic. `δ=0` selects the adapting neutral at that Yf; `δ=1` is identity; `δ>1` extrapolates away from it. The A2 opponent vector scales by δ, so its direction is preserved for δ>0; at δ=0 direction is undefined. This does not establish preservation of Oklab hue or perceived hue. Nor does it guarantee RGB gamut membership. [687–700, 1358–1383.]

### 1.3 Finite per-cone response G

Let `w` be D65 LMS for RGB=(1,1,1), `P_i=peak_value·w_i`, and

\[
p=\text{contrast}\;\text{cone_response_exponent},\quad
k_i=(b_i/P_i)^h,\quad \beta_i=\frac{ph}{1-k_i},
\]
\[
e_i=\frac{k_i}{k_i+(1-k_i)(q'_i)^{-\beta_i}},\qquad
u_i=e_i^{1/h},\qquad G_i=P_i u_i.
\]

The common cone power is **fused into β**, not applied once here and again elsewhere. For `q′>0`, `p>0`, `h>0`, and `0<b_i<P_i`:

- `G_i(1)=b_i`: the finite response maps the input anchor to the output anchor.
- `G_i→0` as `q′_i→0+`; `G_i→P_i` as `q′_i→∞`.
- It is smooth and strictly increasing per cone:
  \[
  \frac{d\log G_i}{d\log q'_i}=\frac{p(1-e_i)}{1-k_i}>0,
  \quad\text{equal to }p\text{ at }q'_i=1.
  \]
- It is not generally hue-, Yf-, or cone-ratio-preserving. Unequal cone loads approach their ceilings at different rates. For neutral output anchors and a uniformly growing positive input, the endpoint is D65 peak white.

`h=1` is a **regular rational-response case**, not “compression off”: the code simply skips the outer power and uses `k=b/P`. Even all nominal controls at one do not make the complete shader identity. The anchor mapping is exact only before any projection that has to move an infeasible output anchor; exposure also means the corresponding *unexposed* input is `anchor_in/E`. [559–605, 764–789.]

### 1.4 Mean-A2: an angular compromise, not hue hold

For any normalized cone vector `v`, define

\[
D=v_L-v_M,\quad C=v_L+v_M+v_S,\quad T=2v_S-v_L-v_M,
\]
\[
X=D/\sqrt2,\quad C_0=C/\sqrt3,\quad Z=T/\sqrt6,
\quad \rho^2=X^2+Z^2=(3D^2+T^2)/6.
\]

Compute source opponent vector `v_s=(X,Z)` from **post-purity q′**, and response vector `v_r` from **peak-relative u**. When both are nonzero and not antipodal:

\[
\widehat m=\frac{v_s/\|v_s\|+v_r/\|v_r\|}
 {\|v_s/\|v_s\|+v_r/\|v_r\|\|},\qquad
v_{\rm authored}=\rho_r\widehat m.
\]

The shader retains response `C` and `ρ`, replacing only direction. This is the exact minor-arc bisector in this Euclidean cone-opponent geometry. It halves the source-to-response angular deviation **in those coordinates**, rather than preserving the source direction. Source and response normalization frames differ; with chromatic output anchors, interpreting their angle average as a common perceptual hue is particularly questionable.

Let `αL=cL·wL/Yf(w)`, `αM=cM·wM/Yf(w)`, so αL+αM=1. Then

\[
A=\frac{Y_f(\ell)}{peak\,Y_f(w)}
 =\frac{2C+3(\alpha_L-\alpha_M)D-T}{6}.
\]

**Holding C and ρ while rotating D,T does not hold Yf.** The code separately saves `A_response=αL·uL+αM·uM` for the next stage's ceiling. Near neutrality it retains the response direction instead: either radius ≤10⁻⁶ skips the mean. Nearly antipodal sums also skip it. At a neutral source there is no meaningful source hue to preserve. These branch thresholds and the antipodal ambiguity preclude an unconditional smoothness claim. [797–839.]

### 1.5 Exact fixed-direction RGB-cube/Yf projection

Let `(D0,Cd,T0)` be the authored coordinate, `R=3D0²+T0²`, and `K=3(αL−αM)D0−T0`. Keep the authored direction by writing `(D,T)=s(D0,T0)`, `s≥0`. In the target RGB basis,

\[
RGB=A\mathbf1+s\,v,\qquad
A=(2C+sK)/6,
\]

where `v=D0·d_RGB+T0·t_RGB` has zero physiological Yf. For example the LMS basis vectors converted to the selected target are

\[
d_{LMS}=(\alpha_Mw_L,-\alpha_Lw_M,-\tfrac12(\alpha_L-\alpha_M)w_S),
\quad t_{LMS}=(0,0,\tfrac12w_S).
\]

Writing `n=−min(v)` and `pR=max(v)`, the complete feasible set is

\[
s\ge0,\qquad sn\le A\le1-sp_R,\qquad0\le A\le A_{response}.
\]

This is a triangle or quadrilateral in `(C,s)`. Its `(A,s)` vertices are `(0,0)`, `(A_response,0)`, plus:

- if `A_response(n+pR)≤n`: `(A_response,A_response/n)` (triangle);
- otherwise `(A_response,(1−A_response)/pR)` and `(n/(n+pR),1/(n+pR))` (quadrilateral).

Convert vertices using `C=3A−sK/2`. The solver returns the desired point if feasible; otherwise it projects `(Cd,1)` onto each edge and chooses minimum

\[
6d^2=2(C-C_d)^2+R(s-1)^2.
\]

For edge `v0+t e`, `t=clamp(((Cd,1)−v0)^T diag(2,R)e/(e^T diag(2,R)e),0,1)`. This is the exact nearest point in the **fixed-direction model**, not the globally nearest RGB-cube colour over all hues. [841–980.]

Properties and limits:

- Full-strength projection enforces the normalized target cube and the **post-G Yf ceiling**, subject to floating-point tolerances (the early return accepts RGB within 10⁻⁶ of the cube).
- It preserves the authored A2 direction while `s>0`; **not original hue, C, radius, exact Yf, or the frame brightness budget**. Yf can move either way relative to the authored point, but cannot exceed the saved ceiling.
- There is **no constraint s≤1**. Nearest-point projection can trade a C change against increased radius. “Gamut compression” is not a guarantee of desaturation.
- `gamut_compression=g` interpolates desired and solved coordinates. For `0≤g≤1`, direction remains fixed and distance travelled is `g·d`; only full strength guarantees containment. Outside that range even those guarantees disappear.
- For a fixed nondegenerate model, convex projection is continuous and piecewise smooth, with derivative changes at active-edge transitions. The whole pipeline additionally has moving directions, near-neutral branches and a signed-path switch; this is not a global continuity/monotonicity proof.

### 1.6 Signed fallback

If any post-purity cone ratio is ≤0, the implementation switches algorithms. It uses `b·sign(q′)|q′|^p`, builds an A2 bisector **in the input-anchor frame**, retains response Yf during that direction construction, then applies an odd scalar finite endpoint to Yf. At positive target Yf, analytic intersections with all target RGB planes give radial support. A weighted MacLeod–Boynton BT.709 source-triangle continuation supplies a soft radial compression curve. Nonpositive target Yf moves toward black as compression reaches one. [1003–1276, 1402–1417.]

This is an engineering continuation, not the positive-path finite per-cone formula evaluated on signed inputs. In particular **continuity across an individual cone crossing zero is not established by these equations**: per-cone finite compression on one side and sign-power plus scalar-Yf compression on the other generally author different directions/ratios. The fallback still uses a BT.709 source triangle even with a different public source-boundary selection. For bounded SDR-derived positive cones it is better treated as a flagged exceptional domain, not an attractive damage-generation mode.

## 2. Controls: what moves, and safe domains

| Control | Actual effect and coupling | Well-behaved domain / caution |
|---|---|---|
| `contrast` | Raises local anchor log-slope through p, while dividing pre-response purity by contrast. Changes shadow/highlight separation and colour response. | Finite and >0. Zero divides by zero. Not an isolated contrast knob. |
| `cone_response_exponent` | Multiplies p without the reciprocal purity compensation; changes contrast **and** local opponent gain. | Finite and >0. Zero destroys the intended black-to-peak response; negative reverses it. |
| `purity_scale` | Changes δ at fixed pre-G Yf; subsequent G, bisector and projection can also change lightness and hue. | δ≥0. For positive q and r, strict positive-path bound is δ < min over q_i<r of `r/(r−q_i)`; δ∈[0,1] is safe for positive q. This is not an RGB-gamut bound. |
| `highlights=H` | Scalar boost above adaptation for H>1; suppression for H<1, ramping toward the fixed raw-Yf reference 1. | Identity H=1 is safest. Requires 0<a=Yf(anchor_in)<1 for its intended ramp. Compression can lose input-order monotonicity in the transition; see below. |
| `shadows=S` | S>1 lifts below adaptation; S<1 initially suppresses. Strength depends on **a²**, not only relative exposure. | S=1 is safe identity. `1<S<2` is a candidate lift range, not a whole-pipeline guarantee. S<1 is not globally safe crush; S≥2 has a floor/divergence problem. |
| `compression=h` | Changes finite-response shape around the same anchor, slope p and peak; also changes fallback compression. | Manual h>0 with 0<b_i/P_i<1. h=1 is regular, not off. h=0 selects auto. No universal linear “more compression” or JND interpretation. |
| `exposure=E` | Multiplies signal before the boundary and grades, not the anchors; shifts placement relative to all knees. Nonlinear cone response then changes colour too. | Finite E>0 for the intended use. Simultaneously scaling signal and input anchor cancels q, but does not generally cancel the absolute scalar-grade conventions. |
| `anchor_in=a` | Defines adapted neutral, relative level and grade thresholds. Chromatic change changes measured hue/purity, not just brightness. | All LMS components positive, Yf(a)>0. Must be a meaningful common reference, not estimated independently from each candidate. |
| `anchor_out=b` | Sets response value at q′=1 and each cone's headroom; can intentionally recolour the background. | 0<b_i<P_i, with margin; anchor must also lie in target cube if final exact mapping is required. |
| `gamut_compression=g` | Strength of the joint radial/C projection; can alter Yf and even increase radius. | [0,1], with g=1 for containment. Not isolated saturation damage. |

The compensation `δ=purity_scale/contrast` is **local, not exact saturation invariance**. Near the adaptation point with neutral output anchor and no active projection, opponent gain is proportional to `pδ=purity_scale·cone_response_exponent`. Far from the anchor, G's channel-dependent slopes and direction averaging break this cancellation. One can hold p fixed while changing contrast and exponent reciprocally, yet still change δ; the controls are not independent perceptual axes.

Auto compression uses

\[
h=\max\left(\frac{1.85}{\log_{10}(Y_{peak,neutral}/Y_f(b))},1\right),
\quad Y_{peak,neutral}=peak\,Y_f(a)/\max(RGB_{target}(a)).
\]

It requires positive headroom; equality makes the logarithm denominator zero. The 3.7-log-unit reference split into equal halves is a rendering heuristic from cited simultaneous-range work, not a calibrated model of our display or the user's observer.

### Exact scalar grades and important failure cases

Define `Q(t)=6t⁵−15t⁴+10t³` on clamped t∈[0,1], `r=x/a`, where x is raw positive Yf and a is raw anchor Yf.

**Highlights:** `t=Q(clamp(log2(r)/log2(1/a),0,1))` for x>a, else zero.

\[
H_H(x)=\begin{cases}
x[1+t(r^{H-1}-1)]&H>1,\\
x/[1+t(r^{1-H}-1)]&H\le1.
\end{cases}
\]

At full gate this is `a·r^H`. It is pointwise ordered with H for r>1, and H>1 is increasing with x under 0<a<1. But for H<1, set `z=r^(1−H)`, `B=1+t(z−1)`; its log-slope is

\[
1-\frac{(dt/d\log r)(z-1)+t(1-H)z}{B}.
\]

The transition term can make this negative even when the fully gated slope H is positive. H<0 explicitly reverses the fully gated curve. A claimed universally safe H interval below one would need an anchor- and signal-domain derivative bound.

**Shadows:** `t=Q(clamp(−log2(r)/4,0,1))` (t=1 below a/16).

\[
S_S(x)=\begin{cases}
x+t[a^3r^{2-S}-a^2x]&S>1,\\
x+t[a^2x-a^3r^S]&S\le1.
\end{cases}
\]

For S<1 in the fully gated region, `S_S(x)/a=(1+a²)r−a²r^S`, which becomes **negative** when

\[
r<\left(\frac{a^2}{1+a^2}\right)^{1/(1-S)}.
\]

The entrypoint subsequently calls `CopySign`, which restores the original sign to the **absolute magnitude**. Thus a negative grade can fold back into positive brightness rather than remain a meaningful crush. This is an algebraic failure mode, not an observed image result. S=2 tends to a³ at black; S>2 diverges as x→0. At exact zero, enabling grades with source-boundary NONE also permits `graded_yf_out/graded_yf = 0/0` or worse; the normal source-boundary black early return avoids that case. Highlights are applied first, then shadows. Smooth quintic gates do not cure these domain or monotonicity problems.

## 3. Loupe: useful features and controlled damage

### 3.1 Anchor policy for display-referred SDR

**Do not interpret SDR RGB as recovered scene radiance or its frame mean as physical retinal adaptation.** A known D65 display reference is a defensible baseline. Choose a documented reference level B (e.g. 0.18 in our `1=203 nit` working convention), and use `a=B·Stockman(D65)`. Keep it fixed across all candidate renders of the same shot.

ShotWhite can supply a **scene-relative neutral chromaticity**, not a drop-in LMS vector or an automatically correct adaptation luminance. The existing implementation returns **unit-CIE-Y CAT16 LMS**, confidence, and separate `Yw`; its held state is log-domain and shot-stable. Convert its returned white through CAT16 inverse→XYZ→Stockman first:

\[
W_{XYZ}=M_{CAT16}^{-1}W_{CAT16},\quad Y(W_{XYZ})=1,
\qquad a=B\,M W_{XYZ}.
\]

Do not feed CAT16 values to Stockman component division. Do not infer B from the magnitude of unit-Y white. `B=Yw` would make the bright-white statistic the response pivot, not an adapting midlevel; it can also put the highlight-grade anchor at/above its raw-Yf reference and invalidate that ramp.

**Proposed critic policy:** retain both D65-relative and ShotWhite-relative features, with ShotWhite confidence as a feature/weight. A dominant cast must not disappear from Loupe just because the candidate estimated its own matching white. Derive masks/white from the source, hold across candidates, and preserve existing cut/flash/fallback handling. Existing PTW uses confidence-weighted *partial CAT16 adaptation* (`D≈0.798c`); plain Stockman division by the full ShotWhite chromaticity is not the same transform. For PTW-aligned diagnostics, apply its existing adaptation to XYZ first and then measure against D65; label this separately from full scene-relative normalization.

An **output anchor is unnecessary for raw q/A2 feature extraction**. To compare source and output, use corresponding frozen references: same neutral chromaticity if grading should be retained, with B_out set by the intended baseline tone mapping of B_in, not by the candidate being scored. For an optional full-PsychoV experiment, neutral anchors `B_in=B_out=0.18` are an interpretable starting pivot in our common units, not a calibration. A chromatic input anchor and D65 output anchor intentionally white-balance the image; that is not automatically desired in film material. Output per-cone anchors must remain strictly below P.

### 3.2 Feature recipes

Use matched pixels and source-derived semantic/confidence masks. For each image/reference anchor, compute q, r, `(X,Z)`, `ρ` above, and

\[
\theta=\operatorname{atan2}(Z,X),\qquad
\chi=\rho/\max(r,\epsilon_r).
\]

Unlike raw ρ, **χ removes uniform positive intensity scaling**. Under the isolated fixed-Yf purity operator, χ′=δχ. Choose the dark floor and chromatic thresholds from noise/visibility calibration, and record excluded counts rather than treating undefined hue as zero error.

| Feature | Concrete statistic | Interpretation / guard |
|---|---|---|
| Near-neutral tint | Masked median/p95 of χ; also signed `(X,Z)/max(r,ε)` differences from source/accepted baseline | Tint relative to frozen adapted white. Raw ρ alone confounds tint with brightness. Keep D65 and scene-relative versions; don't penalize intentional warm lighting blindly. |
| Skin hue drift | `Δθ=atan2(Xs·Zo−Zs·Xo, Xs·Xo+Zs·Zo)` | Face/skin intersection; chromatic source+baseline mask; report lost/new chromatic counts. A2 degrees are not perceptual hue degrees or a universal skin line. |
| Skin/purity growth | `log((χout+εχ)/(χref+εχ))`, positive-tail and signed statistics | Separate excess colourfulness from hue rotation. Source cap alone cannot identify skin already overcooked in SDR. |
| Near-neutral colour error | Norm of the signed normalized-vector difference, rather than Δθ | Avoids arbitrarily huge hue errors near zero chroma. |
| Yf placement | `log2((Yf_out+εY)/(Yf_expected+εY))`, stratified by source dark/mid/highlight bands | Relative luminosity proxy, not perceptual lightness. `expected` is intended baseline expansion, not necessarily SDR identity. Retain CIE-Y/nit black-floor, diffuse-white and budget features. |
| Gamut stress | Exact projection distance `d=sqrt([2ΔC²+RΔs²]/6)`; ΔYf; active boundary; affected fraction | Evaluate actual pre-budget formation output in fixed peak-relative D65 coordinates. Set ceiling to that candidate's own A so no arbitrary extra G is inserted. Also log ordinary channel violations. A pure in-cube pixel has zero cube stress even if it looks over-saturated. |

For a faithful PsychoV diagnostic, distinguish **cube-only stress** from the extra Yf-ceiling correction caused by Mean-A2: its desired point may be inside the cube but above `A_response`. Distance also depends on the chosen peak and cone normalization; freeze them across comparisons. BT.2020 containment does not prove a particular display can render the colour, nor does projection distance replace the frame brightness-budget residual.

Aggregate per region and shot, not just frame mean; retain severe-tail counts, darkness and confidence. Add these as competing features to existing ICtCp/ΔE_ITP diagnostics. Keep them only if title-held-out hard-pick performance improves; the catalog's queued feature idea is not evidence that it already does.

### 3.3 Are the shader controls good graded damage generators?

**Not as an unmodified bundle.** Isolated purity before G is an excellent algebraically graded axis. Full `purity_scale`, contrast, h, exposure and gamut compression are coupled colour/lightness transforms. Highlights can reverse input ordering in its transition; shadows below one have the explicit fold-back above. A scalar parameter ladder is not automatically a perceptual severity ladder, and neither A2 radius nor angle is measured in JNDs.

**Proposed isolated recipes**, operating on a fixed clean render and a frozen anchor/mask:

1. **Oversaturation:** `q_t=r1+exp(t m)(q−r1)`, t≥0 and mask m∈[0,1]. This preserves Yf and A2 direction, with exact monotone `χ_t=exp(tm)χ`. Bound the entire ladder before any cone or RGB boundary is crossed; otherwise projection introduces a second defect. For neutral white-tint damage, add a chosen opponent vector and reconstruct at fixed r instead of multiplying an almost-zero radius.
2. **Hue damage:** hold r and ρ, rotate θ by `m·Δθ`. Reconstruct with `D=√2ρ cosθ`, `T=√6ρ sinθ`, `α_i=c_i a_i/Yf(a)`:
   \[
   q_M=r-\alpha_LD,\quad q_L=r+\alpha_MD,\quad
   q_S=r+T/2-(\alpha_L-\alpha_M)D/2.
   \]
   ±2/5/10 A2 degrees can be candidate ladders, **not asserted JNDs**. Use source-relative skin changes, not a fixed universal skin-hue target.
3. **Crush / shadow lift:** for x=Yf and a chosen scalar pivot a, use `fλ(x)=a(x/a)^(1+λ)` below a for crush, or exponent `1/(1+λ)` for lift; identity above a, λ≥0. Both preserve black and are ordered, increasing scalar maps. Apply `ℓ′=ℓ fλ(x)/x`: chromaticity, A2 direction and χ stay fixed for x>0. For explicit black-floor lift, use `fλ(x)=λb+(1−λb/a)x` below a, identity above, with `0≤λb<a`; define exact black as the neutral at the new floor. These continuous piecewise maps have slope kinks, unlike a validated smooth camera response; their purpose is controlled offline damage.
4. **Highlight compression:** identity for x≤a; for r=x/a>1 use
   \[
   f_\lambda(x)=a\left[1+\frac{\log(1+\lambda(r-1))}{\lambda}\right],
   \quad \lambda\ge0,
   \]
   with the λ=0 limit x. It joins with slope one, remains increasing in x, and decreases pointwise as λ increases. Scale LMS uniformly. This produces monotone highlight compression, not a finite peak or hard clipping; clipping needs its own labelled generator.

Mask blends and gamut constraints must preserve the intended ordering; a spatially selective lift is not a global luminance-order guarantee across different masks. Fixed-Yf colour damage can still change perceived brightness and CIE Y: “isolated” here describes the stated coordinates, not human appearance.

**JND-like calibration:** measure each final decoded HDR pair under a fixed display/reference convention using existing ΔE_ITP/other named defect measures; choose t or λ to reach selected regional quantiles of that measured distance. Fit a psychometric detectability/preference curve from held-out human pairs before naming steps “JND”. A2 values alone cannot supply thresholds. Match masks and severity ladders across damage classes, retain near-boundary failures rather than silently clipping, and include more than one generator family so Loupe does not learn a single shader's fingerprints. A synthetic perturbation is not necessarily disliked if the starting render already has the opposite defect.

## 4. Implications for v4.0.1 skin (#26) and hue (#29)

### Skin cooking: a source-relative constraint is more useful than G

[INFERENCE / proposal] Diagnose orange rotation and excessive purity separately with `(Δθ, log χout/χsource)` in actual faces. A hue-sector request dip is not a delivered-colour cap. Use a smooth semantic skin confidence and a bound such as

\[
\chi_{out}\le g_{skin}\chi_{source}+\epsilon_\chi,
\qquad |\Delta\theta|\le\theta_{skin}
\]

where gains/tolerances come from the user's accepted examples, not observer-model folklore. Already-hot SDR requires an explicitly preference-supported reduction (`g_skin<1`) or a scene-specific target; source preservation alone cannot repair it. Do not push every complexion/illuminant toward one “skin line”.

The fixed-Yf purity operation is a principled way to separate opponent amplitude from its own luminosity coordinate. **It cannot silently replace our fixed-CIE-Y formation plane.** For our chain, retain exact existing photometric tone/budget constraints and use the cone metric to *measure or bound* the result. One compatible radial construction is

\[
y=Y(x),\quad Y(w)=1,\qquad x_\lambda=yw+\lambda(x-yw).
\]

It preserves CIE Y and, when the cone anchor is proportional to w, preserves A2 direction because the neutral has equal q components. It need not preserve Yf; evaluate χ on the result and solve a bounded λ for the desired cap. Recompute actual gamut pressure/allocation for any changed direction or gain. Preserve source shadow taper, near-white PTW and the sky/pastel veto; global neutral pulling would risk recreating washed skies or low-sun colour loss.

### Hue stability: the bisector is not the desired invariant

The Mean-A2 bisector halves G-induced angle displacement; it does not eliminate it. Introducing G to our expansion chain and then half-correcting its hue movement is not a principled fix for renderer-added hue drift. More useful constraints are:

- Hold source/approved A2 direction, or bound angular drift, **after delivered gain and budget allocation**, not only before an inherited hue LUT.
- Also inspect fixed diagnostic Oklab/ICtCp differences: A2 hue hold and perceived hue stability are not equivalent. Near neutral use vectors, never angle alone.
- Separate intentional pre-gain LUT rotation from the final-output error. Compare source, current formation, no-hold at the stored request, and unit-request on the held direction; those are different controls. A rotated direction changes allocation pressure, so a frozen-gain correction does not certify the final result.

### Gamut projection: useful model, wrong default objective for our chain

The exact polygon construction is a strong reference for explicit fixed-direction gamut feasibility and Loupe stress. But PsychoV minimizes cone-Euclidean displacement by allowing Yf/lightness and radius to move. Our formation already has a chosen tone and a frame budget. Prefer a **fixed required-luminance radial support constraint** when compatible with our current plane, rather than importing the C/Yf trade-off and then letting a later budget undo it. If changing the hue plane, solve the resulting device constraints in that plane and re-establish current tone, gamut and budget invariants; do not assume the D65-Yf polygon proves them.

No product adoption follows from this review. A cone-coordinate fix needs a useful normal-view skin/hue example and blinded preference evidence, not only smaller angles or magnified differences. Keep the accepted look≈1.25, deeper v4 shadows, scene-white handling, paler skies and JD4 detail as constraints. The current maths is display-referred **expansion**; finite per-cone compression is neither a recovery of lost SDR highlights nor a replacement for content-aware expansion.

## 5. Risks and numerical caveats

- **Observer model:** the Stockman/CVRL fit represents an average two-degree cone observer. A2 is an orthonormal algebraic opponent plane, not a uniform discrimination space. It lacks calibrated retinal illuminance, rod participation, surround, spatial/temporal adaptation, individual lens/macular variation, and perceptual hue nonlinearities. Physiological provenance does not validate the authored bisector or Euclidean projection as optimal perception.
- **Domain:** anchors must be positive; `b/P` must lie strictly between zero and one. Near unity, `1−k` suffers cancellation and β explodes. Near zero or extreme h, k can underflow; a rational expression that handles overflowing `q^−β` still has 0/0/NaN failure modes. Very small h is not the auto branch unless exactly zero. Use explicit domain validation in any future port, not undocumented colour fallback.
- **Undefined coordinates:** log/ratio features need a documented dark floor; hue is undefined near neutral; antipodal bisectors are undefined. Finite signed values do not guarantee nonzero denominators in the fallback. Source-boundary NONE exposes black/grade corner cases hidden by the usual early return.
- **Continuity:** smooth positive G does not prove smooth complete rendering. Neutral thresholds, fallback switching, source-boundary choices, active gamut faces and potentially invalid scalar grades need separate treatment. Per-cone monotonicity does not prove final luminance, hue or parameter monotonicity.
- **Transport/target:** target mode 0 is BT.709; every nonzero mode is BT.2020. Returned BT.709 channels may legitimately be negative for contained BT.2020 output. RGB cube containment is not a guarantee about real display gamut, chroma subsampling/encode overshoot, or frame APL. The source-boundary policy is independent.
- **Unused API positions:** `bleaching_intensity`, `clip_point`, `hue_restore`, `encoded_response_power`, `white_curve_mode`, and `adaptive_normalization` are compatibility placeholders in this version. They do not provide functioning extra protection or damage axes.
- **Validation boundary:** no numerical sweep, image test or human study was performed for this report. Formula-derived guarantees are restricted to their stated domains; suggested calibration/acceptance work is not an exercised result.

## Prioritised recommendations

1. **Loupe first:** add fixed-anchor q/A2 direction and intensity-normalized purity diagnostics alongside current photometric/ICtCp features. Freeze source white/masks across candidates; keep both D65 and confidence-aware scene-relative readings. Select features by held-out hard picks.
2. **Do not use the full shader controls as severity labels.** Use isolated fixed-Yf purity/rotation and monotone scalar lightness generators, with explicit gamut limits and measured severity. In particular, do not adopt the current shadows<1 grade as a crush generator.
3. **For skin, constrain delivered source-relative purity and renderer-added hue error**, with semantic confidence and preference-derived allowance. Diagnose pre-existing hot SDR separately. Preserve CIE-Y tone/budget rather than silently substituting Yf.
4. **Use exact projection as a reference/stress feature**, distinguishing cube violations from the Mean-A2 Yf-ceiling correction. For formation, prefer a fixed-required-luminance radial constraint compatible with the existing allocator.
5. **Keep Mean-A2 and finite G research-only for this chain.** They introduce coupled changes and compression we have not asked for. Demand a normal-view preference win, preservation of accepted v4 behaviour, and only then consider implementation; no whole-tonemapper swap is justified here.
