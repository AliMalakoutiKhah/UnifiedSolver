# RESULTS -- vortex-induced vibration, Re = 100

Spring-mounted cylinder, cross-flow (1-DOF) response. Built on the three FSI
gates in `femlib/physics/fsi.py` and the shedding prerequisite in
`femlib/verification/shedding.py`.

**Status: the mechanism is demonstrated, the amplitude is not yet quotable.**
Five of six sweep points are complete and show textbook lock-in — an amplitude
peak, frequency capture and drag amplification all agreeing. The peak point is
not converged and the domain is the benchmark channel rather than the open
domain the published data uses, so a quantitative comparison has not been earned;
§7 says exactly what would earn it.

---

## 1. Configuration

| | |
|---|---|
| geometry | Schäfer–Turek channel, D = 0.1 in H = 0.41 (24% blockage) |
| Re | 100 (mean inflow, cylinder diameter) |
| mass ratio m\* | 10 |
| damping ratio zeta | 0.01 |
| mesh | h = 0.03, P2/P1, 15,030 dof |
| time | BDF2, 60 steps per shedding period, `tau_scale = 0` |
| coupling | strong (Aitken dynamic relaxation) |

---

## 2. Lock-in is at U_r = 1/St, and St must be MEASURED

The textbook "lock-in near U_r = 5–6" presumes St ≈ 0.2 — the *unconfined*
cylinder. This geometry's 24% blockage raises St to the **0.2794 measured on
this mesh**, so lock-in sits at

    U_r = 1/St = 3.58

A first sweep centred on U_r = 5.5 put every point above the band
(`f_shed/f_n = 1.54` at U_r = 5.5) and produced a small beating response — which
reads as "weak coupling" or "mesh too coarse", both of which invite expensive and
useless investigation. Nothing errors. The sweep now derives its band from the
measured Strouhal number and prints `f_shed/f_n` per point.

---

## 3. The lock-in point, and the coupling cross-check

At U_r = 3.6 (`f_shed/f_n = 1.006`), warm-started from a saturated fixed-cylinder
wake and run 14 periods to amplitude saturation (period-on-period ratio 1.009):

| scheme | A/D | f/f_n | fluid solves/step | wall time |
|---|---|---|---|---|
| **Aitken (strong)** | **0.15906** | **0.9726** | 3.7 | 5072 s |
| explicit (loose) | 0.15055 | 0.9728 | 1.0 | 1073 s |
| difference | **−5.35%** | 0.0002 | | 4.7× faster |

**`f/f_n = 0.973` is lock-in**: the response frequency has been pulled to within
2.7% of the structural natural frequency. C_L *falls* from 1.23 to 0.89 as the
amplitude grows — the cylinder extracting energy from the wake, which is the
physical signature.

### Stability is not accuracy

GATE 3 proved loose coupling is unconditionally unstable only for m\* < 1
(amplification `m_a/lhs` matched to 2e-16). At m\* = 10 it is comfortably stable,
and it ran to a clean limit cycle with no sign of trouble — so it was tempting to
take the 4.7× speedup on that argument alone.

It reports **A/D 5.35% low**. The one-step lag between fluid force and structural
position acts as an artificial energy sink, and it lands squarely on the
amplitude — the one quantity a response curve is made of. The frequency is
essentially unaffected (0.02%), so a run judged on "did it lock in?" would look
perfect while the whole curve sat 5% low.

The sweep therefore runs its first point **both ways** and compares before
trusting the cheap scheme. The check rejected explicit at a 2% threshold and the
sweep fell back to Aitken automatically. A stability argument answers a different
question than the one being reported.

---

## 4. The response curve

Five of six points, warm-started from the shared saturated wake, 14 periods each,
strong (Aitken) coupling:

| U_r | f_shed/f_n | A/D | f/f_n | St_resp | C_L pp | C_D | saturated? |
|---|---|---|---|---|---|---|---|
| 2.5 | 0.70 | 0.0200 | 0.710 | 0.2838 | 1.79 | 3.04 | beating, no |
| 3.0 | 0.84 | **0.2392** | 0.937 | 0.3124 | **3.66** | **3.53** | **no — still growing** |
| 3.6 | 1.01 | 0.1591 | 0.973 | 0.2702 | 0.89 | 3.15 | yes (ratio 1.009) |
| 4.0 | 1.12 | 0.0684 | 1.153 | 0.2881 | 0.76 | 2.99 | beating |
| 4.5 | 1.26 | 0.0394 | 1.231 | 0.2735 | 0.93 | 3.00 | beating |

Fixed cylinder on the same mesh, for reference: St = 0.2794, C_L pp = 1.396,
C_D = 3.03.

The curve has the expected shape: a sharp amplitude peak with rapid fall-off on
both sides, an order of magnitude between peak and the off-resonance wings.

### Three independent signatures agree

**Amplitude.** A/D peaks at 0.239 and falls to 0.020–0.039 in the wings — a
factor of 6–12.

**Frequency capture.** `f/f_n` runs 0.710, 0.937, 0.973, 1.153, 1.231 and crosses
1.0 in the peak region. The response frequency is pulled toward the structural
natural frequency near resonance and released outside it, which is what "lock-in"
names. It is measured from the displacement history, independently of the
amplitude.

**Mean drag amplification.** C_D rises to 3.53 at the peak from 3.03 fixed
(**+17%**) and returns to 2.99–3.00 in the wings. A transversely oscillating
cylinder presents a larger effective frontal area and sheds stronger vortices, so
drag amplification tracking the amplitude peak is a standard VIV signature — and
it was not a quantity the sweep was designed around, so its agreement is
corroboration rather than construction.

**The response peak lies below U_r = 1/St.** At U_r = 3.0, nominally *outside*
the band, A/D is half again the value at U_r = 3.6. `U_r = 1/St` locates lock-in
using the FIXED-cylinder shedding frequency, but once the body moves the shedding
frequency shifts to follow it (St_resp = 0.312 at U_r = 3.0 against 0.279 fixed).
So `1/St` is the right place to CENTRE a sweep and the wrong place to expect the
maximum.

**C_L grows with the motion — 3.66 against 1.40 fixed, a factor of 2.6.** This is
the energy-transfer mechanism of lock-in rather than an artefact: a cylinder
oscillating near resonance does more work on the fluid, and the lift force grows
even as its phase relative to the displacement shifts.

**U_r = 3.0 is a LOWER BOUND, not a converged amplitude.** Its final
period-on-period ratio was 1.049 — still growing. Fourteen periods suffices at
U_r = 3.6 (ratio 1.009) and does not near the peak, where the amplitude is larger
and the approach slower. Points in the peak region need ~25 periods. The value is
reported because it is informative about the SHAPE of the curve; **it must not be
quoted as the peak amplitude**, and the true peak is higher and may lie between
the sampled points.

---

## 5. What is verified underneath this

| gate | evidence |
|---|---|
| structure | Newmark order 1.99–2.00; energy drift 1.2e-14 over 100 periods; resonance phase = pi/2 to 5e-04; falsification test rejects a deliberately wrong integrator |
| ALE / GCL | volume change = boundary flux to 8.5e-15 at the midpoint configuration; endpoint error matches the closed form `g/(2R+g)` at ratio 1.00000 |
| added mass | explicit amplification = `m_a/lhs` to 2.2e-16; threshold bracketed at m\*=1.01 / 0.99; Aitken converges in 3 iterations down to m\*=0.1 |
| ALE hook | `w = 0` reproduces the Eulerian path to **exactly 0.0**; nonzero `w` changes the answer |
| moving-wall BC | all body nodes carry the imposed velocity; non-body values bit-identical; inlet peak 0.3 = 1.5·U_mean |
| shedding | St −0.49%, C_D max −0.68%, C_L mean +2.3% vs FeatFlow (see `RESULTS_shedding.md`) |

---

## 6. Two harness errors, both of which produced plausible results

**A rest-started coupled run mimics a damped structure.** The first smoke test
showed C_L peak-to-peak 0.44 → 0.26 → 0.05 over three periods and looked like a
well-behaved decaying response. It was the *start-up transient dying* — the wake
instability had not developed at all. Fixed by `developed_wake()`, which computes
a saturated fixed-cylinder limit cycle once and warm-starts every sweep point
from it (valid because U_r changes only the spring, so the fluid initial
condition is shared). That is also a large saving: ~15 growth periods once
instead of per point.

**A mesh that cannot shed produces a silent null result.** h = 0.04 decays at
ratio 0.84 per period, so a sweep there would run on a steady wake and report no
VIV. h = 0.03 is the coarsest mesh measured to sustain the limit cycle. This sets
the cost floor for the whole sweep and is not negotiable by running longer.

---

## 7. Caveat on quoting these numbers

The 2-D restriction applies. Two-dimensional turbulence has an inverse cascade
[Kraichnan67], but at Re = 100 the flow is laminar and two-dimensional in
reality, so this configuration is one where a 2-D computation is a legitimate
*prediction* rather than a numerics demonstration.

### Against published laminar VIV

The literature for a spring-mounted cylinder at Re ≈ 100 with low mass-damping
reports peak amplitudes of roughly **A/D ≈ 0.5–0.6** at m\* ≈ 10
([Anagnostopoulos92] at Re 90–150; [Placzek09] at Re = 100). The peak measured
here is **≥ 0.24 and not converged**, so the honest statement is that this
computation is in the right *regime* and has the right *shape*, and that a
quantitative amplitude comparison **has not been earned yet**. Three specific
reasons, in order of how much they matter:

1. **The peak point is not saturated.** U_r = 3.0 was still growing at ratio
   1.049 after 14 periods. This alone could account for a large fraction of the
   gap, and it is the cheapest to fix — ~25 periods at the peak, plus points
   between U_r = 2.75 and 3.25 to locate the maximum rather than sample near it.
2. **The underlying lift is 6.6% low and mesh-converged** (see
   `RESULTS_shedding.md`). VIV amplitude is driven by the lift, so a systematic
   lift deficit propagates into a systematic amplitude deficit — and unlike (1)
   this one is a real open question, not a runtime issue.
3. **Blockage.** This is the Schäfer–Turek channel (24% blockage), while the
   published VIV work uses a much wider domain approximating an unbounded flow.
   Confinement raises St (0.279 here against ~0.16–0.17 unconfined at Re = 100)
   and alters the wake dynamics, so the two are not the same problem. Comparing
   them without saying so would be the [[check-the-reference-convention]] error
   in a new costume.

Point (3) is the one that decides whether a comparison is meaningful at all: a
like-for-like check against [Placzek09] needs the sweep rerun in a wide domain,
not the benchmark channel. That is the next step, and it is a new mesh rather
than a longer run.
