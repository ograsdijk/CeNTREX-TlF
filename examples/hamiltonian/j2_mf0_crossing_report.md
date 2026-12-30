# TlF J=2, mF=0 Stark-level crossing

## Result

The two zero-field-labelled TlF `X`-state levels

- `J=2, F1=5/2, F=2, mF=0`, and
- `J=2, F1=5/2, F=3, mF=0`

**do cross** in the repository's default Hamiltonian when the magnetic field is zero, and, as shown further below, whenever the magnetic field is perpendicular to the electric field. The symmetry-resolved calculation places the crossing at

\[
\mathcal E_c = 0.349028351\ \mathrm{kV/cm}
\]

with a common calculated energy of \(E/h=40005.982375\) MHz in the package's energy convention. No other crossing between these two branches occurs through 30 kV/cm.

This is an exact crossing within the modeled symmetry, not a missed avoided crossing. At the computed root, the numerical signed gap is about \(2\times10^{-5}\) Hz and the cross-sector matrix element is about \(1\times10^{-5}\) Hz; both are floating-point residuals on top of a 40 GHz absolute energy.

For the practical upshot in a beamline, a molecule leaving a quadrupole lens into a field-free region, skip to [Conclusion for a molecule leaving the lens](#conclusion-for-a-molecule-leaving-the-lens).

![Overview of the four J=2, mJ=0-dominated Stark branches](j2_mf0_crossing_images/j2_mj0_stark_overview.png)

The upper panel shows the common Stark shift of the four levels requested: the `F=2,mF=0` branch and the `F=3,mF=0,+1,-1` branches. The lower panel removes the common shift so the hyperfine-scale crossings and splittings are visible.

![Zoom of the exact mF=0 crossing](j2_mf0_crossing_images/j2_mf0_crossing_zoom.png)

### High-field character of the two branches

The crossing is forced by the way the two branches are ordered at the two ends of the sweep. Following each branch inside its own reflection sector out to 30 kV/cm and evaluating the nuclear spin-exchange expectation \(\langle P_{12}\rangle\), which is \(-1\) for a nuclear singlet and \(+1\) for a triplet, gives

| Zero-field label | \(\sigma_v\) | \(\langle P_{12}\rangle\) at 30 kV/cm | high-field character |
|---|---:|---:|---|
| `J=2, F1=5/2, F=2, mF=0` | \(+1\) | \(-1.0000\) | \(m_J=0\), nuclear singlet |
| `J=2, F1=5/2, F=3, mF=0` | \(-1\) | \(+1.0000\) | \(m_J=0\), nuclear triplet |

Both branches are pure \(m_J=0\) at 30 kV/cm to six decimal places, and the singlet/triplet labels are exact rather than approximate. The singlet branch lies 12.74 kHz **above** the triplet branch at 30 kV/cm, while at zero field `F=2` lies 35.22 kHz **below** `F=3`. A crossing between them is therefore unavoidable, and the calculation finds exactly one.

## Why quantum mechanics allows the crossing

The familiar non-crossing rule is more limited than “two levels with the same \(m_F\) can never cross.” For a Hamiltonian depending on one real parameter, generic level repulsion applies to states in the **same complete symmetry sector**. Having the same \(m_F\) is not, by itself, enough to establish that two states have the same complete symmetry.

### Conserved mF versus reflection symmetry

When the electric field defines the \(z\) axis, axial rotations about \(z\) are a symmetry. Their conserved quantum number is

\[
m_F=m_J+m_{I_\mathrm{F}}+m_{I_\mathrm{Tl}}.
\]

The two levels considered here both have \(m_F=0\), so they are in the same axial-angular-momentum block. This means that \(m_F\) alone does **not** prevent them from coupling. It also does not prove that they must couple: another symmetry can divide the \(m_F=0\) block into smaller, mutually uncoupled blocks.

At \(\mathbf B=0\), the needed additional symmetry is reflection in any vertical plane containing the electric-field axis. Denote this reflection by \(\sigma_v\). For example, reflection in the \(xz\) plane sends \(y\rightarrow-y\) while leaving the polar vector \(\mathbf E=\mathcal E\hat z\) unchanged. The field-free rotational and hyperfine terms and the dc Stark interaction are therefore invariant under this operation.

One can write the spatial reflection as inversion followed by a rotation by \(\pi\) about an axis perpendicular to \(z\), schematically

\[
\sigma_v=P R_y(\pi).
\]

For an \(X\,^1\Sigma^+\) rotational state, inversion contributes the rotational parity \((-1)^J\). For a coupled state with \(m_F=0\), the \(\pi\) rotation contributes \((-1)^F\). Consequently the complete reflection label in the coupled basis is

\[
\sigma_v=(-1)^{J+F}.
\]

Although \(J\) and \(F\) cease to be individually exact quantum numbers once the electric field mixes rotational and hyperfine states, \(\sigma_v\) remains exact at \(B=0\). The finite-field branches can therefore still be followed by their \(\sigma_v=+1\) or \(-1\) labels inherited from zero field.

Consequently:

| Zero-field label | Reflection eigenvalue |
|---|---:|
| `J=2, F=2, mF=0` | \(+1\) |
| `J=2, F=3, mF=0` | \(-1\) |

Because \([H,\sigma_v]=0\), the Hamiltonian is block diagonal in the \(\sigma_v=+1\) and \(-1\) sectors. The cross-sector matrix element must vanish:

\[
\begin{aligned}
\langle +|H|-\rangle
&=\langle +|\sigma_v^{-1}H\sigma_v|-\rangle\\
&=(+1)(-1)\langle +|H|-\rangle\\
&=-\langle +|H|-\rangle=0.
\end{aligned}
\]

The states therefore cannot repel one another and may cross as the electric field is varied. Numerically, the constructed reflection operator satisfies \(\lVert M^2-I\rVert=3.9\times10^{-15}\), while the relative commutators with the field-free and Stark terms are \(3.4\times10^{-22}\) and \(4.4\times10^{-16}\), respectively.

So it is **not physically impossible** for these two `mF=0` levels to cross. In the ideal zero-magnetic-field Hamiltonian, symmetry requires that the crossing remain exact.

### Connection to the non-crossing rule

The non-crossing rule and the result here are therefore consistent:

- Same \(m_F\), same \(\sigma_v\): coupling is generally allowed, so a one-parameter sweep normally produces an avoided crossing.
- Same \(m_F\), opposite \(\sigma_v\): coupling is forbidden at \(B=0\), so an exact crossing is allowed.
- Once an external perturbation destroys \(\sigma_v\), the two states share the remaining symmetry and generally form an avoided crossing.

## The 1 mG bias used in the repository example

[`plot_StarkShift_TlF_J2.py`](plot_StarkShift_TlF_J2.py) retains `Bz=1e-3` G during its electric-field sweep to lift degeneracies for state tracking. That bias breaks the reflection protection relevant to this pair. Repeating the local calculation with the same bias gives an avoided crossing at essentially the same electric field, with a minimum gap of approximately

\[
\Delta_{\min}/h = 1.62\ \mathrm{Hz}.
\]

This gap is too small to see on the kHz-scale crossing plot, so it is shown separately:

![Avoided crossing caused by the example's 1 mG bias field](j2_mf0_crossing_images/j2_mf0_bias_avoided_gap.png)

Thus the answer depends on the intended field condition:

- At **B=0**, the two levels cross exactly at 0.349028351 kV/cm.
- With the example's **Bz=1 mG tracking bias**, they undergo a roughly 1.62 Hz avoided crossing.

Other perturbations that create a nonzero matrix element between the reflection sectors can likewise turn the exact crossing into an avoided crossing.

## Consequence of the Earth's magnetic field

Only the component of \(\mathbf B\) **along** \(\mathbf E\) matters.

An electric field is a polar vector and a magnetic field is an axial vector, so the two survive a mirror reflection in complementary ways. Under reflection in a plane \(\Pi\), the component of \(\mathbf E\) lying *in* \(\Pi\) is preserved, whereas for \(\mathbf B\) it is the component *along the normal* of \(\Pi\) that is preserved. A protecting reflection therefore requires \(\mathbf E\) to lie in \(\Pi\) and \(\mathbf B\) to lie along its normal. Because \(\Pi\) must contain \(\mathbf E\), that normal is perpendicular to \(\mathbf E\), and both requirements can be satisfied at once precisely when

\[
\mathbf B\perp\mathbf E .
\]

A transverse magnetic field is thus the harmless direction: a reflection symmetry survives, in the plane that contains \(\mathbf E\) and is perpendicular to \(\mathbf B\); the two levels remain in opposite sectors; and the crossing stays exact. Only the longitudinal component \(B_\parallel=\mathbf B\cdot\hat{\mathcal E}\) destroys the protection and opens a gap.

The notebook verifies this by diagonalizing the full Hamiltonian across all \(m_F\) blocks, so nothing is assumed about \(m_F\) remaining conserved. The computed minimum gap is

\[
\Delta_{\min}/h = 1620\ \mathrm{Hz}\times\frac{B_\parallel}{1\ \mathrm G},
\]

linear to a relative spread of \(2\times10^{-4}\) between 1 mG and 1 G. The 1.62 Hz found for the example script's 1 mG bias is simply the \(B_\parallel=1\) mG point on this line.

![Gap versus the angle between B and E](j2_mf0_crossing_images/j2_mf0_field_orientation.png)

At \(|\mathbf B|=0.5\) G the computed gap follows \(1620\ \mathrm{Hz}\times|\mathbf B|\cos\theta\) across the whole tilt scan and falls to 0.00 Hz, the numerical floor, at \(\theta=90^\circ\). The worst case for an unshielded laboratory is therefore a fully longitudinal Earth field, giving

\[
\Delta_{\min}/h\approx810\ \mathrm{Hz}.
\]

A transverse field has a second, weaker effect: it mixes \(m_F\) about the electric-field axis. The comparison that decides when this matters is the transverse Zeeman coupling against the Stark splitting between adjacent \(m_F\) sublevels of the \(F=3\) branch. That splitting is second order in \(\mathcal E\), so it is the low-field end of the ramp that is vulnerable, not the crossing. At 0.5 G the two scales become equal only at \(\mathcal E\approx17.7\) V/cm, twenty times below the crossing field, where the splitting is 6.8 kHz against a 1.1 kHz coupling. \(m_F\) is therefore a good label throughout the crossing region, and is lost only in the final approach to zero field, where the quantization axis rotates from \(\hat{\mathcal E}\) towards \(\hat B\). The \(F_1\) and \(F\) labels are unaffected.

## Does the beam follow the gap?

A gap changes the outcome only if the molecules follow it adiabatically. For a linear sweep through a two-level avoided crossing of minimum gap \(\Delta=hg\), the Landau–Zener probability of *jumping across* is

\[
P_\mathrm{dia}=\exp\left(-\frac{\pi^2g^2}{\alpha\,\left|\mathrm d\mathcal E/\mathrm dt\right|}\right),
\qquad
\alpha=\left|\frac{\mathrm d(E_3-E_2)}{\mathrm d\mathcal E}\right|=61.71\ \frac{\mathrm{Hz}}{\mathrm{V/cm}},
\]

with \(g\) in Hz and \(\mathcal E\) in V/cm; the slope \(\alpha\) is evaluated at the crossing.

For the worst-case 810 Hz gap, reaching the adiabatic regime would require

\[
\left|\frac{\mathrm d\mathcal E}{\mathrm dt}\right|\lesssim1.05\times10^{5}\ \frac{\mathrm{V/cm}}{\mathrm s}.
\]

### The two ways a molecule meets the crossing

The lens is an electrostatic **quadrupole** with a 1.75 inch bore, so \(|\mathcal E|\) vanishes on the axis and rises linearly to about 30 kV/cm at the electrodes:

\[
\frac{\mathrm d|\mathcal E|}{\mathrm dr}=\frac{\mathcal E_\mathrm{max}}{R}=1.35\times10^{4}\ \frac{\mathrm{V/cm}}{\mathrm{cm}},
\qquad R=2.2225\ \mathrm{cm}.
\]

The crossing field therefore sits at a radius of only \(r_c=259\ \mu\mathrm m\) from the axis. A molecule can sweep through it in two ways.

**Radially, inside the lens.** Because \(|\mathcal E|\) is a fixed linear function of radius, the sweep rate is set by the *transverse* velocity, \(|\mathrm d\mathcal E/\mathrm dt|=(\mathcal E_\mathrm{max}/R)\,v_r\), independent of where in the bore the passage happens. Only molecules that come within \(r_c\) of the axis meet the crossing at all.

**Longitudinally, on the way out.** As the molecule leaves, the field at its radius collapses to zero across the exit fringe field, giving \(|\mathrm d\mathcal E/\mathrm dt|=v_z\,|\mathrm d\mathcal E/\mathrm dz|\) at 184 m/s. Every molecule meets the crossing this way exactly once.

![Landau-Zener diabatic probability](j2_mf0_crossing_images/j2_mf0_landau_zener.png)

Both mechanisms land in the same range of sweep rate, roughly \(10^{6}\) to \(10^{7}\) (V/cm) per second, and both are strongly diabatic for the worst-case 810 Hz gap:

| passage | parameter | sweep rate ((V/cm)/s) | \(P_\mathrm{dia}\) |
|---|---|---:|---:|
| radial, in lens | \(v_r=0.5\) m/s | \(6.7\times10^{5}\) | 0.856 |
| radial, in lens | \(v_r=1\) m/s | \(1.35\times10^{6}\) | 0.925 |
| radial, in lens | \(v_r=4\) m/s | \(5.4\times10^{6}\) | 0.981 |
| radial, in lens | \(v_r=10\) m/s | \(1.35\times10^{7}\) | 0.992 |
| exit fringe | \(\lambda=1\) cm | \(6.4\times10^{6}\) | 0.984 |
| exit fringe | \(\lambda=R\) | \(2.9\times10^{6}\) | 0.964 |
| exit fringe | \(\lambda=5\) cm | \(1.3\times10^{6}\) | 0.922 |

The cleanest way to state the margin is as a critical radial velocity: adiabatic passage would need

\[
v_r\lesssim7.8\ \mathrm{cm/s}.
\]

No molecule that has sampled 30 kV/cm can be that slow radially. A molecule reaching the electrodes at \(r\approx R\) and also passing within \(r_c\) of the axis is at the fastest point of its radial oscillation when it crosses, with \(v_r\) of order metres per second. Molecules slow enough to satisfy the bound have radial oscillation amplitudes of a few hundred microns, never leave the neighbourhood of the axis, and so never experience the high-field end of the mapping in the first place.

The practical conclusion is:

- With shielding and active cancellation approaching \(B=0\), the crossing is exact.
- With an Earth-strength field **transverse** to \(\mathbf E\), the crossing is still exact, protected by the surviving reflection symmetry.
- With an Earth-strength field **along** \(\mathbf E\), the crossing is avoided, but with a gap of at most about 810 Hz.
- In every one of these cases the population follows the diabatic branches, so the states behave as though they cross. Resolving the gap experimentally would require a deliberately slow ramp, not a quadrupole lens.

## Which detected channels are at risk?

If the detection reads out the whole \(F=3\), \(F_1=5/2\) manifold, what matters is not the label of any single level but whether a channel exchanges population with something **outside** the manifold on the way out of the lens.

There is a symmetry argument that settles most of this in advance. The reflection \(\sigma_v\) maps \(m_F\rightarrow-m_F\), so it is a quantum number *within* a block only for \(m_F=0\). Everywhere else the non-crossing rule applies with nothing to exempt it, which predicts that the \(m_F\neq0\) branches never cross anything at all.

The notebook checks this directly. For each \(m_F\) it tracks the branch that ends at zero field as \(|J=2,F_1=5/2,F=3,m_F\rangle\) across the full sweep and records its closest approach to any other level in the same block. The nearest-neighbour separation in Hz is

| \(m_F\) | block dim. | 0 V/cm | 1 kV/cm | 10 kV/cm | 30 kV/cm |
|---|---:|---:|---:|---:|---:|
| 0 | 34 | \(3.5\times10^{4}\) | \(1.1\times10^{4}\) | \(1.2\times10^{4}\) | \(1.3\times10^{4}\) |
| ±1 | 32 | \(3.5\times10^{4}\) | \(8.1\times10^{6}\) | \(1.1\times10^{9}\) | \(1.3\times10^{10}\) |
| ±2 | 28 | \(3.5\times10^{4}\) | \(2.4\times10^{7}\) | \(2.2\times10^{9}\) | \(1.2\times10^{10}\) |
| ±3 | 24 | \(4.0\times10^{10}\) | \(4.0\times10^{10}\) | \(4.1\times10^{10}\) | \(4.5\times10^{10}\) |

and the closest approach over the whole sweep is

| \(m_F\) | closest approach | at \(\mathcal E\) | partner \((J,F_1,F)\) | character |
|---|---:|---:|---|---|
| 0 | \(4.9\times10^{-6}\) Hz | 349.028 V/cm | \((2,5/2,2)\) | **crossing**, interior minimum |
| ±1 | 35.2 kHz | 0 | \((2,5/2,2)\) | no crossing, separation only grows |
| ±2 | 35.2 kHz | 0 | \((2,5/2,2)\) | no crossing, separation only grows |
| ±3 | 40.0 GHz | 0 | \((3,5/2,3)\) | no crossing, separation only grows |

The symmetry prediction holds. Only \(m_F=0\) has an interior minimum, and it is the exact crossing already analysed. For \(m_F=\pm1\) and \(\pm2\) the closest approach is simply the 35.2 kHz zero-field hyperfine splitting to \(F=2\); once the field is applied the branches separate monotonically, reaching gigahertz scales well before the lens field. For \(m_F=\pm3\) the question does not arise at all: \(F=2\) has no \(m_F=\pm3\), and the whole \(m_F=3\) block contains exactly one \(J=2\) state, whose nearest neighbour of any kind is a \(J=3\) level 40 GHz away.

So of the seven detected states, six map cleanly out of the lens and only the \(m_F=0\) channel is in question. There the diabatic passage puts the \(m_J=0\) nuclear **triplet** into \(F=3,m_F=0\), inside the detected manifold, and the **singlet** into \(F=2,m_F=0\), outside it. The residual adiabatic fraction, at most about 2% for a fully longitudinal Earth field, moves that much of the singlet into the manifold and that much of the triplet out. The two contributions have opposite sign in the summed population, so the net systematic on the total \(F=3\) signal is 2% of the *difference* between the two feeding populations, not of either one.

One scope note. This survey works within conserved-\(m_F\) blocks, which is exact at \(B=0\). A transverse field couples different \(m_F\), so in principle an \(F=3,m_F=2\) branch could cross an \(F=2,m_F=0\) branch and leak. That case is not tracked explicitly, but it cannot matter: any Earth-field-induced coupling is at most a few kHz, and a gap that size is traversed diabatically by the wide margin established above. A field too weak to open the protected crossing is also too weak to open an unprotected one.

## Conclusion for a molecule leaving the lens

Assembling the pieces for the geometry that matters: molecules at 184 m/s leaving a quadrupole lens into a field-free detection region that reads out the whole \(F=3\), \(F_1=5/2\) manifold.

**The crossing is forced, not incidental.** At 30 kV/cm the \(m_J=0\) nuclear singlet lies 12.74 kHz above the \(m_J=0\) triplet; at zero field `F=2` lies 35.22 kHz below `F=3`. The two branches have to meet, and they meet exactly once, at 0.349 kV/cm.

**The Earth's field barely touches it.** Only \(B_\parallel\) opens a gap, at 1620 Hz/G, and the quadrupole field direction rotates with azimuth around the bore, so \(B_\parallel\) varies across the beam between zero and \(|\mathbf B|\). The 810 Hz worst case is an upper bound over the ensemble, not a typical value.

**The passage that matters is the exit.** The crossing sits at \(r_c=259\ \mu\mathrm m\) from the axis, so most molecules never approach it inside the lens; they spend their transit at much larger radius and much higher field. They meet it once, on the way out, when the field at their radius collapses. A field that collapses *quickly* is the safe direction here, because a faster collapse is a higher sweep rate and therefore a more diabatic passage. With \(P_\mathrm{dia}\approx0.98\) the margin is wide, and adiabatic passage would need the field to decay through 349 V/cm over roughly 60 cm, or a radial velocity below 7.8 cm/s.

**So the physical mapping is the diabatic one.** The \(m_J=0\) nuclear triplet arrives in \(|F_1=5/2,F=3,m_F=0\rangle\), inside the detected manifold; the singlet arrives in \(|F_1=5/2,F=2,m_F=0\rangle\), outside it. This is the same correspondence as the exact \(B=0\) crossing, so shielding the experiment does not change the answer, it only makes it exact.

**The residue is small and partly self-cancelling.** At most about 2% of the singlet enters the detected manifold and about 2% of the \(m_J=0\) triplet leaves it. The two have opposite sign in the summed population, so the net systematic on the total \(F=3\) signal is 2% of the *difference* between the two feeding populations, on one channel out of seven. The other six channels have no crossings at all, \(F\) itself stays 99.97% pure at 0.5 G, and because all \(m_F\) are collected, the rotation of the quantization axis from \(\hat{\mathcal E}\) to \(\hat B\) at the very end only redistributes population inside the manifold being summed.

The only conditions that would invert the correlation are a longitudinal field of several gauss, or ramping the lens voltage slowly in time with molecules still inside. Neither describes a molecule flying out of a lens into a field-free region.

### A note on presenting this as an adiabatic mapping

A level-mapping figure drawn from 30 kV/cm down to zero field is adiabatic with respect to the rotational and hyperfine structure everywhere except this one point. At the \(m_F=0\) crossing the passage is either exact, when \(B_\parallel=0\), or deliberately diabatic, when it is not. Both give the same correspondence, so a figure that shows the singlet branch crossing the triplet branch is correct either way, but the mechanism is worth naming: a reader who applies the non-crossing rule will stop at that crossing and expect it to be avoided.

### Revised caption for `state_evolution.tex`

```latex
Mapping of the $J=2$ manifold as the electric field magnitude is reduced from
$|E|\approx 30~\rm kV/cm$ to zero. The high-field states (left) are labeled by $m_J$
and by their nuclear-spin components $m_{I_1},m_{I_2}$ as, for example,
$\uparrow,\uparrow\downarrow$. The first arrow denotes the sign of $m_J$, while the
latter two arrows denote $m_{I_i}=\pm 1/2$, respectively. For $m_J=0$, the first arrow
is omitted. The zero-field states (right) are labeled in the coupled basis
$\ket{F_1,F,m_F}$; $m_F$, referred to the electric-field axis, is conserved throughout
the mapping. Colors indicate the correlations: green and red denote states with
$|m_J|=1$ and $|m_J|=2$, respectively, while blue and orange denote the $m_J=0$ states
with total nuclear spin $I_t=1$ and $I_t=0$, respectively. The mapping is adiabatic
with respect to the rotational and hyperfine structure, with one exception: the two
$m_F=0$ branches cross at $|E|\approx0.35~\rm kV/cm$, where they are protected from
mixing by reflection symmetry about the electric-field axis, and a beam traverses this
crossing diabatically. Vertical positions indicate the relative energy spacing;
separations are not to scale.
```

Four changes from the original caption, in decreasing order of importance:

1. **"Adiabatic mapping" is qualified rather than asserted up front.** The mapping is adiabatic with respect to the rotational and hyperfine structure everywhere except at the \(m_F=0\) crossing, which a beam must traverse diabatically for the drawn topology to hold. Left unqualified, the word invites a reader to apply the non-crossing rule to the one place where it does not apply. "Colors indicate the adiabatic correlations" is likewise reduced to "the correlations", since the coloring is a statement about which states map to which, not about how the passage is made.
2. **A sentence naming the crossing was added.** It gives the field, the reason two \(m_F=0\) levels are allowed to cross, and the fact that the passage is diabatic. This is the sentence that keeps a careful reader from reading the crossing as an error.
3. **\(m_F\) conservation is now referred to an axis.** It holds with respect to the electric-field axis, which remains the quantization axis down to \(\mathcal E\approx17.7\) V/cm for a 0.5 G transverse field, far below the crossing. Below that the axis rotates towards \(\hat B\), so in a field-free detection region \(m_F\) is defined about the magnetic field instead. \(F_1\) and \(F\) are unaffected either way. If the detection sums over all \(m_F\) in a manifold this distinction does not reach the signal, but the unqualified claim is not correct as written.
4. **A missing verb was restored**: "The first arrow *denotes* the sign of \(m_J\)."

If space is tight, the added sentence compresses to a clause without losing the essential point: "the two \(m_F=0\) branches cross at \(|E|\approx0.35\ \mathrm{kV/cm}\), allowed by reflection symmetry and traversed diabatically."

## Calculation and checks

The reproducible calculation is in [`j2_mf0_crossing_analysis.ipynb`](j2_mf0_crossing_analysis.ipynb). It was executed top-to-bottom from the repository root.

Method:

1. Generate the uncoupled TlF `X`-state basis and Hamiltonian with the repository APIs.
2. Use rotational levels `J=0,...,8` and the package's default molecular constants.
3. Identify the requested levels by overlap with coupled zero-field basis states.
4. Work in exact conserved-`mF` blocks.
5. Split the `mF=0` block into the two reflection sectors and track each branch by eigenvector overlap.
6. Locate the zero of the signed sector-to-sector energy difference with a scalar root finder.
7. For the magnetic-field results, drop the `mF` blocking entirely and diagonalize the full Hamiltonian, selecting the two levels of interest by their weight on the fixed two-dimensional subspace spanned by the `B=0` crossing states. That selection stays well defined at the degeneracy, where an eigensolver returns an arbitrary mixture, and it assumes nothing about `mF` remaining conserved.
8. Combine the resulting gap with the diabatic slope at the crossing in the Landau-Zener formula, evaluated at the sweep rates a quadrupole lens produces both radially and in its exit fringe field.
9. For the channel survey, track each `F=3, F1=5/2, mF` branch through its own `mF` block and classify its closest approach. A minimum in the interior of the sweep is a crossing and is refined against a fixed two-state reference; a minimum sitting at the zero-field endpoint means the branch only ever separates from its neighbours, so there is nothing to traverse.

The zero-field overlaps with the requested coupled labels are 0.996639 for `F=2,mF=0` and 1.000000 for each `F=3` target. The small deviation for `F=2` is physical mixing with the other `F=2` hyperfine basis state.

The crossing field is stable to roughly the displayed digits from `Jmax=4` through 8. The more demanding 30 kV/cm Stark shifts change by only about 1.4 kHz between `Jmax=7` and 8, compared with a total shift of about 12.0 GHz. The reported curves use `Jmax=8`.

## Scope

These numbers are predictions of the current repository Hamiltonian and default constants; they do not include uncertainty in molecular constants or unmodeled laboratory fields. The exact-crossing statement applies to the stated electric-field geometry at `B=0` and, as shown above, to any magnetic field perpendicular to the electric field. The notebook includes the repository example's 1 mG bias as a separate, explicitly labeled comparison.

The Landau-Zener numbers carry further modelling assumptions: a 184 m/s forward velocity, an ideal quadrupole field rising linearly from zero on the axis to 30 kV/cm at a 1.75 inch bore, and an exit fringe field described by a single decay length \(\lambda\). The conclusion that the passage is diabatic is insensitive to all of these, since it holds by more than an order of magnitude across \(v_r=0.5\)–10 m/s and \(\lambda=0.5\)–5 cm, but a quantitative laboratory number would need the measured field map and the transverse velocity distribution.

Two further effects of the quadrupole geometry are noted but not modelled. The field direction rotates with azimuth in the bore, so \(B_\parallel=\mathbf B\cdot\hat{\mathcal E}\), and with it the gap, varies across the beam between zero and the quoted worst case; the 810 Hz figure is therefore an upper bound over the ensemble rather than a typical value. And a molecule whose radial oscillation carries it inside \(r_c\) meets the crossing twice per oscillation rather than once, so repeated passages interfere; at \(P_\mathrm{dia}\approx0.98\) per passage this is a small correction on an already small effect.
