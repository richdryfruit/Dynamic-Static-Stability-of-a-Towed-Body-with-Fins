# Tethered Sensor Simulator — Plain-English README

This tool simulates a heavy finned sensor hanging from an aircraft on a 9 ft (2.7432 m) towline. You can drag the fin corners on a millimeter grid, slide or drag any towline attachment point anywhere along the body (ahead of or behind the CG), test how the sensor behaves in a wind tunnel, straight flight, a sharp turn roll-out, or a full racetrack lap, and export both the final outer shape and simulation data to CSV files.

---

## 1. Quick Start & Running Information

### Install the Required Python Libraries
```bash
pip install numpy scipy matplotlib
```
*(You only need `pip install cadquery trimesh` if you load `.step` or `.stl` CAD files. OpenRocket `.ork` files work out of the box with no extra packages.)*

### Folder Setup
Put all 8 Python scripts and your OpenRocket file (`babydragon.ork`) inside one folder (for example, `tethered_sim/`):
```text
tethered_sim/
├── babydragon.ork     # Your OpenRocket sensor file
├── config.py          # Physical constants, 2.98 mm towline specs, loop settings
├── geometry.py        # .ork / .step / .stl parser & live 3D fin mesh builder
├── aerodynamics.py    # Static stability, 3D fin panels, 10-strip body aero, bridle rig
├── dynamics.py        # 6-DOF motion, warm-started bridle solver, modes, full loop
├── optimizer.py       # On-demand 2-stage 6-DOF design optimizer
├── plots.py           # On-demand plot windows (Static, Modes, Time, Track, 3D)
├── exporter.py        # CSV exporter for updated outer shape & simulation data
├── studio.py          # Instant-launch Interactive Design Studio GUI
├── main.py            # Entry point (GUI & CLI)
└── README.md          # This guide
```

### Launch the Interactive Design Studio (Recommended)
```powershell
cd tethered_sim
py main.py --ork babydragon.ork --cg 0.141
```
Only the lightweight **Design Studio** window opens at startup (in under 1 second) so nothing freezes. Inside the Studio you can:
1. **Drag the 4 yellow/red fin corners** on the millimeter grid (root points follow your fuselage/boat-tail contour; tip points stay within the 40 mm max semispan cap).
2. **Choose your towline layout** (`4-Pt`, `2-Pt Top`, `2-Pt Side`, or `1-Pt Top`) and **drag or slide any attachment point** anywhere from the nose tip (`0 mm`) to the tail (`L`)—including placing both top bridle lugs ahead of the CG.
3. **Check only the scenarios and graphs you want** on the right panel, then click **`RUN SELECTED SIMS & OPEN CHECKED GRAPHS`**.
4. Click **`Auto-Optimize Fins & Towpoint (6-DOF)`** to test fin and towpoint combinations with the real 6-DOF solver and automatically apply the best verified layout.
5. Click **`Export CSV (Shape+Sim)`** anytime to save your updated outer shape and simulation results.

### Optional Command-Line Mode (Skip the Studio)
Run only the full racetrack loop, open the Static Stability + Time Histories + Ground Track plots, and export CSVs immediately:
```powershell
py main.py --ork babydragon.ork --cg 0.141 --cli-sim loop --cli-plots static,time --export-csv babydragon_loop
```

Test custom fin coordinates and both top bridle lugs forward of the CG directly from the terminal:
```powershell
py main.py --ork babydragon.ork --cg 0.141 --tow-mode bridle --x-top-fwd 0.095 --x-top-aft 0.132 --x-apex 0.118 --n-fins 6 --c-r 0.125 --c-t 0.099 --x-le 0.2946 --sweep 33.2 --s-fin 0.040
```

| CLI Flag | What It Does |
|---|---|
| `--ork <file>` | Path to your OpenRocket `.ork` file (auto-detects `babydragon.ork` if present). |
| `--step <file>` | Path to a `.step`, `.stp`, or `.stl` CAD file. |
| `--demo` | Uses the built-in parametric sensor if no `.ork` or `.step` file is available. |
| `--cg <m>` | Distance from nose tip to Center of Gravity in meters (default `0.141`). |
| `--tow-mode <mode>` | `4point`, `bridle` (2-pt top), `side` (2-pt port/stbd), or `single` (1-pt top). |
| `--x-apex`, `--x-top-fwd`, `--x-top-aft`, `--x-side` | Absolute lug/apex positions from the nose tip in meters (unrestricted in $[0, L]$). |
| `--n-fins`, `--c-r`, `--c-t`, `--s-fin`, `--x-le`, `--sweep` | Override fin count (4 or 6), chords (m), semispan (m), root LE (m), and sweep (deg). |
| `--cli-sim <list>` | Run headless without the Studio: comma-separated subset of `loop,exit,flight,tunnel`. |
| `--cli-plots <list>` | With `--cli-sim`, open only the requested plots: `static,modes,time,3d`. |
| `--export-csv <prefix>` | Export `<prefix>_outer_shape.csv` and `<prefix>_sim_<scenario>.csv`. |

---

## 2. How All the Python Files Connect to Each Other

Instead of one huge script that is hard to edit and slow to start, the simulator is split into modular files. Here is how data flows through the package:

```text
                        ┌──────────────┐
                        │  config.py   │  (All numbers: mass, CG, 2.98 mm towline, speeds)
                        └──────┬───────┘
                               │
                               ▼
┌───────────┐           ┌──────────────┐
│  main.py  ├──────────►│ geometry.py  │  (Reads .ork / .step, builds body profile & 3D mesh)
└─────┬─────┘           └──────┬───────┘
      │                        │
      ▼                        ▼
┌───────────┐           ┌───────────────┐
│ studio.py │◄─────────►│aerodynamics.py│ (Computes static CP, fin/body 3D forces & bridle rig)
└─────┬─────┘           └──────┬────────┘
      │                        │
      │ (on button click)      ▼
      ├────────────────►┌──────────────┐
      │                 │ dynamics.py  │  (6-DOF motion, towline/bridle solver, modes, full loop)
      │                 └──────┬───────┘
      │                        │
      ├──► optimizer.py ───────┘  (Screens & verifies fin + towpoint designs with 6-DOF)
      │
      ├──► plots.py               (Draws only the windows you checked: Static, Modes, Time, 3D)
      │
      └──► exporter.py            (Saves updated outer shape & time-history tables as CSV)
```

* **`config.py`** is your master control sheet. Every physical constant (sensor mass $4.75\text{ kg}$, measured moments of inertia, measured 2.98 mm towline stiffness/damping, loop lengths, air density) lives here.
* **`geometry.py`** reads your `.ork` (or `.step`/`.stl`) file, measures the outer radius $r(x)$ from nose to tail, extracts the fins, and builds the 3D triangle mesh. Whenever you drag a fin corner in the Studio, `rebuild_geometry_with_fins()` updates the shape immediately.
* **`aerodynamics.py`** answers two questions:
  1. *Where is the Center of Pressure ($X_{CP}$)?* (Static stability)
  2. *What aerodynamic force and torque does the air create on the body and every fin right now?* (Called at every time step of the 6-DOF solver)
* **`dynamics.py`** moves the sensor forward in time using SciPy's stiff-safe `LSODA` integrator. At every step it combines gravity, air forces, towline/bridle pull, and turning forces to compute how the sensor swings, pitches, yaws, and rolls. It also computes the linearized vibration modes (frequencies and damping ratios).
* **`studio.py`** draws the interactive grid, sliders, and checkboxes, and only calls `dynamics.py`, `optimizer.py`, `plots.py`, or `exporter.py` when you click a button.
* **`plots.py`** opens only the exact charts you ticked (`Static Stability`, `Dynamic Modes`, `Time Histories`, `3D CAD Viewer`, plus the top-down racetrack map when `Full Loop` is checked).
* **`exporter.py`** writes your updated outer shape and simulation time histories into `.csv` spreadsheets.

---

## 3. Coordinate Frames (Which Way Is Which?)

The simulator uses two clean right-handed coordinate systems:

1. **Aircraft Path Frame** (centered at the tow hook on the aircraft belly):
   * **Origin $(0, 0, 0)$**: The point on the aircraft where the 9 ft towline attaches.
   * **$+X$ (Downstream / Aft)**: Points straight behind the aircraft (the same direction the wind blows past it).
   * **$+Y$ (Outboard / Lateral)**: Points sideways to the right. During a turn, the sensor swings outward toward $+Y$.
   * **$+Z$ (Down)**: Points straight down toward the ground.
2. **Sensor Body Frame** (centered at the sensor's Center of Gravity, `CG`):
   * **$+x$ (Forward)**: Points from the CG toward the nose tip. A point at distance $x_{\text{nose}}$ from the nose tip sits at $x_b = x_{CG} - x_{\text{nose}}$.
   * **$+y$ (Starboard / Right)**: Points out the right side of the sensor.
   * **$+z$ (Down)**: Points out the bottom belly of the sensor. The **top dorsal skin** sits at $z_b = -r(x)$.

---

## 4. How the Wind Is Modelled

Real air does not hit every part of a swinging, rotating sensor at the same speed or angle. The code builds the airflow in three layers:

1. **Freestream Wind from Aircraft Motion**:
   As the aircraft flies forward at speed $v_{ac}(t)$, air rushes past it along $+X$ at $v_{ac}(t)$.
2. **Turn Speed Gradient (Why the Outer Side Sees Faster Air)**:
   When the aircraft turns at angular rate $\Omega_z(t)$ (rad/s), a sensor hanging outboard at $+y$ travels along a slightly larger circle than the aircraft, so it moves faster through the air. A sensor trailing behind at $+x$ also sees a slight sideways angle from the curved path. At any point $(x, y, z)$ in the path frame, the local wind velocity is:
   $$\mathbf{V}_{\text{wind}}(x, y) = \begin{bmatrix} v_{ac}(t) + \Omega_z(t)\,y \\ -\Omega_z(t)\,x + V_{\text{gust}}(t) \\ 0 \end{bmatrix}$$
   In the straight-flight case, an optional sideways gust pulse $V_{\text{gust}}$ hits during the configured time window.
3. **Local Relative Airspeed at Every Fin and Body Strip**:
   The sensor is also swinging at velocity $\mathbf{v}$ and spinning at inertial angular rate $\boldsymbol{\omega}_{\text{in}}$. The air hitting a specific part located at offset $\mathbf{r}_k$ from the CG is:
   $$\mathbf{v}_{\text{local},k} = \mathbf{R}_{bi}(\mathbf{v} - \mathbf{V}_{\text{wind}}) + \boldsymbol{\omega}_{\text{in}} \times \mathbf{r}_k$$
   This single equation is why pitch damping, yaw damping, and roll damping happen naturally without guesswork: when the tail swings sideways, the fins automatically feel an opposing wind and push back to slow the rotation down.

---

## 5. How the Towline and Bridles Are Modelled

### Measured 2.98 mm Towline Physics
Your towline (1 mm UHMWPE core + helically wrapped 26 AWG PTFE wires, 2.98 mm outer diameter, 23.79 g total mass) is modelled with four physical pieces:

1. **One-Way Elastic Stretch + Internal Damping (No Pushing)**:
   A rope pulls when stretched past its unstretched length $L_0$, but cannot push when compressed. Whenever the distance $d$ between the two ends exceeds $L_0$, the tension is:
   $$T = \max\!\Big(0,\; k(d - L_0) + c\,\dot{d}\Big)$$
   where $k = 23{,}839.1847\text{ N/m}$ and $c = 13.4165\text{ N}\cdot\text{s/m}$ for the main line, and $T = 0$ the instant $d \le L_0$ (slack).
2. **Distributed Air Drag Along the 9 ft Line (5-Point Gauss-Legendre)**:
   Instead of guessing cable drag at one point, the code samples 5 points along the towline ($s_n \in [0, 1]$), finds the wind perpendicular to the cable at each point, and integrates the moment-equivalent force pulling on the sensor end:
   $$\mathbf{F}_{\text{cable}} = \sum_{n=1}^{5} w_n\,s_n \left(\frac{1}{2}\rho C_{D,\text{cable}} d_{\text{cable}} L_{\text{seg}}\right) |\mathbf{v}_{\perp,n}|\,\mathbf{v}_{\perp,n}$$
   Using $C_{D,\text{cable}} = 1.17$ matches your measured $3.67\text{ N}$ cable drag at $25\text{ m/s}$ (90 km/h).
3. **Transverse Rope Structural Damping & Cable Mass**:
   Half of the cable's mass ($11.89\text{ g}$) is lumped at the sensor end, and your measured transverse rope damping ($c_{\text{rope}} = 0.4650\text{ N}\cdot\text{s/m}$) opposes sideways swing velocity.
4. **Multi-Point Bridle Junction Solver (1, 2, or 4 Legs)**:
   For a 2-point or 4-point bridle, the main towline meets the short bridle legs at a 3D junction knot $\mathbf{r}_J$ above the sensor. At every time step, a warm-started Newton solver moves $\mathbf{r}_J$ until all tensions balance:
   $$\mathbf{F}_{\text{main}}(\mathbf{r}_J) + \sum_{k=1}^{N_{\text{legs}}} \mathbf{F}_{\text{leg},k}(\mathbf{r}_J) = \mathbf{0}$$
   Each leg can go slack independently. Each leg pulls on its own lug $\mathbf{r}_{\text{lug},k}$ on the sensor skin, creating the torque $\sum \mathbf{r}_{\text{lug},k} \times \mathbf{F}_{\text{lug},k}$ about the CG.

---

## 6. All Equations Used in the Simulation

### A. Static Stability (Will It Point Into the Wind?)

1. **Nose Cone & Boat-Tail Center of Pressure (Exact Slender-Body Volume Formula)**:
   For any tapered axisymmetric section whose cross-sectional area changes from $S_0$ to $S_1$ over $[x_0, x_1]$ with volume $V = \int_{x_0}^{x_1} \pi r(x)^2\,dx$:
   $$C_{N\alpha,\text{seg}} = \frac{2(S_1 - S_0)}{S_{\text{ref}}}, \qquad X_{CP,\text{seg}} = \frac{x_1 S_1 - x_0 S_0 - V}{S_1 - S_0}$$
   * For a nose cone ($S_0 = 0, S_1 = S_{\text{ref}}$), $C_{N\alpha} = +2.0$ (destabilizing, ahead of CG).
   * For a tapering aft boat-tail ($S_1 < S_0$), $C_{N\alpha} < 0$ (also slightly destabilizing because the narrowing tail loses pressure recovery).
2. **Multi-Fin Normal Force & Center of Pressure (Barrowman + OpenRocket/Niskanen Interference)**:
   Using the actual exposed span $s_{\text{exp}} = R_{\text{tip}} - r_{\text{root,avg}}$ above the local body/boat-tail radius:
   $$K_{FB} = 1 + \frac{r_{\text{root,avg}}}{s_{\text{exp}} + r_{\text{root,avg}}}, \qquad C_{N\alpha,1\text{fin}} = \eta_N K_{FB}\frac{8(s_{\text{exp}}/D)^2}{1 + \sqrt{1 + \left(\frac{2 l_f}{c_r + c_t}\right)^2}}$$
   $$C_{N\alpha,\text{fins}} = \frac{N}{2}\,C_{N\alpha,1\text{fin}}$$
   Here $\eta_N$ accounts for fins crowding each other's airflow ($\eta_4 = 1.000$, $\eta_6 = 0.913$, $\eta_8 = 0.810$). The fin CP is:
   $$X_{\text{fins}} = x_{\text{LE}} + \frac{x_m}{3}\frac{c_r + 2 c_t}{c_r + c_t} + \frac{1}{6}\left(c_r + c_t - \frac{c_r c_t}{c_r + c_t}\right)$$
3. **Whole-Body Aerodynamic Static Margin**:
   $$X_{CP} = \frac{C_{N\alpha,\text{nose}} X_{\text{nose}} + C_{N\alpha,\text{bt}} X_{\text{bt}} + C_{N\alpha,\text{fins}} X_{\text{fins}}}{C_{N\alpha,\text{tot}}}, \qquad SM_{\text{aero}} = \frac{X_{CP} - x_{CG}}{D}$$
   Values between **1.0 and 3.0 calibers** are generally healthy for free-flight weathercocking.
4. **True Tethered Static Stiffness (Pitch, Yaw, Roll)**:
   Around the solved trim angle, the code nudges the sensor by $\pm\varepsilon$ ($0.0001\text{ rad}$) in pitch ($\theta$), yaw ($\psi$), and roll ($\phi$) and measures the exact restoring torque from both air and bridle:
   $$K_\theta = -\frac{\partial M_y}{\partial \theta}, \qquad K_\psi = -\frac{\partial M_z}{\partial \psi}, \qquad K_\phi = -\frac{\partial M_x}{\partial \phi}$$
   A positive $K$ means the sensor pushes back toward trim.

### B. 3D Component Aerodynamics (Used Inside 6-DOF Flight)

1. **Axial Drag**:
   $$F_x = -\frac{1}{2}\rho V^2 S_{\text{ref}} C_{D0} \cos\alpha_{\text{tot}}$$
2. **10 Axial Body Crossflow Strips**:
   The fuselage is sliced into 10 strips of area $\Delta A_i = 2 r_i \Delta x_i$. At each strip, perpendicular airspeed $\mathbf{v}_{\perp,i}$ produces viscous crossflow drag:
   $$\mathbf{F}_{\perp,i} = -\frac{1}{2}\rho C_{Dc}\,\Delta A_i\,|\mathbf{v}_{\perp,i}|\,\mathbf{v}_{\perp,i}$$
3. **Individual 3D Fin Panels with Smooth Stall**:
   Each fin $k$ computes its own local angle of attack $\alpha_k$ from its local airspeed plus build-tolerance fin cant. Below $14^\circ$ it uses attached lifting theory; past $14^\circ$ it blends smoothly (cubic Hermite curve over $14^\circ\text{--}24^\circ$) into flat-plate post-stall drag ($C_{D,\text{stall}} = 1.17$):
   $$F_{N,k} = q_k S_{\text{ref}}\Big[w(\alpha_k)\,C_{N\alpha,1\text{fin}}\sin\alpha_k\cos\alpha_k + (1 - w(\alpha_k))\,C_{D,\text{stall}}\frac{S_{\text{fin}}}{S_{\text{ref}}}\sin\alpha_k|\sin\alpha_k|\Big]$$

### C. 6-DOF Rigid-Body Motion & Turning Frame Forces

1. **Translation in the Aircraft Path Frame**:
   $$m\,\ddot{\mathbf{r}} = m\mathbf{g} + \mathbf{F}_{\text{tether}} + \mathbf{R}_{ib}\mathbf{F}_{\text{aero}} + \mathbf{F}_{\text{non-inertial}}$$
   When the aircraft flies at speed $v_{ac}(t)$ and turns at rate $\Omega_z(t)$, the anchor itself accelerates at $\mathbf{a}_O = [-\dot{v}_{ac},\; -v_{ac}\Omega_z,\; 0]^T$. The exact apparent force felt by the hanging sensor is:
   $$\mathbf{F}_{\text{non-inertial}} = -m\Big(\mathbf{a}_O + 2\boldsymbol{\Omega}\times\dot{\mathbf{r}} + \dot{\boldsymbol{\Omega}}\times\mathbf{r} + \boldsymbol{\Omega}\times(\boldsymbol{\Omega}\times\mathbf{r})\Big)$$
   Here $m v_{ac}\Omega_z = m V^2/R$ is the outward centrifugal pull that swings the sensor out to $\sim 68^\circ$ in a 20 m radius turn at 22 m/s.
2. **Rotation (Euler's Equations + Quaternions)**:
   $$\mathbf{I}\,\dot{\boldsymbol{\omega}}_{\text{in}} + \boldsymbol{\omega}_{\text{in}}\times(\mathbf{I}\boldsymbol{\omega}_{\text{in}}) = \mathbf{M}_{\text{aero}} + \mathbf{M}_{\text{tether}}$$
   Orientation is tracked with a 4-number unit quaternion $\mathbf{q} = [q_w, q_x, q_y, q_z]$ so the math never hits gimbal lock even at large bank or pitch angles:
   $$\dot{\mathbf{q}} = \frac{1}{2}\mathbf{q}\otimes\begin{bmatrix}0 \\ \boldsymbol{\omega}\end{bmatrix} + 5(1 - \|\mathbf{q}\|^2)\mathbf{q}$$
3. **Linearized Dynamic Stability (Vibration Modes)**:
   Around equilibrium trim, the 12-state system is differentiated numerically into a $12\times 12$ matrix $\mathbf{A}$ whose complex eigenvalues $\lambda = \sigma \pm j\omega_d$ give every natural mode:
   $$\omega_n = |\lambda| \text{ (rad/s)}, \qquad f_n = \frac{\omega_n}{2\pi} \text{ (Hz)}, \qquad \zeta = -\frac{\sigma}{\omega_n}, \qquad t_{1/2} = \frac{\ln 2}{-\sigma}$$
   If all $\sigma < 0$ ($\zeta > 0$), small wobbles decay. If any $\sigma > 0$, that mode grows.

---

## 7. How the Full Racetrack Loop Works

Selecting **Full Loop (300m+20mR)** flies the aircraft around one complete stadium lap:
1. **Straight 1 (300 m):** Cruises at `25 m/s` (90 km/h) and smoothly slows to `22 m/s` over the final `1.5 s` before Turn 1.
2. **Turn 1 (20 m radius / 40 m diameter semicircle):** Ramps smoothly into a $63.0^\circ/\text{s}$ left turn ($2.47\,g$ lateral load), holds, and ramps smoothly back to $0$ so the total heading change is **exact $180^\circ$**.
3. **Straight 2 (300 m):** Accelerates back to `25 m/s`, flies the 300 m return leg while the sensor swings across from the turn exit, and slows back to `22 m/s` before Turn 2.
4. **Turn 2 (20 m radius / 40 m diameter semicircle):** Completes the second exact $180^\circ$ turn.
5. **Post-Turn Coast (4 s):** Accelerates back into straight flight so you can see the exit swing out of Turn 2 as well.

When `Time Histories` is checked with `Full Loop`, an extra **Top-Down Ground Track** window automatically opens showing the 300 m $\times$ 40 m aircraft loop and the sensor's actual trail colored by swing angle.

---

## 8. Exported CSV Files

Clicking **Export CSV (Shape+Sim)** (or passing `--export-csv my_run`) writes:
1. **`<prefix>_outer_shape.csv`**:
   * `body_profile`: Every `(x_mm, r_mm)` point along your nose cone, body tube, and boat-tail.
   * `fin_2d_outline`: The exact 4 corner points `(x_mm, r_mm)` of your updated fin (ready to type into SolidWorks, Onshape, or OpenRocket).
   * `fin_3d_panel`: The exact 3D `(x_mm, y_mm, z_mm)` corner coordinates for all 4 or 6 clocked fins.
   * `bridle_rig`: Exact `(x_mm, y_mm, z_mm)` of every lug and the apex, plus exact rope cut lengths in `mm`.
   * `reference_pts`: Active `CG` and `Aero_CP_0deg`.
2. **`<prefix>_sim_<scenario>.csv`** (one file per simulated scenario):
   * Complete time history: time, loop phase, aircraft `(X, Y, heading, speed, turn rate)`, sensor 3D position, swing angle, pitch, yaw error, sideslip $\beta$, roll, bridle twist, angular rates `(p, q, r)`, main towline tension, and every individual bridle leg tension.

---

## 9. When This Simulation Fails (Honest Limitations)

No engineering model captures everything. Keep these blind spots in mind when deciding whether your hardware is safe to fly:

1. **No Cable Whip, S-Waves, or Catenary Sag**:
   The 9 ft towline is treated as a straight line between the aircraft hook and the bridle junction. If the line goes completely slack during a sudden pull-up or sharp dive and then snaps tight, real cables form loops or whip waves that can cause higher snatch spikes than a single-segment spring predicts.
2. **Zero Torsional Stiffness in the Main Towline**:
   Because a 9 ft braided line twists very easily, its torsional resistance is set to zero. If you use the **1-Pt Top Single** mode, a real cable with helical copper wires can actually build up slight twist torque and unwind suddenly (making multi-point bridles much safer).
3. **No Aircraft Propeller Wash or Downwash**:
   The code assumes clean, uniform freestream air. If the 9 ft line sits inside the towing aircraft's wing downwash or fuselage wake, the sensor can experience extra buffeting and a lower-speed turbulent pocket—especially right after deployment or during a shallow climb.
4. **No Fin-to-Body Vortex Shedding or Aeroelastic Flutter**:
   At very high angles of attack ($\alpha > 20^\circ\text{--}25^\circ$), cylindrical bodies shed asymmetric Kármán vortices that can kick the sensor sideways or induce roll even if the fins are perfectly symmetric. Also, fins are treated as rigid—thin 3D-printed fins can flex or flutter at 90 km/h if not stiff enough.
5. **Steady Quasi-Static Bridle Junction**:
   The bridle apex knot is treated as massless and always in instantaneous force balance. This is very accurate while at least two legs are taut, but if **all** legs go slack at once (zero-$g$ bunt), the junction position becomes poorly defined until tension returns.
6. **Subsonic Incompressible Flow & Flat-Plate Fin Stall**:
   Valid for low-speed UAV flight (10–120 km/h, Mach $< 0.15$). The stall transition past $14^\circ$ is a smooth empirical blend rather than full CFD, so extreme tumbling angles ($> 30^\circ$) should be treated as qualitative warnings rather than exact angle predictions.
7. **Uniform Wind-Tunnel Flow (No Wall Blockage)**:
   In a small lab wind tunnel, nearby walls speed up the local flow slightly and constrain wide pendulum swings. Real tunnel damping can also appear slightly different if the tunnel has high freestream turbulence.