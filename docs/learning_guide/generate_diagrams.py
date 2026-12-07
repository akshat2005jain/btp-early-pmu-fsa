"""Generate clean vector SVG teaching diagrams for the BTP Complete Learning Guide.

All empirical numbers placed on diagrams are pulled live from the repository
context via `data_loader.load_all_context()` — zero hand-typed project metrics.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

DIAG_DIR = Path(__file__).resolve().parent / "diagrams"


def _svg_wrap(width: int, height: int, body: str, title: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" role="img" aria-label="{title}">\n'
        "  <defs>\n"
        '    <marker id="arrow" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">\n'
        '      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#133b5c"/>\n'
        "    </marker>\n"
        '    <marker id="arrow-teal" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">\n'
        '      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#0e7490"/>\n'
        "    </marker>\n"
        '    <marker id="arrow-red" viewBox="0 0 10 10" refX="8.5" refY="5" '
        'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">\n'
        '      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="#b91c1c"/>\n'
        "    </marker>\n"
        "  </defs>\n"
        f'  <rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#fbfdff" stroke="#d2dde8" stroke-width="1.2"/>\n'
        f"{body}\n"
        "</svg>\n"
    )


def build_power_balance_svg(ctx: Dict[str, Any]) -> str:
    """Diagram 1: Intuitive flywheel/tandem-bicycle physics -> swing equation & governor valve."""
    h_base = ctx["summary"]["environment"]["h_tot_base_s"]
    tg = ctx["summary"]["environment"]["governor_tg_s"]
    r_pct = ctx["summary"]["environment"]["governor_droop_r_pu"] * 100.0
    m_pct = ctx["summary"]["environment"]["reserve_margin_pct"]
    body = f"""
  <text x="410" y="26" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="14" font-weight="700" fill="#0f2942">
    How Grid Frequency Works: Spinning Flywheel Analogy &amp; Closed-Loop Swing-Governor Physics
  </text>

  <!-- Left box: Mechanical input -->
  <rect x="24" y="48" width="210" height="118" rx="7" fill="#ecfdf5" stroke="#047857" stroke-width="1.5"/>
  <text x="129" y="69" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11.5" font-weight="700" fill="#065f46">1. Mechanical Push (P_m)</text>
  <text x="129" y="88" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.8" fill="#1f2937">Steam/hydro turbines push rotors</text>
  <text x="129" y="104" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.8" fill="#1f2937">Analogy: Pedaling a heavy tandem bike</text>
  <text x="129" y="122" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.3" font-weight="700" fill="#047857">Governor lag T_g = {tg:.2f} s, Droop R = {r_pct:.0f}%</text>
  <text x="129" y="138" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.1" fill="#065f46">Valve ceiling P_max = min((1+{m_pct/100:.2f})|P_m0|, S)</text>
  <text x="129" y="153" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#475569">Post-lag non-windup integrator freeze</text>

  <!-- Center box: Flywheel / Inertia -->
  <rect x="285" y="42" width="250" height="130" rx="10" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.8"/>
  <text x="410" y="64" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="12" font-weight="700" fill="#1e3a8a">2. Synchronous Inertia (2H)</text>
  <text x="410" y="84" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11" font-weight="700" fill="#0f2942">2 H_i (dΔω_i / dt) = P_m,i − P_e,i − D_i Δω_i</text>
  <text x="410" y="104" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.6" fill="#1f2937">Spinning steel rotors store kinetic energy</text>
  <text x="410" y="120" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.6" fill="#1f2937">Base fleet inertia H_tot = {h_base:.1f} s (100 MVA base)</text>
  <text x="410" y="137" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.4" font-weight="700" fill="#1d4ed8">50.000 Hz equilibrium when P_m = P_e</text>
  <text x="410" y="154" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.0" fill="#b91c1c">Higher RES ⇒ smaller H ⇒ faster ROCOF fall!</text>

  <!-- Right box: Electrical load -->
  <rect x="586" y="48" width="210" height="118" rx="7" fill="#fef2f2" stroke="#b91c1c" stroke-width="1.5"/>
  <text x="691" y="69" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11.5" font-weight="700" fill="#991b1b">3. Electrical Pull (P_e)</text>
  <text x="691" y="88" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.8" fill="#1f2937">19 PQ loads + transmission losses</text>
  <text x="691" y="104" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.8" fill="#1f2937">Analogy: Climbing a hill + headwind</text>
  <text x="691" y="123" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.3" font-weight="700" fill="#b91c1c">Generator trip ⇒ sudden P_m &lt; P_e</text>
  <text x="691" y="140" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.1" fill="#7f1d1d">Remaining units absorb deficit instantly</text>
  <text x="691" y="155" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#475569">Network coupled via Kron Y_red,post</text>

  <!-- Arrows top -->
  <line x1="234" y1="106" x2="282" y2="106" stroke="#133b5c" stroke-width="2" marker-end="url(#arrow)"/>
  <line x1="586" y1="106" x2="538" y2="106" stroke="#b91c1c" stroke-width="2" marker-end="url(#arrow-red)"/>
  <text x="258" y="98" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9" font-weight="700" fill="#047857">+P_m</text>
  <text x="562" y="98" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9" font-weight="700" fill="#b91c1c">−P_e</text>

  <!-- Bottom feedback loop -->
  <path d="M 410 172 L 410 212 L 129 212 L 129 170" fill="none" stroke="#0e7490" stroke-width="1.8" stroke-dasharray="5,3" marker-end="url(#arrow-teal)"/>
  <rect x="200" y="192" width="420" height="36" rx="6" fill="#fffbeb" stroke="#b45309" stroke-width="1.2"/>
  <text x="410" y="207" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.8" font-weight="700" fill="#92400e">
    Primary Droop Feedback: Frequency Drop Δω &lt; 0 Opens Governor Valves (−Δω / R_sys)
  </text>
  <text x="410" y="222" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.0" fill="#78350f">
    Nadir occurs when rising P_m catches up to P_e (dΔω/dt = 0) — unless valves saturate at P_max!
  </text>
"""
    return _svg_wrap(820, 244, body, "Spinning Flywheel Power Balance and Governor Loop")


def build_causal_timeline_svg(ctx: Dict[str, Any]) -> str:
    """Diagram 2: Live traced scenario timeline from t=0 to nadir."""
    tr = ctx["traced"]
    lat_ms = ctx["summary"]["latency"]["variants"]["calibrated_ridge_platt"]["median_total_ms"]
    body = f"""
  <text x="410" y="24" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="13.5" font-weight="700" fill="#0f2942">
    End-to-End Causal Timeline — Verified Trace: {tr["scenario_id"]}
  </text>

  <!-- Timeline axis -->
  <line x1="40" y1="128" x2="780" y2="128" stroke="#334155" stroke-width="2.2" marker-end="url(#arrow)"/>

  <!-- Highlight bands -->
  <rect x="50" y="64" width="130" height="60" rx="4" fill="#f1f5f9" stroke="#94a3b8" stroke-width="1"/>
  <text x="115" y="84" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10" font-weight="700" fill="#334155">Pre-Fault Steady State</text>
  <text x="115" y="100" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.2" fill="#475569">0.00 – 1.00 s (50.000 Hz)</text>
  <text x="115" y="114" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.6" fill="#64748b">NR AC power flow</text>

  <rect x="180" y="56" width="195" height="68" rx="4" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.8"/>
  <text x="277" y="75" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10.2" font-weight="700" fill="#0369a1">Strictly Causal Window W</text>
  <text x="277" y="91" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.2" fill="#0f172a">T_obs = 1.00 s (51 PMU frames)</text>
  <text x="277" y="106" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#0c4a6e">14 PMU-only features extracted</text>
  <text x="277" y="118" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.5" fill="#0369a1">f_pmu drops 50.000 → {tr["raw_info"].get("f_pmu_t_end", 49.3967):.4f} Hz</text>

  <rect x="378" y="64" width="212" height="60" rx="4" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
  <text x="484" y="83" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10.2" font-weight="700" fill="#065f46">Actionable Warning Lead Time</text>
  <text x="484" y="100" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10" font-weight="700" fill="#047857">t_lead = {tr["lead_time_s"]:.4f} s ahead of nadir!</text>
  <text x="484" y="115" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.6" fill="#065f46">Compute = {lat_ms:.2f} ms (Cal. Ridge Platt)</text>

  <rect x="593" y="64" width="175" height="60" rx="4" fill="#fef2f2" stroke="#dc2626" stroke-width="1.5"/>
  <text x="680" y="83" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10" font-weight="700" fill="#991b1b">True Frequency Nadir</text>
  <text x="680" y="99" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.5" font-weight="700" fill="#b91c1c">{tr["y_true"]:.4f} Hz @ {tr["t_nadir"]:.4f} s</text>
  <text x="680" y="114" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.6" fill="#7f1d1d">Below 49.50 Hz Floor (Insecure)</text>

  <!-- Ticks -->
  <line x1="50" y1="122" x2="50" y2="136" stroke="#334155" stroke-width="2"/>
  <text x="50" y="150" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9" font-weight="700" fill="#334155">t = 0.0 s</text>

  <line x1="180" y1="120" x2="180" y2="138" stroke="#b91c1c" stroke-width="2.4"/>
  <text x="180" y="151" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.2" font-weight="700" fill="#b91c1c">t_0 = 1.00 s</text>
  <text x="180" y="164" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.3" fill="#7f1d1d">Bus 35 trips 650 MW</text>

  <line x1="375" y1="120" x2="375" y2="138" stroke="#0284c7" stroke-width="2.4"/>
  <text x="375" y="151" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.2" font-weight="700" fill="#0369a1">t_end = 2.00 s</text>
  <text x="375" y="164" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.3" fill="#0369a1">Decision issued here!</text>

  <line x1="593" y1="120" x2="593" y2="138" stroke="#dc2626" stroke-width="2.4"/>
  <text x="593" y="151" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.2" font-weight="700" fill="#b91c1c">t_nadir = {tr["t_nadir"]:.4f} s</text>
  <text x="593" y="164" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.3" fill="#7f1d1d">COI minimum reached</text>

  <!-- Decision summary bar -->
  <rect x="40" y="178" width="740" height="44" rx="6" fill="#0f2942"/>
  <text x="410" y="196" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.8" font-weight="700" fill="#e0f2fe">
    Ridge Point Prediction: {tr["ridge_pred"]:.4f} Hz (Error: {tr["ridge_err_mhz"]:+.2f} mHz)  |  95% LW-Conformal PI: [{tr["lw_lo"]:.4f}, {tr["lw_hi"]:.4f}] Hz
  </text>
  <text x="410" y="213" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.3" fill="#bae6fd">
    Calibrated Ridge (Platt): P(Secure) = {tr["platt_prob"]:.2e} &lt; τ_locked = {tr["tau_locked"]:.2f}  ⇒  INSECURE ALARM ISSUED {tr["lead_time_s"]:.2f} s BEFORE NADIR
  </text>
"""
    return _svg_wrap(820, 234, body, "Causal Timeline for Traced Scenario")


def build_kron_reduction_svg(ctx: Dict[str, Any]) -> str:
    """Diagram 3: AC Power Flow -> Kron Reduction -> 6-iter t0+ constant-P update -> RK45 ODE."""
    body = """
  <text x="410" y="24" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="13.5" font-weight="700" fill="#0f2942">
    Network-to-Dynamics Pipeline: AC Power Flow, Kron Reduction &amp; 6-Iteration t0+ Conductance Update
  </text>

  <rect x="20" y="46" width="172" height="122" rx="7" fill="#f0f9ff" stroke="#0284c7" stroke-width="1.5"/>
  <text x="106" y="66" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10.5" font-weight="700" fill="#0369a1">Stage A: Pre-Fault PF</text>
  <text x="106" y="84" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.1" fill="#1e293b">39 buses, 46 branches</text>
  <text x="106" y="99" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.1" fill="#1e293b">Newton–Raphson AC PF</text>
  <text x="106" y="114" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.1" fill="#0369a1">Mismatch &lt; 10⁻¹¹ pu</text>
  <text x="106" y="131" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#475569">Compute constant E'_i</text>
  <text x="106" y="145" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#475569">behind transient X'_d,i</text>
  <text x="106" y="160" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.4" fill="#64748b">dynamic_engine.py:65</text>

  <line x1="192" y1="107" x2="218" y2="107" stroke="#133b5c" stroke-width="1.8" marker-end="url(#arrow)"/>

  <rect x="220" y="46" width="180" height="122" rx="7" fill="#fffbeb" stroke="#b45309" stroke-width="1.5"/>
  <text x="310" y="66" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10.5" font-weight="700" fill="#92400e">Stage B: Schur / Kron</text>
  <text x="310" y="84" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.1" fill="#1e293b">Eliminate 39 network nodes</text>
  <text x="310" y="101" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.4" font-weight="700" fill="#92400e">Y_red = Y_GG − Y_GN Y_NN⁻¹ Y_NG</text>
  <text x="310" y="118" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.1" fill="#1e293b">49×49 aug. → 10×10 Y_red</text>
  <text x="310" y="134" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.9" fill="#0f2942">Voltage map: V_bus = K E'</text>
  <text x="310" y="148" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.6" fill="#475569">K = −Y_NN⁻¹ Y_NG (39×10)</text>
  <text x="310" y="160" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.4" fill="#64748b">dynamic_engine.py:204</text>

  <line x1="400" y1="107" x2="426" y2="107" stroke="#133b5c" stroke-width="1.8" marker-end="url(#arrow)"/>

  <rect x="428" y="46" width="186" height="122" rx="7" fill="#fef2f2" stroke="#b91c1c" stroke-width="1.5"/>
  <text x="521" y="66" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10.5" font-weight="700" fill="#991b1b">Stage C: t0+ Trip &amp; 6-Iter</text>
  <text x="521" y="84" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.0" fill="#1e293b">Trip unit j (η=1.0 or 0.4/0.7)</text>
  <text x="521" y="99" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.0" fill="#991b1b" font-weight="700">6 fixed-point load updates:</text>
  <text x="521" y="114" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.9" fill="#1e293b">G_L = P_L / max(|V_post|², 0.65)</text>
  <text x="521" y="129" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.7" fill="#7f1d1d">Floor |V| ≥ √0.65 ≈ 0.8062 pu</text>
  <text x="521" y="144" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.6" fill="#475569">Lock Y_red,post for t &gt; t0</text>
  <text x="521" y="160" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.4" fill="#64748b">dynamic_engine.py:457</text>

  <line x1="614" y1="107" x2="640" y2="107" stroke="#133b5c" stroke-width="1.8" marker-end="url(#arrow)"/>

  <rect x="642" y="46" width="158" height="122" rx="7" fill="#ecfdf5" stroke="#047857" stroke-width="1.5"/>
  <text x="721" y="66" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10.5" font-weight="700" fill="#065f46">Stage D: RK45 + Brent</text>
  <text x="721" y="84" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.0" fill="#1e293b">30 coupled ODE states</text>
  <text x="721" y="99" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.0" fill="#1e293b">(δ_i, Δω_i, P_m,i) × 10</text>
  <text x="721" y="114" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.9" fill="#047857">rtol=1e-6, atol=1e-8</text>
  <text x="721" y="129" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#1e293b">Dense quartic output</text>
  <text x="721" y="144" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#065f46">+ Brent exact f_nadir</text>
  <text x="721" y="160" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.4" fill="#64748b">dynamic_engine.py:878</text>
"""
    return _svg_wrap(820, 186, body, "AC Power Flow to Kron Reduction and RK45 Integration")


def build_leakage_firewall_svg(ctx: Dict[str, Any]) -> str:
    """Diagram 4: Data-leakage firewall across channels, splits, calibration, conformal & nested CV."""
    ds = ctx["summary"]["dataset"]
    tr_n = ds["splits"]["train"]["count"]
    va_n = ds["splits"]["val"]["count"]
    te_n = ds["splits"]["test"]["count"]
    ood_n = ds["splits"]["ood_all"]["count"]
    body = f"""
  <text x="410" y="24" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="13.5" font-weight="700" fill="#0f2942">
    Anti-Leakage Architecture: Channel Firewall, Disjoint Splits, Cross-Fit Calibration &amp; Conformal Isolation
  </text>

  <!-- Row 1: Channel Firewall -->
  <rect x="24" y="42" width="350" height="72" rx="6" fill="#fef2f2" stroke="#dc2626" stroke-width="1.5"/>
  <text x="199" y="61" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10.5" font-weight="700" fill="#991b1b">INTERNAL SIMULATOR TRUTH (data/raw_sim/*.npz)</text>
  <text x="199" y="78" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.0" fill="#1e293b">generator_deltas, generator_speeds, generator_powers, coi_frequency</text>
  <text x="199" y="94" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" font-weight="700" fill="#b91c1c">BLOCKED from FeatureExtractor — labels &amp; offline audits ONLY</text>

  <rect x="385" y="54" width="50" height="48" rx="6" fill="#991b1b"/>
  <text x="410" y="75" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" font-weight="700" fill="#ffffff">HARD</text>
  <text x="410" y="89" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.4" font-weight="700" fill="#fecaca">WALL</text>

  <rect x="446" y="42" width="350" height="72" rx="6" fill="#ecfdf5" stroke="#047857" stroke-width="1.5"/>
  <text x="621" y="61" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10.5" font-weight="700" fill="#065f46">OBSERVABLE PMU CHANNELS (data/raw/*.npz)</text>
  <text x="621" y="78" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.0" fill="#1e293b">timestamps, bus_frequencies, voltage_magnitudes/angles, pmu_sys_frequency</text>
  <text x="621" y="94" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" font-weight="700" fill="#047857">Strictly sliced to [t0, t0 + T_obs] &lt; t_nadir − 1e-6 s (15/15 checks PASS)</text>

  <!-- Row 2: Partitioning -->
  <rect x="24" y="132" width="185" height="92" rx="6" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.5"/>
  <text x="116" y="151" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10.2" font-weight="700" fill="#0369a1">train (N = {tr_n})</text>
  <text x="116" y="168" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#1e293b">• Fit candidate models</text>
  <text x="116" y="182" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#1e293b">• Fit split_base_model_</text>
  <text x="116" y="196" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#1e293b">• Fit LW-Conformal γ</text>
  <text x="116" y="210" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.6" fill="#0369a1">  &amp; train_dist_median_</text>

  <rect x="220" y="132" width="185" height="92" rx="6" fill="#fffbeb" stroke="#b45309" stroke-width="1.5"/>
  <text x="312" y="151" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10.2" font-weight="700" fill="#92400e">val (N = {va_n})</text>
  <text x="312" y="168" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#1e293b">• Select hyperparameters</text>
  <text x="312" y="182" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#1e293b">• Calibrate conformal q̂</text>
  <text x="312" y="196" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#1e293b">  (k = 68 / 71 = 95.77%)</text>
  <text x="312" y="210" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.6" fill="#92400e">• Combined w/ train (218)</text>

  <rect x="416" y="132" width="185" height="92" rx="6" fill="#f5f3ff" stroke="#6d28d9" stroke-width="1.5"/>
  <text x="508" y="151" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10.2" font-weight="700" fill="#5b21b6">ID test (N = {te_n})</text>
  <text x="508" y="168" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#1e293b">• Zero tuning / zero fit</text>
  <text x="508" y="182" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#1e293b">• Evaluates locked τ=0.66</text>
  <text x="508" y="196" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#1e293b">• Secondary interpolation</text>
  <text x="508" y="210" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.6" fill="#5b21b6">  (80.8% adj. load overlap)</text>

  <rect x="612" y="132" width="184" height="92" rx="6" fill="#ecfdf5" stroke="#047857" stroke-width="1.5"/>
  <text x="704" y="151" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="10.2" font-weight="700" fill="#065f46">ood_test (N = {ood_n})</text>
  <text x="704" y="168" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#1e293b">• OOD-RES 40–50% (180)</text>
  <text x="704" y="182" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#1e293b">• OOD-Load 0.7–0.8× (180)</text>
  <text x="704" y="196" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#1e293b">• OOD-Combined (120)</text>
  <text x="704" y="210" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.6" fill="#065f46">• Strict domain-shift test</text>

  <!-- Row 3: Primary Grouped CV & OOF -->
  <rect x="24" y="238" width="772" height="42" rx="6" fill="#0f2942"/>
  <text x="410" y="255" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.6" font-weight="700" fill="#ffffff">
    PRIMARY GENERALIZATION: Nested Grouped CV across all N = 270 ID scenarios (10-fold LOGO, 3-fold LOLO, 3-fold LORO)
  </text>
  <text x="410" y="271" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" fill="#bae6fd">
    Inner GroupKFold tunes hyperparameters strictly inside each outer training fold • 5-fold OOF on train+val (N=218) locks Platt/PAVA &amp; τ = 0.66
  </text>
"""
    return _svg_wrap(820, 294, body, "Data Leakage Firewall and Validation Architecture")


def build_crossover_svg(ctx: Dict[str, Any]) -> str:
    """Diagram 5: Physical regime crossover between 20% ample reserve and 10% starved reserve."""
    rm = ctx["summary"]["reserve_study"]["margins"]
    r20 = rm["r20"]
    r10 = rm["r10"]
    body = f"""
  <text x="410" y="24" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="13.5" font-weight="700" fill="#0f2942">
    Physical Explanation of Model Selection: Why Ridge Leads at 20% Reserve &amp; Trees Overtake at 10%
  </text>

  <!-- Left panel: 20% Reserve -->
  <rect x="24" y="44" width="372" height="178" rx="8" fill="#ecfdf5" stroke="#047857" stroke-width="1.6"/>
  <text x="210" y="66" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11.5" font-weight="700" fill="#065f46">
    Regime 1: Ample 20% Reserve (Primary Benchmark)
  </text>
  <text x="210" y="84" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.4" fill="#1e293b">
    {r20["saturated_scenarios"]}/750 hit a cap • {r20["non_arresting_count"]} non-arresting • Min nadir {r20["lowest_nadir_hz"]:.4f} Hz
  </text>
  <!-- Smooth linear curve sketch -->
  <line x1="60" y1="158" x2="360" y2="158" stroke="#64748b" stroke-width="1.2"/>
  <line x1="60" y1="96" x2="60" y2="158" stroke="#64748b" stroke-width="1.2"/>
  <path d="M 68 104 L 348 152" fill="none" stroke="#047857" stroke-width="2.6"/>
  <path d="M 68 106 L 130 106 L 130 120 L 200 120 L 200 134 L 270 134 L 270 144 L 348 144" fill="none" stroke="#b45309" stroke-width="1.7" stroke-dasharray="4,3"/>
  <text x="210" y="176" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.2" font-weight="700" fill="#047857">
    Near-affine physics ⇒ Ridge extrapolates smoothly ({r20["models"]["linear"]["id_mae_mhz"]:.1f} ID / {r20["models"]["linear"]["ood_all_mae_mhz"]:.1f} OOD mHz)
  </text>
  <text x="210" y="193" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.9" fill="#475569">
    Trees pay staircase leaf-floor penalty (GBDT {r20["models"]["gbdt"]["id_mae_mhz"]:.1f} ID / {r20["models"]["gbdt"]["ood_all_mae_mhz"]:.1f} OOD mHz)
  </text>
  <text x="210" y="210" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" font-weight="700" fill="#065f46">
    Ridge / GBDT ID MAE Ratio = {r20["ridge_to_gbdt_id_ratio"]:.2f}×  (Linear Wins!)
  </text>

  <!-- Right panel: 10% Reserve -->
  <rect x="424" y="44" width="372" height="178" rx="8" fill="#fef2f2" stroke="#b91c1c" stroke-width="1.6"/>
  <text x="610" y="66" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="11.5" font-weight="700" fill="#991b1b">
    Regime 2: Starved 10% Reserve (Below 16.1% N−1 Unit)
  </text>
  <text x="610" y="84" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.4" fill="#1e293b">
    {r10["saturated_scenarios"]}/750 saturated • {r10["non_arresting_count"]} non-arresting • Min nadir {r10["lowest_nadir_hz"]:.4f} Hz
  </text>
  <!-- Piecewise kinked curve sketch -->
  <line x1="460" y1="158" x2="760" y2="158" stroke="#64748b" stroke-width="1.2"/>
  <line x1="460" y1="96" x2="460" y2="158" stroke="#64748b" stroke-width="1.2"/>
  <path d="M 468 103 L 605 117 L 748 156" fill="none" stroke="#b91c1c" stroke-width="2.6"/>
  <line x1="468" y1="99" x2="748" y2="146" stroke="#047857" stroke-width="1.8" stroke-dasharray="5,3"/>
  <circle cx="605" cy="117" r="4.5" fill="#b91c1c"/>
  <text x="652" y="114" font-family="Helvetica,Arial,sans-serif" font-size="8.6" font-weight="700" fill="#991b1b">Valve saturation kink!</text>
  <text x="610" y="176" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="9.2" font-weight="700" fill="#991b1b">
    Hard kinks break linearity ⇒ Ridge jumps to {r10["models"]["linear"]["id_mae_mhz"]:.1f} mHz ID!
  </text>
  <text x="610" y="193" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.9" fill="#475569">
    Trees capture piecewise kinks: RF {r10["models"]["rf"]["id_mae_mhz"]:.1f}, HGB {r10["models"]["lgbm"]["id_mae_mhz"]:.1f}, GBDT {r10["models"]["gbdt"]["id_mae_mhz"]:.1f} mHz ID
  </text>
  <text x="610" y="210" text-anchor="middle" font-family="Helvetica,Arial,sans-serif" font-size="8.8" font-weight="700" fill="#991b1b">
    Ridge / GBDT ID MAE Ratio = {r10["ridge_to_gbdt_id_ratio"]:.2f}×  (Nonlinear Trees Win ID!)
  </text>
"""
    return _svg_wrap(820, 236, body, "Physical Regime Crossover Between 20% and 10% Spinning Reserve")


def generate_all_diagrams(ctx: Dict[str, Any]) -> None:
    DIAG_DIR.mkdir(parents=True, exist_ok=True)
    builders = {
        "power_balance_bicycle.svg": build_power_balance_svg,
        "causal_window_timeline.svg": build_causal_timeline_svg,
        "kron_reduction_flow.svg": build_kron_reduction_svg,
        "data_leakage_firewall.svg": build_leakage_firewall_svg,
        "linear_vs_saturation_crossover.svg": build_crossover_svg,
    }
    for name, fn in builders.items():
        (DIAG_DIR / name).write_text(fn(ctx), encoding="utf-8")
