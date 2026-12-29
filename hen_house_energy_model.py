"""Day-by-day energy and carbon model for the closed laying-hen house study.

Simulates two internal configurations (four-tier multideck cages; single-level
floor system) of the same 12 m x 100 m x 3 m closed house under two climate
scenarios (central Saudi Arabia; Germany) over the 560-day (80-week)
production cycle, and produces every quantitative table of the manuscript:

  - stage-representative days                         (Table 3)
  - cycle energy, cost, and Scope 2 emissions         (Table 4)
  - harmonized-capacity run (10,800 hens both houses) (Table 5)
  - sensitivities: insulation, winter minimum
    ventilation, gas heating with heat recovery,
    photovoltaic self-consumption, 2027 tariff,
    placement date                                    (Table 7)
  - connected-load checks and standby-generator
    sizing                                            (Table 2 / Sec. 2.6)

Method summary
  * Quasi-steady sensible heat balance per day (Eq. 1): conduction (Eq. 2) +
    infiltration + ventilation loss (Eq. 3) against CIGR animal heat
    (Eqs. 4-6) and a constant equipment sensible gain.
  * The CIGR sensible/latent split is evaluated at the indoor setpoint
    (Eqs. 5-6); the latent share drives moisture-balance minimum ventilation.
  * Outdoor temperature is a sinusoidal annual cycle; outdoor relative
    humidity follows a seasonal cycle (Germany 80% winter / 65% summer;
    Saudi Arabia 45% winter / 22% summer design means).
  * Tunnel ventilation is staged with the temperature excess above setpoint;
    evaporative pads run above 30 C outdoor temperature.
  * Gas + heat-recovery scenario: 45% sensible recovery on the exhaust-air
    stream is applied inside the heat balance (not as post-hoc scaling),
    the gas heater is 85% efficient and sized to the design load, and
    heat-recovery fans add 4,500 kWh per cycle on heating days.
  * PV scenario: 140 kWp, 1,850 kWh/kWp/yr, 4% losses, 365.25-day year;
    self-consumption = 60% daylight load share x 75% hourly coincidence
    = 45% of cycle load (gross generation exceeds daylight-hour load).
"""

import math
import json

# ------------------------------------------------------------------ envelope
A_WALL, A_ROOF, A_FLOOR = 2 * (12 + 100) * 3, 12 * 100, 12 * 100   # m2
UW, UR, UF = 0.35, 0.30, 0.10            # W/m2K wall/roof/floor-on-ground
UA = A_WALL * UW + A_ROOF * UR + A_FLOOR * UF                          # 715 W/K
V_HOUSE, RHO, CP, LHV = 3600.0, 1.2, 1006.0, 2454.0   # LHV in J/g for g/s moisture
K_INF = 0.2 / 3600.0 * V_HOUSE * RHO * CP   # 0.2 ACH infiltration = 241 W/K

PROP_BIRD = 0.63   # share of non-HVAC base load scaling with flock size
                  # (feeding 4.40 + egg 3.70 + manure 4.50 + drinking 1.00 kW
                  #  of 21.70 kW non-HVAC non-heating connected load)

def xsat(t):
    """Saturation humidity ratio, g/kg (Magnus formula at 101.325 kPa)."""
    es = 611.2 * math.exp(17.62 * t / (243.12 + t))
    return 0.622 * es / (101325 - 0.378 * es) * 1000

def tout(d, climate):
    if climate == "SA":       # Buraydah: Jan mean 13.5 C, Jul 36 C; cycle starts Sep 1
        return 24.75 - 11.25 * math.cos(2 * math.pi * ((243 + d) % 365 - 15) / 365)
    return 9.9 - 9.4 * math.cos(2 * math.pi * (d % 365 - 15) / 365)   # Germany, start Jan 1

def rh_out(d, climate):
    """Seasonal outdoor RH: Germany 80% Jan / 65% Jul; Saudi Arabia 45% Jan / 22% Jul."""
    if climate == "SA":
        return 0.335 + 0.115 * math.cos(2 * math.pi * ((243 + d) % 365 - 15) / 365)
    return 0.725 + 0.075 * math.cos(2 * math.pi * (d % 365 - 15) / 365)

def growth(d):
    wp = [(0, .040), (7, .065), (28, .240), (56, .620), (84, 1.050),
          (112, 1.380), (119, 1.450), (160, 1.750), (200, 1.900), (560, 1.900)]
    for (d0, m0), (d1, m1) in zip(wp, wp[1:]):
        if d <= d1:
            return m0 + (m1 - m0) * (d - d0) / (d1 - d0)
    return 1.9

def setpoint(d):
    return max(20.0, 33.0 - 2.0 * d / 7.0)   # 33 C brooding, -2 K/wk to 20 C at wk 7

def lay_rate(d):
    age = d / 7.0                      # age in weeks (chicks placed day-old on d=0)
    if age < 18: return 0.0
    if age < 22: return min(0.93, 0.10 + 0.2075 * (age - 18))
    if age < 60: return 0.93
    return max(0.82, 0.93 - 0.0055 * (age - 60))   # 82% at week 80

# ------------------------------------------------------------------ systems
SYS = {
    "MD": dict(placed=21500, peak=20480, cage=True, tunnel_n=10, pad_kw=2.20,
               heat_cap=180.0, base=80.4, minvent_winter=0.70),
    "FL": dict(placed=11350, peak=10800, cage=False, tunnel_n=9, pad_kw=1.50,
               heat_cap=150.0, base=54.2, minvent_winter=0.95),
}
FAN_KW, FAN_M3H = 1.10, 41000.0    # per 50-inch tunnel fan (nameplate)
EGG_MASS = 0.062                   # kg/egg
V_TUN = {s: SYS[s]["tunnel_n"] * FAN_M3H / 3600 for s in SYS}      # m3/s
P_TUN = {s: SYS[s]["tunnel_n"] * FAN_KW for s in SYS}              # 11.00 / 9.90 kW
V_MOIST_FLOOR = 0.35      # m3/h/kg outside heating season (air quality)
BROOD_VENT = 0.55         # m3/h/chick brooding air-quality floor
REAR_VENT = 0.60          # m3/h/kg rearing winter floor
CHICK_PHI = 10.0          # W/kg^0.75 chick total heat (weeks 1-2), 60% sensible
EQUIP_GAIN = {"MD": 1.8, "FL": 1.5}   # kW sensible equipment gain (Eq. 1)

def sfrac_hpu(cage, t):
    """CIGR house-level sensible heat, W/hpu, at indoor temperature t (Eqs. 5-6)."""
    base = 1000 + 20 * (20 - t)
    if cage:
        return 0.67 * base - 9.80e-8 * t ** 6
    return 0.64 * base - 0.240 * t ** 2

def vent_power(v_tun, p_tun, v):
    """Staged fan curve: min-vent fans -> full tunnel complement, linear in airflow."""
    a = [(0.0, 0.55), (5.0, 2.60), (v_tun, p_tun)]
    if v <= a[0][0]: return a[0][1]
    for (v0, p0), (v1, p1) in zip(a, a[1:]):
        if v <= v1: return p0 + (p1 - p0) * (v - v0) / (v1 - v0)
    return a[-1][1]

def simulate(s, climate, cap=None, u_scale=1.0, minvent_win=None, hrv=0.0,
             start_shift=0, resized=False):
    """One 560-day run. hrv>0 activates the gas + heat-recovery scenario
    (electric heating off, gas heater uncapped, HRV fans added later)."""
    cfg = dict(SYS[s])
    v_tun, p_tun = V_TUN[s], P_TUN[s]
    if resized:                # cage house fitted with the floor-house tunnel/pad set
        v_tun, p_tun, cfg["pad_kw"] = V_TUN["FL"], P_TUN["FL"], SYS["FL"]["pad_kw"]
    capfrac = 1.0
    if cap is not None:
        capfrac = cap / SYS[s]["peak"]
        cfg["placed"] = SYS[s]["placed"] * capfrac
        cfg["peak"] = cap
    if minvent_win is not None:
        cfg["minvent_winter"] = minvent_win
    UA_s = (A_WALL * UW + A_ROOF * UR) * u_scale + A_FLOOR * UF   # walls + roof
    base_kwh = cfg["base"] * (PROP_BIRD * capfrac + 1 - PROP_BIRD)  # kWh/d
    E = dict(vent=0.0, pad=0.0, heat=0.0, base=0.0, gas=0.0, hrvfan=0.0)
    daily = []            # total kWh per day (for monthly SA billing)
    eggs = 0.0
    weekly = [dict(vent=0.0, pad=0.0, heat=0.0, base=0.0) for _ in range(80)]
    heat_days = 0
    capped_days = 0
    for d in range(560):
        To = tout(d + start_shift, climate)
        if climate == "DE" and d < 7 and start_shift == 0:
            To = -2.0                      # brooding week at winter design condition
        Tsp = setpoint(d)
        m = growth(d)
        # mortality: linear placed->peak over rearing (119 d), 0.5%/month in lay
        if d <= 119:
            n = cfg["placed"] + (cfg["peak"] - cfg["placed"]) * d / 119.0
        else:
            n = cfg["peak"] * (1 - 0.005) ** ((d - 119) / 30.4)
        bio = n * m
        # ---------------- animal heat and moisture (Eqs. 4-6)
        if d < 14:
            phi_tot = CHICK_PHI * m ** 0.75        # W/bird total
            phi_s = 0.60 * phi_tot                 # 60% sensible for chicks
        else:
            Y2 = lay_rate(d) * EGG_MASS if d >= 119 else 0.0
            phi_tot20 = (6.28 if cfg["cage"] else 6.8) * m ** 0.75 + 25 * Y2
            base_hpu = 1000 + 20 * (20 - Tsp)      # total heat per hpu at Tsp
            phi_tot = phi_tot20 * base_hpu / 1000.0        # W/bird at Tsp
            phi_s = phi_tot20 / 1000.0 * sfrac_hpu(cfg["cage"], Tsp)  # W/bird
        phi_s_house = phi_s * n                                  # W sensible
        mw = max(0.0, (phi_tot - phi_s) * n) / LHV               # g/s moisture
        # ---------------- minimum ventilation (moisture balance + floors)
        x_in = 0.70 * xsat(Tsp)
        x_out = rh_out(d + start_shift, climate) * xsat(To)
        dx = max(0.5, x_in - x_out)                              # g/kg
        v_moist = mw / (dx * RHO)                                # m3/s
        if d < 14:
            v_floor = BROOD_VENT * n / 3600.0
        elif d < 119:
            v_floor = (REAR_VENT if To < Tsp else V_MOIST_FLOOR) * bio / 3600.0
        else:
            v_floor = (cfg["minvent_winter"] if To < Tsp else V_MOIST_FLOOR) * bio / 3600.0
        v_air = max(v_moist, v_floor)
        # ---------------- tunnel / pad mode
        if To > Tsp + 1:
            frac = min(1.0, (To - Tsp - 1) / 5.0)
            v = v_air + frac * (v_tun - v_air)
            pad = cfg["pad_kw"] * max(0.0, min(1.0, (To - 30.0) / 4.0))
        else:
            v, pad = v_air, 0.0
        # ---------------- heating (Eq. 1); HRV reduces the ventilation loss term
        sens = phi_s_house / 1000.0 + EQUIP_GAIN[s]              # kW gains
        K = UA_s + K_INF + RHO * CP * v * (1 - hrv)
        heat = max(0.0, (K * (Tsp - To) - sens * 1000.0) / 1000.0)  # kW
        if hrv > 0:
            if heat > 0: heat_days += 1
            E["gas"] += heat / 0.85 * 24            # kWh gas (85% heater)
        else:
            if heat > cfg["heat_cap"]: capped_days += 1
            heat = min(heat, cfg["heat_cap"])
            E["heat"] += heat * 24                  # kWh electric heating
        vent_kw = vent_power(v_tun, p_tun, min(v, v_tun))
        E["vent"] += vent_kw * 24; E["pad"] += pad * 24
        E["base"] += base_kwh * (0.65 if d < 14 else 1.0)
        if d >= 119: eggs += n * lay_rate(d) * EGG_MASS
        wk = min(79, d // 7)
        weekly[wk]["vent"] += vent_kw * 24; weekly[wk]["pad"] += pad * 24
        weekly[wk]["heat"] += (0.0 if hrv > 0 else heat * 24)
        weekly[wk]["base"] += base_kwh * (0.65 if d < 14 else 1.0)
        daily.append(vent_kw * 24 + pad * 24 + heat * 24 +
                     base_kwh * (0.65 if d < 14 else 1.0))
    # HRV fan energy: 4,500 kWh/cycle spread over heating days
    if hrv > 0 and heat_days:
        E["hrvfan"] = 4500.0
        daily = [dd + 4500.0 / len(daily) for dd in daily]
    E["total"] = E["vent"] + E["pad"] + E["base"] + E["heat"] + E["hrvfan"]
    E["capped_days"] = capped_days
    return E, eggs, weekly, daily

# ------------------------------------------------------------------ tariffs
EF = {"SA": 0.614, "DE": 0.344}            # kg CO2/kWh (direct-CO2 grid factors)
EF_GAS = 0.202                             # kg CO2/kWh thermal (IPCC 2006, NCV)
DE_PRICE, DE_GAS = 0.2264, 0.08            # EUR/kWh excl. VAT
USD_PER_EUR, SAR_PER_USD = 1.0695, 3.75    # ECB 24 Dec 2026; riyal peg
SA_2026, SA_2027 = (0.18, 0.22), (0.19, 0.23)   # SAR/kWh, agricultural, excl. VAT
YEARS = 560 / 365.25

def sa_bill(daily, rates=SA_2026):
    """Tiered bill in consecutive 30-day periods; threshold 200 kWh/day."""
    total = 0.0
    for i in range(0, len(daily), 30):
        chunk = daily[i:i + 30]
        use, limit = sum(chunk), 200.0 * len(chunk)
        total += rates[0] * min(use, limit) + rates[1] * max(0.0, use - limit)
    return total

# ------------------------------------------------------------------ run
R = {"base": {}, "weekly": {}, "harm": {}, "sens": {}}
for s in ("MD", "FL"):
    for c in ("SA", "DE"):
        E, eggs, weekly, daily = simulate(s, c)
        k = f"{s}-{c}"
        cost = sa_bill(daily) if c == "SA" else E["total"] * DE_PRICE
        s2 = E["total"] * EF[c] / 1000
        R["base"][k] = dict(E, eggs_kg=eggs, EI=E["total"] / eggs, cost=cost,
                            usd=cost / SAR_PER_USD if c == "SA" else cost * USD_PER_EUR,
                            s2=s2, CI=s2 * 1000 / eggs,
                            per_hen_year=E["total"] / SYS[s]["peak"] / YEARS)
        if c == "SA":
            R["base"][k]["cost2027"] = sa_bill(daily, SA_2027)
        R["weekly"][k] = weekly
        E, eggs, _, _ = simulate(s, c, cap=10800)
        R["harm"][k] = dict(total=E["total"], eggs_kg=eggs, EI=E["total"] / eggs)
E, eggs, _, _ = simulate("MD", "SA", cap=10800, resized=True)
R["harm"]["MD-SA-resized"] = dict(total=E["total"], eggs_kg=eggs, EI=E["total"] / eggs)
E, eggs, _, _ = simulate("MD", "DE", cap=10800, resized=True)
R["harm"]["MD-DE-resized"] = dict(total=E["total"], eggs_kg=eggs, EI=E["total"] / eggs)

for s in ("MD", "FL"):
    runs = {"ins_m15": dict(u_scale=0.85), "ins_p15": dict(u_scale=1.15),
            "mv050": dict(minvent_win=0.50), "mv120": dict(minvent_win=1.20),
            "july": dict(start_shift=181)}
    for label, kw in runs.items():
        E = simulate(s, "DE", **kw)[0]
        R["sens"][f"{label}-{s}"] = dict(E=E["total"], s2=E["total"] * EF["DE"] / 1000,
            chg=E["total"] / R["base"][f"{s}-DE"]["total"] - 1, capped=E["capped_days"])
    E = simulate(s, "DE", hrv=0.45)[0]
    elec = E["vent"] + E["pad"] + E["base"] + E["hrvfan"]
    s1, s2 = E["gas"] * EF_GAS / 1000, elec * EF["DE"] / 1000
    R["sens"][f"gas-{s}"] = dict(E=elec, gas=E["gas"], s1=s1, s2=s2, tot=s1 + s2,
        chg=(s1 + s2) / R["base"][f"{s}-DE"]["s2"] - 1, cost=elec * DE_PRICE + E["gas"] * DE_GAS)
    Et = R["base"][f"{s}-SA"]["total"]
    gen = 140 * 1850 * 0.96 * YEARS
    used = min(gen, 0.60 * 0.75 * Et)
    R["sens"][f"pv-{s}"] = dict(gen=gen, used=used, E=Et - used, s2=(Et - used) * EF["SA"] / 1000,
                                chg=-used / Et)

for k, v in R["base"].items():
    print(k, {a: round(b, 3) for a, b in v.items()})
for part in ("harm", "sens"):
    for k, v in R[part].items():
        print(k, {a: round(b, 3) for a, b in v.items()})
print("Stage weeks, kWh/d (vent, pad, heat, base):")
for k, w in R["weekly"].items():
    for wk in (0, 8, 34, 47, 52):
        x = w[wk]
        print(f"  {k} week {wk+1}: " + ", ".join(f"{x[a]/7:.1f}" for a in ("vent", "pad", "heat", "base"))
              + f" | total {sum(x.values())/7:.1f}")
json.dump(R, open("hen_model_results.json", "w"), indent=1)
