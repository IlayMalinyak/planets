import pandas as pd
import numpy as np
from astropy import units as u
from astropy import constants as const
import matplotlib.pyplot as plt


# ==========================================
# 1. PHYSICAL CALCULATION FUNCTIONS
# ==========================================

def calculate_mass_muller2024(radius_earth):
    """
    Calculates planet mass (Earth Masses) based on Müller et al. (2024).
    Regime 3 (Giants) is clamped to the transition mass for continuity.
    """
    R = np.array(radius_earth, dtype=float)
    M = np.full_like(R, np.nan)

    # Constants (Equation 5)
    C1, alpha1 = 1.02, 0.27
    C2, alpha2 = 0.56, 0.67

    # Breakpoints
    M_trans1 = 4.37
    R_trans1 = C1 * (M_trans1 ** alpha1)  # ~1.516 Re
    M_trans2 = 127.0
    R_trans2 = C2 * (M_trans2 ** alpha2)  # ~14.43 Re

    # 1. Small Planets
    mask_small = R <= R_trans1
    M[mask_small] = (R[mask_small] / C1) ** (1 / alpha1)

    # 2. Intermediate Planets
    mask_inter = (R > R_trans1) & (R <= R_trans2)
    M[mask_inter] = (R[mask_inter] / C2) ** (1 / alpha2)

    # 3. Giant/Inflated Planets (Clamped)
    mask_giant = R > R_trans2
    M[mask_giant] = M_trans2

    return M


def calculate_semimajor_axis_vectorized(period_days, mass_star_solar, mass_planet_earth):
    """
    Calculates Semi-Major Axis (AU) using Kepler's 3rd Law.
    Vectorized for performance.
    """
    # Convert inputs to consistent Astropy Units
    P = period_days.values * u.day
    M_star = mass_star_solar.values * u.M_sun
    M_planet = mass_planet_earth.values * u.M_earth

    # Total Mass
    M_total = M_star + M_planet

    # Kepler's 3rd Law: a^3 = (G * M_total * P^2) / (4 * pi^2)
    val_G = const.G
    val_4pi2 = 4 * np.pi ** 2

    a_cubed = (val_G * M_total * P ** 2) / val_4pi2
    a = a_cubed ** (1 / 3)

    return a.to(u.AU).value


# ==========================================
# 2. SYSTEM METRIC FUNCTIONS (Applied to Grouped Data)
# ==========================================

def calculate_outer_pair_metrics(row):
    """
    Calculates metrics for the two outermost planets in a system:
    1. Mutual Hill Radius (AU)
    2. Dimensionless Spacing (Delta)

    Expects 'row' to contain lists of planet properties sorted by period.
    """
    # Unpack lists
    periods = row['planet_Prot']
    masses_earth = row['planet_mass_earth']  # Calculated via Muller
    semimajors = row['semi_major_axis']
    mstar_solar = row['Mstar']

    # Need at least 2 planets
    if len(periods) < 2:
        return pd.Series([np.nan, np.nan], index=['mutual_hill_radius_au', 'spacing_delta'])

    # Select outer two planets (last two in sorted list)
    # [-2] is Inner of the pair, [-1] is Outer of the pair
    a_in, a_out = semimajors[-2], semimajors[-1]
    m_in_earth, m_out_earth = masses_earth[-2], masses_earth[-1]

    # Convert Planet Masses to Solar Masses for the Hill formula
    # Conversion factor: 1 M_earth approx 3.003e-6 M_sun
    m_in_sol = m_in_earth * 3.00273e-6
    m_out_sol = m_out_earth * 3.00273e-6

    # --- Mutual Hill Radius ---
    # RH = [(a_in + a_out)/2] * [(M_in + M_out) / (3 * M_star)]^(1/3)
    avg_a = (a_in + a_out) / 2.0
    mass_ratio = (m_in_sol + m_out_sol) / (3 * mstar_solar)
    rh = avg_a * (mass_ratio ** (1 / 3))

    # --- Delta Spacing ---
    # Delta = (a_out - a_in) / RH
    delta = (a_out - a_in) / rh

    return pd.Series([rh, delta], index=['mutual_hill_radius_au', 'spacing_delta'])


# ==========================================
# 3. MAIN PIPELINE
# ==========================================

def process_kepler_multiplanets(df):
    """
    Main processing pipeline.
    1. Filters and Sorts Data
    2. Calculates Per-Planet Physics (Mass, SMA)
    3. Aggregates by System
    4. Calculates System Interaction Metrics (Hill Radius)
    """
    # --- A. PRE-PROCESSING ---
    print("Filtering and Sorting Data...")

    # Filter Confirmed/Candidate
    clean_df = df[df['koi_disposition'].isin(['CONFIRMED', 'CANDIDATE'])].copy()

    # Filter for Multi-planet systems
    planet_counts = clean_df['KID'].value_counts()
    multi_kids = planet_counts[planet_counts > 1].index
    multis = clean_df[clean_df['KID'].isin(multi_kids)].copy()

    # Ensure Star Mass exists
    if 'Mstar' not in multis.columns:
        print("Warning: 'Mstar' not found. Defaulting to 1.0.")
        multis['Mstar'] = 1.0
    else:
        multis['Mstar'] = multis['Mstar'].fillna(1.0)

    # Sort: Crucial for "Outer Pair" logic (Inner -> Outer)
    multis = multis.sort_values(by=['KID', 'planet_Prot'])

    # --- B. PER-PLANET CALCULATIONS (Vectorized) ---
    print("Calculating Planet Properties...")

    # 1. Mass (Earth Masses)
    multis['planet_mass_earth'] = calculate_mass_muller2024(multis['koi_prad'])

    # 2. Semi-Major Axis (AU)
    # Note: Passing columns directly ensures unit consistency
    multis['semi_major_axis'] = calculate_semimajor_axis_vectorized(
        period_days=multis['planet_Prot'],
        mass_star_solar=multis['Mstar'],
        mass_planet_earth=multis['planet_mass_earth']
    )

    # --- C. SYSTEM AGGREGATION ---
    print("Aggregating Systems...")

    system_view = multis.groupby('KID').agg({
        'planet_Prot': list,
        'koi_prad': list,
        'planet_mass_earth': list,
        'semi_major_axis': list,
        'koi_disposition': list,
        'Mstar': 'first',
        'Teff': 'first',
        'logg': 'first'
    }).reset_index()

    system_view['num_planets'] = system_view['planet_Prot'].apply(len)

    # --- D. SYSTEM METRICS ---
    print("Calculating Interaction Metrics...")

    metrics = system_view.apply(calculate_outer_pair_metrics, axis=1)
    system_view = pd.concat([system_view, metrics], axis=1)

    return system_view


# ==========================================
# 4. EXECUTION
# ==========================================

if __name__ == "__main__":
    # Example Usage assuming you have the CSVs locally
    try:
        # Load your data
        path_koi = r"C:\Users\Ilay\projects\kepler\data\lightPred\tables\kois.csv"
        path_berger = r"C:\Users\Ilay\projects\kepler\data\lightPred\tables\berger_catalog_full.csv"

        df_koi = pd.read_csv(path_koi)
        df_berger = pd.read_csv(path_berger)

        # Merge
        # Note: Using suffixes to handle overlapping columns (like Mstar/Teff)
        # usually Berger parameters are more precise for stars
        df = df_koi.merge(df_berger, on='KID', how='left', suffixes=('_koi', ''))

        # If 'Mstar' came from Berger (empty suffix), it's already there.
        # If not, might need to coalesce with Mstar_koi.
        if 'Mstar' not in df.columns and 'Mstar_koi' in df.columns:
            df['Mstar'] = df['Mstar_koi']

        # Run Pipeline
        final_systems = process_kepler_multiplanets(df)

        print("\nProcessing Complete.")
        print(f"Total Multi-planet Systems: {len(final_systems)}")
        print("\nSample Output (Outer Pair Metrics):")
        print(final_systems[['KID', 'num_planets', 'mutual_hill_radius_au', 'spacing_delta']].head())

        plt.hist(final_systems['spacing_delta'])
        plt.xlabel(r"$\Delta (r_h)$")
        plt.show()

    except FileNotFoundError:
        print("Error: Files not found. Check paths.")