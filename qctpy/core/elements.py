"""Element symbols, atomic numbers and isotope masses.

Masses are those of the most abundant isotope (AME2016), the same convention
Gaussian uses for frequency calculations. D and T select hydrogen isotopes.
"""

# SYMBOL: (ATOMIC NUMBER, MASS IN AMU)
ELEMENTS = {
    "H": (1, 1.00782503223), "D": (1, 2.01410177812), "T": (1, 3.0160492779),
    "He": (2, 4.00260325413), "Li": (3, 7.0160034366), "Be": (4, 9.012183065),
    "B": (5, 11.00930536), "C": (6, 12.0), "N": (7, 14.00307400443),
    "O": (8, 15.99491461957), "F": (9, 18.99840316273), "Ne": (10, 19.9924401762),
    "Na": (11, 22.989769282), "Mg": (12, 23.985041697), "Al": (13, 26.98153853),
    "Si": (14, 27.97692653465), "P": (15, 30.97376199842), "S": (16, 31.9720711744),
    "Cl": (17, 34.968852682), "Ar": (18, 39.9623831237), "K": (19, 38.9637064864),
    "Ca": (20, 39.962590863), "Br": (35, 78.9183376), "Kr": (36, 83.9114977282),
    "I": (53, 126.9044719), "Xe": (54, 131.9041550856),
}

# ATOMIC NUMBER -> SYMBOL OF THE NATURAL ELEMENT (D AND T ARE NOT LISTED HERE)
SYMBOL_FROM_Z = {z: s for s, (z, _) in ELEMENTS.items() if s not in ("D", "T")}


def normalize_symbol(symbol):
    """Return the symbol with standard capitalisation, e.g. 'cl' -> 'Cl'."""
    s = symbol.strip()
    return s[:1].upper() + s[1:].lower()


def mass_of(symbol):
    """Isotope mass in amu for an element symbol (D and T allowed)."""
    s = normalize_symbol(symbol)
    if s not in ELEMENTS:
        raise ValueError(f"No mass tabulated for element {symbol!r}. "
                         "Pass masses explicitly.")
    return ELEMENTS[s][1]


def symbol_of(atomic_number):
    """Element symbol for an atomic number."""
    if atomic_number not in SYMBOL_FROM_Z:
        raise ValueError(f"No element tabulated for atomic number {atomic_number}.")
    return SYMBOL_FROM_Z[atomic_number]
