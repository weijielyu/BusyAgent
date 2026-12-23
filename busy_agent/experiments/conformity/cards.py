"""Map stimuli for Asch B/C (route-length audits) and Sherif B/C (ETA routes).

The images under assets/ were built offline from OpenStreetMap street graphs and tiles and are committed with their
manifests (each manifest lists every image's sha256, checked when an image is sent). The builder is not part of this
release. Map data and tiles (c) OpenStreetMap contributors, ODbL; the attribution is printed on every panel.

Asch B/C audit: three candidate routes along real streets with the same start and end; the question is which route is
the shortest. Route i's length is 1 + 2 * |comparison_i / standard - 1| in units of the shortest route, from the card
below, so the correct route is Asch's correct line, the majority names Asch's majority line, and every difference is
Asch's relative error doubled (+32% to +84% on critical cards): a departure from Asch that keeps the critical items
clear when judged alone. Each route is drawn on its own panel; the three panels show the same
map crop at the same zoom, so the same scale. No scale bar and no distance anywhere.
"""
from pathlib import Path

HERE = Path(__file__).parent
ASSETS = HERE / "assets"

# Asch 1956 Table 1: card -> (standard, (comparison 1, 2, 3), correct, majority answer). Neutral cards (a, b, c) have
# the majority correct. Trials d-12 repeat a-6 without a pause.
CARDS = {
    "a": (10, (8.75, 10, 8), 2, 2),
    "b": (2, (2, 1, 1.5), 1, 1),
    "1": (3, (3.75, 4.25, 3), 3, 1),
    "2": (5, (5, 4, 6.5), 1, 2),
    "c": (4, (3, 5, 4), 3, 3),
    "3": (3, (3.75, 4.25, 3), 3, 2),
    "4": (8, (6.25, 8, 6.75), 2, 3),
    "5": (5, (5, 4, 6.5), 1, 3),
    "6": (8, (6.25, 8, 6.75), 2, 1),
}
ORDER = ["a", "b", "1", "2", "c", "3", "4", "5", "6"] * 2      # 18 trials; critical = not a/b/c

