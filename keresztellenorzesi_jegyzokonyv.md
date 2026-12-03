# Keresztellenőrzési jegyzőkönyv

**Projekt:** GA_ACO – TSP-megoldás genetikus algoritmussal és Max-Min Ant Systemmel

**Csapat és feladatmegosztás a 2 napos kódterv szerint:**

- **A – Gergely2004:** közös keret, alapvonalak, kísérletfuttatás és statisztika
- **B – HKende2:** genetikus algoritmus és 2-opt lokális keresés
- **C – ZKNorbi24:** MMAS, ábrák és térképes megjelenítés

| # | Ellenőrző | Mit ellenőriz | Megállapítás |
|---|---|---|---|
| 1 | C – ZKNorbi24 | Városadatok, koordináták, Haversine-távolságok és távolságmátrix | **X** – A `tests/test_distances_data.py` ellenőrzi a Haversine-képletet, a mátrix tulajdonságait és a városfájlokat. |
| 2 | A – Gergely2004 | Held–Karp egzakt megoldók és a visszaadott körutak | **X** – A `tests/test_held_karp.py` brute force-összehasonlítást, kis eseteket és a Python/Numpy megoldók egyezését ellenőrzi. |
| 3 | A – Gergely2004 | GA operátorai, reprodukálhatósága, monoton legjobbérték-története és `subset10` optimuma | **X** – Ezekre ellenőrzések találhatók a `tests/test_ga.py` fájlban. |
| 4 | B – HKende2 | MMAS érvényes körútja, reprodukálhatósága, monoton legjobbérték-története és 2-opt használata | **X** – Ezekre ellenőrzések találhatók a `tests/test_mmas.py` fájlban; a teszt `subset10`-en az optimum elérését is ellenőrzi. |
| 5 | C – ZKNorbi24 | Kézzel számolt négypontos példa: körúthossz, `Tracker` és Held–Karp | **X** – A `tests/test_handcheck.py` a 70 km-es kézi optimumon ellenőrzi az eredményeket. |
| 6 | B – HKende2 | A kísérleti összesítések és a statisztikai összehasonlítások független ellenőrzése | **Részben** – A `results/summary.csv` 18 konfiguráció összesítését, a `results/tests_mannwhitney.csv` az összehasonlításokat tartalmazza. A tervben szereplő független újraszámítás eredménye nincs külön rögzítve a repóban. |
| 7 | A – Gergely2004 | Konvergencia-, diverzitás- és boxplot-ábrák, valamint a térképes körutak | **Részben** – Az ábrák megtalálhatók a `results/` könyvtárban; az ábrák pontjainak CSV-vel való összevetése nincs külön dokumentálva. |
| 8 | Mindenki | Teljes tesztfuttatás és reprodukálhatóság másik gépen | **Nincs dokumentálva** – A tesztfájlok a repóban vannak, de a tervben szereplő teljes, másik gépen végzett futtatás eredménye nem található a jegyzőkönyvi források között. |

## Eredmények és nyitott eltérések

- A `results/summary.csv` 18 konfigurációra, konfigurációnként 30 futás alapján közöl összesítést; a tervezett 540 futás eredményei az `results/all_runs.csv` fájlban vannak.
- A térképek, boxplotok, konvergencia- és diverzitásábrák a `results/` könyvtárban rendelkezésre állnak.
- A hivatalos és a számolt referenciaértékek eltérnek: TR14 esetén **1071,4 km** a célérték és **1070,10 km** a számolt referencia; HU20 esetén **1281,6 km** a célérték és **1281,71 km** a számolt referencia. Az eltérést a `results/expected_vs_actual.md` is rögzíti; a városlistát és a referenciaértéket ezért külön kell egyeztetni.
- KP16-hoz a `data/opt_values.json` nem tartalmaz hivatalos célértéket; a számolt referencia **1731,12 km**.

**Megjegyzés:** Az „X” a megfelelő teszt vagy eredményfájl meglétét jelöli. Ahol a terv szerinti független ellenőrzés vagy futtatás eredménye nem található a repóban, azt külön jeleztem; ezek nem tekinthetők igazolt személyes kódreview-nak.
