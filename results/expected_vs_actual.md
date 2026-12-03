# Elvárt vs. kapott eredmények

Az eredmények az elemzéshez megadott `all_runs.csv` alapján készültek. A százalékos eltéréseknél a kisebb érték a jobb.

| Követelmény | Elvárt | Kapott | Teljesül-e |
|---|---|---|---|
| Ismert optimumú kis példány | Held–Karp optimum; GA és MMAS érje el | Held–Karp brute-force teszt; GA és MMAS optimumteszt a `subset10` példányon | Tesztkód megvan; futtatási állapot nincs a CSV-ben |
| TR14 GA veri mindkét alapvonalat (medián) | Kisebb eltérés, mint Random és NN | GA medián eltérése 0.0001%; Random 28.9496%; NN 0.0001%; kiértékelésszámok: [50000], [50000], [50000] | Nem |
| TR14 MMAS veri mindkét alapvonalat (medián) | Kisebb eltérés, mint Random és NN | MMAS medián eltérése 0.0001%; Random 28.9496%; NN 0.0001%; kiértékelésszámok: [50000], [50000], [50000] | Nem |
| KP16 GA veri mindkét alapvonalat (medián) | Kisebb eltérés, mint Random és NN | GA medián eltérése 0.0001%; Random 44.5145%; NN 0.0001%; kiértékelésszámok: [50000], [50000], [50000] | Nem |
| KP16 MMAS veri mindkét alapvonalat (medián) | Kisebb eltérés, mint Random és NN | MMAS medián eltérése 0.0001%; Random 44.5145%; NN 0.0001%; kiértékelésszámok: [50000], [50000], [50000] | Nem |
| HU20 GA veri mindkét alapvonalat (medián) | Kisebb eltérés, mint Random és NN | GA medián eltérése 0.4972%; Random 72.7842%; NN 2.5199%; kiértékelésszámok: [50000], [50000], [50000] | Igen |
| HU20 MMAS veri mindkét alapvonalat (medián) | Kisebb eltérés, mint Random és NN | MMAS medián eltérése 0.0000%; Random 72.7842%; NN 2.5199%; kiértékelésszámok: [50000], [50000], [50000] | Igen |
| Legalább 30 futás minden konfigurációban | 30 seed/config | 30–30 futás/config, 540 összes futás | Igen |
| Egységes kiértékelésszám az összes futásban | Egy közös kiértékelésszám | 50000 | Igen |
| Medián, IQR és statisztikai összehasonlítás | 30 futásból számítva | 18 konfiguráció összesítése mediánnal és Q1–Q3-mal; 24/24 érvényes Mann–Whitney összehasonlítás | Igen |
| GA 2-opt ablation | 2-opt ki/be összehasonlítása | TR14: ls=0 30, ls=1 30, KP16: ls=0 30, ls=1 30, HU20: ls=0 30, ls=1 30 futás | Igen |
| MMAS 2-opt ablation | 2-opt ki/be összehasonlítása | TR14: ls=0 30, ls=1 30, KP16: ls=0 30, ls=1 30, HU20: ls=0 30, ls=1 30 futás | Igen |
| TR14 hivatalos optimum | Legfeljebb 1071.4 km | Legjobb út 1070.10 km; adatreferencia 1070.10 km, hivatalos cél 1071.4 km | Nem összevethető (referenciaeltérés) |
| HU20 hivatalos optimum | Legfeljebb 1281.6 km | Legjobb út 1281.71 km; adatreferencia 1281.71 km, hivatalos cél 1281.6 km | Nem összevethető (referenciaeltérés) |
