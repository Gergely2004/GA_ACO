# GA_ACO – Utazó ügynök probléma (TSP) megoldása genetikus algoritmussal és hangyakolónia-optimalizálással

Kárpát-medencei, erdélyi és magyarországi városhálózatok optimális körútjainak meghatározása egzakt (Held–Karp) és metaheurisztikus (GA, MMAS) algoritmusokkal.

---

## Adatleírás és távolságszámítás

* **Példányok (`data/*.csv`):**
  * `subset10.csv` – 10 városból álló részhalmaz (referencia-ellenőrzéshez)
  * `cities_tr14.csv` – 14 erdélyi város
  * `cities_kp16.csv` – 16 Kárpát-medencei város
  * `cities_hu20.csv` – 20 magyarországi város
* **Távolságképlet:** Nagykör-távolság (Haversine-formula) a Föld átlagos sugarával számolva ($R = 6371\text{ km}$).
* **Koordináta-forrás:** Földrajzi adatbázisok (GeoNames / OpenStreetMap) alapján rögzített szélességi és hosszúsági fokok (WGS84).

---

## Telepítés és futtatás

### 1. Környezet beállítása
```bash
git clone <repó-url>
cd <repó-mappa>
py -m venv .venv