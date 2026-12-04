import io
import json
import os
import struct
import time
import urllib.request
from urllib.parse import quote
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch
from datetime import datetime
from zoneinfo import ZoneInfo
from datetime import timedelta
wspr_24h_pfad = "wspr_dl_24h.json"

def _info_details_html(sieht, herkunft, berechnung, erklärung, titel="Beschreibung, Datenherkunft &amp; Berechnung; Erklärung"):
    return (
        '<details class="diagramm-info">'
        f'<summary>{titel}</summary>'
        '<div class="diagramm-info-inhalt">'
        f'<p><strong>Was man sieht:</strong> {sieht}</p>'
        f'<p><strong>Datenherkunft:</strong> {herkunft}</p>'
        f'<p><strong>Berechnung:</strong> {berechnung}</p>'
        f'<p><strong>Erklärungen:</strong> {erklärung}</p>'
        '</div></details>'
    )


def _lese_shp_linien_in_box(shp_pfad, lon_min, lon_max, lat_min, lat_max):
    """Liest Polygone/Linien aus einer ESRI-.shp-Datei ohne externe GIS-Pakete."""
    if not shp_pfad:
        return []
    shx_pfad = os.path.splitext(shp_pfad)[0] + ".shx"
    if not (os.path.exists(shp_pfad) and os.path.exists(shx_pfad)):
        return []

    linien = []
    with open(shp_pfad, "rb") as f_shp, open(shx_pfad, "rb") as f_shx:
        shp_header = f_shp.read(100)
        shx_header = f_shx.read(100)
        if len(shp_header) < 100 or len(shx_header) < 100:
            return []

        shape_type = struct.unpack("<i", shp_header[32:36])[0]
        if shape_type not in (3, 5, 13, 15, 23, 25):
            return []

        shx_data = f_shx.read()
        anzahl_records = len(shx_data) // 8

        for idx in range(anzahl_records):
            offset_words, _ = struct.unpack(">ii", shx_data[idx * 8:(idx + 1) * 8])
            byte_offset = offset_words * 2
            if byte_offset + 8 > os.path.getsize(shp_pfad):
                continue

            f_shp.seek(byte_offset)
            rec_header = f_shp.read(8)
            if len(rec_header) < 8:
                continue
            _, content_words = struct.unpack(">ii", rec_header)
            content_bytes = content_words * 2
            if content_bytes < 4:
                continue

            body = f_shp.read(content_bytes)
            rec_type = struct.unpack("<i", body[0:4])[0]
            if rec_type == 0 or len(body) < 44:
                continue

            xmin, ymin, xmax, ymax = struct.unpack("<dddd", body[4:36])
            if xmax < lon_min or xmin > lon_max or ymax < lat_min or ymin > lat_max:
                continue

            num_parts, num_points = struct.unpack("<ii", body[36:44])
            if num_parts <= 0 or num_points <= 0:
                continue

            parts_start = 44
            parts_end = parts_start + 4 * num_parts
            points_start = parts_end
            points_end = points_start + 16 * num_points
            if points_end > len(body):
                continue

            parts = list(struct.unpack(f"<{num_parts}i", body[parts_start:parts_end]))
            raw_pts = struct.unpack(f"<{2 * num_points}d", body[points_start:points_end])
            xs = raw_pts[0::2]
            ys = raw_pts[1::2]

            for p_i, start_idx in enumerate(parts):
                end_idx = parts[p_i + 1] if p_i + 1 < num_parts else num_points
                if end_idx - start_idx >= 2:
                    px = np.asarray(xs[start_idx:end_idx], dtype=float)
                    py = np.asarray(ys[start_idx:end_idx], dtype=float)
                    if np.any((px >= lon_min) & (px <= lon_max) & (py >= lat_min) & (py <= lat_max)):
                        linien.append(np.column_stack([px, py]))

    return linien


# 1. WETTZELL-DATEN EINLESEN
zeilen = []
with open("clt_f107_nf_final.txt", "r", encoding="latin1") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        teile = line.split(":")
        if len(teile) >= 4:
            datum = teile.pop(0).strip()
            stunde = teile.pop(0).strip()
            _ = teile.pop(0)
            wert = teile.pop(0).strip()
            zeilen.append({"date": datum, "hour": stunde, "sfu": wert})

df = pd.DataFrame(zeilen)
df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce")
df["hour"] = pd.to_numeric(df["hour"], errors="coerce")
df["sfu"] = pd.to_numeric(df["sfu"], errors="coerce")
df = df.dropna(subset=["date", "sfu"])

df_noon = df[df["hour"] == 12].groupby("date", as_index=False)["sfu"].mean()
df_all = df.groupby("date", as_index=False)["sfu"].mean()
df_daily = pd.merge(df_all, df_noon, on="date", how="left", suffixes=("_all", "_noon"))
df_daily["sfu"] = df_daily["sfu_noon"].fillna(df_daily["sfu_all"])
df_daily = df_daily[["date", "sfu"]].sort_values("date").reset_index(drop=True)

letztes_datum = df_daily["date"].max()
aktueller_sfu = float(df_daily.loc[df_daily["date"] == letztes_datum, "sfu"].mean())

# 2. GFZ-DATEN EINLESEN
gfz_rows = []
with open("gfz_since_1932.txt", "r", encoding="latin1") as f:
    for raw_line in f:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        teile = line.split()
        if len(teile) >= 27:
            y_str = teile.pop(0)
            m_str = teile.pop(0)
            d_str = teile.pop(0)
            if y_str.isdigit() and int(y_str) >= 1947:
                for _ in range(20):
                    teile.pop(0)
                ap_str = teile.pop(0)
                sn_str = teile.pop(0)
                _ = teile.pop(0)
                sfu_str = teile.pop(0)
                try:
                    gfz_rows.append({
                        "date": f"{y_str}-{m_str.zfill(2)}-{d_str.zfill(2)}",
                        "ap": float(ap_str),
                        "sn": float(sn_str),
                        "sfu": float(sfu_str)
                    })
                except ValueError:
                    pass

df_gfz = pd.DataFrame(gfz_rows)
df_gfz["date"] = pd.to_datetime(df_gfz["date"], errors="coerce")
df_gfz = df_gfz.dropna(subset=["date"])

# 2b. TAGESAKTUELLE GFZ-F10.7-WERTE AN WETTZELL ANHÄNGEN
df_gfz_sfu_neu = df_gfz[(df_gfz["sfu"] > 50) & (df_gfz["sfu"] < 600) & (df_gfz["date"] > letztes_datum)][["date", "sfu"]].copy()

if not df_gfz_sfu_neu.empty:
    df_daily = pd.concat([df_daily, df_gfz_sfu_neu], ignore_index=True).sort_values("date").reset_index(drop=True)
    letztes_datum = df_daily["date"].max()
    aktueller_sfu = float(df_daily.loc[df_daily["date"] == letztes_datum, "sfu"].mean())
    f107_quelle_hinweis = "GFZ / Penticton"
else:
    f107_quelle_hinweis = "BKG Wettzell"

# DIAGRAMM 1: Letzte 30 Tage (F10.7 tagesaktuell)
start_30 = letztes_datum - pd.Timedelta(days=29)
df_30 = df_daily[df_daily["date"] >= start_30]

fig1, ax = plt.subplots(figsize=(10, 5), dpi=150)
ax.plot(df_30["date"], df_30["sfu"], marker="o", linestyle="-", linewidth=2, markersize=5, color="#1f77b4")
ax.set_title(
    f"Solar Flux Index (F10.7) – Letzte 30 Tage (Stand: {letztes_datum.strftime('%d.%m.%Y')})",
    fontsize=13, fontweight="bold", pad=12
)
ax.set_xlabel("Datum (UTC)", fontsize=10)
ax.set_ylabel("Solar Flux Density [sfu]", fontsize=10)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m."))
ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
plt.xticks(rotation=45)
ax.grid(True, linestyle="--", alpha=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("sfu_30tage.png")
plt.close(fig1)

# DIAGRAMM 2: Gesamtauswertung ab 01.01.2024
df_2024 = df_daily[df_daily["date"] >= "2024-01-01"].copy().reset_index(drop=True)
df_2024["ma27"] = df_2024["sfu"].rolling(window=27, min_periods=10).mean()
df_2024["ma81"] = df_2024["sfu"].rolling(window=81, min_periods=20).mean()

fig2 = plt.figure(figsize=(13, 9.5), dpi=160)
fig2.subplots_adjust(hspace=0.55, wspace=0.22)

ax_top = plt.subplot2grid((2, 2), (0, 0), colspan=2, fig=fig2)
ax_top.plot(df_2024["date"], df_2024["sfu"], color="#9ecae1", linewidth=0.9, label="Tagesmittel (Mittagsfluss)")
ax_top.plot(df_2024["date"], df_2024["ma27"], color="#1f4e78", linewidth=1.6, label="27-Tage-Mittel (1 Sonnenrotation)")
ax_top.plot(df_2024["date"], df_2024["ma81"], color="#8b0000", linewidth=1.8, label="81-Tage-Mittel (F10.7A Index)")

idx_max = df_2024["sfu"].idxmax()
idx_min = df_2024["sfu"].idxmin()
row_max = df_2024.loc[idx_max]
row_min = df_2024.loc[idx_min]

ax_top.scatter(row_max["date"], row_max["sfu"], color="#d62728", zorder=5, s=35)
ax_top.annotate(
    f"Max: {row_max['sfu']:.1f} sfu\n({row_max['date'].strftime('%d.%m.%Y')})",
    xy=(row_max["date"], row_max["sfu"]),
    xytext=(15, -5), textcoords="offset points",
    fontsize=8.5, color="#8b0000",
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d62728", alpha=0.9),
    arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8)
)

ax_top.scatter(row_min["date"], row_min["sfu"], color="#1f77b4", zorder=5, s=35)
ax_top.annotate(
    f"Min: {row_min['sfu']:.1f} sfu\n({row_min['date'].strftime('%d.%m.%Y')})",
    xy=(row_min["date"], row_min["sfu"]),
    xytext=(-95, 18), textcoords="offset points",
    fontsize=8.5, color="#1f4e78",
    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#1f77b4", alpha=0.9),
    arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=0.8)
)

ax_top.set_title(
    f"Solarer Radiofluss F10.7 (2800 MHz) – Observatorium Wettzell & GFZ (01.01.2024 – {letztes_datum.strftime('%d.%m.%Y')})",
    fontsize=12.5, fontweight="bold", pad=12
)
ax_top.set_ylabel("Flussdichte [sfu]", fontsize=9.5)
ax_top.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax_top.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
ax_top.tick_params(axis="x", rotation=30, labelsize=8.5)
ax_top.grid(True, linestyle="--", alpha=0.35)
ax_top.spines["top"].set_visible(False)
ax_top.spines["right"].set_visible(False)
ax_top.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

ax_bl = plt.subplot2grid((2, 2), (1, 0), fig=fig2)
df_2024["year"] = df_2024["date"].dt.year
df_2024["ym"] = df_2024["date"].dt.to_period("M")
monthly = df_2024.groupby(["year", "ym"], as_index=False)["sfu"].mean().sort_values("ym")

jahre = sorted(df_2024["year"].unique())
farben = ["#2b5c8f", "#5b9bd5", "#8ab8e6", "#b4d2f0"]

for idx, jahr in enumerate(jahre):
    sub = monthly[monthly["year"] == jahr]
    jahresmittel = df_2024[df_2024["year"] == jahr]["sfu"].mean()
    farbe = farben[idx % len(farben)]
    ax_bl.bar(
        sub["ym"].astype(str), sub["sfu"], color=farbe, width=0.72,
        label=f"{jahr} (Ø {jahresmittel:.1f} sfu)".replace(".", ",")
    )

tick_pos = list(range(0, len(monthly), 4))
tick_lbl = [monthly["ym"].iloc[i].strftime("%m/%y") for i in tick_pos]
ax_bl.set_xticks(tick_pos)
ax_bl.set_xticklabels(tick_lbl, rotation=35, fontsize=8.5)
ax_bl.set_title(f"Monatliche Durchschnittswerte (2024 – {max(jahre)})", fontsize=10.5, fontweight="bold", pad=10)
ax_bl.set_ylabel("Mittlerer F10.7 [sfu]", fontsize=9.5)
ax_bl.grid(axis="y", linestyle="--", alpha=0.35)
ax_bl.spines["top"].set_visible(False)
ax_bl.spines["right"].set_visible(False)
ax_bl.legend(loc="upper right", fontsize=8, framealpha=0.9)

ax_br = plt.subplot2grid((2, 2), (1, 1), fig=fig2)
daten_jahre = [df_2024[df_2024["year"] == j]["sfu"].values for j in jahre]
labels_jahre = [f"{j}\n(n={len(d)})" for j, d in zip(jahre, daten_jahre)]

bp = ax_br.boxplot(
    daten_jahre, tick_labels=labels_jahre, patch_artist=True, widths=0.38,
    medianprops=dict(color="#8b0000", linewidth=1.8),
    flierprops=dict(marker="o", markersize=3.5, markeredgecolor="#666666", alpha=0.7)
)

for idx, patch in enumerate(bp["boxes"]):
    patch.set_facecolor("#dbe9f6")
    patch.set_edgecolor("#4a6fe3")

mittelwerte = [np.mean(d) for d in daten_jahre]
ax_br.scatter(range(1, len(jahre) + 1), mittelwerte, marker="D", color="#1f4e78", zorder=5, s=35, label="Jahresmittelwert")

for idx, mw in enumerate(mittelwerte):
    ax_br.text(idx + 1.23, mw, f"{mw:.1f}".replace(".", ","), va="center", fontsize=8.5, color="#1f4e78")

ax_br.set_title("Verteilung der Tagesmittel nach Jahren", fontsize=10.5, fontweight="bold", pad=10)
ax_br.set_ylabel("Flussdichte [sfu]", fontsize=9.5)
ax_br.grid(axis="y", linestyle="--", alpha=0.35)
ax_br.spines["top"].set_visible(False)
ax_br.spines["right"].set_visible(False)
ax_br.legend(loc="upper right", fontsize=8, framealpha=0.9)

fig2.text(
    0.04, 0.015,
    "Quelle: Bundesamt für Kartographie und Geodäsie (BKG) – Geodätisches Observatorium Wettzell (WESIS F10.7 Final Noonflux) & GFZ Potsdam",
    fontsize=8, color="#555555"
)

plt.savefig("sfu_gesamt_auswertung.png", bbox_inches="tight")
plt.close(fig2)

# DIAGRAMM 3: Historische Sonnenzyklen seit 1947
df_hist_sfu = df_gfz[(df_gfz["sfu"] > 50) & (df_gfz["sfu"] < 600)][["date", "sfu"]].copy()
df_all_hist = pd.concat([df_hist_sfu, df_daily[["date", "sfu"]]], ignore_index=True)

df_h_daily = df_all_hist.groupby("date", as_index=False)["sfu"].mean().sort_values("date").reset_index(drop=True)
df_h_daily["ma81"] = df_h_daily["sfu"].rolling(window=81, min_periods=30, center=True).mean()
df_h_daily["ma365"] = df_h_daily["sfu"].rolling(window=365, min_periods=150, center=True).mean()

fig3, ax3 = plt.subplots(figsize=(13, 5.5), dpi=160)
ax3.plot(df_h_daily["date"], df_h_daily["ma81"], color="#7fb3d5", linewidth=0.9, label="81-Tage-Mittel (F10.7A)")
ax3.plot(df_h_daily["date"], df_h_daily["ma365"], color="#1f4e78", linewidth=2.0, label="365-Tage-Mittel (Zyklusverlauf)")

zyklen = [
    ("Zyklus 18", "1947-11-01", 255),
    ("Zyklus 19\n(Rekord)", "1958-03-01", 285),
    ("Zyklus 20", "1968-11-01", 180),
    ("Zyklus 21", "1979-12-01", 230),
    ("Zyklus 22", "1989-11-01", 235),
    ("Zyklus 23", "2000-07-01", 205),
    ("Zyklus 24", "2014-04-01", 165),
    ("Zyklus 25", "2024-10-01", 215),
]

for name, datum_str, y_pos in zyklen:
    ax3.text(
        pd.to_datetime(datum_str), y_pos, name,
        ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#8b0000",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#d0d0d0", alpha=0.85)
    )

letztes_hist = df_h_daily["date"].max()
ax3.set_title(
    f"Historischer Solarer Radiofluss F10.7 (1947 – {letztes_hist.strftime('%Y')}): Sonnenzyklen 18 bis 25",
    fontsize=12.5, fontweight="bold", pad=12
)
ax3.set_ylabel("Adjusted Solar Flux [sfu]", fontsize=10)
ax3.set_ylim(55, 325)
ax3.xaxis.set_major_locator(mdates.YearLocator(5))
ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax3.grid(True, linestyle="--", alpha=0.35)
ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)
ax3.legend(loc="upper right", fontsize=9, framealpha=0.9)

fig3.text(
    0.01, 0.01,
    "Quellen: GFZ Helmholtz-Zentrum Potsdam / DRAO Ottawa & Penticton (1947–heute) & BKG Observatorium Wettzell – Adjusted F10.7 Flux",
    fontsize=8, color="#555555"
)

plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig("sfu_zyklen_1947.png")
plt.close(fig3)

# DIAGRAMM 3b: K9LA-Vergleich – Sonnenzyklus 25 vs. Zyklus 23 & 24 (Monate ab Minimum)
df_monat_hist = df_h_daily.copy()
df_monat_hist["ym"] = df_monat_hist["date"].dt.to_period("M")
df_m = df_monat_hist.groupby("ym", as_index=False)["sfu"].mean().sort_values("ym").reset_index(drop=True)
df_m["sfu_smooth"] = df_m["sfu"].rolling(window=13, min_periods=7, center=True).mean()

def zyklus_monate(start_ym, dauer_monate):
    start_p = pd.Period(start_ym, freq="M")
    sub = df_m[(df_m["ym"] >= start_p) & (df_m["ym"] < start_p + dauer_monate)].copy()
    sub["monat"] = [(p - start_p).n for p in sub["ym"]]
    return sub

df_z23 = zyklus_monate("1996-05", 96)
df_z24 = zyklus_monate("2008-12", 96)
df_z25 = zyklus_monate("2019-12", 96)

fig_k9la, ax_k = plt.subplots(figsize=(12, 5.4), dpi=150)

ax_k.axhline(130, color="#d62728", linestyle=":", linewidth=1.1, alpha=0.8)
ax_k.text(1, 132, " Richtwert: 10m-DX regelmäßig offen (Herbst/Winter, F10.7 ≥ 130 sfu)", color="#d62728", fontsize=8.5, fontweight="bold")
ax_k.axhline(95, color="#ff7f0e", linestyle=":", linewidth=1.1, alpha=0.8)
ax_k.text(1, 97, " Richtwert: 15m-DX regelmäßig offen (F10.7 ≥ 95 sfu)", color="#d95f02", fontsize=8.5, fontweight="bold")

ax_k.plot(df_z23["monat"], df_z23["sfu_smooth"], color="#ff9800", linestyle="--", linewidth=1.8, label="Zyklus 23 (ab Mai 1996 – starker Vergleichszyklus)")
ax_k.plot(df_z24["monat"], df_z24["sfu_smooth"], color="#7f8c8d", linestyle="-.", linewidth=1.8, label="Zyklus 24 (ab Dez 2008 – schwacher Vorgängerzyklus)")
ax_k.plot(df_z25["monat"], df_z25["sfu_smooth"], color="#1f4e78", linewidth=2.8, label="Zyklus 25 (ab Dez 2019 – aktueller Zyklus)")

if not df_z25.empty:
    akt_z25 = df_z25.dropna(subset=["sfu_smooth"]).tail(1).iloc[0]
    m_akt = int(akt_z25["monat"])
    v_akt = float(akt_z25["sfu_smooth"])
    ax_k.scatter(m_akt, v_akt, color="#d62728", zorder=6, s=55)
    ax_k.annotate(
        f"Aktuell (Monat {m_akt})\nGeglättet: {v_akt:.1f} sfu",
        xy=(m_akt, v_akt),
        xytext=(12, 10), textcoords="offset points",
        fontsize=8.5, fontweight="bold", color="#8b0000",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d62728", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.9)
    )

ax_k.set_xlim(0, 96)
ax_k.set_ylim(60, 235)
ax_k.set_xticks(range(0, 97, 12))
ax_k.set_xticklabels([f"Jahr {j}\n(Monat {j*12})" for j in range(0, 9)])
ax_k.set_title(
    "K9LA-Zyklusvergleich: Geglätteter F10.7-Verlauf ab Zyklusbeginn (Zyklus 25 vs. Zyklus 23 & 24)",
    fontsize=12, fontweight="bold", pad=12
)
ax_k.set_ylabel("13-Monats-Mittel F10.7 [sfu]", fontsize=10)
ax_k.set_xlabel("Verlauf ab Sonnenflecken-Minimum", fontsize=10)
ax_k.grid(True, linestyle="--", alpha=0.35)
ax_k.spines["top"].set_visible(False)
ax_k.spines["right"].set_visible(False)
ax_k.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

fig_k9la.text(
    0.01, 0.01,
    "Methodik nach Carl Luetzelschwab (K9LA) | Daten: GFZ Potsdam & BKG Wettzell (13-Monats-Mittel F10.7)",
    fontsize=8, color="#555555"
)

plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig("k9la_zyklus_vergleich.png")
plt.close(fig_k9la)
print("K9LA-Zyklusvergleich erstellt.")

# DIAGRAMM 3c: K9LA Option B – Sonnenzyklus 25 & Geomagnetische Störtage (Koronale Löcher)
df_gfz_z25 = df_gfz[(df_gfz["date"] >= "2019-12-01") & (df_gfz["ap"] >= 0)].copy()
df_gfz_z25["ym"] = df_gfz_z25["date"].dt.to_period("M")
df_gfz_z25["ist_gestoert"] = df_gfz_z25["ap"] >= 15

df_ap_monat = df_gfz_z25.groupby("ym", as_index=False)["ist_gestoert"].sum().rename(columns={"ist_gestoert": "gestoerte_tage"})
df_z25_combo = pd.merge(df_z25, df_ap_monat, on="ym", how="left").sort_values("ym").reset_index(drop=True)
df_z25_combo["datum_plot"] = df_z25_combo["ym"].dt.to_timestamp()

fig_k9b, ax_s = plt.subplots(figsize=(12, 5.2), dpi=150)
ax_g = ax_s.twinx()

ax_g.bar(
    df_z25_combo["datum_plot"], df_z25_combo["gestoerte_tage"],
    width=22, color="#ff9800", alpha=0.45, label="Gestörte Tage/Monat (Ap ≥ 15 / Koronale Löcher)"
)
ax_g.set_ylabel("Gestörte Tage pro Monat (Ap ≥ 15)", color="#cc7000", fontsize=10)
ax_g.tick_params(axis="y", labelcolor="#cc7000")
ax_g.set_ylim(0, max(22, df_z25_combo["gestoerte_tage"].max() + 4))
ax_g.spines["top"].set_visible(False)

ax_s.plot(
    df_z25_combo["datum_plot"], df_z25_combo["sfu_smooth"],
    color="#1f4e78", linewidth=2.6, label="13-Monats-Mittel F10.7 [sfu] (Zyklus 25)"
)
ax_s.set_ylabel("Geglätteter F10.7 [sfu]", color="#1f4e78", fontsize=10)
ax_s.tick_params(axis="y", labelcolor="#1f4e78")
ax_s.set_ylim(60, 235)
ax_s.set_zorder(ax_g.get_zorder() + 1)
ax_s.patch.set_visible(False)

ax_s.set_title(
    "K9LA-Analyse: Sonnenzyklus 25 (F10.7) vs. Geomagnetische Störtage pro Monat (Ap ≥ 15)",
    fontsize=12, fontweight="bold", pad=12
)
ax_s.set_xlabel("Verlauf Sonnenzyklus 25 (Dez 2019 – heute)", fontsize=10)
ax_s.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax_s.xaxis.set_major_locator(mdates.YearLocator(1))
ax_s.grid(True, linestyle="--", alpha=0.35)
ax_s.spines["top"].set_visible(False)

lines1, labels1 = ax_s.get_legend_handles_labels()
lines2, labels2 = ax_g.get_legend_handles_labels()
ax_s.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5, framealpha=0.92)

fig_k9b.text(
    0.01, 0.01,
    "Methodik nach Carl Luetzelschwab (K9LA) | Daten: GFZ Potsdam (Ap-Index) & BKG Wettzell (F10.7)",
    fontsize=8, color="#555555"
)

plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig("k9la_zyklus_stoerungen.png")
plt.close(fig_k9b)
print("K9LA Option B (Zyklus 25 & Störtage) erstellt.")

# DIAGRAMM 4: Weltraumwetter der letzten 30 Tage (Sonnenflecken SN & Ap-Index)
df_gfz_valid = df_gfz[(df_gfz["sn"] >= 0) & (df_gfz["ap"] >= 0)].sort_values("date")
letztes_gfz = df_gfz_valid["date"].max()
df_gfz_30 = df_gfz_valid[df_gfz_valid["date"] >= (letztes_gfz - pd.Timedelta(days=29))].copy()

aktueller_sn = int(df_gfz_30["sn"].tail(1).mean())
aktueller_ap = int(df_gfz_30["ap"].tail(1).mean())

fig4, (ax_sn, ax_ap) = plt.subplots(2, 1, figsize=(11, 7), dpi=150, sharex=True)

ax_sn.plot(df_gfz_30["date"], df_gfz_30["sn"], marker="o", color="#d95f02", linewidth=2, markersize=4.5)
ax_sn.fill_between(df_gfz_30["date"], df_gfz_30["sn"], color="#d95f02", alpha=0.12)
ax_sn.set_title(
    f"Weltraumwetter (Letzte 30 Tage bis {letztes_gfz.strftime('%d.%m.%Y')}): Sonnenfleckenzahl (SN) & Geomagnetischer Ap-Index",
    fontsize=12, fontweight="bold", pad=12
)
ax_sn.set_ylabel("Sonnenfleckenzahl [SN]", fontsize=10)
ax_sn.grid(True, linestyle="--", alpha=0.4)
ax_sn.spines["top"].set_visible(False)
ax_sn.spines["right"].set_visible(False)

ap_farben = ["#2ca02c" if v < 15 else ("#ff7f0e" if v < 30 else "#d62728") for v in df_gfz_30["ap"]]
ax_ap.bar(df_gfz_30["date"], df_gfz_30["ap"], color=ap_farben, width=0.68)
ax_ap.axhline(15, color="#ff7f0e", linestyle="--", linewidth=1, label="Unruhig (Ap ≥ 15 / Kp ≈ 3–4)")
ax_ap.axhline(30, color="#d62728", linestyle="--", linewidth=1, label="Geomagnetischer Sturm (Ap ≥ 30 / Kp ≥ 5)")
ax_ap.set_ylabel("Tages-Ap-Index", fontsize=10)
ax_ap.set_xlabel("Datum (UTC)", fontsize=10)
ax_ap.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m."))
ax_ap.xaxis.set_major_locator(mdates.DayLocator(interval=3))
plt.xticks(rotation=45)
ax_ap.grid(axis="y", linestyle="--", alpha=0.4)
ax_ap.spines["top"].set_visible(False)
ax_ap.spines["right"].set_visible(False)
ax_ap.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

fig4.text(
    0.01, 0.01,
    "Quelle: GFZ Helmholtz-Zentrum Potsdam (Kp / Ap & SILSO Sunspot Number SN)",
    fontsize=8, color="#555555"
)

plt.tight_layout(rect=[0, 0.03, 1, 1])
plt.savefig("weltraumwetter_30tage.png")
plt.close(fig4)

# DIAGRAMM 4b: Planetarer Kp-Index der letzten 30 Tage (3-Stunden-Auflösung)
kp_3h_rows = []
with open("gfz_since_1932.txt", "r", encoding="latin1") as f_kp:
    for raw_line in f_kp:
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        teile = line.split()
        if len(teile) >= 15:
            y_str = teile.pop(0)
            m_str = teile.pop(0)
            d_str = teile.pop(0)
            if y_str.isdigit() and int(y_str) >= 2025:
                for _ in range(4):
                    teile.pop(0)
                for idx_3h in range(8):
                    kp_str = teile.pop(0)
                    try:
                        kp_val = float(kp_str)
                        if kp_val >= 0:
                            stunde_str = str(idx_3h * 3).zfill(2)
                            kp_3h_rows.append({
                                "time": f"{y_str}-{m_str.zfill(2)}-{d_str.zfill(2)} {stunde_str}:00",
                                "kp": kp_val
                            })
                    except ValueError:
                        pass

df_kp = pd.DataFrame(kp_3h_rows)
if not df_kp.empty:
    df_kp["time"] = pd.to_datetime(df_kp["time"], errors="coerce")
    df_kp = df_kp.dropna(subset=["time", "kp"]).sort_values("time").reset_index(drop=True)

    max_kp_t = df_kp["time"].max()
    df_kp_30 = df_kp[df_kp["time"] >= (max_kp_t - pd.Timedelta(days=30))].copy()

    aktueller_kp = float(df_kp_30["kp"].tail(1).mean())
    max_kp_30 = float(df_kp_30["kp"].max())

    def kp_farbe(val):
        if val >= 7.0:
            return "#800026"
        elif val >= 5.0:
            return "#d62728"
        elif val >= 4.0:
            return "#ff9800"
        else:
            return "#2ca02c"

    kp_colors = [kp_farbe(v) for v in df_kp_30["kp"]]

    fig_kp, ax_kp = plt.subplots(figsize=(12, 4.8), dpi=150)
    ax_kp.bar(df_kp_30["time"], df_kp_30["kp"], color=kp_colors, width=0.11, align="edge")

    ax_kp.axhline(4.0, color="#ff9800", linestyle="--", linewidth=1.0, label="Aktiv / Unruhig (Kp 4)")
    ax_kp.axhline(5.0, color="#d62728", linestyle="--", linewidth=1.0, label="Geomagnetischer Sturm G1 (Kp ≥ 5)")
    ax_kp.axhline(7.0, color="#800026", linestyle=":", linewidth=1.0, label="Starker Sturm G3 (Kp ≥ 7)")

    ax_kp.set_ylim(0, 9.5)
    ax_kp.set_yticks(range(0, 10))
    ax_kp.set_title(
        f"Planetarer Kp-Index (3-Stunden-Intervalle) – Letzte 30 Tage bis {max_kp_t.strftime('%d.%m.%Y %H:%M')} UTC",
        fontsize=12, fontweight="bold", pad=12
    )
    ax_kp.set_ylabel("Kp-Index [0 – 9]", fontsize=10)
    ax_kp.set_xlabel("Datum (UTC)", fontsize=10)
    ax_kp.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m."))
    ax_kp.xaxis.set_major_locator(mdates.DayLocator(interval=2))
    plt.xticks(rotation=35)
    ax_kp.grid(axis="y", linestyle="--", alpha=0.35)
    ax_kp.spines["top"].set_visible(False)
    ax_kp.spines["right"].set_visible(False)
    ax_kp.legend(loc="upper right", fontsize=8.5, framealpha=0.9)

    fig_kp.text(
        0.01, 0.01,
        f"Quelle: GFZ Helmholtz-Zentrum Potsdam (Planetarer Kp-Index) | Aktuell: Kp {aktueller_kp:.1f} | 30d-Max: Kp {max_kp_30:.1f}",
        fontsize=8, color="#555555"
    )

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    plt.savefig("kp_index_30tage.png")
    plt.close(fig_kp)
    print(f"Planetarer Kp-Index (30 Tage) erstellt (Aktuell: Kp {aktueller_kp:.1f}).")

# DIAGRAMM 5: Solar Flares / GOES Röntgenfluss der letzten 7 Tage
flare_status_html = ""
try:
    with open("xrays_7d.json", "r", encoding="utf-8") as f:
        xray_daten = json.load(f)

    xray_rows = []
    for eintrag in xray_daten:
        if eintrag.get("energy") == "0.1-0.8nm":
            t_str = eintrag.get("time_tag")
            flux = eintrag.get("flux")
            if t_str and flux is not None and float(flux) > 0:
                xray_rows.append({"time": t_str, "flux": float(flux)})

    df_xray = pd.DataFrame(xray_rows)
    if not df_xray.empty:
        df_xray["time"] = pd.to_datetime(df_xray["time"], errors="coerce", utc=True).dt.tz_localize(None)
        df_xray = df_xray.dropna(subset=["time", "flux"]).sort_values("time").reset_index(drop=True)

        max_idx = df_xray["flux"].idxmax()
        max_flux = float(df_xray.loc[max_idx, "flux"])
        max_time = df_xray.loc[max_idx, "time"]

        def flux_zu_klasse(val):
            if val >= 1e-4:
                return f"X{val / 1e-4:.1f}"
            elif val >= 1e-5:
                return f"M{val / 1e-5:.1f}"
            elif val >= 1e-6:
                return f"C{val / 1e-6:.1f}"
            elif val >= 1e-7:
                return f"B{val / 1e-7:.1f}"
            else:
                return f"A{val / 1e-8:.1f}"

        max_klasse = flux_zu_klasse(max_flux)
        aktuell_flux = float(df_xray["flux"].tail(1).mean())
        aktuelle_klasse = flux_zu_klasse(aktuell_flux)

        flare_status_html = (
            f'<div class="status-item"><strong>Röntgenfluss (GOES):</strong> {aktuelle_klasse} '
            f'(7d-Max: <strong>{max_klasse}</strong> am {max_time.strftime("%d.%m. %H:%M")} UTC)</div>'
        )

        fig5, ax5 = plt.subplots(figsize=(12, 5.2), dpi=150)
        ax5.axhspan(1e-8, 1e-6, color="#e8f5e9", alpha=0.45)
        ax5.axhspan(1e-6, 1e-5, color="#fffde7", alpha=0.65)
        ax5.axhspan(1e-5, 1e-4, color="#fff3e0", alpha=0.75)
        ax5.axhspan(1e-4, 1e-2, color="#ffebee", alpha=0.80)

        ax5.plot(df_xray["time"], df_xray["flux"], color="#1f4e78", linewidth=1.2, label="GOES Röntgenfluss (0,1–0,8 nm)")
        schwellen = [
            (1e-6, "C1.0", "#7cb342"),
            (1e-5, "M1.0 (Radio Blackout R1)", "#fb8c00"),
            (1e-4, "X1.0 (Starker Blackout R3)", "#e53935"),
        ]
        for lvl, lbl, col in schwellen:
            ax5.axhline(lvl, color=col, linestyle="--", linewidth=0.9)
            ax5.text(df_xray["time"].min(), lvl * 1.15, f" {lbl}", color=col, fontsize=8, fontweight="bold", va="bottom")

        ax5.scatter(max_time, max_flux, color="#d62728", zorder=5, s=40)
        ax5.annotate(
            f"Max: {max_klasse}\n({max_time.strftime('%d.%m. %H:%M')} UTC)",
            xy=(max_time, max_flux),
            xytext=(12, -10), textcoords="offset points",
            fontsize=8.5, fontweight="bold", color="#8b0000",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d62728", alpha=0.9),
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=0.8)
        )

        ax5.set_yscale("log")
        ax5.set_ylim(1e-8, 2e-3)
        ax5.set_title(
            f"Solar Flares / Röntgenfluss der letzten 7 Tage (Stand: {df_xray['time'].max().strftime('%d.%m.%Y %H:%M')} UTC)",
            fontsize=12.5, fontweight="bold", pad=12
        )
        ax5.set_ylabel("Röntgenfluss [W/m²]", fontsize=10)
        ax5.set_xlabel("Datum / Uhrzeit (UTC)", fontsize=10)
        ax5.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m."))
        ax5.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax5.grid(True, which="major", linestyle="--", alpha=0.4)
        ax5.spines["top"].set_visible(False)
        ax5.spines["right"].set_visible(False)

        fig5.text(
            0.01, 0.01,
            "Quelle: NOAA Space Weather Prediction Center (SWPC) – GOES Primary X-Ray Flux (0.1–0.8 nm)",
            fontsize=8, color="#555555"
        )

        plt.tight_layout(rect=[0, 0.03, 1, 1])
        plt.savefig("solar_flares_7tage.png")
        plt.close(fig5)
        print(f"Solar-Flare-Diagramm erstellt (7d-Max: {max_klasse}).")
except Exception as e:
    print("Hinweis Solar Flares:", e)

# DIAGRAMM 5b: Live-Sonnenwind & Magnetfeld Bz (DSCOVR L1 Frühwarnung, 24h)
sonnenwind_status_html = ""
try:
    with open("solarwind_plasma.json", "r", encoding="utf-8") as f_p:
        plasma_raw = json.load(f_p)
    with open("solarwind_mag.json", "r", encoding="utf-8") as f_m:
        mag_raw = json.load(f_m)

    p_rows = []
    for row in plasma_raw:
        if isinstance(row, dict) and row.get("active"):
            t_val = row.get("time_tag")
            spd_val = row.get("proton_speed")
            if t_val and spd_val is not None:
                p_rows.append({"time": t_val, "speed": float(spd_val)})

    m_rows = []
    for row in mag_raw:
        if isinstance(row, dict) and row.get("active"):
            t_val = row.get("time_tag")
            bz_val = row.get("bz_gsm")
            if t_val and bz_val is not None:
                m_rows.append({"time": t_val, "bz": float(bz_val)})

    df_p = pd.DataFrame(p_rows)
    df_m = pd.DataFrame(m_rows)

    if not df_p.empty and not df_m.empty:
        df_p["time"] = pd.to_datetime(df_p["time"], errors="coerce", utc=True).dt.tz_convert("Europe/Berlin").dt.tz_localize(None)
        df_m["time"] = pd.to_datetime(df_m["time"], errors="coerce", utc=True).dt.tz_convert("Europe/Berlin").dt.tz_localize(None)
        df_p = df_p.dropna().sort_values("time").reset_index(drop=True)
        df_m = df_m.dropna().sort_values("time").reset_index(drop=True)

        akt_speed = float(df_p["speed"].tail(3).mean())
        akt_bz = float(df_m["bz"].tail(3).mean())

        if akt_bz <= -7.0:
            bz_hinweis = f'<span style="color:#b00020;font-weight:bold;">{akt_bz:+.1f} nT (Sturm-Warnung!)</span>'
        elif akt_bz <= -4.0:
            bz_hinweis = f'<span style="color:#cc7000;font-weight:bold;">{akt_bz:+.1f} nT (Süd / Aktiv)</span>'
        else:
            bz_hinweis = f'<span style="color:#0f5132;font-weight:bold;">{akt_bz:+.1f} nT (Ruhig)</span>'

        sonnenwind_status_html = (
            f'<div class="status-item"><strong>Sonnenwind (L1):</strong> {akt_speed:.0f} km/s | '
            f'<strong>Bz:</strong> {bz_hinweis}</div>'
        )

        fig_sw, (ax_v, ax_bz) = plt.subplots(2, 1, figsize=(12, 6.2), dpi=150, sharex=True)

        ax_v.plot(df_p["time"], df_p["speed"], color="#1f4e78", linewidth=1.4, label="Sonnenwind-Geschwindigkeit [km/s]")
        ax_v.axhline(500, color="#ff7f0e", linestyle="--", linewidth=1.0, label="Schneller Sonnenwind (≥ 500 km/s)")
        ax_v.set_title(
            f"DSCOVR Sonnenwind & Magnetfeld Bz (L1-Frühwarnung, letzte 24h bis {df_m['time'].max().strftime('%d.%m.%Y %H:%M')} Uhr)",
            fontsize=12, fontweight="bold", pad=12
        )
        ax_v.set_ylabel("Geschwindigkeit [km/s]", fontsize=10)
        ax_v.grid(True, linestyle="--", alpha=0.35)
        ax_v.spines["top"].set_visible(False)
        ax_v.spines["right"].set_visible(False)
        ax_v.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

        ax_bz.plot(df_m["time"], df_m["bz"], color="#333333", linewidth=1.0)
        ax_bz.fill_between(df_m["time"], df_m["bz"], 0, where=(df_m["bz"] >= 0), color="#2ca02c", alpha=0.45, interpolate=True, label="Bz Nord (+nT, abschirmend)")
        ax_bz.fill_between(df_m["time"], df_m["bz"], 0, where=(df_m["bz"] < 0), color="#d62728", alpha=0.55, interpolate=True, label="Bz Süd (-nT, koppelt ans Erdmagnetfeld)")
        ax_bz.axhline(0, color="#666666", linewidth=0.9)
        ax_bz.axhline(-7.0, color="#8b0000", linestyle="--", linewidth=1.0, label="Sturm-/Aurora-Schwelle (-7 nT)")

        ax_bz.set_ylabel("Magnetfeld Bz [nT]", fontsize=10)
        ax_bz.set_xlabel("Ortszeit (MEZ / MESZ)", fontsize=10)
        ax_bz.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax_bz.xaxis.set_major_locator(mdates.HourLocator(interval=2))
        plt.xticks(rotation=30)
        ax_bz.grid(True, linestyle="--", alpha=0.35)
        ax_bz.spines["top"].set_visible(False)
        ax_bz.spines["right"].set_visible(False)
        ax_bz.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

        fig_sw.text(
            0.01, 0.01,
            "Quelle: NOAA Space Weather Prediction Center (DSCOVR Real-Time Solar Wind am Lagrange-Punkt L1 – ca. 45 Min. Vorwarnzeit)",
            fontsize=8, color="#555555"
        )

        plt.tight_layout(rect=[0, 0.03, 1, 1])
        plt.savefig("sonnenwind_24h.png")
        plt.close(fig_sw)
        print(f"Sonnenwind- & Bz-Diagramm erstellt ({akt_speed:.0f} km/s, Bz {akt_bz:+.1f} nT).")
except Exception as e:
    print("Hinweis Sonnenwind:", e)

# DIAGRAMM 6: MUF(3000) & foF2 Verlauf über Juliusruh (Eigene 24h- & 7d-Historie)
juliusruh_card_html = ""
juliusruh_7d_html = ""

def _berechne_sonnenzeiten_juliusruh(datum_tag, lat=54.63, lon=13.38, hoehe_km=300.0):
    """
    Liefert (sunrise_dt, solar_noon_dt, sunset_dt, sr_f2_dt, ss_f2_dt)
    als naive datetimes in Europe/Berlin.
    """
    tag_date = datum_tag.date() if isinstance(datum_tag, datetime) else datum_tag
    n = tag_date.timetuple().tm_yday
    dt_mittag_berlin = datetime(
        tag_date.year, tag_date.month, tag_date.day, 12, 0, tzinfo=ZoneInfo("Europe/Berlin")
    )
    offset_h = dt_mittag_berlin.utcoffset().total_seconds() / 3600.0

    gamma = (2.0 * np.pi / 365.0) * (n - 1)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.001480 * np.sin(3 * gamma)
    )

    basis = datetime(tag_date.year, tag_date.month, tag_date.day)
    noon_min = (720.0 - 4.0 * lon - eqtime + offset_h * 60.0) % 1440.0
    solar_noon_dt = basis + timedelta(minutes=float(noon_min))

    lat_rad = np.radians(lat)
    cos_lat = np.cos(lat_rad)
    sin_lat = np.sin(lat_rad)
    cos_decl = np.cos(decl)
    sin_decl = np.sin(decl)

    zenith_boden = np.radians(90.833)
    cos_ha_boden = (np.cos(zenith_boden) - sin_lat * sin_decl) / (cos_lat * cos_decl)

    sunrise_dt = None
    sunset_dt = None
    if -1.0 <= cos_ha_boden <= 1.0:
        ha_deg = np.degrees(np.arccos(cos_ha_boden))
        sunrise_min = (720.0 - 4.0 * (lon + ha_deg) - eqtime + offset_h * 60.0) % 1440.0
        sunset_min = (720.0 - 4.0 * (lon - ha_deg) - eqtime + offset_h * 60.0) % 1440.0
        sunrise_dt = basis + timedelta(minutes=float(sunrise_min))
        sunset_dt = basis + timedelta(minutes=float(sunset_min))

    r_erde = 6371.0
    verhaeltnis = min(1.0, r_erde / (r_erde + max(0.0, float(hoehe_km))))
    cos_zenith_f2 = -np.sqrt(max(0.0, 1.0 - verhaeltnis ** 2))
    cos_ha_f2 = (cos_zenith_f2 - sin_lat * sin_decl) / (cos_lat * cos_decl)

    sr_f2_dt = None
    ss_f2_dt = None
    if -1.0 <= cos_ha_f2 <= 1.0:
        ha_f2_deg = np.degrees(np.arccos(cos_ha_f2))
        sr_f2_min = (720.0 - 4.0 * (lon + ha_f2_deg) - eqtime + offset_h * 60.0) % 1440.0
        ss_f2_min = (720.0 - 4.0 * (lon - ha_f2_deg) - eqtime + offset_h * 60.0) % 1440.0
        sr_f2_dt = basis + timedelta(minutes=float(sr_f2_min))
        ss_f2_dt = basis + timedelta(minutes=float(ss_f2_min))

    return sunrise_dt, solar_noon_dt, sunset_dt, sr_f2_dt, ss_f2_dt

try:
    df_verlauf = pd.read_csv("ionosonden_verlauf.csv")

    neue_eintraege = []
    with open("ionosonden.json", "r", encoding="utf-8") as f:
        sonden_daten = json.load(f)

    for eintrag in sonden_daten:
        code = eintrag.get("station", {}).get("code", "")
        if code in ("JR055", "DB049"):
            t_str = eintrag.get("time")
            mufd = eintrag.get("mufd")
            fof2 = eintrag.get("fof2")
            if t_str and mufd is not None and fof2 is not None:
                muf_v = float(mufd)
                fof2_v = float(fof2)
                if 1.0 <= fof2_v <= 16.0 and 2.0 <= muf_v <= 50.0:
                    neue_eintraege.append({
                        "time": t_str,
                        "station": code,
                        "muf": muf_v,
                        "fof2": fof2_v
                    })

    if neue_eintraege:
        df_verlauf = pd.concat([df_verlauf, pd.DataFrame(neue_eintraege)], ignore_index=True)

    df_verlauf["time_dt"] = pd.to_datetime(df_verlauf["time"], errors="coerce", utc=True).dt.tz_convert("Europe/Berlin").dt.tz_localize(None)
    df_verlauf["muf"] = pd.to_numeric(df_verlauf["muf"], errors="coerce")
    df_verlauf["fof2"] = pd.to_numeric(df_verlauf["fof2"], errors="coerce")
    df_verlauf = df_verlauf[(df_verlauf["fof2"] <= 16.0) & (df_verlauf["muf"] <= 50.0)]
    df_verlauf = df_verlauf.dropna(subset=["time_dt", "muf", "fof2"]).drop_duplicates(subset=["time", "station"]).sort_values("time_dt")

    grenze_7d = df_verlauf["time_dt"].max() - pd.Timedelta(days=7)
    df_verlauf = df_verlauf[df_verlauf["time_dt"] >= grenze_7d]
    df_verlauf[["time", "station", "muf", "fof2"]].to_csv("ionosonden_verlauf.csv", index=False)

    df_jr_all7d = df_verlauf[df_verlauf["station"] == "JR055"].copy()
    df_jr = pd.DataFrame()
    if not df_jr_all7d.empty:
        max_t = df_jr_all7d["time_dt"].max()
        df_jr_all7d = df_jr_all7d[df_jr_all7d["time_dt"] >= (max_t - pd.Timedelta(days=7))].copy()
        df_jr = df_jr_all7d[df_jr_all7d["time_dt"] >= (max_t - pd.Timedelta(hours=24))].copy()

    h_f2_km = 300.0
    sonden_by_code = {
        e.get("station", {}).get("code", ""): e
        for e in sonden_daten
        if isinstance(e, dict) and e.get("station", {}).get("code")
    }
    for kandidat_codes in (["JR055"], ["JR055", "PQ052", "DB049", "RL052"]):
        f_vals, m_vals = [], []
        for c in kandidat_codes:
            st = sonden_by_code.get(c)
            if st and st.get("fof2") is not None and st.get("mufd") is not None:
                fv = float(st["fof2"])
                mv = float(st["mufd"])
                if 1.5 <= fv <= 16.0 and 3.0 <= mv <= 45.0:
                    f_vals.append(fv)
                    m_vals.append(mv)
        if f_vals and m_vals:
            f_ref = float(np.mean(f_vals))
            m_ref = float(np.mean(m_vals))
            m_fak = max(2.6, min(4.0, m_ref / f_ref))
            h_f2_km = float(np.clip(1490.0 / m_fak - 176.0, 230.0, 390.0))
            break

    h_label = f"~{h_f2_km:.0f} km"
    print(f"Juliusruh-24h-Einträge: {len(df_jr)} | Juliusruh-7d-Einträge: {len(df_jr_all7d)} | Geschätzte F2-Höhe: {h_f2_km:.0f} km")

    af_baender = [
        (28.0, "10m (28 MHz)", "#d62728"),
        (24.9, "12m (24,9 MHz)", "#e377c2"),
        (21.0, "15m (21 MHz)", "#ff7f0e"),
        (18.1, "17m (18,1 MHz)", "#bcbd22"),
        (14.0, "20m (14 MHz)", "#2ca02c"),
        (10.1, "30m (10,1 MHz)", "#17becf"),
        (7.0,  "40m (7 MHz)", "#7f7f7f"),
    ]

    if len(df_jr) >= 2:
        fig6, ax6 = plt.subplots(figsize=(12, 5.0), dpi=150)
        y_obergrenze = max(32.0, float(df_jr["muf"].max()) + 3.0)
        for freq, label, col in af_baender:
            if freq <= y_obergrenze:
                ax6.axhline(freq, color=col, linestyle=":", linewidth=1.0, alpha=0.75)
                ax6.text(df_jr["time_dt"].min(), freq + 0.3, f" {label}", color=col, fontsize=8, fontweight="bold")

        ax6.plot(df_jr["time_dt"], df_jr["muf"], marker="o", markersize=4.5, linewidth=2.2, color="#1f4e78", label="MUF(3000)F₂ [MHz] (3.000 km Sprung)")
        ax6.plot(df_jr["time_dt"], df_jr["fof2"], marker="s", markersize=4.0, linewidth=1.6, color="#5b9bd5", linestyle="--", label="f₀F₂ [MHz] (Steilstrahlung / NVIS)")

        ax6.set_ylim(2, y_obergrenze)
        ax6.set_title(
            f"Ionosonde Juliusruh (Rügen) – MUF(3000) & f₀F₂ Verlauf der letzten 24h (Stand: {max_t.strftime('%d.%m.%Y %H:%M')} Uhr)",
            fontsize=12, fontweight="bold", pad=12
        )
        ax6.set_ylabel("Frequenz [MHz]", fontsize=10)
        ax6.set_xlabel("Ortszeit (MEZ / MESZ)", fontsize=10)
        ax6.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax6.xaxis.set_major_locator(mdates.HourLocator(interval=2))
        plt.xticks(rotation=30)
        ax6.grid(True, linestyle="--", alpha=0.35)
        ax6.spines["top"].set_visible(False)
        ax6.spines["right"].set_visible(False)

        xlim_min_dt = mdates.num2date(ax6.get_xlim()[0]).replace(tzinfo=None)
        xlim_max_dt = mdates.num2date(ax6.get_xlim()[1]).replace(tzinfo=None)

        tage_im_fenster = sorted(
            {dt.date() for dt in df_jr["time_dt"]}
            | {xlim_min_dt.date(), xlim_max_dt.date()}
        )
        lbl_f2_licht = lbl_sr_f2 = lbl_ss_f2 = lbl_sr = lbl_noon = lbl_ss = False

        for tag in tage_im_fenster:
            sr_dt, noon_dt, ss_dt, sr_f2_dt, ss_f2_dt = _berechne_sonnenzeiten_juliusruh(
                tag, hoehe_km=h_f2_km
            )

            if sr_f2_dt is not None and ss_f2_dt is not None:
                f2_start = max(sr_f2_dt, xlim_min_dt)
                f2_end = min(ss_f2_dt, xlim_max_dt)
                if f2_start < f2_end:
                    ax6.axvspan(
                        f2_start, f2_end,
                        color="#e3f2fd", alpha=0.45, zorder=0,
                        label=f"Sonnenlicht in {h_label} F2-Höhe" if not lbl_f2_licht else None
                    )
                    lbl_f2_licht = True

            if sr_f2_dt is not None and xlim_min_dt <= sr_f2_dt <= xlim_max_dt:
                ax6.axvline(
                    sr_f2_dt, color="#0288d1", linestyle=":", linewidth=1.4, alpha=0.95,
                    label=f"SR F2 ({h_label} Höhe)" if not lbl_sr_f2 else None
                )
                ax6.text(
                    sr_f2_dt, y_obergrenze * 0.96, f" SR F2 {sr_f2_dt.strftime('%H:%M')}",
                    color="#01579b", fontsize=8, fontweight="bold", va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#e1f5fe", ec="#0288d1", alpha=0.92)
                )
                lbl_sr_f2 = True

            if sr_dt is not None and xlim_min_dt <= sr_dt <= xlim_max_dt:
                ax6.axvline(
                    sr_dt, color="#e67e22", linestyle="--", linewidth=1.3, alpha=0.9,
                    label="SR Boden (Juliusruh)" if not lbl_sr else None
                )
                ax6.text(
                    sr_dt, y_obergrenze * 0.84, f" SR Boden {sr_dt.strftime('%H:%M')}",
                    color="#b85d00", fontsize=8, fontweight="bold", va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#fff8e7", ec="#e67e22", alpha=0.92)
                )
                lbl_sr = True

            if noon_dt is not None and xlim_min_dt <= noon_dt <= xlim_max_dt:
                ax6.axvline(
                    noon_dt, color="#d4ac0d", linestyle="-.", linewidth=1.3, alpha=0.9,
                    label="High Noon / Kulmination" if not lbl_noon else None
                )
                ax6.text(
                    noon_dt, y_obergrenze * 0.62, f" Noon {noon_dt.strftime('%H:%M')}",
                    color="#7d6608", fontsize=8, fontweight="bold", va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#fef9e7", ec="#d4ac0d", alpha=0.92)
                )
                lbl_noon = True

            if ss_dt is not None and xlim_min_dt <= ss_dt <= xlim_max_dt:
                ax6.axvline(
                    ss_dt, color="#6c3483", linestyle="--", linewidth=1.3, alpha=0.9,
                    label="SS Boden (Juliusruh)" if not lbl_ss else None
                )
                ax6.text(
                    ss_dt, y_obergrenze * 0.96, f" SS Boden {ss_dt.strftime('%H:%M')}",
                    color="#512e5f", fontsize=8, fontweight="bold", va="top", ha="left",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#f5eef8", ec="#6c3483", alpha=0.92)
                )
                lbl_ss = True

            if ss_f2_dt is not None and xlim_min_dt <= ss_f2_dt <= xlim_max_dt:
                ax6.axvline(
                    ss_f2_dt, color="#0288d1", linestyle=":", linewidth=1.4, alpha=0.95,
                    label=f"SS F2 ({h_label} Höhe)" if not lbl_ss_f2 else None
                )
                ax6.text(
                    ss_f2_dt, y_obergrenze * 0.84, f" SS F2 {ss_f2_dt.strftime('%H:%M')}",
                    color="#01579b", fontsize=8, fontweight="bold", va="top", ha="right",
                    bbox=dict(boxstyle="round,pad=0.2", fc="#e1f5fe", ec="#0288d1", alpha=0.92)
                )
                lbl_ss_f2 = True

        ax6.legend(loc="upper left", fontsize=8.5, framealpha=0.9)

        fig6.text(
            0.01, 0.01,
            f"Quelle: Ionosonde Juliusruh (JR055 / IAP Kühlungsborn) via KC2G – Eigene Verlaufsaufzeichnung (24h) | F2-Höhe {h_label}",
            fontsize=8, color="#555555"
        )

        plt.tight_layout(rect=[0, 0.03, 1, 1])
        plt.savefig("juliusruh_muf_24h.png")
        plt.close(fig6)
        juliusruh_card_html = '<div style="margin-top: 1.2rem; padding-top: 1rem; border-top: 1px solid #eef2f6;"><img src="juliusruh_muf_24h.png" alt="MUF(3000) und foF2 Verlauf über Juliusruh (24h)"></div>'

    if len(df_jr_all7d) >= 2:
        max_t_7d = df_jr_all7d["time_dt"].max()
        fig6_7d, ax6_7d = plt.subplots(figsize=(12, 5.0), dpi=150)
        y_ober_7d = max(32.0, float(df_jr_all7d["muf"].max()) + 3.0)

        for freq, label, col in af_baender:
            if freq <= y_ober_7d:
                ax6_7d.axhline(freq, color=col, linestyle=":", linewidth=1.0, alpha=0.75)
                ax6_7d.text(df_jr_all7d["time_dt"].min(), freq + 0.3, f" {label}", color=col, fontsize=8, fontweight="bold")

        ax6_7d.plot(
            df_jr_all7d["time_dt"], df_jr_all7d["muf"],
            marker="o", markersize=3.2, linewidth=1.9, color="#1f4e78",
            label="MUF(3000)F₂ [MHz] (3.000 km Sprung)"
        )
        ax6_7d.plot(
            df_jr_all7d["time_dt"], df_jr_all7d["fof2"],
            marker="s", markersize=2.8, linewidth=1.4, color="#5b9bd5", linestyle="--",
            label="f₀F₂ [MHz] (Steilstrahlung / NVIS)"
        )

        ax6_7d.set_ylim(2, y_ober_7d)
        ax6_7d.set_title(
            f"Ionosonde Juliusruh (Rügen) – MUF(3000) & f₀F₂ Verlauf der letzten 7 Tage (Stand: {max_t_7d.strftime('%d.%m.%Y %H:%M')} Uhr)",
            fontsize=12, fontweight="bold", pad=12
        )
        ax6_7d.set_ylabel("Frequenz [MHz]", fontsize=10)
        ax6_7d.set_xlabel("Datum / Ortszeit (MEZ / MESZ)", fontsize=10)
        ax6_7d.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m. %H:%M"))
        ax6_7d.xaxis.set_major_locator(mdates.HourLocator(interval=12))
        ax6_7d.tick_params(axis="x", rotation=30, labelsize=8.5)
        ax6_7d.grid(True, linestyle="--", alpha=0.35)
        ax6_7d.spines["top"].set_visible(False)
        ax6_7d.spines["right"].set_visible(False)

        xlim7_min_dt = mdates.num2date(ax6_7d.get_xlim()[0]).replace(tzinfo=None)
        xlim7_max_dt = mdates.num2date(ax6_7d.get_xlim()[1]).replace(tzinfo=None)
        tage_7d = sorted(
            {dt.date() for dt in df_jr_all7d["time_dt"]}
            | {xlim7_min_dt.date(), xlim7_max_dt.date()}
        )
        lbl7_f2 = lbl7_noon = False
        for tag in tage_7d:
            _, noon_dt, _, sr_f2_dt, ss_f2_dt = _berechne_sonnenzeiten_juliusruh(
                tag, hoehe_km=h_f2_km
            )
            if sr_f2_dt is not None and ss_f2_dt is not None:
                s_span = max(sr_f2_dt, xlim7_min_dt)
                e_span = min(ss_f2_dt, xlim7_max_dt)
                if s_span < e_span:
                    ax6_7d.axvspan(
                        s_span, e_span,
                        color="#e3f2fd", alpha=0.38, zorder=0,
                        label=f"Sonnenlicht in {h_label} F2-Höhe" if not lbl7_f2 else None
                    )
                    lbl7_f2 = True
            if noon_dt is not None and xlim7_min_dt <= noon_dt <= xlim7_max_dt:
                ax6_7d.axvline(
                    noon_dt, color="#d4ac0d", linestyle="-.", linewidth=1.0, alpha=0.7,
                    label="High Noon / Kulmination" if not lbl7_noon else None
                )
                lbl7_noon = True

        ax6_7d.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
        fig6_7d.text(
            0.01, 0.01,
            f"Quelle: Ionosonde Juliusruh (JR055 / IAP Kühlungsborn) via KC2G – Eigene Verlaufsaufzeichnung (7 Tage) | F2-Höhe {h_label}",
            fontsize=8, color="#555555"
        )
        plt.tight_layout(rect=[0, 0.03, 1, 1])
        plt.savefig("juliusruh_muf_7d.png")
        plt.close(fig6_7d)
        juliusruh_7d_html = '<div style="margin-top: 1.2rem; padding-top: 1rem; border-top: 1px solid #eef2f6;"><img src="juliusruh_muf_7d.png" alt="MUF(3000) und foF2 Verlauf über Juliusruh (7 Tage)"></div>'

except Exception as e:
    import traceback
    print("Hinweis Juliusruh-Verlauf:", e)
    traceback.print_exc()

# 2c. EUROPA-MUFD-KARTE AUS IONOSONDEN-MESSWERTEN (SHAPEFILES MIT FALLBACK)
europa_mufd_card_html = ""
EUROPA_UMRISSE = [
    [(-9.5, 37.0), (-8.8, 41.8), (-9.3, 43.0), (-7.5, 43.7), (-1.8, 43.4), (3.2, 42.3), (0.8, 40.7), (-0.5, 38.5), (-5.3, 36.1), (-7.5, 37.1), (-9.5, 37.0)],
    [(-4.7, 48.0), (-1.5, 43.4), (3.1, 42.4), (7.5, 43.7), (7.6, 45.8), (6.0, 47.6), (8.2, 49.0), (6.1, 49.5), (6.4, 50.8), (4.8, 51.4), (2.5, 51.1), (1.6, 50.7), (-1.8, 49.7), (-4.7, 48.0)],
    [(7.6, 45.8), (8.5, 44.3), (10.3, 44.0), (12.3, 41.9), (14.2, 40.8), (15.7, 40.0), (16.5, 38.0), (15.7, 38.2), (17.1, 39.0), (18.4, 40.1), (16.8, 41.2), (14.0, 42.6), (12.4, 44.5), (13.8, 45.7), (12.2, 45.5), (10.6, 45.8), (7.6, 45.8)],
    [(12.4, 37.5), (15.2, 36.7), (15.6, 38.2), (14.5, 38.1), (12.4, 37.5)],
    [(8.2, 40.9), (9.8, 41.2), (9.5, 39.0), (8.4, 39.2), (8.2, 40.9)],
    [(8.6, 42.9), (9.5, 42.8), (9.3, 41.4), (8.7, 41.5), (8.6, 42.9)],
    [(6.1, 50.8), (8.2, 49.0), (6.0, 47.6), (7.4, 45.9), (10.5, 45.9), (13.6, 46.5), (16.9, 48.1), (18.9, 49.5), (22.6, 49.1), (24.1, 49.8), (23.5, 54.4), (19.6, 54.4), (14.3, 53.9), (11.1, 54.4), (8.6, 53.6), (8.3, 54.9), (9.8, 54.8), (8.5, 53.5), (6.8, 53.5), (6.1, 50.8)],
    [(-5.7, 50.1), (-4.5, 51.6), (-5.2, 53.3), (-3.0, 53.4), (-3.5, 54.8), (-5.0, 55.2), (-5.7, 57.5), (-3.1, 58.6), (-1.8, 57.2), (-0.2, 53.5), (1.7, 52.5), (1.3, 51.2), (-1.5, 50.7), (-5.7, 50.1)],
    [(-10.3, 51.8), (-9.5, 54.3), (-7.2, 55.2), (-5.5, 54.4), (-6.1, 52.1), (-8.5, 51.5), (-10.3, 51.8)],
    [(8.1, 55.5), (8.3, 57.1), (10.6, 57.7), (10.8, 56.1), (9.8, 54.8), (8.1, 55.5)],
    [(10.9, 55.2), (12.6, 55.7), (12.2, 54.7), (10.9, 55.2)],
    [(5.3, 59.0), (10.7, 59.1), (11.2, 58.9), (16.5, 56.6), (18.5, 59.3), (17.5, 63.0), (21.5, 65.0), (24.2, 65.8), (25.5, 65.0), (25.0, 60.2), (27.8, 60.5), (30.5, 62.5), (29.0, 69.8), (31.2, 70.1), (28.0, 71.0), (22.0, 70.6), (16.0, 68.5), (10.5, 63.8), (5.3, 59.0)],
    [(21.0, 55.3), (24.4, 57.0), (24.5, 59.4), (28.1, 59.4), (27.5, 57.5), (24.3, 54.0), (21.0, 55.3)],
    [(13.8, 45.7), (15.5, 44.3), (18.8, 42.4), (20.0, 40.2), (20.8, 39.0), (22.5, 36.6), (23.8, 37.8), (26.3, 40.8), (28.1, 41.2), (27.5, 43.3), (29.7, 45.2), (28.2, 45.4), (26.5, 47.8), (22.6, 48.2), (19.8, 46.1), (16.0, 46.2), (13.8, 45.7)],
]

try:
    with open("ionosonden.json", "r", encoding="utf-8") as f_karte:
        sonden_karte_daten = json.load(f_karte)

    lon_min, lon_max = -15.0, 35.0
    lat_min, lat_max = 34.0, 72.0
    punkte_eu = []
    zeitstempel_eu = []

    if isinstance(sonden_karte_daten, list):
        for eintrag in sonden_karte_daten:
            if not isinstance(eintrag, dict):
                continue
            st = eintrag.get("station") if isinstance(eintrag.get("station"), dict) else {}
            code = (
                st.get("code")
                or eintrag.get("code")
                or eintrag.get("station_code")
                or ""
            )

            mufd_raw = eintrag.get("mufd")
            if mufd_raw is None:
                mufd_raw = eintrag.get("muf")
            if mufd_raw is None:
                continue

            try:
                mufd_val = float(mufd_raw)
            except (TypeError, ValueError):
                continue

            if not (2.0 <= mufd_val <= 45.0):
                continue

            lat_val = lon_val = None
            for obj in (st, eintrag):
                if not isinstance(obj, dict):
                    continue
                for k_lat in ("latitude", "lat"):
                    if obj.get(k_lat) is not None:
                        try:
                            lat_val = float(obj[k_lat])
                            break
                        except (TypeError, ValueError):
                            pass
                for k_lon in ("longitude", "lon", "lng"):
                    if obj.get(k_lon) is not None:
                        try:
                            lon_val = float(obj[k_lon])
                            break
                        except (TypeError, ValueError):
                            pass

                if (lat_val is None or lon_val is None) and isinstance(obj.get("geom"), dict):
                    coords = obj["geom"].get("coordinates")
                    if isinstance(coords, (list, tuple)) and len(coords) >= 2:
                        try:
                            lon_val = float(coords[0])
                            lat_val = float(coords[1])
                        except (TypeError, ValueError):
                            pass

            if lat_val is None or lon_val is None:
                continue
            if not (np.isfinite(lat_val) and np.isfinite(lon_val)):
                continue
            if lon_min <= lon_val <= lon_max and lat_min <= lat_val <= lat_max:
                punkte_eu.append((lon_val, lat_val, mufd_val, str(code)))
                if eintrag.get("time"):
                    zeitstempel_eu.append(str(eintrag.get("time")))

    if len(punkte_eu) >= 3:
        lons_eu = np.array([p[0] for p in punkte_eu], dtype=float)
        lats_eu = np.array([p[1] for p in punkte_eu], dtype=float)
        mufs_eu = np.array([p[2] for p in punkte_eu], dtype=float)
        codes_eu = [p[3] for p in punkte_eu]

        vmin_eu, vmax_eu = 5.0, 32.0
        norm_eu = Normalize(vmin=vmin_eu, vmax=vmax_eu)
        cmap_eu = LinearSegmentedColormap.from_list(
            "mufd_baender_eu",
            [
                (norm_eu(5.0),  "#8e8ca8"),
                (norm_eu(10.1), "#5c8d99"),
                (norm_eu(14.0), "#6fb98f"),
                (norm_eu(18.0), "#9fd38c"),
                (norm_eu(21.0), "#c8e087"),
                (norm_eu(24.8), "#ece884"),
                (norm_eu(28.0), "#f8f39c"),
                (norm_eu(32.0), "#fff9bd"),
            ],
        )

        grid_lon, grid_lat = np.meshgrid(
            np.linspace(lon_min, lon_max, 220),
            np.linspace(lat_min, lat_max, 180),
        )

        cos_lat_ref = np.cos(np.radians(np.mean(lats_eu)))
        dx = (grid_lon[..., None] - lons_eu[None, None, :]) * cos_lat_ref
        dy = grid_lat[..., None] - lats_eu[None, None, :]
        dist = np.sqrt(dx ** 2 + dy ** 2)

        min_dist = np.min(dist, axis=2)
        weights = 1.0 / np.maximum(dist, 0.08) ** 2.2
        grid_muf = np.sum(weights * mufs_eu[None, None, :], axis=2) / np.sum(weights, axis=2)

        exact_mask = min_dist < 1e-4
        if np.any(exact_mask):
            nearest_idx = np.argmin(dist, axis=2)
            grid_muf[exact_mask] = mufs_eu[nearest_idx[exact_mask]]

        fig_eu, ax_eu = plt.subplots(figsize=(11.5, 6.2), dpi=150)

        mesh_eu = ax_eu.pcolormesh(
            grid_lon, grid_lat, grid_muf,
            shading="auto", cmap=cmap_eu, norm=norm_eu, alpha=0.75, zorder=1
        )

        umrisse_quelle = "schematische Umrisse"
        shp_kandidaten = [
            "ne_50m_admin_0_countries.shp",
            "ne_110m_admin_0_countries.shp",
        ]
        shp_gefunden = next((p for p in shp_kandidaten if os.path.exists(p)), None)
        shp_linien = _lese_shp_linien_in_box(shp_gefunden, lon_min, lon_max, lat_min, lat_max) if shp_gefunden else []

        if shp_linien:
            lc_eu = LineCollection(shp_linien, colors="#2c3e50", linewidths=0.9, alpha=0.88, zorder=3)
            ax_eu.add_collection(lc_eu)
            umrisse_quelle = os.path.basename(shp_gefunden)
        else:
            if shp_gefunden:
                print(f"Hinweis Shapefile-Umrisse: {shp_gefunden} nicht lesbar oder .shx fehlt (Fallback aktiv).")
            for poly in EUROPA_UMRISSE:
                px = [pt[0] for pt in poly]
                py = [pt[1] for pt in poly]
                ax_eu.plot(px, py, color="#2c3e50", linewidth=1.15, alpha=0.9, zorder=3)

        band_levels = [10.1, 14.0, 18.0, 21.0, 24.8, 28.0]
        aktiv_levels = [lvl for lvl in band_levels if np.nanmin(grid_muf) <= lvl <= np.nanmax(grid_muf)]
        if aktiv_levels:
            cs_eu = ax_eu.contour(
                grid_lon, grid_lat, grid_muf,
                levels=aktiv_levels, colors="#2c3e50", linewidths=0.85, alpha=0.65, zorder=2
            )
            ax_eu.clabel(cs_eu, fmt="%.1f", fontsize=7.5, inline=True)

        ax_eu.scatter(
            lons_eu, lats_eu, c=mufs_eu, cmap=cmap_eu, norm=norm_eu,
            s=58, edgecolors="#1b2631", linewidths=1.1, zorder=4
        )
        for lon_v, lat_v, muf_v, code_v in zip(lons_eu, lats_eu, mufs_eu, codes_eu):
            beschriftung = f"{code_v} ({muf_v:.1f})" if code_v else f"{muf_v:.1f}"
            ax_eu.annotate(
                beschriftung,
                (lon_v, lat_v),
                xytext=(5, 4), textcoords="offset points",
                fontsize=7.5, fontweight="bold", color="#111111",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75),
                zorder=5,
            )

        cbar_eu = fig_eu.colorbar(mesh_eu, ax=ax_eu, pad=0.02, aspect=28)
        cbar_eu.set_label("MUFD [MHz] (Bandgrenzen: 30m / 20m / 17m / 15m / 12m / 10m)", fontsize=8.5)
        cbar_eu.set_ticks(band_levels)
        cbar_eu.ax.tick_params(labelsize=8)

        stand_hinweis = ""
        if zeitstempel_eu:
            t_max_eu = pd.to_datetime(zeitstempel_eu, errors="coerce", utc=True).max()
            if pd.notna(t_max_eu):
                stand_hinweis = f" (Stand: {t_max_eu.tz_convert('Europe/Berlin').strftime('%d.%m.%Y %H:%M')} Uhr)"

        ax_eu.set_title(
            f"Europa – MUFD-Übersicht aus Ionosonden-Messwerten (n={len(punkte_eu)}){stand_hinweis}",
            fontsize=12, fontweight="bold", pad=10
        )
        ax_eu.set_xlabel("Geografische Länge [°E]", fontsize=9.5)
        ax_eu.set_ylabel("Geografische Breite [°N]", fontsize=9.5)
        ax_eu.set_xlim(lon_min, lon_max)
        ax_eu.set_ylim(lat_min, lat_max)
        ax_eu.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, zorder=3)

        fig_eu.text(
            0.01, 0.01,
            f"Eigene IDW-Näherung aus Ionosonden-Messwerten (KC2G / GIRO / INGV / WWROF) | Umrisse: {umrisse_quelle}",
            fontsize=7.8, color="#555555"
        )

        plt.tight_layout(rect=[0, 0.03, 1, 1])
        plt.savefig("europa_mufd_karte.png")
        plt.close(fig_eu)
        europa_mufd_card_html = (
            '<div style="margin-top: 1.2rem; padding-top: 1rem; border-top: 1px solid #eef2f6;">'
            '<img src="europa_mufd_karte.png" alt="Europa MUFD-Karte aus Ionosonden-Messwerten">'
            '</div>'
        )
        print(f"Europa-MUFD-Karte erstellt ({len(punkte_eu)} Stationen, Umrisse: {umrisse_quelle}).")
    else:
        print(f"Europa-MUFD-Karte übersprungen: zu wenige Stationen mit Koordinaten ({len(punkte_eu)}).")
except Exception as e:
    print("Hinweis Europa-MUFD-Karte:", e)

# 3. LIVE-IONOSONDEN EUROPA (EIGENER KARTEN-BLOCK)
ionosonden_block_html = ""
try:
    with open("ionosonden.json", "r", encoding="utf-8") as f:
        sonden_daten = json.load(f)

    europa_sonden = [
        ("JR055", "Juliusruh (DE)", "Nord / Ostsee"),
        ("DB049", "Dourbes (BE)", "West / Benelux"),
        ("PQ052", "Průhonice (CZ)", "Ost / Mitteleuropa"),
        ("RL052", "Chilton (UK)", "Nordwest / Atlantik"),
        ("RO041", "Rom (IT)", "Süd / Mittelmeer"),
        ("EB040", "Roquetes (ES)", "Südwest / Iberien"),
        ("VT139", "San Vito (IT)", "Südost / Balkan"),
        ("SO166", "Sodankylä (FI)", "Polarregion / Nord"),
    ]

    sonden_map = {}
    for eintrag in sonden_daten:
        code = eintrag.get("station", {}).get("code", "")
        if code:
            sonden_map[code] = eintrag

    karten_sonden = []
    for code, name, richtung in europa_sonden:
        eintrag = sonden_map.get(code)
        if eintrag and eintrag.get("mufd") is not None and eintrag.get("fof2") is not None:
            muf_val = float(eintrag.get("mufd"))
            fof2_val = float(eintrag.get("fof2"))
            zeit = eintrag.get("time", "")
            if 1.0 <= fof2_val <= 16.0 and 2.0 <= muf_val <= 50.0:
                zeit_kurz = zeit[11:16] + " UTC" if len(zeit) >= 16 else ""
                if muf_val >= 21.0:
                    muf_farbe = "#0f5132"
                    muf_bg = "#d1e7dd"
                elif muf_val >= 14.0:
                    muf_farbe = "#1f4e78"
                    muf_bg = "#eef4fa"
                else:
                    muf_farbe = "#41464b"
                    muf_bg = "#f1f3f5"

                karten_sonden.append(
                    f'<div style="flex: 1 1 220px; border: 1px solid #dcdcdc; border-radius: 7px; padding: 0.65rem 0.85rem; background: #fafbfc;">'
                    f'<div style="font-weight: bold; color: #1f4e78; font-size: 0.95rem;">{name}</div>'
                    f'<div style="font-size: 0.78rem; color: #666; margin-bottom: 0.45rem;">{richtung} &bull; {code}</div>'
                    f'<div style="background: {muf_bg}; color: {muf_farbe}; padding: 0.3rem 0.5rem; border-radius: 4px; font-weight: bold; font-size: 0.92rem; margin-bottom: 0.25rem;">'
                    f'MUF(3000): {muf_val:.1f} MHz</div>'
                    f'<div style="font-size: 0.8rem; color: #444;">f₀F₂: <strong>{fof2_val:.1f} MHz</strong> &bull; {zeit_kurz}</div>'
                    f'</div>'
                )

    if karten_sonden:
        ionosonden_block_html = (
            '<div id="europa-sonden" class="card">'
            '<div class="card-head"><h2>Europäische Ionosonden – Live-MUF(3000), 24h- &amp; 7d-Verlauf &amp; Europa-Karte</h2><a href="#top">&uarr; Nach oben</a></div>'
            + _info_details_html(
                "Oben aktuelle Einzelwerte (MUF(3000) und f₀F₂) ausgewählter europäischer Stationen; darunter der 24h- und 7d-Verlauf von MUF(3000)F₂ (3.000 km Sprungdistanz) und f₀F₂ (Steilstrahlung/NVIS) für Juliusruh inkl. Bandlinien und F₂-Tageslichtzone sowie die flächige Europa-MUFD-Karte.",
                "Live-Messdaten aus <code>ionosonden.json</code> (KC2G / GIRO / INGV / WWROF, u. a. Juliusruh JR055 / IAP Kühlungsborn) kombiniert mit der lokalen Verlaufsdatei <code>ionosonden_verlauf.csv</code>; Kartenumrisse aus Natural-Earth-Shapefile oder schematischen Polygonen.",
                "Plausibilitätsfilterung (f₀F₂ 1–16 MHz, MUF 2–50 MHz), Umrechnung in Ortszeit (<code>Europe/Berlin</code>) und Deduplizierung über 7 Tage. Die F₂-Höhe wird über den M-Faktor (<code>1490 / M − 176 km</code>, begrenzt auf 230–390 km) abgeschätzt; Sonnen- und F₂-Höhenzeiten werden astronomisch berechnet. Die Europa-Karte interpoliert gültige Stationswerte per Inverse Distance Weighting (IDW) auf ein 220×180-Raster.",
                "Die MUF(3000) – die maximale nutzbare Frequenz für eine Sprungdistanz von 3.000 Kilometern – gibt an, bis zu welcher Funkfrequenz ein flach abgestrahltes Kurzwellensignal noch von der Ionosphäre zur Erde zurückreflektiert wird, statt ins Weltall zu entweichen. Anschaulich wirkt die Ionosphäre für Kurzwelle wie ein Spiegel in rund 250 bis 350 Kilometern Höhe. Je flacher ein Funksignal nach oben gesendet wird, desto größer ist ein einzelner Sprung über die Erde – maximal etwa 3.000 Kilometer pro Reflexion. Tagsüber lädt die Sonne die Ionosphäre stärker auf, sodass die MUF(3000) steigt und höhere Bänder für Weitverbindungen nutzbar werden; nachts sinkt sie ab, und es rücken eher die unteren Bänder in den Vordergrund. Die Ionosonde in Juliusruh auf Rügen misst fortlaufend den Zustand der Ionosphäre und liefert damit einen zuverlässigen Richtwert für die Kurzwellenausbreitung über Deutschland und Mitteleuropa. Als Faustregel gilt: Bänder mit einer Frequenz unterhalb der gezeigten MUF(3000)-Kurve haben gute Chancen für Weitverbindungen, während Frequenzen deutlich darüber meist durch die Ionosphäre hindurchgehen."
            ) +
            '<div style="display: flex; flex-wrap: wrap; gap: 0.75rem;">'
            + "".join(karten_sonden) +
            '</div>' + juliusruh_card_html + juliusruh_7d_html + europa_mufd_card_html + '</div>'
        )

except Exception as e:
    print("Hinweis Europa-Ionosonden:", e)

# 3b. TOTE-ZONE- & SPRUNGDISTANZ-RECHNER (AUS LIVE-IONOSONDEN MITTELEUROPA)
skip_rechner_html = ""
try:
    mitteleuropa_codes = ["JR055", "PQ052", "DB049", "RL052"]
    fof2_liste = []
    muf_liste = []

    for c in mitteleuropa_codes:
        e = sonden_map.get(c)
        if e and e.get("fof2") is not None and e.get("mufd") is not None:
            fv = float(e.get("fof2"))
            mv = float(e.get("mufd"))
            if 1.5 <= fv <= 16.0 and 3.0 <= mv <= 45.0:
                fof2_liste.append(fv)
                muf_liste.append(mv)

    if fof2_liste and muf_liste:
        fof2_ref = float(np.mean(fof2_liste))
        muf_ref = float(np.mean(muf_liste))
        m_faktor = max(2.6, min(4.0, muf_ref / fof2_ref))
        h_f2 = max(230.0, min(390.0, 1490.0 / m_faktor - 176.0))

        baender_calc = [
            ("10m", 28.2),
            ("12m", 24.9),
            ("15m", 21.1),
            ("17m", 18.1),
            ("20m", 14.1),
            ("30m", 10.1),
            ("40m", 7.1),
        ]

        zeilen_html = []
        for b_name, freq_mhz in baender_calc:
            if freq_mhz <= fof2_ref:
                tote_zone_str = "0 km (Keine Tote Zone)"
                ziel_str = "NVIS &amp; Nahbereich (DL komplett offen) + EU"
                status_badge = '<span style="background:#d1e7dd;color:#0f5132;padding:2px 7px;border-radius:4px;font-weight:bold;">Steilstrahlung + DX</span>'
            elif freq_mhz <= muf_ref * 1.05:
                cos_phi = min(0.999, fof2_ref / freq_mhz)
                sin_phi = np.sqrt(1.0 - cos_phi ** 2)
                tan_phi = sin_phi / cos_phi
                skip_km = int(round((2.0 * h_f2 * tan_phi) / 50.0) * 50)
                skip_km = max(150, min(3200, skip_km))

                if skip_km < 500:
                    ziel_str = "Fast ganz DL &amp; Nachbarländer (ab ~" + f"{skip_km} km)"
                elif skip_km < 1100:
                    ziel_str = "Europa-DX (Italien, UK, Skandinavien, Balkan)"
                elif skip_km < 1900:
                    ziel_str = "Rand-Europa (Spanien, Griechenland, Nordkap, Nahost)"
                else:
                    ziel_str = "Weit-DX / Multi-Hop (Übersee, Afrika, Asien, USA)"

                tote_zone_str = f"ca. {skip_km:,} km".replace(",", ".")
                status_badge = '<span style="background:#eef4fa;color:#1f4e78;padding:2px 7px;border-radius:4px;font-weight:bold;">Offen (Sprung)</span>'
            else:
                tote_zone_str = "&gt; 3.500 km / Zu"
                ziel_str = "Oberhalb MUF (Nur Sporadic-E / TEP / Transäquatorial)"
                status_badge = '<span style="background:#f1f3f5;color:#555;padding:2px 7px;border-radius:4px;">Meist geschlossen</span>'

            zeilen_html.append(
                f'<tr style="border-bottom:1px solid #eef2f6;">'
                f'<td style="padding:0.55rem 0.6rem;font-weight:bold;color:#1f4e78;">{b_name} ({freq_mhz:.1f} MHz)</td>'
                f'<td style="padding:0.55rem 0.6rem;">{status_badge}</td>'
                f'<td style="padding:0.55rem 0.6rem;font-weight:bold;">{tote_zone_str}</td>'
                f'<td style="padding:0.55rem 0.6rem;color:#333;">{ziel_str}</td>'
                f'</tr>'
            )

        skip_rechner_html = (
            '<div id="skip-rechner" class="card">'
            '<div class="card-head"><h2>Live-Sprungdistanz &amp; Tote Zone (Mitteleuropa)</h2><a href="#top">&uarr; Nach oben</a></div>'
            + _info_details_html(
                "Tabellarische Übersicht für 10m bis 40m mit Bandstatus, geschätzter Toter Zone (Skip-Distanz) und erreichbaren Zielregionen ab Deutschland.",
                "Aktuelle Messwerte der mitteleuropäischen Ionosonden Juliusruh (JR055), Průhonice (PQ052), Dourbes (DB049) und Chilton (RL052) aus <code>ionosonden.json</code>.",
                "Aus den Mittelwerten von f₀F₂ uDo : Erklärungennd MUF(3000) wird der M-Faktor (<code>MUF / f₀F₂</code>) sowie die effektive F₂-Reflexionshöhe (<code>1490 / M − 176 km</code>) bestimmt. Liegt die Bandfrequenz unter f₀F₂, besteht keine Tote Zone (NVIS); zwischen f₀F₂ und 1,05 × MUF ergibt sich die Skip-Distanz aus dem Sekansgesetz (<code>2 · h_F2 · tan(arccos(f₀F₂ / f))</code>).",
                "ToDo : Erklärungen"
            ) +
            f'<p style="margin-top:0;margin-bottom:0.8rem;font-size:0.88rem;color:#555;">'
            f'Berechnet aus aktuellen Ionosonden-Mittelwerten (Mitteleuropa): <strong>f₀F₂ = {fof2_ref:.1f} MHz</strong> | '
            f'<strong>MUF(3000) = {muf_ref:.1f} MHz</strong> | M-Faktor = {m_faktor:.2f} (F₂-Höhe ca. {h_f2:.0f} km)</p>'
            '<div style="overflow-x:auto;">'
            '<table style="width:100%;border-collapse:collapse;font-size:0.9rem;text-align:left;">'
            '<thead><tr style="background:#eef4fa;color:#1f4e78;border-bottom:2px solid #cdddec;">'
            '<th style="padding:0.55rem 0.6rem;">Band</th>'
            '<th style="padding:0.55rem 0.6rem;">Status</th>'
            '<th style="padding:0.55rem 0.6rem;">Tote Zone (Skip)</th>'
            '<th style="padding:0.55rem 0.6rem;">Erreichbare Zielregionen (ab DL)</th>'
            '</tr></thead><tbody>'
            + "".join(zeilen_html) +
            '</tbody></table></div></div>'
        )

except Exception as e:
    print("Hinweis Skip-Rechner:", e)

# 3c. WSPR-AUSBREITUNGSRAD & EMPFANGSKARTE AB DEUTSCHLAND (SENDEN AUS DL, LETZTE 1H)
wspr_radar_html = ""
wspr_karte_html = ""
TOP_N_PRO_BAND_SEKTOR = 10  # Auf 5 oder 20 anpassbar

try:
    df_wspr = pd.DataFrame()
    wspr_quelle_hinweis = "WSPR Live (db1.wspr.live)"

    # 1. Lokalen Cache nutzen, falls vorhanden und aktuell (max. 10 Min.), sonst Live-GET-Abruf
    wspr_1h_cache = "wspr_dl_1h_cache.json"
    cache_gueltig = (
        os.path.exists(wspr_1h_cache)
        and os.path.getsize(wspr_1h_cache) > 10
        and (time.time() - os.path.getmtime(wspr_1h_cache)) < 600
    )

    if os.path.exists("wspr_dl.json") and os.path.getsize("wspr_dl.json") > 10:
        df_wspr = pd.read_json("wspr_dl.json", lines=True)
        wspr_quelle_hinweis = "wspr_dl.json"
    elif cache_gueltig:
        df_wspr = pd.read_json(wspr_1h_cache, lines=True)
        wspr_quelle_hinweis = "wspr_dl_1h_cache.json (Cache)"
    else:
        sql_wspr_1h = """
        SELECT
            time,
            band,
            tx_sign,
            rx_sign,
            rx_lat,
            rx_lon,
            distance,
            azimuth,
            snr
        FROM wspr.rx
        WHERE time >= now() - INTERVAL 1 HOUR
          AND substring(tx_sign, 1, 2) IN (
              'DA','DB','DC','DD','DE','DF','DG','DH','DJ',
              'DK','DL','DM','DN','DO','DP','DQ','DR'
          )
          AND tx_lat BETWEEN 47.2 AND 55.1
          AND tx_lon BETWEEN 5.8 AND 15.1
          AND distance BETWEEN 50 AND 20000
          AND azimuth BETWEEN 0 AND 360
        ORDER BY time DESC
        LIMIT 8000
        FORMAT JSONEachRow
        """.strip()

        url_wspr_1h = f"https://db1.wspr.live/?query={quote(sql_wspr_1h)}"
        req_wspr_1h = urllib.request.Request(
            url_wspr_1h,
            headers={
                "User-Agent": "db9lg-csv-diagramm-bot/1.0",
                "Accept": "application/json, text/plain, */*",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req_wspr_1h, timeout=25) as resp_w:
                roh_1h = resp_w.read().decode("utf-8")
            if roh_1h.strip():
                with open(wspr_1h_cache, "w", encoding="utf-8") as f_c1:
                    f_c1.write(roh_1h)
                df_wspr = pd.read_json(io.StringIO(roh_1h), lines=True)
        except Exception as e_w1h:
            print("Hinweis WSPR-1h-Abruf:", e_w1h)
            if os.path.exists(wspr_1h_cache) and os.path.getsize(wspr_1h_cache) > 10:
                df_wspr = pd.read_json(wspr_1h_cache, lines=True)
                wspr_quelle_hinweis = "wspr_dl_1h_cache.json (Fallback)"
            elif os.path.exists("wspr_dl_24h.json") and os.path.getsize("wspr_dl_24h.json") > 10:
                df_df24 = pd.read_json("wspr_dl_24h.json", lines=True)
                if not df_df24.empty and "time" in df_df24.columns:
                    t_24 = pd.to_datetime(df_df24["time"], utc=True, errors="coerce")
                    df_wspr = df_df24[t_24 >= (t_24.max() - pd.Timedelta(hours=1))].copy()
                    wspr_quelle_hinweis = "wspr_dl_24h.json (letzte 1h Fallback)"

    if not df_wspr.empty:
        df_wspr["time"] = pd.to_datetime(df_wspr["time"], utc=True, errors="coerce")
        df_wspr["distance"] = pd.to_numeric(df_wspr["distance"], errors="coerce")
        df_wspr["azimuth"] = pd.to_numeric(df_wspr["azimuth"], errors="coerce")
        df_wspr["snr"] = pd.to_numeric(df_wspr["snr"], errors="coerce")
        df_wspr["band"] = pd.to_numeric(df_wspr["band"], errors="coerce")
        if "rx_lat" in df_wspr.columns:
            df_wspr["rx_lat"] = pd.to_numeric(df_wspr["rx_lat"], errors="coerce")
        if "rx_lon" in df_wspr.columns:
            df_wspr["rx_lon"] = pd.to_numeric(df_wspr["rx_lon"], errors="coerce")

        df_wspr = df_wspr.dropna(subset=["time", "distance", "azimuth", "snr", "band"]).copy()
        df_wspr = df_wspr[
            df_wspr["distance"].between(50, 20000) & df_wspr["azimuth"].between(0, 360)
        ].copy()

        band_namen_wspr = {
            -1: "2200m", 0: "630m", 1: "160m", 3: "80m", 5: "60m",
            7: "40m", 10: "30m", 14: "20m", 18: "17m", 21: "15m",
            24: "12m", 28: "10m", 50: "6m", 70: "4m", 144: "2m",
        }
        band_farben_wspr = {
            "6m":   "#1565c0",
            "10m":  "#d62728",
            "12m":  "#e377c2",
            "15m":  "#ff7f0e",
            "17m":  "#c0ca33",
            "20m":  "#2ca02c",
            "30m":  "#17becf",
            "40m":  "#5c6bc0",
            "60m":  "#78909c",
            "80m":  "#8e44ad",
            "160m": "#4a148c",
        }
        band_reihenfolge = ["6m", "10m", "12m", "15m", "17m", "20m", "30m", "40m", "60m", "80m", "160m"]

        df_wspr["band_label"] = df_wspr["band"].map(band_namen_wspr)
        df_wspr = df_wspr.dropna(subset=["band_label"]).copy()

        if not df_wspr.empty:
            max_rad_km = 4000
            ring_breite = 500
            df_rad = df_wspr[df_wspr["distance"] < max_rad_km].copy()
            df_rad["sektor_idx"] = (((df_rad["azimuth"] + 15.0) % 360.0) // 30.0).astype(int)
            df_rad["ring_idx"] = (df_rad["distance"] // ring_breite).astype(int)

            fig_rad = plt.figure(figsize=(13.8, 9.0), dpi=150)
            ax_rad = fig_rad.add_subplot(111, projection="polar")
            ax_rad.set_theta_zero_location("N")
            ax_rad.set_theta_direction(-1)

            sektor_zentren_deg = np.arange(0, 360, 30)
            sektor_zentren_rad = np.radians(sektor_zentren_deg)
            sektor_breite_rad = np.radians(30.0)
            aktive_baender_im_plot = set()

            for s_idx in range(12):
                for r_idx in range(max_rad_km // ring_breite):
                    zelle = df_rad[(df_rad["sektor_idx"] == s_idx) & (df_rad["ring_idx"] == r_idx)]
                    r_innen = r_idx * ring_breite
                    theta_mitte = sektor_zentren_rad[s_idx]

                    if zelle.empty:
                        ax_rad.bar(
                            theta_mitte, ring_breite,
                            width=sektor_breite_rad, bottom=r_innen,
                            color="#f4f6f9", edgecolor="#cbd5e1", linewidth=0.8,
                            align="center", zorder=1,
                        )
                    else:
                        top_band_lbl = band_namen_wspr.get(int(zelle["band"].max()), "20m")
                        aktive_baender_im_plot.add(top_band_lbl)
                        farbe = band_farben_wspr.get(top_band_lbl, "#1f4e78")
                        n_spots = len(zelle)
                        alpha_val = float(np.clip(0.55 + 0.35 * (np.log1p(n_spots) / np.log1p(25)), 0.55, 0.90))

                        ax_rad.bar(
                            theta_mitte, ring_breite,
                            width=sektor_breite_rad, bottom=r_innen,
                            color=farbe, alpha=alpha_val,
                            edgecolor="#ffffff", linewidth=1.1,
                            align="center", zorder=2,
                        )
                        ax_rad.text(
                            theta_mitte, r_innen + ring_breite * 0.5,
                            f"{top_band_lbl}\n({n_spots})",
                            ha="center", va="center",
                            fontsize=6.8, fontweight="bold", color="#ffffff",
                            zorder=4,
                        )

            ax_rad.set_ylim(0, max_rad_km)
            ringe_500 = list(range(500, max_rad_km + 1, 500))
            ax_rad.set_yticks(ringe_500)
            ax_rad.set_yticklabels(
                [f"{x:,} km".replace(",", ".") for x in ringe_500],
                fontsize=7.8, color="#222222", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#cbd5e1", alpha=0.85),
            )
            ax_rad.set_rlabel_position(15)
            ax_rad.set_xticks(np.radians(np.arange(15, 360, 30)))
            ax_rad.set_xticklabels([])
            ax_rad.grid(True, linestyle="-", linewidth=0.7, color="#94a3b8", alpha=0.55, zorder=3)

            richtung_zusatz = {
                0: "N (0°)", 30: "30°", 60: "60°", 90: "O (90°)",
                120: "120°", 150: "150°", 180: "S (180°)", 210: "210°",
                240: "240°", 270: "W (270°)", 300: "300°", 330: "330°",
            }
            for w_deg in sektor_zentren_deg:
                ax_rad.text(
                    np.radians(w_deg), max_rad_km + 240,
                    richtung_zusatz[int(w_deg)],
                    ha="center", va="center",
                    fontsize=9.2, fontweight="bold", color="#1f4e78",
                    clip_on=False,
                )

            ax_rad.spines["polar"].set_color("#1f4e78")
            ax_rad.spines["polar"].set_linewidth(1.2)

            legende_items = [
                Patch(facecolor=band_farben_wspr[b], edgecolor="white", label=f"Höchstes Band: {b}")
                for b in band_reihenfolge if b in aktive_baender_im_plot
            ]
            legende_items.append(
                Patch(facecolor="#f4f6f9", edgecolor="#cbd5e1", label="Keine Spots (Tote Zone / Zu)")
            )

            stand_wspr_de = df_wspr["time"].max().tz_convert("Europe/Berlin").strftime("%d.%m.%Y %H:%M Uhr")
            ax_rad.set_title(
                f"WSPR-Ausbreitungsrad ab Deutschland (DL) – Senden aus DL (Letzte 1h)\n30°-Sektoren & 500-km-Ringe (Stand: {stand_wspr_de})",
                fontsize=12, fontweight="bold", pad=28, color="#1f4e78",
            )
            ax_rad.legend(
                handles=legende_items,
                loc="upper left", bbox_to_anchor=(1.08, 1.02),
                title="Farbe = Höchstes Band\nZahl = WSPR-Spots im Sektor",
                title_fontsize=8.3, fontsize=8.3, framealpha=0.95,
            )

            band_stats_liste = []
            for b in band_reihenfolge:
                grp_b = df_wspr[df_wspr["band_label"] == b]
                if grp_b.empty:
                    continue
                d_min_num = int(grp_b["distance"].min())
                d_med_num = int(grp_b["distance"].median())
                d_max_num = int(grp_b["distance"].max())
                band_stats_liste.append({
                    "band": b,
                    "min_num": d_min_num,
                    "med_num": d_med_num,
                    "max_num": d_max_num,
                    "min_str": f"{d_min_num:,} km".replace(",", "."),
                    "med_str": f"{d_med_num:,} km".replace(",", "."),
                    "max_str": f"{d_max_num:,} km".replace(",", "."),
                    "n": len(grp_b),
                })

            band_stats_liste.sort(key=lambda x: (-x["max_num"], -x["med_num"], -x["n"]))
            tab_baender = [item["band"] for item in band_stats_liste]
            tab_rows = [
                [item["band"], item["min_str"], item["med_str"], item["max_str"], str(item["n"])]
                for item in band_stats_liste
            ]

            if tab_rows:
                ax_rad.text(
                    1.08, 0.505,
                    "aktuelles TOP-Band",
                    transform=ax_rad.transAxes,
                    ha="left", va="bottom",
                    fontsize=9.0, fontweight="bold", color="#1f4e78",
                )
                tab_ax = ax_rad.table(
                    cellText=tab_rows,
                    colLabels=["Band", "Min", "Median", "Max", "n"],
                    colWidths=[0.14, 0.22, 0.23, 0.24, 0.17],
                    cellLoc="right",
                    colLoc="right",
                    bbox=[1.08, 0.01, 0.58, 0.48],
                )
                tab_ax.auto_set_font_size(False)
                tab_ax.set_fontsize(7.5)
                for (row_i, col_j), cell in tab_ax.get_celld().items():
                    cell.set_edgecolor("#d0d7de")
                    cell.set_linewidth(0.7)
                    if row_i == 0:
                        cell.set_facecolor("#1f4e78")
                        cell.set_text_props(color="#ffffff", fontweight="bold", ha="center")
                    else:
                        b_cur = tab_baender[row_i - 1]
                        if col_j == 0:
                            cell.set_facecolor(band_farben_wspr.get(b_cur, "#eef4fa"))
                            cell.set_text_props(color="#ffffff", fontweight="bold", ha="center")
                        else:
                            cell.set_facecolor("#ffffff" if row_i % 2 == 1 else "#f8fafc")
                            cell.set_text_props(color="#222222", ha="right")

            fig_rad.text(
                0.01, 0.01,
                f"Quelle: {wspr_quelle_hinweis} | Senden aus DL (TX -> wo werden wir gehört) | Spots DL gesamt (1h): {len(df_wspr)} ({len(df_rad)} ≤ 4.000 km)",
                fontsize=7.8, color="#555555",
            )
            plt.subplots_adjust(left=0.05, right=0.67, top=0.88, bottom=0.07)
            plt.savefig("wspr_radar_dl.png")
            plt.close(fig_rad)

            # Top-N Verbindungen pro Band und Sektor
            df_tabelle_sb = df_wspr.copy()
            df_tabelle_sb["sektor_idx"] = (((df_tabelle_sb["azimuth"] + 15.0) % 360.0) // 30.0).astype(int)

            sektor_titel_map = {
                0: "0° Nord (345°–15°)",
                1: "30° NNO (15°–45°)",
                2: "60° ONO (45°–75°)",
                3: "90° Ost (75°–105°)",
                4: "120° OSO (105°–135°)",
                5: "150° SSO (135°–165°)",
                6: "180° Süd (165°–195°)",
                7: "210° SSW (195°–225°)",
                8: "240° WSW (225°–255°)",
                9: "270° West (255°–285°)",
                10: "300° WNW (285°–315°)",
                11: "330° NNW (315°–345°)",
            }

            sektor_tabellen_html = []
            for s_idx in range(12):
                sub_s = df_tabelle_sb[df_tabelle_sb["sektor_idx"] == s_idx]
                if sub_s.empty:
                    continue

                zeilen_sektor = []
                for b_lbl in band_reihenfolge:
                    sub_sb = (
                        sub_s[sub_s["band_label"] == b_lbl]
                        .sort_values(by="distance", ascending=False)
                        .head(TOP_N_PRO_BAND_SEKTOR)
                    )
                    if sub_sb.empty:
                        continue

                    b_col_badge = band_farben_wspr.get(b_lbl, "#1f4e78")
                    for rank_i, (_, r_sb) in enumerate(sub_sb.iterrows(), start=1):
                        tx_c = str(r_sb.get("tx_sign", "–")).strip() or "–"
                        rx_c = str(r_sb.get("rx_sign", "–")).strip() or "–"
                        d_km_str = f"{int(round(float(r_sb['distance']))):,} km".replace(",", ".")
                        az_str = f"{float(r_sb['azimuth']):.0f}°"
                        snr_str = f"{float(r_sb['snr']):+.0f} dB"
                        t_utc = pd.to_datetime(r_sb["time"], utc=True, errors="coerce")
                        zeit_str = t_utc.tz_convert("Europe/Berlin").strftime("%H:%M") if pd.notna(t_utc) else "–"

                        zeilen_sektor.append(
                            f'<tr style="border-bottom:1px solid #eef2f6;">'
                            f'<td style="padding:0.32rem 0.45rem;color:#64748b;">{rank_i}</td>'
                            f'<td style="padding:0.32rem 0.45rem;"><span style="background:{b_col_badge};color:#fff;padding:1px 6px;border-radius:3px;font-weight:bold;font-size:0.78rem;">{b_lbl}</span></td>'
                            f'<td style="padding:0.32rem 0.45rem;font-family:monospace;">{tx_c}</td>'
                            f'<td style="padding:0.32rem 0.45rem;font-family:monospace;">{rx_c}</td>'
                            f'<td style="padding:0.32rem 0.45rem;font-weight:bold;text-align:right;">{d_km_str}</td>'
                            f'<td style="padding:0.32rem 0.45rem;text-align:right;">{az_str}</td>'
                            f'<td style="padding:0.32rem 0.45rem;text-align:right;">{snr_str}</td>'
                            f'<td style="padding:0.32rem 0.45rem;color:#555;">{zeit_str}</td>'
                            f'</tr>'
                        )

                if zeilen_sektor:
                    sektor_tabellen_html.append(
                        f'<details style="border:1px solid #d5e3f2;border-radius:6px;background:#f8fbff;margin-bottom:0.6rem;">'
                        f'<summary style="cursor:pointer;padding:0.48rem 0.75rem;font-weight:600;color:#1f4e78;font-size:0.9rem;">'
                        f'{sektor_titel_map[s_idx]} &ndash; {len(sub_s)} Spots gesamt</summary>'
                        f'<div style="padding:0.55rem 0.75rem 0.75rem;background:#ffffff;overflow-x:auto;">'
                        f'<table style="width:100%;border-collapse:collapse;font-size:0.83rem;text-align:left;">'
                        f'<thead><tr style="background:#eef4fa;color:#1f4e78;border-bottom:2px solid #cdddec;">'
                        f'<th style="padding:0.38rem 0.45rem;">#</th>'
                        f'<th style="padding:0.38rem 0.45rem;">Band</th>'
                        f'<th style="padding:0.38rem 0.45rem;">TX</th>'
                        f'<th style="padding:0.38rem 0.45rem;">RX</th>'
                        f'<th style="padding:0.38rem 0.45rem;text-align:right;">Distanz</th>'
                        f'<th style="padding:0.38rem 0.45rem;text-align:right;">Azimut</th>'
                        f'<th style="padding:0.38rem 0.45rem;text-align:right;">SNR</th>'
                        f'<th style="padding:0.38rem 0.45rem;">Zeit</th>'
                        f'</tr></thead><tbody>'
                        + "".join(zeilen_sektor) +
                        f'</tbody></table></div></details>'
                    )

            wspr_sektor_top_html = (
                '<div style="margin-top:1.1rem;">'
                f'<h3 style="margin:0 0 0.55rem 0;font-size:1rem;color:#1f4e78;">Weiteste {TOP_N_PRO_BAND_SEKTOR} Verbindungen pro Band und Sektor (Senden aus DL, letzte 1h)</h3>'
                + ("".join(sektor_tabellen_html) if sektor_tabellen_html else "<p style='margin:0;font-size:0.85rem;color:#555;'>Keine Sektor-Daten vorhanden.</p>") +
                '</div>'
            )

            band_stats_zeilen = []
            for b_lbl in tab_baender:
                grp_all = df_wspr[df_wspr["band_label"] == b_lbl]
                d_min = int(grp_all["distance"].min())
                d_med = int(grp_all["distance"].median())
                d_max = int(grp_all["distance"].max())
                band_stats_zeilen.append(
                    f'<span style="background:#eef4fa;color:#1f4e78;padding:3px 8px;border-radius:4px;font-size:0.82rem;border:1px solid #cdddec;">'
                    f'<strong>{b_lbl}:</strong> {d_min:,}–{d_max:,} km (Median {d_med:,} km, n={len(grp_all)})'
                    f'</span>'.replace(",", ".")
                )

            wspr_radar_html = (
                '<div id="wspr-radar" class="card">'
                '<div class="card-head"><h2>WSPR-Ausbreitungsrad ab Deutschland (Senden aus DL, letzte 1h)</h2><a href="#top">&uarr; Nach oben</a></div>'
                + _info_details_html(
                    "Polardiagramm mit zwölf 30°-Richtungssektoren (0° = Nordsektor 345°–15°, im Uhrzeigersinn) und 500-km-Entfernungsringen bis 4.000 km sowie ausklappbaren Tabellen der weitesten Verbindungen pro Band und Sektor.",
                    f"WSPR-Empfangsberichte der letzten Stunde aus <code>{wspr_quelle_hinweis}</code> für deutsche Sender (<code>DA</code>–<code>DR</code> im Bereich 47,2°–55,1°N, 5,8°–15,1°E).",
                    f"Spots werden auf Bänder gemappt und für das Rad auf Distanzen unter 4.000 km gefiltert; die Tabellen sortieren je Band und Sektor nach Distanz (Top {TOP_N_PRO_BAND_SEKTOR}).",
                    "ToDo : Erklärungen"
                ) +
                f'<p style="margin-top:0;margin-bottom:0.8rem;font-size:0.88rem;color:#555;">'
                f'<strong>Senden aus DL (wo werden wir gehört):</strong> {len(df_wspr)} Empfangsberichte deutscher WSPR-Sender '
                f'der letzten Stunde (Stand: {stand_wspr_de}).</p>'
                '<div style="display:flex;flex-wrap:wrap;gap:0.45rem;margin-bottom:0.9rem;">'
                + "".join(band_stats_zeilen) +
                '</div>'
                '<img src="wspr_radar_dl.png" alt="WSPR Ausbreitungsrad ab Deutschland (Senden aus DL, letzte 1 Stunde)">'
                + wspr_sektor_top_html +
                '</div>'
            )

            # Empfangsorte-Weltkarte (letzte 1h)
            if "rx_lat" in df_wspr.columns and "rx_lon" in df_wspr.columns:
                df_rx_map = df_wspr.dropna(subset=["rx_lat", "rx_lon"]).copy()
                df_rx_map = df_rx_map[
                    df_rx_map["rx_lat"].between(-85.0, 85.0)
                    & df_rx_map["rx_lon"].between(-180.0, 180.0)
                    & ~((df_rx_map["rx_lat"] == 0.0) & (df_rx_map["rx_lon"] == 0.0))
                ]
                if not df_rx_map.empty:
                    fig_wk, ax_wk = plt.subplots(figsize=(12.2, 6.0), dpi=150)
                    ax_wk.set_facecolor("#e8f1f8")
                    wk_lon_min, wk_lon_max = -180.0, 180.0
                    wk_lat_min, wk_lat_max = -60.0, 80.0

                    shp_gefunden_wk = next(
                        (p for p in ("ne_50m_admin_0_countries.shp", "ne_110m_admin_0_countries.shp") if os.path.exists(p)),
                        None,
                    )
                    shp_linien_wk = (
                        _lese_shp_linien_in_box(shp_gefunden_wk, wk_lon_min, wk_lon_max, wk_lat_min, wk_lat_max)
                        if shp_gefunden_wk else []
                    )
                    if shp_linien_wk:
                        ax_wk.add_collection(LineCollection(shp_linien_wk, colors="#475569", linewidths=0.75, alpha=0.85, zorder=2))
                        umrisse_quelle_wk = os.path.basename(shp_gefunden_wk)
                    else:
                        for poly in EUROPA_UMRISSE:
                            ax_wk.plot([pt[0] for pt in poly], [pt[1] for pt in poly], color="#475569", linewidth=1.0, alpha=0.85, zorder=2)
                        umrisse_quelle_wk = "schematische Umrisse"

                    dl_lon, dl_lat = 10.4, 51.1
                    for _, row_rx in df_rx_map.iterrows():
                        col_b = band_farben_wspr.get(row_rx["band_label"], "#1f4e78")
                        if abs(float(row_rx["rx_lon"]) - dl_lon) < 160.0:
                            ax_wk.plot(
                                [dl_lon, float(row_rx["rx_lon"])],
                                [dl_lat, float(row_rx["rx_lat"])],
                                color=col_b, linewidth=0.55, alpha=0.35, zorder=2,
                            )

                    for b_lbl in band_reihenfolge:
                        sub_b = df_rx_map[df_rx_map["band_label"] == b_lbl]
                        if not sub_b.empty:
                            ax_wk.scatter(
                                sub_b["rx_lon"], sub_b["rx_lat"],
                                s=34, c=band_farben_wspr.get(b_lbl, "#1f4e78"),
                                edgecolors="#ffffff", linewidths=0.7, alpha=0.9,
                                label=f"{b_lbl} (n={len(sub_b)})", zorder=4,
                            )

                    ax_wk.scatter(
                        [dl_lon], [dl_lat],
                        s=75, marker="*", c="#facc15", edgecolors="#111111",
                        linewidths=0.9, label="TX: Deutschland (DL)", zorder=5,
                    )

                    stand_wk_de = df_rx_map["time"].max().tz_convert("Europe/Berlin").strftime("%d.%m.%Y %H:%M Uhr")
                    ax_wk.set_xlim(wk_lon_min, wk_lon_max)
                    ax_wk.set_ylim(wk_lat_min, wk_lat_max)
                    ax_wk.set_xlabel("Geografische Länge [°]", fontsize=9.5)
                    ax_wk.set_ylabel("Geografische Breite [°]", fontsize=9.5)
                    ax_wk.set_title(
                        f"WSPR-Empfangsorte deutscher Aussendungen (Senden aus DL – Letzte 1h)\nWo werden wir gehört? (n={len(df_rx_map)} Spots, Stand: {stand_wk_de})",
                        fontsize=12, fontweight="bold", pad=12, color="#1f4e78",
                    )
                    ax_wk.grid(True, linestyle="--", linewidth=0.6, color="#94a3b8", alpha=0.5, zorder=1)
                    ax_wk.spines["top"].set_visible(False)
                    ax_wk.spines["right"].set_visible(False)
                    ax_wk.legend(loc="lower left", fontsize=8.0, ncol=2, framealpha=0.92)

                    fig_wk.text(
                        0.01, 0.01,
                        f"Quelle: {wspr_quelle_hinweis} | Empfangsorte (1h): {len(df_rx_map)} | Umrisse: {umrisse_quelle_wk}",
                        fontsize=7.8, color="#555555",
                    )
                    plt.tight_layout(rect=[0, 0.03, 1, 1])
                    plt.savefig("wspr_gehoert_dl_1h.png")
                    plt.close(fig_wk)

                    wspr_karte_html = (
                        '<div id="wspr-karte" class="card">'
                        '<div class="card-head"><h2>WSPR-Karte: Wo deutsche Stationen gehört werden (Senden aus DL, letzte 1h)</h2><a href="#top">&uarr; Nach oben</a></div>'
                        + _info_details_html(
                            "Weltkarte mit den geografischen Empfangsorten deutscher WSPR-Aussendungen der letzten Stunde, farblich nach Band und verbunden mit Deutschland (10,4°E, 51,1°N).",
                            f"1h-WSPR-Daten aus <code>{wspr_quelle_hinweis}</code> sowie Natural-Earth- oder schematische Umrisse.",
                            "Filterung gültiger Koordinaten (ohne 0°/0°) und Darstellung der Verbindungslinien bei Längengradabstand unter 160°.",
                            "ToDo : Erklärungen"
                        )
                        + f'<p style="margin-top:0;margin-bottom:0.8rem;font-size:0.88rem;color:#555;">'
                        f'<strong>Senden aus DL (wo werden wir gehört):</strong> {len(df_rx_map)} Empfangsberichte (Stand: {stand_wk_de}).</p>'
                        '<img src="wspr_gehoert_dl_1h.png" alt="WSPR Karte wo deutsche Stationen gehört werden (letzte 1 Stunde)">'
                        '</div>'
                    )
except Exception as e:
    import traceback
    print("Hinweis WSPR-Radar / WSPR-Karte (3c):", e)
    traceback.print_exc()

# 3e. 160M-SPEZIAL: WSPR-AUSBREITUNG (24H, SENDEN AUS DL), D-SCHICHT-DÄMPFUNG & GREYLINE
topband_160m_html = ""
try:
    now_berlin = datetime.now(ZoneInfo("Europe/Berlin"))
    now_naive = now_berlin.replace(tzinfo=None)
    sr_dt_160, noon_dt_160, ss_dt_160, sr_f2_160, ss_f2_160 = _berechne_sonnenzeiten_juliusruh(
        now_berlin.date(), lat=51.1, lon=10.4, hoehe_km=300.0
    )

    greyline_fenster = []
    for label_gl, ref_dt in [("Morgen-Greyline", sr_dt_160), ("Abend-Greyline", ss_dt_160)]:
        if ref_dt is not None:
            t_start = ref_dt - timedelta(minutes=45)
            t_ende = ref_dt + timedelta(minutes=45)
            greyline_fenster.append(
                f"{label_gl}: <strong>{t_start.strftime('%H:%M')}–{t_ende.strftime('%H:%M')} Uhr</strong> (Sonne {ref_dt.strftime('%H:%M')})"
            )

    ist_greyline_aktiv = False
    ist_tag_aktiv = False
    for ref_dt in (sr_dt_160, ss_dt_160):
        if ref_dt is not None and abs((now_naive - ref_dt).total_seconds()) <= 45 * 60:
            ist_greyline_aktiv = True
    if sr_dt_160 is not None and ss_dt_160 is not None and sr_dt_160 < now_naive < ss_dt_160:
        ist_tag_aktiv = True

    flux_akt = float(globals().get("aktuell_flux", 1e-7))
    ap_akt = float(globals().get("aktueller_ap", 10))
    kp_akt = float(globals().get("aktueller_kp", max(1.0, ap_akt / 5.0)))
    bz_akt = float(globals().get("akt_bz", 0.0))

    if flux_akt >= 1e-4 or (ist_tag_aktiv and flux_akt >= 1e-5):
        daempfung_lbl = "Stark erhöht (Flare / D-Schicht)"
        daempfung_bg = "#f8d7da"
        daempfung_fg = "#842029"
    elif ist_tag_aktiv:
        daempfung_lbl = "Hoch (Tagsüber / D-Schicht aktiv)"
        daempfung_bg = "#fff3cd"
        daempfung_fg = "#664d03"
    elif ist_greyline_aktiv:
        daempfung_lbl = "Übergang / Greyline (Dämpfung baut ab)"
        daempfung_bg = "#e8f1fb"
        daempfung_fg = "#1f4e78"
    else:
        daempfung_lbl = "Gering (Nacht / D-Schicht abgebaut)"
        daempfung_bg = "#d1e7dd"
        daempfung_fg = "#0f5132"

    if ap_akt >= 30 or kp_akt >= 5.0 or bz_akt <= -7.0:
        geomag_160_lbl = f"Gestört (Ap {ap_akt:.0f}, Kp {kp_akt:.1f}, Bz {bz_akt:+.1f} nT)"
        geomag_160_bg = "#f8d7da"
        geomag_160_fg = "#842029"
    elif ap_akt >= 15 or kp_akt >= 3.5 or bz_akt <= -4.0:
        geomag_160_lbl = f"Unruhig (Ap {ap_akt:.0f}, Kp {kp_akt:.1f}, Bz {bz_akt:+.1f} nT)"
        geomag_160_bg = "#fff3cd"
        geomag_160_fg = "#664d03"
    else:
        geomag_160_lbl = f"Ruhig (Ap {ap_akt:.0f}, Kp {kp_akt:.1f}, Bz {bz_akt:+.1f} nT)"
        geomag_160_bg = "#d1e7dd"
        geomag_160_fg = "#0f5132"

    df_160 = pd.DataFrame()
    if os.path.exists("wspr_160m_24h.json") and os.path.getsize("wspr_160m_24h.json") > 10:
        df_160 = pd.read_json("wspr_160m_24h.json", lines=True)
    else:
        sql_160 = """
        SELECT
            time,
            band,
            tx_sign,
            rx_sign,
            distance,
            azimuth,
            snr
        FROM wspr.rx
        WHERE time >= now() - INTERVAL 24 HOUR
          AND band = 1
          AND (
              tx_sign LIKE 'DA%' OR tx_sign LIKE 'DB%' OR tx_sign LIKE 'DC%' OR
              tx_sign LIKE 'DD%' OR tx_sign LIKE 'DE%' OR tx_sign LIKE 'DF%' OR
              tx_sign LIKE 'DG%' OR tx_sign LIKE 'DH%' OR tx_sign LIKE 'DJ%' OR
              tx_sign LIKE 'DK%' OR tx_sign LIKE 'DL%' OR tx_sign LIKE 'DM%' OR
              tx_sign LIKE 'DN%' OR tx_sign LIKE 'DO%' OR tx_sign LIKE 'DP%' OR
              tx_sign LIKE 'DQ%' OR tx_sign LIKE 'DR%'
          )
          AND tx_lat BETWEEN 47.2 AND 55.1
          AND tx_lon BETWEEN 5.8 AND 15.1
          AND distance BETWEEN 50 AND 20000
          AND azimuth BETWEEN 0 AND 360
        ORDER BY time DESC
        LIMIT 5000
        FORMAT JSONEachRow
        """
        wspr_160_url = f"https://db1.wspr.live/?query={quote(sql_160.strip())}"
        df_160 = pd.read_json(wspr_160_url, lines=True)

    wspr_160_grafik_html = ""
    wspr_160_stats_html = "<p style='margin:0.4rem 0 0;font-size:0.86rem;color:#555;'>Aktuell keine 160m-WSPR-Spots (24h, Senden aus DL) verfügbar.</p>"

    if not df_160.empty:
        df_160["time_utc"] = pd.to_datetime(df_160["time"], utc=True, errors="coerce")
        df_160["time_de"] = df_160["time_utc"].dt.tz_convert("Europe/Berlin").dt.tz_localize(None)
        df_160["distance"] = pd.to_numeric(df_160["distance"], errors="coerce")
        df_160["azimuth"] = pd.to_numeric(df_160["azimuth"], errors="coerce")
        df_160["snr"] = pd.to_numeric(df_160["snr"], errors="coerce")
        df_160 = df_160.dropna(subset=["time_de", "distance", "azimuth", "snr"])

        if len(df_160) >= 2:
            max_dist_160 = int(df_160["distance"].max())
            med_dist_160 = int(df_160["distance"].median())
            max_snr_160 = float(df_160["snr"].max())
            stand_160_str = df_160["time_de"].max().strftime("%d.%m.%Y %H:%M Uhr")

            wspr_160_stats_html = (
                f'<div style="display:flex;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.85rem;font-size:0.83rem;">'
                f'<span style="background:#eef4fa;color:#1f4e78;padding:3px 8px;border-radius:4px;border:1px solid #cdddec;"><strong>Spots (24h):</strong> {len(df_160)}</span>'
                f'<span style="background:#eef4fa;color:#1f4e78;padding:3px 8px;border-radius:4px;border:1px solid #cdddec;"><strong>Top-Distanz:</strong> {max_dist_160:,} km</span>'.replace(",", ".") +
                f'<span style="background:#eef4fa;color:#1f4e78;padding:3px 8px;border-radius:4px;border:1px solid #cdddec;"><strong>Median:</strong> {med_dist_160:,} km</span>'.replace(",", ".") +
                f'<span style="background:#eef4fa;color:#1f4e78;padding:3px 8px;border-radius:4px;border:1px solid #cdddec;"><strong>Bestes SNR:</strong> {max_snr_160:+.0f} dB</span>'
                f'<span style="background:#eef4fa;color:#1f4e78;padding:3px 8px;border-radius:4px;border:1px solid #cdddec;"><strong>Stand:</strong> {stand_160_str}</span>'
                f'</div>'
            )

            fig_160 = plt.figure(figsize=(13.2, 5.4), dpi=150)
            ax_pol_160 = fig_160.add_subplot(121, projection="polar")
            ax_pol_160.set_theta_zero_location("N")
            ax_pol_160.set_theta_direction(-1)

            r_lim_160 = max(4000, int(np.ceil(min(12000, max_dist_160 * 1.1) / 1000.0)) * 1000)
            sc_160 = ax_pol_160.scatter(
                np.radians(df_160["azimuth"]),
                np.minimum(df_160["distance"], r_lim_160),
                c=df_160["snr"], cmap="viridis", s=34, alpha=0.88, edgecolors="#ffffff", linewidths=0.5
            )
            ax_pol_160.set_ylim(0, r_lim_160)
            ax_pol_160.set_title("Richtung & Distanz ab DL (160m, 24h)", fontsize=10.5, fontweight="bold", pad=16, color="#1f4e78")
            cbar_160 = fig_160.colorbar(sc_160, ax=ax_pol_160, pad=0.1, shrink=0.85)
            cbar_160.set_label("SNR [dB]", fontsize=8.5)

            ax_ts_160 = fig_160.add_subplot(122)
            if sr_dt_160 is not None and ss_dt_160 is not None:
                t_min_160, t_max_160 = df_160["time_de"].min(), df_160["time_de"].max()
                ax_ts_160.axvspan(t_min_160, sr_dt_160, color="#dbeafe", alpha=0.35, label="Nacht / Dämmerung")
                ax_ts_160.axvspan(ss_dt_160, t_max_160, color="#dbeafe", alpha=0.35)
            ax_ts_160.scatter(df_160["time_de"], df_160["snr"], c=df_160["distance"], cmap="plasma", s=32, alpha=0.88)
            ax_ts_160.set_title("SNR-Verlauf über die letzten 24h (MEZ/MESZ)", fontsize=10.5, fontweight="bold", pad=10, color="#1f4e78")
            ax_ts_160.set_ylabel("SNR [dB]", fontsize=9.5)
            ax_ts_160.set_xlabel("Ortszeit", fontsize=9.5)
            ax_ts_160.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax_ts_160.grid(True, linestyle="--", alpha=0.35)
            ax_ts_160.spines["top"].set_visible(False)
            ax_ts_160.spines["right"].set_visible(False)

            fig_160.text(
                0.01, 0.01,
                "Quelle: WSPR Live (db1.wspr.live) | 160m (1,8 MHz) – Senden aus DL (TX -> wo werden wir gehört, letzte 24h)",
                fontsize=7.8, color="#555555"
            )
            plt.tight_layout(rect=[0, 0.03, 1, 1])
            plt.savefig("wspr_160m_24h.png")
            plt.close(fig_160)
            wspr_160_grafik_html = '<img src="wspr_160m_24h.png" alt="160m WSPR Ausbreitung (24h, Senden aus DL)">'
            print(f"160m-WSPR-Ansicht (24h) erstellt ({len(df_160)} Spots).")

    greyline_text = " &bull; ".join(greyline_fenster) if greyline_fenster else "Sonnenzeiten nicht verfügbar"
    topband_160m_html = (
        '<div id="topband-160m" class="card">'
        '<div class="card-head"><h2>160m-Spezial: WSPR-Ausbreitung (24h, Senden aus DL), D-Schicht-Dämpfung &amp; Greyline</h2><a href="#top">&uarr; Nach oben</a></div>'
        + _info_details_html(
            "Drei Statusboxen für D-Schicht-Dämpfung, Geomagnetik und Greyline-Fenster (±45 min um Sonnenauf- und -untergang), darunter Kennzahlen und zwei Teilgrafiken: links ein Polardiagramm (Azimut und Distanz, farbkodiert nach SNR) und rechts der 24h-SNR-Verlauf in Ortszeit mit schattierten Nacht-/Dämmerungsphasen.",
            "160m-WSPR-Spots (<code>band = 1</code>) der letzten 24 Stunden aus <code>wspr_160m_24h.json</code> bzw. <code>db1.wspr.live</code> (TX in DL), kombiniert mit Röntgenfluss, Ap/Kp und Bz aus NOAA SWPC / GFZ.",
            "Sonnenauf- und -untergangszeiten werden astronomisch für Deutschland (51,1°N, 10,4°E) berechnet und auf ±45 min als Greyline-Fenster erweitert. D-Schicht-Dämpfung und Geomagnetik-Bewertung ergeben sich aus Schwellenwerten für Röntgenfluss, Ap, Kp, Bz sowie Tages-/Nachtzeit; der Polarradius skaliert dynamisch auf 4.000 bis 12.000 km."
            "ToDo : Erklärungen"
        ) +
        '<div style="display:flex;flex-wrap:wrap;gap:0.65rem;margin-bottom:0.8rem;">'
        f'<div style="flex:1 1 250px;background:{daempfung_bg};color:{daempfung_fg};padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
        f'<strong>D-Schicht-Dämpfung:</strong> {daempfung_lbl}</div>'
        f'<div style="flex:1 1 250px;background:{geomag_160_bg};color:{geomag_160_fg};padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
        f'<strong>Geomagnetik (Topband):</strong> {geomag_160_lbl}</div>'
        f'<div style="flex:1 1 320px;background:#eef4fa;color:#1f4e78;padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
        f'<strong>Greyline-Fenster (±45 min):</strong> {greyline_text}</div>'
        '</div>'
        + wspr_160_stats_html
        + wspr_160_grafik_html +
        '</div>'
    )
except Exception as e:
    print("Hinweis 160m-Spezial:", e)

# 3f. SPORADIC-E (Es) FRÜHERKENNUNG AUS WSPR (10m/6m SHORT-SKIP 600–2300 KM) & IONOSONDEN
sporadic_e_html = ""
try:
    es_sonden_treffer = []
    max_foes_eu = 0.0
    if "sonden_daten" in globals() and isinstance(sonden_daten, list):
        for eintrag in sonden_daten:
            if not isinstance(eintrag, dict):
                continue
            st = eintrag.get("station") if isinstance(eintrag.get("station"), dict) else {}
            code = str(st.get("code") or eintrag.get("code") or "")
            name = str(st.get("name") or code)
            lat_s = st.get("latitude") or st.get("lat")
            lon_s = st.get("longitude") or st.get("lon")
            try:
                if lat_s is not None and lon_s is not None:
                    if not (-15.0 <= float(lon_s) <= 35.0 and 34.0 <= float(lat_s) <= 72.0):
                        continue
            except (TypeError, ValueError):
                pass

            foes_raw = eintrag.get("foes") if eintrag.get("foes") is not None else eintrag.get("foEs")
            if foes_raw is not None:
                try:
                    foes_val = float(foes_raw)
                    if 2.0 <= foes_val <= 30.0:
                        max_foes_eu = max(max_foes_eu, foes_val)
                        if foes_val >= 6.5:
                            es_sonden_treffer.append((foes_val, code, name))
                except (TypeError, ValueError):
                    pass

    es_sonden_treffer.sort(reverse=True)

    df_es_wspr = pd.DataFrame()
    if os.path.exists("wspr_es_1h.json") and os.path.getsize("wspr_es_1h.json") > 10:
        df_es_wspr = pd.read_json("wspr_es_1h.json", lines=True)
    else:
        sql_es = """
        SELECT
            time,
            band,
            tx_sign,
            rx_sign,
            distance,
            azimuth,
            snr
        FROM wspr.rx
        WHERE time >= now() - INTERVAL 1 HOUR
          AND band IN (28, 50)
          AND distance BETWEEN 600 AND 2300
          AND azimuth BETWEEN 0 AND 360
          AND (
              (tx_lat BETWEEN 47.2 AND 55.1 AND tx_lon BETWEEN 5.8 AND 15.1)
              OR
              (rx_lat BETWEEN 47.2 AND 55.1 AND rx_lon BETWEEN 5.8 AND 15.1)
          )
        ORDER BY time DESC
        LIMIT 3000
        FORMAT JSONEachRow
        """
        wspr_es_url = f"https://db1.wspr.live/?query={quote(sql_es.strip())}"
        df_es_wspr = pd.read_json(wspr_es_url, lines=True)

    n_es_6m = 0
    n_es_10m = 0
    es_grafik_html = ""
    es_tabelle_html = ""
    es_stand_str = ""

    if not df_es_wspr.empty:
        df_es_wspr["time_utc"] = pd.to_datetime(df_es_wspr["time"], utc=True, errors="coerce")
        df_es_wspr["time_de"] = df_es_wspr["time_utc"].dt.tz_convert("Europe/Berlin").dt.tz_localize(None)
        df_es_wspr["band"] = pd.to_numeric(df_es_wspr["band"], errors="coerce")
        df_es_wspr["distance"] = pd.to_numeric(df_es_wspr["distance"], errors="coerce")
        df_es_wspr["azimuth"] = pd.to_numeric(df_es_wspr["azimuth"], errors="coerce")
        df_es_wspr["snr"] = pd.to_numeric(df_es_wspr["snr"], errors="coerce")
        df_es_wspr = df_es_wspr.dropna(subset=["time_de", "band", "distance", "azimuth", "snr"])
        df_es_wspr = df_es_wspr[df_es_wspr["distance"].between(600, 2300)].copy()

        muf_f2_check = float(globals().get("muf_ref", 18.0))
        if muf_f2_check >= 26.0:
            df_es_wspr = df_es_wspr[df_es_wspr["band"] == 50].copy()

        n_es_6m = int((df_es_wspr["band"] == 50).sum())
        n_es_10m = int((df_es_wspr["band"] == 28).sum())

        if not df_es_wspr.empty:
            es_stand_str = df_es_wspr["time_de"].max().strftime("%d.%m.%Y %H:%M Uhr")

            fig_es = plt.figure(figsize=(13.2, 5.0), dpi=150)
            ax_es_pol = fig_es.add_subplot(121, projection="polar")
            ax_es_pol.set_theta_zero_location("N")
            ax_es_pol.set_theta_direction(-1)

            for b_num, b_lbl, b_col in [(28, "10m (28 MHz)", "#d62728"), (50, "6m (50 MHz)", "#1565c0")]:
                sub_es = df_es_wspr[df_es_wspr["band"] == b_num]
                if not sub_es.empty:
                    ax_es_pol.scatter(
                        np.radians(sub_es["azimuth"]), sub_es["distance"],
                        c=b_col, s=38, alpha=0.85, edgecolors="#ffffff", linewidths=0.6,
                        label=f"{b_lbl} (n={len(sub_es)})"
                    )

            ax_es_pol.set_ylim(0, 2500)
            ax_es_pol.set_yticks([600, 1200, 1800, 2300])
            ax_es_pol.set_yticklabels(["600", "1.200", "1.800", "2.300 km"], fontsize=7.5)
            ax_es_pol.set_title("Es-Richtungen & Sprungdistanz (DL, 1h)", fontsize=10.5, fontweight="bold", pad=16, color="#1f4e78")
            ax_es_pol.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

            ax_es_dist = fig_es.add_subplot(122)
            ax_es_dist.axvspan(800, 2200, color="#fff3cd", alpha=0.45, label="Typischer Es-Single-Hop (800–2.200 km)")
            for b_num, b_lbl, b_col in [(28, "10m (28 MHz)", "#d62728"), (50, "6m (50 MHz)", "#1565c0")]:
                sub_es = df_es_wspr[df_es_wspr["band"] == b_num]
                if not sub_es.empty:
                    ax_es_dist.scatter(
                        sub_es["distance"], sub_es["snr"],
                        c=b_col, s=38, alpha=0.85, edgecolors="#ffffff", linewidths=0.6,
                        label=b_lbl
                    )

            ax_es_dist.set_xlim(550, 2350)
            ax_es_dist.set_title("Sprungdistanz vs. SNR (Kurz-Skips 600–2.300 km)", fontsize=10.5, fontweight="bold", pad=10, color="#1f4e78")
            ax_es_dist.set_xlabel("Entfernung [km]", fontsize=9.5)
            ax_es_dist.set_ylabel("SNR [dB]", fontsize=9.5)
            ax_es_dist.grid(True, linestyle="--", alpha=0.35)
            ax_es_dist.spines["top"].set_visible(False)
            ax_es_dist.spines["right"].set_visible(False)
            ax_es_dist.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

            fig_es.text(
                0.01, 0.01,
                f"Quelle: WSPR Live (db1.wspr.live) & KC2G Ionosonden | Sporadic-E Kurz-Skip-Filter (600–2.300 km, Stand: {es_stand_str})",
                fontsize=7.8, color="#555555"
            )
            plt.tight_layout(rect=[0, 0.03, 1, 1])
            plt.savefig("sporadic_e_1h.png")
            plt.close(fig_es)
            es_grafik_html = '<div style="margin-top:0.85rem;"><img src="sporadic_e_1h.png" alt="Sporadic-E WSPR Kurz-Skips 10m und 6m"></div>'
            print(f"Sporadic-E-Diagramm erstellt (6m: {n_es_6m}, 10m: {n_es_10m}).")

            df_es_top50 = (
                df_es_wspr.sort_values(by="distance", ascending=False)
                .head(50)
                .reset_index(drop=True)
            )
            band_anzeige_es = {50: "6m (50 MHz)", 28: "10m (28 MHz)"}
            tab_zeilen_es = []
            for idx_es, row_es in df_es_top50.iterrows():
                b_code = int(row_es["band"])
                b_txt = band_anzeige_es.get(b_code, f"{b_code} MHz")
                tx_txt = str(row_es.get("tx_sign", "–")).strip() or "–"
                rx_txt = str(row_es.get("rx_sign", "–")).strip() or "–"
                dist_km = int(round(float(row_es["distance"])))
                dist_txt = f"{dist_km:,} km".replace(",", ".")
                az_txt = f"{float(row_es['azimuth']):.0f}°" if pd.notna(row_es.get("azimuth")) else "–"
                snr_txt = f"{float(row_es['snr']):+.0f} dB" if pd.notna(row_es.get("snr")) else "–"
                zeit_txt = (
                    row_es["time_de"].strftime("%d.%m. %H:%M")
                    if pd.notna(row_es.get("time_de"))
                    else "–"
                )
                bg_row = "#ffffff" if idx_es % 2 == 0 else "#f8fafc"
                tab_zeilen_es.append(
                    f'<tr style="background:{bg_row};border-bottom:1px solid #eef2f6;">'
                    f'<td style="padding:0.4rem 0.55rem;color:#666;">{idx_es + 1}</td>'
                    f'<td style="padding:0.4rem 0.55rem;font-weight:bold;color:#1f4e78;">{b_txt}</td>'
                    f'<td style="padding:0.4rem 0.55rem;font-family:monospace;">{tx_txt}</td>'
                    f'<td style="padding:0.4rem 0.55rem;font-family:monospace;">{rx_txt}</td>'
                    f'<td style="padding:0.4rem 0.55rem;font-weight:bold;text-align:right;">{dist_txt}</td>'
                    f'<td style="padding:0.4rem 0.55rem;text-align:right;">{az_txt}</td>'
                    f'<td style="padding:0.4rem 0.55rem;text-align:right;">{snr_txt}</td>'
                    f'<td style="padding:0.4rem 0.55rem;color:#555;">{zeit_txt}</td>'
                    f'</tr>'
                )

            es_tabelle_html = (
                '<div style="margin-top:1rem;">'
                f'<h3 style="margin:0 0 0.5rem 0;font-size:1rem;color:#1f4e78;">Top {len(df_es_top50)} weiteste Sporadic-E-Spots (600–2.300 km, 1h)</h3>'
                '<div style="overflow-x:auto;max-height:360px;overflow-y:auto;border:1px solid #e2e8f0;border-radius:6px;">'
                '<table style="width:100%;border-collapse:collapse;font-size:0.85rem;text-align:left;">'
                '<thead style="position:sticky;top:0;background:#eef4fa;color:#1f4e78;border-bottom:2px solid #cdddec;">'
                '<tr>'
                '<th style="padding:0.45rem 0.55rem;">#</th>'
                '<th style="padding:0.45rem 0.55rem;">Band</th>'
                '<th style="padding:0.45rem 0.55rem;">TX</th>'
                '<th style="padding:0.45rem 0.55rem;">RX</th>'
                '<th style="padding:0.45rem 0.55rem;text-align:right;">Distanz</th>'
                '<th style="padding:0.45rem 0.55rem;text-align:right;">Azimut</th>'
                '<th style="padding:0.45rem 0.55rem;text-align:right;">SNR</th>'
                '<th style="padding:0.45rem 0.55rem;">Zeit (MEZ/MESZ)</th>'
                '</tr>'
                '</thead>'
                '<tbody>'
                + "".join(tab_zeilen_es) +
                '</tbody></table></div></div>'
            )

    if n_es_6m >= 2 or max_foes_eu >= 13.5:
        es_status_lbl = "Aktiv bis 6m (50 MHz)!"
        es_status_bg = "#d1e7dd"
        es_status_fg = "#0f5132"
    elif (n_es_6m + n_es_10m) >= 3 or max_foes_eu >= 8.0:
        es_status_lbl = "Aktiv auf 10m / Ansatz 6m"
        es_status_bg = "#fff3cd"
        es_status_fg = "#664d03"
    elif (n_es_6m + n_es_10m) >= 1 or max_foes_eu >= 6.5:
        es_status_lbl = "Erste Es-Anzeichen / Lokal"
        es_status_bg = "#e8f1fb"
        es_status_fg = "#1f4e78"
    else:
        es_status_lbl = "Aktuell unauffällig (Keine Es-Wolken)"
        es_status_bg = "#f1f3f5"
        es_status_fg = "#41464b"

    if es_sonden_treffer:
        top_sonden_str = ", ".join(f"{c} ({v:.1f} MHz)" for v, c, _ in es_sonden_treffer[:4])
    elif max_foes_eu > 0:
        top_sonden_str = f"Max. foEs EU: {max_foes_eu:.1f} MHz (&lt; 6,5 MHz)"
    else:
        top_sonden_str = "Keine erhöhten foEs-Werte in EU"

    wspr_es_info = (
        f"6m: <strong>{n_es_6m}</strong> Spots | 10m: <strong>{n_es_10m}</strong> Spots"
        + (f" ({es_stand_str})" if es_stand_str else "")
    )

    sporadic_e_html = (
        '<div id="sporadic-e" class="card">'
        '<div class="card-head"><h2>Sporadic-E (Es) Früherkennung – WSPR (10m/6m Kurz-Skips) &amp; Ionosonden (foEs)</h2><a href="#top">&uarr; Nach oben</a></div>'
        + _info_details_html(
            "Drei Statusboxen (Es-Status Europa/DL, WSPR-Kurz-Skip-Zahlen auf 6m/10m und höchste Ionosonden-foEs-Werte), darunter links ein Polardiagramm (600–2.300 km), rechts ein Streudiagramm (Sprungdistanz vs. SNR mit markierter Single-Hop-Zone 800–2.200 km) sowie eine Tabelle der bis zu 50 weitesten Spots.",
            "WSPR-Spots auf 6m und 10m (<code>band IN (28, 50)</code>, 600–2.300 km, TX oder RX in DL, letzte 1h) aus <code>wspr_es_1h.json</code> bzw. <code>db1.wspr.live</code> sowie europäische <code>foEs</code>-Messwerte aus <code>ionosonden.json</code>.",
            "Liegt die F₂-Referenz-MUF bei mindestens 26,0 MHz, werden 10m-Spots ausgeblendet, um reguläre F₂-Ausbreitung von Sporadic-E zu trennen. Der Es-Status kombiniert 6m-/10m-Kurz-Skip-Zahlen mit europäischen foEs-Werten ≥ 6,5 MHz; die Tabelle listet die 50 weitesten erkannten Spots absteigend nach Distanz."
            "ToDo : Erklärungen"
        ) +
        '<div style="display:flex;flex-wrap:wrap;gap:0.65rem;margin-bottom:0.6rem;">'
        f'<div style="flex:1 1 240px;background:{es_status_bg};color:{es_status_fg};padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
        f'<strong>Es-Status (Europa / DL):</strong> {es_status_lbl}</div>'
        f'<div style="flex:1 1 260px;background:#eef4fa;color:#1f4e78;padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
        f'<strong>WSPR Kurz-Skips (600–2.300 km, 1h):</strong> {wspr_es_info}</div>'
        f'<div style="flex:1 1 280px;background:#eef4fa;color:#1f4e78;padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
        f'<strong>Ionosonden (foEs):</strong> {top_sonden_str}</div>'
        '</div>'
        '<p style="margin:0.35rem 0 0;font-size:0.84rem;color:#555;">'
        'Erkennt sporadische E-Schicht-Wolken anhand von Kurz-Sprung-Verbindungen (600–2.300 km) auf 6m &amp; 10m (bei F2-MUF &lt; 26 MHz) '
        'sowie erhöhten kritischen E-Schicht-Frequenzen (<strong>foEs ≥ 6,5 MHz</strong>) europäischer Ionosonden.</p>'
        + es_grafik_html + es_tabelle_html +
        '</div>'
    )
except Exception as e:
    print("Hinweis Sporadic-E:", e)

def bewerte_baender_tag_nacht(sfu, ap):
    if ap >= 30:
        b10_tag = ("Gestört / Zu", "#f8d7da", "#842029")
    elif sfu >= 140 and ap < 15:
        b10_tag = ("Sehr gut (DX)", "#d1e7dd", "#0f5132")
    elif sfu >= 105 and ap < 22:
        b10_tag = ("Mittel / Süd-DX", "#fff3cd", "#664d03")
    else:
        b10_tag = ("Schwach / Zu", "#e2e3e5", "#41464b")
    b10_nacht = ("Geschlossen", "#e2e3e5", "#41464b")

    if ap >= 35:
        b15_tag = ("Gestört", "#f8d7da", "#842029")
    elif sfu >= 110 and ap < 20:
        b15_tag = ("Sehr gut (DX)", "#d1e7dd", "#0f5132")
    elif sfu >= 85 and ap < 28:
        b15_tag = ("Gut", "#d1e7dd", "#0f5132")
    else:
        b15_tag = ("Mittel", "#fff3cd", "#664d03")

    if sfu >= 165 and ap < 15:
        b15_nacht = ("Spätöffnung (Süd/West)", "#fff3cd", "#664d03")
    else:
        b15_nacht = ("Geschlossen", "#e2e3e5", "#41464b")

    if ap >= 40:
        b20_tag = ("Gestört", "#f8d7da", "#842029")
        b20_nacht = ("Gestört / Zu", "#f8d7da", "#842029")
    elif ap >= 20:
        b20_tag = ("Mittel (Europa)", "#fff3cd", "#664d03")
        b20_nacht = ("Schwach / Zu", "#e2e3e5", "#41464b")
    else:
        b20_tag = ("Sehr gut (DX)", "#d1e7dd", "#0f5132")
        if sfu >= 130:
            b20_nacht = ("Gut (DX bis spät)", "#d1e7dd", "#0f5132")
        elif sfu >= 95:
            b20_nacht = ("Mittel (Abend-DX)", "#fff3cd", "#664d03")
        else:
            b20_nacht = ("Schwach / Früh zu", "#e2e3e5", "#41464b")

    if ap >= 30:
        b40_tag = ("Gestört / QSB", "#f8d7da", "#842029")
        b40_nacht = ("Gestört (Polarpfade)", "#f8d7da", "#842029")
    elif ap >= 15:
        b40_tag = ("Mittel (DL / EU)", "#fff3cd", "#664d03")
        b40_nacht = ("Mittel (EU stabil)", "#fff3cd", "#664d03")
    else:
        b40_tag = ("Gut (DL / Nahbereich)", "#d1e7dd", "#0f5132")
        b40_nacht = ("Sehr gut (DX & EU)", "#d1e7dd", "#0f5132")

    return [
        ("10m / 12m", b10_tag, b10_nacht),
        ("15m / 17m", b15_tag, b15_nacht),
        ("20m", b20_tag, b20_nacht),
        ("40m / 80m", b40_tag, b40_nacht),
    ]

baender_liste = bewerte_baender_tag_nacht(aktueller_sfu, aktueller_ap)
band_karten_html = ""
for band_name, (st_tag, bg_tag, txt_tag), (st_nacht, bg_nacht, txt_nacht) in baender_liste:
    band_karten_html += (
        f'<div style="flex: 1 1 230px; background: #ffffff; border-radius: 8px; border: 1px solid #dcdcdc; overflow: hidden;">'
        f'<div style="background: #1f4e78; color: #ffffff; padding: 0.45rem 0.9rem; font-weight: bold; font-size: 0.95rem;">Band {band_name}</div>'
        f'<div style="padding: 0.75rem 0.9rem; display: flex; flex-direction: column; gap: 0.55rem;">'
        f'<div style="background: {bg_tag}; color: {txt_tag}; padding: 0.45rem 0.65rem; border-radius: 5px; font-size: 0.88rem;"><strong>&#9728; Tag:</strong> {st_tag}</div>'
        f'<div style="background: {bg_nacht}; color: {txt_nacht}; padding: 0.45rem 0.65rem; border-radius: 5px; font-size: 0.88rem;"><strong>&#9790; Nacht:</strong> {st_nacht}</div>'
        f'</div></div>'
    )

# 3h. TAGESVERLAUF (24H): MUF(3000) VS. GRÖSSTE WSPR-DISTANZ
muf_vs_wspr_dist_html = ""
try:
    df_wspr_dist_24h = pd.DataFrame()
    if os.path.exists(wspr_24h_pfad) and os.path.getsize(wspr_24h_pfad) > 10:
        df_wspr_dist_24h = pd.read_json(wspr_24h_pfad, lines=True)

    df_muf_dist_24h = pd.DataFrame()
    if "df_jr" in globals() and isinstance(globals()["df_jr"], pd.DataFrame) and not globals()["df_jr"].empty:
        df_muf_dist_24h = globals()["df_jr"][["time_dt", "muf"]].dropna().sort_values("time_dt").copy()

    if not df_wspr_dist_24h.empty and "distance" in df_wspr_dist_24h.columns and not df_muf_dist_24h.empty:
        t_raw_d = pd.to_datetime(df_wspr_dist_24h["time"], utc=True, errors="coerce")
        df_wspr_dist_24h["t_dist"] = t_raw_d.dt.tz_convert("Europe/Berlin").dt.tz_localize(None)
        df_wspr_dist_24h["distance"] = pd.to_numeric(df_wspr_dist_24h["distance"], errors="coerce")
        df_wspr_dist_24h = df_wspr_dist_24h.dropna(subset=["t_dist", "distance"]).copy()
        df_wspr_dist_24h = df_wspr_dist_24h[df_wspr_dist_24h["distance"].between(50, 20000)].sort_values("t_dist")

        t_start_d = df_muf_dist_24h["time_dt"].min()
        t_ende_d = df_muf_dist_24h["time_dt"].max()

        df_d_win = df_wspr_dist_24h[
            (df_wspr_dist_24h["t_dist"] >= t_start_d - pd.Timedelta(minutes=30)) &
            (df_wspr_dist_24h["t_dist"] <= t_ende_d + pd.Timedelta(minutes=30))
        ].copy()

        if not df_d_win.empty:
            df_d_win["hour_bin"] = df_d_win["t_dist"].dt.floor("1h")
            df_d_hourly = (
                df_d_win.groupby("hour_bin", as_index=False)
                .agg(
                    max_km=("distance", "max"),
                    p90_km=("distance", lambda s: float(np.percentile(s, 90))),
                    spots=("distance", "count"),
                )
                .sort_values("hour_bin")
                .reset_index(drop=True)
            )
            df_d_hourly["time_bin_mid"] = df_d_hourly["hour_bin"] + pd.Timedelta(minutes=30)

            akt_muf_d = float(df_muf_dist_24h["muf"].tail(1).mean())
            max_muf_24h = float(df_muf_dist_24h["muf"].max())
            max_km_24h = int(df_d_hourly["max_km"].max())
            akt_km_1h = int(df_d_hourly["max_km"].tail(1).mean())

            fig_md, ax_muf_d = plt.subplots(figsize=(12, 5.3), dpi=150)
            ax_km_d = ax_muf_d.twinx()

            ax_km_d.bar(
                df_d_hourly["time_bin_mid"], df_d_hourly["max_km"],
                width=0.034, color="#0d9488", alpha=0.25,
                edgecolor="#0f766e", linewidth=0.8,
                label="Größte WSPR-Distanz (1h-Max, Senden aus DL) [km]", zorder=1
            )
            ax_km_d.plot(
                df_d_hourly["time_bin_mid"], df_d_hourly["max_km"],
                color="#0f766e", linewidth=1.8, marker="^", markersize=5.0,
                alpha=0.95, label="Verlauf 1h-Max-Distanz [km]", zorder=3
            )

            ax_muf_d.plot(
                df_muf_dist_24h["time_dt"], df_muf_dist_24h["muf"],
                color="#1f4e78", linewidth=2.4, marker="o", markersize=3.8,
                label="MUF(3000)F₂ Juliusruh [MHz]", zorder=4
            )

            y_top_muf_d = max(32.0, max_muf_24h + 3.0)
            y_top_km_d = max(5000.0, float(df_d_hourly["max_km"].max()) * 1.18)

            ax_muf_d.set_ylim(1.0, y_top_muf_d)
            ax_km_d.set_ylim(0, y_top_km_d)
            ax_muf_d.set_xlim(t_start_d, t_ende_d)

            ax_muf_d.set_ylabel("MUF(3000)F₂ Juliusruh [MHz]", color="#1f4e78", fontsize=10, fontweight="bold")
            ax_km_d.set_ylabel("Größte WSPR-Distanz ab DL [km]", color="#0f766e", fontsize=10, fontweight="bold")
            ax_muf_d.tick_params(axis="y", labelcolor="#1f4e78")
            ax_km_d.tick_params(axis="y", labelcolor="#0f766e")

            ax_muf_d.set_xlabel("Ortszeit (MEZ / MESZ)", fontsize=10)
            ax_muf_d.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax_muf_d.xaxis.set_major_locator(mdates.HourLocator(interval=2))
            ax_muf_d.tick_params(axis="x", rotation=30, labelsize=8.5)

            ax_muf_d.set_title(
                f"Tagesverlauf (24h): MUF(3000) Juliusruh vs. größte WSPR-Distanz ab DL (Stand: {t_ende_d.strftime('%d.%m.%Y %H:%M')} Uhr)",
                fontsize=12, fontweight="bold", pad=12, color="#1f4e78"
            )
            ax_muf_d.grid(True, linestyle="--", alpha=0.35, zorder=0)
            ax_muf_d.spines["top"].set_visible(False)
            ax_km_d.spines["top"].set_visible(False)

            lines_m, labels_m = ax_muf_d.get_legend_handles_labels()
            lines_k, labels_k = ax_km_d.get_legend_handles_labels()
            ax_muf_d.legend(lines_m + lines_k, labels_m + labels_k, loc="upper left", fontsize=8.3, framealpha=0.92)

            fig_md.text(
                0.01, 0.01,
                "Quellen: Ionosonde Juliusruh (JR055) via KC2G & WSPR Live (wspr_dl_24h.json / db1.wspr.live, Senden aus DL, 1h-Spitzendistanz im gleichen 24h-Fenster)",
                fontsize=7.8, color="#555555"
            )
            plt.tight_layout(rect=[0, 0.03, 1, 1])
            plt.savefig("muf_vs_wspr_distanz.png")
            plt.close(fig_md)

            muf_vs_wspr_dist_html = (
                '<div id="muf-vs-wspr-distanz" class="card">'
                '<div class="card-head"><h2>Tagesverlauf (24h): MUF(3000) vs. größte WSPR-Distanz</h2><a href="#top">&uarr; Nach oben</a></div>'
                + _info_details_html(
                    "Gegenüberstellung im selben 24-Stunden-Zeitfenster: links die gemessene MUF(3000)F₂ über Juliusruh [MHz] und rechts die jeweils größte erreichte WSPR-Distanz deutscher Stationen pro Stunde [km].",
                    "Juliusruh-MUF-Verlauf (<code>JR055</code>) sowie 24h-WSPR-Distanzen (50–20.000 km, Senden aus DL) aus der gemeinsamen Cache-Datei <code>wspr_dl_24h.json</code>.",
                    "Alle gültigen WSPR-Spots im exakten 24h-Zeitraum der Juliusruh-Daten werden in 1-Stunden-Blöcke gruppiert und auf ihre Maximaldistanz (<code>max_km</code>) ausgewertet."
                    "ToDo : Erklärungen"
                ) +
                '<div style="display:flex;flex-wrap:wrap;gap:0.65rem;margin-bottom:0.8rem;">'
                f'<div style="flex:1 1 200px;background:#eef4fa;color:#1f4e78;padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
                f'<strong>Aktuelle MUF(3000):</strong> {akt_muf_d:.1f} MHz (24h-Max: {max_muf_24h:.1f} MHz)</div>'
                f'<div style="flex:1 1 200px;background:#eef4fa;color:#1f4e78;padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
                f'<strong>24h-Max WSPR-Distanz:</strong> {max_km_24h:,} km</div>'.replace(",", ".") +
                f'<div style="flex:1 1 200px;background:#eef4fa;color:#1f4e78;padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
                f'<strong>Letzte Stunde Max-Distanz:</strong> {akt_km_1h:,} km</div>'.replace(",", ".") +
                f'<div style="flex:1 1 240px;background:#e8f1fb;color:#1f4e78;padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
                f'<strong>Ausgewertete 1h-Fenster:</strong> {len(df_d_hourly)}h</div>'
                '</div>'
                '<img src="muf_vs_wspr_distanz.png" alt="Tagesverlauf MUF(3000) und größte WSPR-Distanz">'
                '</div>'
            )
            print(f"24h-Diagramm MUF vs. WSPR-Distanz erstellt (Max: {max_km_24h:,} km).".replace(",", "."))
except Exception as e:
    import traceback
    print("Hinweis MUF vs. WSPR-Distanz (24h):", e)
    traceback.print_exc()

# 3i. TAGESVERLAUF (24H): MUF(3000) VS. HÖCHSTE WSPR-FREQUENZ (DL)
muf_vs_wspr_freq_html = ""
try:
    df_wspr_f_24h = pd.DataFrame()
    if os.path.exists(wspr_24h_pfad) and os.path.getsize(wspr_24h_pfad) > 10:
        df_wspr_f_24h = pd.read_json(wspr_24h_pfad, lines=True)

    df_muf_f_24h = pd.DataFrame()
    if "df_jr" in globals() and isinstance(globals()["df_jr"], pd.DataFrame) and not globals()["df_jr"].empty:
        df_muf_f_24h = globals()["df_jr"][["time_dt", "muf"]].dropna().sort_values("time_dt").copy()

    band_mitten_mhz = {
        -1: 0.137, 0: 0.474, 1: 1.838, 3: 3.569, 5: 5.357,
        7: 7.040, 10: 10.140, 14: 14.097, 18: 18.106, 21: 21.096,
        24: 24.926, 28: 28.126, 50: 50.294, 70: 70.091, 144: 144.490
    }

    if not df_wspr_f_24h.empty and not df_muf_f_24h.empty:
        t_raw_f = pd.to_datetime(df_wspr_f_24h["time"], utc=True, errors="coerce")
        df_wspr_f_24h["t_freq"] = t_raw_f.dt.tz_convert("Europe/Berlin").dt.tz_localize(None)

        freq_col = next((c for c in ["tx_freq", "freq", "frequency"] if c in df_wspr_f_24h.columns), None)
        if freq_col is not None:
            f_num = pd.to_numeric(df_wspr_f_24h[freq_col], errors="coerce")
            freq_mhz = pd.Series(np.where(f_num > 1000.0, f_num / 1e6, f_num), index=df_wspr_f_24h.index)
            freq_mhz = freq_mhz.where(freq_mhz.between(1.8, 60.0))
        else:
            freq_mhz = pd.Series(np.nan, index=df_wspr_f_24h.index, dtype=float)

        if "band" in df_wspr_f_24h.columns:
            band_num = pd.to_numeric(df_wspr_f_24h["band"], errors="coerce")
            band_mhz = band_num.map(band_mitten_mhz)
            freq_mhz = freq_mhz.fillna(band_mhz)

        df_wspr_f_24h["freq_mhz"] = freq_mhz
        df_wspr_f_24h = df_wspr_f_24h.dropna(subset=["t_freq", "freq_mhz"]).copy()
        df_wspr_f_24h = df_wspr_f_24h[df_wspr_f_24h["freq_mhz"].between(1.8, 60.0)].sort_values("t_freq")

        t_start_f = df_muf_f_24h["time_dt"].min()
        t_ende_f = df_muf_f_24h["time_dt"].max()

        df_f_win = df_wspr_f_24h[
            (df_wspr_f_24h["t_freq"] >= t_start_f - pd.Timedelta(minutes=30)) &
            (df_wspr_f_24h["t_freq"] <= t_ende_f + pd.Timedelta(minutes=30))
        ].copy()

        print(f"WSPR-Freq 24h Rohzeilen: {len(df_wspr_f_24h)} | Im MUF-Fenster: {len(df_f_win)}")

        if not df_f_win.empty:
            df_f_win["hour_bin"] = df_f_win["t_freq"].dt.floor("1h")
            df_f_hourly = (
                df_f_win.groupby("hour_bin", as_index=False)
                .agg(
                    max_freq_mhz=("freq_mhz", "max"),
                    spots=("freq_mhz", "count"),
                )
                .sort_values("hour_bin")
                .reset_index(drop=True)
            )
            df_f_hourly["time_bin_mid"] = df_f_hourly["hour_bin"] + pd.Timedelta(minutes=30)

            df_f_line = df_f_hourly.dropna(subset=["time_bin_mid", "max_freq_mhz"]).sort_values("time_bin_mid").copy()
            print(f"WSPR-Freq 1h-Bins vorhanden: {len(df_f_line)}")

            akt_muf_f = float(df_muf_f_24h["muf"].tail(1).mean())
            max_muf_f_24h = float(df_muf_f_24h["muf"].max())
            max_wspr_mhz_24h = float(df_f_line["max_freq_mhz"].max())
            akt_wspr_mhz_1h = float(df_f_line["max_freq_mhz"].tail(1).mean())

            fig_mf, ax_mf = plt.subplots(figsize=(12, 5.3), dpi=150)

            ax_mf.bar(
                df_f_line["time_bin_mid"], df_f_line["max_freq_mhz"],
                width=0.034, color="#fca5a5", alpha=0.22,
                edgecolor="#dc2626", linewidth=0.7,
                label="1h-Max WSPR-Frequenz (Säulen) [MHz]", zorder=1
            )
            ax_mf.plot(
                df_f_line["time_bin_mid"], df_f_line["max_freq_mhz"],
                color="#dc2626", linewidth=2.3, linestyle="-",
                marker="o", markersize=5.2, markerfacecolor="#dc2626", markeredgecolor="#ffffff", markeredgewidth=0.7,
                label="Höchste WSPR-Frequenz (1h-Max, Senden aus DL) [MHz]", zorder=6
            )
            ax_mf.plot(
                df_muf_f_24h["time_dt"], df_muf_f_24h["muf"],
                color="#1f4e78", linewidth=2.4, marker="o", markersize=3.8,
                label="MUF(3000)F₂ Juliusruh [MHz]", zorder=5
            )

            y_top_f = max(32.0, max_muf_f_24h + 3.0, max_wspr_mhz_24h + 3.0)
            ax_mf.set_ylim(1.0, y_top_f)
            ax_mf.set_xlim(t_start_f, t_ende_f)

            ax_mf.set_ylabel("Frequenz [MHz]", fontsize=10, fontweight="bold", color="#1f4e78")
            ax_mf.set_xlabel("Ortszeit (MEZ / MESZ)", fontsize=10)
            ax_mf.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax_mf.xaxis.set_major_locator(mdates.HourLocator(interval=2))
            ax_mf.tick_params(axis="x", rotation=30, labelsize=8.5)

            ax_mf.set_title(
                f"Tagesverlauf (24h): MUF(3000) Juliusruh vs. höchste WSPR-Frequenz ab DL (Stand: {t_ende_f.strftime('%d.%m.%Y %H:%M')} Uhr)",
                fontsize=12, fontweight="bold", pad=12, color="#1f4e78"
            )
            ax_mf.grid(True, linestyle="--", alpha=0.35, zorder=0)
            ax_mf.spines["top"].set_visible(False)
            ax_mf.legend(loc="upper left", fontsize=8.3, framealpha=0.92)

            fig_mf.text(
                0.01, 0.01,
                "Quellen: Ionosonde Juliusruh (JR055) via KC2G & WSPR Live (wspr_dl_24h.json / db1.wspr.live, Senden aus DL, höchste Frequenz pro Stunde)",
                fontsize=7.8, color="#555555"
            )
            plt.tight_layout(rect=[0, 0.03, 1, 1])
            plt.savefig("muf_vs_wspr_frequenz.png")
            plt.close(fig_mf)

            muf_vs_wspr_freq_html = (
                '<div id="muf-vs-wspr-frequenz" class="card">'
                '<div class="card-head"><h2>Tagesverlauf (24h): MUF(3000) vs. höchste WSPR-Frequenzen</h2><a href="#top">&uarr; Nach oben</a></div>'
                + _info_details_html(
                    "Direkter Vergleich in MHz im selben 24h-Fenster: MUF(3000)F₂ über Juliusruh im Verhältnis zur jeweils höchsten Frequenz, auf der WSPR-Verbindungen aus DL erfolgreich gemeldet wurden.",
                    "Juliusruh-MUF-Verlauf (<code>JR055</code>) sowie 24h-WSPR-Frequenzen aus DL aus der gemeinsamen Cache-Datei <code>wspr_dl_24h.json</code> (mit Fallback auf Band-Mittenfrequenzen).",
                    "Alle gültigen WSPR-Spots aus DL im 24h-Zeitraum von Juliusruh werden in 1h-Blöcke unterteilt; pro Stunde wird die höchste Frequenz (<code>max_freq_mhz</code>) ermittelt."
                    "ToDo : Erklärungen"
                ) +
                '<div style="display:flex;flex-wrap:wrap;gap:0.65rem;margin-bottom:0.8rem;">'
                f'<div style="flex:1 1 200px;background:#eef4fa;color:#1f4e78;padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
                f'<strong>Aktuelle MUF(3000):</strong> {akt_muf_f:.1f} MHz (24h-Max: {max_muf_f_24h:.1f} MHz)</div>'
                f'<div style="flex:1 1 200px;background:#eef4fa;color:#1f4e78;padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
                f'<strong>24h-Max WSPR-Frequenz:</strong> {max_wspr_mhz_24h:.2f} MHz</div>'
                f'<div style="flex:1 1 200px;background:#eef4fa;color:#1f4e78;padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
                f'<strong>Letzte Stunde Max-Frequenz:</strong> {akt_wspr_mhz_1h:.2f} MHz</div>'
                f'<div style="flex:1 1 240px;background:#e8f1fb;color:#1f4e78;padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
                f'<strong>Ausgewertete 1h-Fenster:</strong> {len(df_f_line)}h</div>'
                '</div>'
                '<img src="muf_vs_wspr_frequenz.png" alt="Tagesverlauf MUF(3000) und höchste WSPR-Frequenzen">'
                '</div>'
            )
            print(f"24h-Diagramm MUF vs. WSPR-Frequenz erstellt (Max: {max_wspr_mhz_24h:.2f} MHz).")
except Exception as e:
    import traceback
    print("Hinweis MUF vs. WSPR-Frequenz (24h):", e)
    traceback.print_exc()

# 3j. KORRELATION BZ / KP MIT UNTEREN BÄNDERN (40m / 80m / 160m – 24H)
bz_kp_lowbands_html = ""
try:
    now_lb_dt = datetime.now(ZoneInfo("Europe/Berlin")).replace(tzinfo=None)
    t_ende_lb = now_lb_dt
    if "df_m" in globals() and isinstance(globals()["df_m"], pd.DataFrame) and not globals()["df_m"].empty:
        t_ende_lb = max(t_ende_lb, pd.to_datetime(globals()["df_m"]["time"], errors="coerce").max())
    t_start_lb = t_ende_lb - pd.Timedelta(hours=24)

    # WSPR-Daten für 40m (7), 80m (3) und 160m (1) aus allen verfügbaren Quellen sammeln
    lb_frames = []
    lb_quellen_genutzt = []

    for pfad_kand in ("wspr_dl_24h.json", "wspr_lowbands_24h_cache.json", "wspr_160m_24h.json", "wspr_dl.json"):
        if os.path.exists(pfad_kand) and os.path.getsize(pfad_kand) > 10:
            try:
                df_k = pd.read_json(pfad_kand, lines=True)
                if not df_k.empty and {"time", "band", "distance"}.issubset(df_k.columns):
                    lb_frames.append(df_k[["time", "band", "distance"]].copy())
                    lb_quellen_genutzt.append(pfad_kand)
            except Exception:
                pass

    # Ergänzender GET-Abruf nur für die unteren Bänder (1, 3, 7) über 24h, falls noch keine frischen Daten da sind
    if not lb_frames:
        sql_lb_24h = """
        SELECT
            time,
            band,
            distance
        FROM wspr.rx
        WHERE time >= now() - INTERVAL 24 HOUR
          AND band IN (1, 3, 7)
          AND substring(tx_sign, 1, 2) IN (
              'DA','DB','DC','DD','DE','DF','DG','DH','DJ',
              'DK','DL','DM','DN','DO','DP','DQ','DR'
          )
          AND tx_lat BETWEEN 47.2 AND 55.1
          AND tx_lon BETWEEN 5.8 AND 15.1
          AND distance BETWEEN 50 AND 15000
        ORDER BY time DESC
        LIMIT 15000
        FORMAT JSONEachRow
        """.strip()
        try:
            url_lb_24h = f"https://db1.wspr.live/?query={quote(sql_lb_24h)}"
            req_lb = urllib.request.Request(
                url_lb_24h,
                headers={
                    "User-Agent": "db9lg-csv-diagramm-bot/1.0",
                    "Accept": "application/json, text/plain, */*",
                },
                method="GET",
            )
            with urllib.request.urlopen(req_lb, timeout=25) as resp_lb:
                roh_lb = resp_lb.read().decode("utf-8")
            if roh_lb.strip():
                df_api_lb = pd.read_json(io.StringIO(roh_lb), lines=True)
                if not df_api_lb.empty and {"time", "band", "distance"}.issubset(df_api_lb.columns):
                    lb_frames.append(df_api_lb[["time", "band", "distance"]].copy())
                    lb_quellen_genutzt.append("db1.wspr.live (GET)")
        except Exception as e_lb_get:
            print("Hinweis WSPR-Lowbands-24h-GET:", e_lb_get)

    df_wspr_lb = pd.concat(lb_frames, ignore_index=True) if lb_frames else pd.DataFrame()
    lb_quelle = ", ".join(dict.fromkeys(lb_quellen_genutzt)) if lb_quellen_genutzt else "keine WSPR-Daten"

    if not df_wspr_lb.empty:
        df_wspr_lb["t_de"] = (
            pd.to_datetime(df_wspr_lb["time"], utc=True, errors="coerce")
            .dt.tz_convert("Europe/Berlin")
            .dt.tz_localize(None)
        )
        df_wspr_lb["band"] = pd.to_numeric(df_wspr_lb["band"], errors="coerce")
        df_wspr_lb["distance"] = pd.to_numeric(df_wspr_lb["distance"], errors="coerce")
        df_wspr_lb = df_wspr_lb.dropna(subset=["t_de", "band", "distance"]).copy()
        df_wspr_lb = df_wspr_lb[
            df_wspr_lb["band"].isin([1, 3, 7])
            & df_wspr_lb["distance"].between(50, 15000)
            & (df_wspr_lb["t_de"] >= t_start_lb - pd.Timedelta(minutes=30))
            & (df_wspr_lb["t_de"] <= t_ende_lb + pd.Timedelta(minutes=30))
        ].drop_duplicates(subset=["t_de", "band", "distance"]).sort_values("t_de")

    df_lb_hourly = pd.DataFrame(columns=["hour_bin", "band", "max_km", "spots", "time_mid"])
    if not df_wspr_lb.empty:
        df_wspr_lb["hour_bin"] = df_wspr_lb["t_de"].dt.floor("1h")
        df_lb_hourly = (
            df_wspr_lb.groupby(["hour_bin", "band"], as_index=False)
            .agg(max_km=("distance", "max"), spots=("distance", "count"))
            .sort_values("hour_bin")
        )
        df_lb_hourly["time_mid"] = df_lb_hourly["hour_bin"] + pd.Timedelta(minutes=30)

    # Bz (24h, Ortszeit) aus df_m übernehmen
    df_bz_24 = pd.DataFrame()
    if "df_m" in globals() and isinstance(globals()["df_m"], pd.DataFrame) and not globals()["df_m"].empty:
        df_bz_24 = globals()["df_m"][
            (globals()["df_m"]["time"] >= t_start_lb) & (globals()["df_m"]["time"] <= t_ende_lb)
        ].sort_values("time").copy()

    # Kp (3h-Intervalle, Ortszeit) aus df_kp übernehmen und bis t_ende_lb fortführen
    df_kp_plot = pd.DataFrame()
    if "df_kp" in globals() and isinstance(globals()["df_kp"], pd.DataFrame) and not globals()["df_kp"].empty:
        df_kp_tmp = globals()["df_kp"].copy()
        df_kp_tmp["time_de"] = pd.to_datetime(df_kp_tmp["time"], errors="coerce")
        df_kp_tmp = df_kp_tmp.dropna(subset=["time_de", "kp"]).sort_values("time_de")
        df_kp_24 = df_kp_tmp[
            (df_kp_tmp["time_de"] >= t_start_lb - pd.Timedelta(hours=3))
            & (df_kp_tmp["time_de"] <= t_ende_lb)
        ].copy()
        if df_kp_24.empty and not df_kp_tmp.empty:
            # Letzten bekannten Kp-Wert als Basis nehmen, falls im Fenster noch kein neuer Block steht
            df_kp_24 = df_kp_tmp.tail(1).copy()
        if not df_kp_24.empty:
            letzter_kp_row = df_kp_24.tail(1).copy()
            letzter_kp_row["time_de"] = t_ende_lb
            df_kp_plot = pd.concat([df_kp_24, letzter_kp_row], ignore_index=True).sort_values("time_de")

    if not df_bz_24.empty or not df_lb_hourly.empty:
        fig_lb, (ax_geomag, ax_bands) = plt.subplots(
            2, 1, figsize=(12.2, 6.8), dpi=150, sharex=True,
            gridspec_kw={"height_ratios": [1.0, 1.35]}
        )

        # Nacht-/Dämmerungs-Schattierung für Deutschland Mitte
        tage_lb = sorted({t_start_lb.date(), t_ende_lb.date()})
        lbl_nacht_lb = False
        for tag_i in tage_lb:
            sr_i, _, ss_i, _, _ = _berechne_sonnenzeiten_juliusruh(tag_i, lat=51.1, lon=10.4, hoehe_km=300.0)
            if sr_i is not None and ss_i is not None:
                n1_s = max(datetime(tag_i.year, tag_i.month, tag_i.day), t_start_lb)
                n1_e = min(sr_i, t_ende_lb)
                if n1_s < n1_e:
                    ax_geomag.axvspan(n1_s, n1_e, color="#dbeafe", alpha=0.32, zorder=0)
                    ax_bands.axvspan(
                        n1_s, n1_e, color="#dbeafe", alpha=0.32, zorder=0,
                        label="Nacht / Dämmerung (DL)" if not lbl_nacht_lb else None
                    )
                    lbl_nacht_lb = True

                n2_s = max(ss_i, t_start_lb)
                n2_e = min(datetime(tag_i.year, tag_i.month, tag_i.day) + timedelta(days=1), t_ende_lb)
                if n2_s < n2_e:
                    ax_geomag.axvspan(n2_s, n2_e, color="#dbeafe", alpha=0.32, zorder=0)
                    ax_bands.axvspan(
                        n2_s, n2_e, color="#dbeafe", alpha=0.32, zorder=0,
                        label="Nacht / Dämmerung (DL)" if not lbl_nacht_lb else None
                    )
                    lbl_nacht_lb = True

        # Oben: Bz [nT] und Kp [0-9]
        if not df_bz_24.empty:
            ax_geomag.plot(df_bz_24["time"], df_bz_24["bz"], color="#334155", linewidth=1.0, label="Bz [nT]")
            ax_geomag.fill_between(
                df_bz_24["time"], df_bz_24["bz"], 0,
                where=(df_bz_24["bz"] >= 0), color="#2ca02c", alpha=0.38, interpolate=True, label="Bz Nord (+nT)"
            )
            ax_geomag.fill_between(
                df_bz_24["time"], df_bz_24["bz"], 0,
                where=(df_bz_24["bz"] < 0), color="#d62728", alpha=0.50, interpolate=True, label="Bz Süd (−nT)"
            )
        ax_geomag.axhline(0, color="#64748b", linewidth=0.8)
        ax_geomag.axhline(-7.0, color="#8b0000", linestyle="--", linewidth=0.9, label="Sturm-Schwelle Bz −7 nT")
        ax_geomag.set_ylabel("Magnetfeld Bz [nT]", fontsize=9.5, fontweight="bold", color="#1e293b")
        ax_geomag.grid(True, linestyle="--", alpha=0.35)
        ax_geomag.spines["top"].set_visible(False)

        ax_kp_sub = ax_geomag.twinx()
        if not df_kp_plot.empty:
            ax_kp_sub.step(
                df_kp_plot["time_de"], df_kp_plot["kp"], where="post",
                color="#d97706", linewidth=2.0, label="Planetarer Kp (3h)"
            )
            ax_kp_sub.scatter(df_kp_plot["time_de"].iloc[:-1], df_kp_plot["kp"].iloc[:-1], color="#d97706", s=24, zorder=4)
        ax_kp_sub.axhline(4.0, color="#f59e0b", linestyle=":", linewidth=0.9)
        ax_kp_sub.set_ylim(0, 9.5)
        ax_kp_sub.set_ylabel("Kp-Index [0–9]", fontsize=9.5, fontweight="bold", color="#b45309")
        ax_kp_sub.tick_params(axis="y", labelcolor="#b45309")
        ax_kp_sub.spines["top"].set_visible(False)

        h1, l1 = ax_geomag.get_legend_handles_labels()
        h2, l2 = ax_kp_sub.get_legend_handles_labels()
        ax_geomag.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.8, ncol=3, framealpha=0.9)
        ax_geomag.set_title(
            f"Korrelation Bz & Kp mit unteren Bändern (40m / 80m / 160m) – Letzte 24h (Stand: {t_ende_lb.strftime('%d.%m.%Y %H:%M')} Uhr)",
            fontsize=11.8, fontweight="bold", pad=12, color="#1f4e78"
        )

        # Unten: 1h-Maximaldistanz für 40m, 80m, 160m
        lowband_styles = [
            (7, "40m (7 MHz)",    "#2563eb", "o"),
            (3, "80m (3,5 MHz)",  "#7c3aed", "s"),
            (1, "160m (1,8 MHz)", "#0f766e", "^"),
        ]
        max_stats_text = []
        for b_num, b_lbl, b_col, b_mk in lowband_styles:
            sub_b = (
                df_lb_hourly[df_lb_hourly["band"] == b_num].sort_values("time_mid")
                if not df_lb_hourly.empty else pd.DataFrame()
            )
            if not sub_b.empty:
                ax_bands.plot(
                    sub_b["time_mid"], sub_b["max_km"],
                    color=b_col, linewidth=2.1, marker=b_mk, markersize=4.8,
                    label=f"{b_lbl} (1h-Max)", zorder=4
                )
                b_24_max = int(sub_b["max_km"].max())
                max_stats_text.append(f"<strong>{b_lbl.split()[0]}:</strong> {b_24_max:,} km".replace(",", "."))
            else:
                max_stats_text.append(f"<strong>{b_lbl.split()[0]}:</strong> –")

        y_max_lb = max(3500.0, float(df_lb_hourly["max_km"].max()) * 1.15) if not df_lb_hourly.empty else 3500.0
        ax_bands.set_xlim(t_start_lb, t_ende_lb)
        ax_bands.set_ylim(0, y_max_lb)
        ax_bands.set_ylabel("1h-Maximaldistanz ab DL [km]", fontsize=9.5, fontweight="bold", color="#1f4e78")
        ax_bands.set_xlabel("Ortszeit (MEZ / MESZ)", fontsize=9.5)
        ax_bands.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax_bands.xaxis.set_major_locator(mdates.HourLocator(interval=2))
        ax_bands.tick_params(axis="x", rotation=30, labelsize=8.5)
        ax_bands.grid(True, linestyle="--", alpha=0.35)
        ax_bands.spines["top"].set_visible(False)
        ax_bands.spines["right"].set_visible(False)
        ax_bands.legend(loc="upper left", fontsize=8.3, framealpha=0.92)

        fig_lb.text(
            0.01, 0.01,
            f"Quellen: NOAA SWPC (DSCOVR Bz), GFZ Potsdam (Kp) & WSPR ({lb_quelle}, Senden aus DL – 1h-Maximaldistanz auf 40m/80m/160m)",
            fontsize=7.8, color="#555555"
        )
        plt.tight_layout(rect=[0, 0.03, 1, 1])
        plt.savefig("bz_kp_lowbands_24h.png")
        plt.close(fig_lb)

        bz_akt_str = f"{float(df_bz_24['bz'].tail(3).mean()):+.1f} nT" if not df_bz_24.empty else "–"
        kp_max_str = f"{float(df_kp_plot['kp'].max()):.1f}" if not df_kp_plot.empty else "–"

        bz_kp_lowbands_html = (
            '<div id="bz-kp-lowbands" class="card">'
            '<div class="card-head"><h2>Korrelation Bz / Kp mit unteren Bändern (40m / 80m / 160m – 24h)</h2><a href="#top">&uarr; Nach oben</a></div>'
            + _info_details_html(
                "Zweiteiliger 24h-Vergleich in Ortszeit (<code>Europe/Berlin</code>): oben das Magnetfeld Bz [nT] und der 3-stündige Kp-Index; unten die stündliche Maximaldistanz deutscher WSPR-Spots auf 40m, 80m und 160m vor schattierter Nacht-/Dämmerungszeit.",
                f"DSCOVR (<code>solarwind_mag.json</code>), GFZ Potsdam (<code>gfz_since_1932.txt</code>) und WSPR-Daten für 40m/80m/160m aus <code>{lb_quelle}</code>.",
                "Für die Bänder 40m (<code>band=7</code>), 80m (<code>band=3</code>) und 160m (<code>band=1</code>) wird je Stunde die größte gemeldete Distanz (<code>max_km</code>) ermittelt.",
                "ToDo : Erklärungen"
            )
            + '<div style="display:flex;flex-wrap:wrap;gap:0.65rem;margin-bottom:0.8rem;">'
            f'<div style="flex:1 1 190px;background:#eef4fa;color:#1f4e78;padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
            f'<strong>Aktuelles Bz (L1):</strong> {bz_akt_str}</div>'
            f'<div style="flex:1 1 190px;background:#eef4fa;color:#1f4e78;padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
            f'<strong>24h-Max Kp:</strong> {kp_max_str}</div>'
            f'<div style="flex:2 1 320px;background:#e8f1fb;color:#1f4e78;padding:0.55rem 0.75rem;border-radius:6px;font-size:0.88rem;">'
            f'<strong>24h-Max-Distanz ab DL:</strong> {" &bull; ".join(max_stats_text)}</div>'
            '</div>'
            '<img src="bz_kp_lowbands_24h.png" alt="Korrelation Bz und Kp mit 40m, 80m und 160m WSPR-Reichweite">'
            '</div>'
        )
        print(f"24h-Korrelationsdiagramm Bz/Kp vs. 40m/80m/160m erstellt (Quellen: {lb_quelle}).")
except Exception as e:
    import traceback
    print("Hinweis Bz/Kp vs. Lowbands (3j):", e)
    traceback.print_exc()
    
jetzt_de = datetime.now(ZoneInfo("Europe/Berlin")).strftime("%d.%m.%Y um %H:%M Uhr (%Z)")

info_box_eintraege = [
    '<li><strong>Aktuelle Hinweise:</strong><ul>',
    '<li>Korrelation Bz / Kp mit unteren Bändern (40m / 80m / 160m – 24h) --> funktioniert noch nicht richtig ...</li>',
    '<li>160m-Spezial: WSPR-Ausbreitung (24h, Senden aus DL), D-Schicht-Dämpfung & Greyline --> muss ich noch verstehen ;-)...</li>',
    '<ul></li>',
]

info_box_liste_html = (
    '<div id="hinweise-liste" class="info-box-liste">'
    '<h2>Hinweise &amp; Lagebericht</h2>'
    '<ul>'
    + "".join(info_box_eintraege) +
    '</ul>'
    '</div>'
) if info_box_eintraege else ""

WEBSEITEN_VERSION = "v1.4.0"
run_nr = os.environ.get("GITHUB_RUN_NUMBER")
versions_label = f"{WEBSEITEN_VERSION} (Build #{run_nr})" if run_nr else WEBSEITEN_VERSION

versions_box_html = (
    '<details id="versions-changelog" class="card" style="padding:0.7rem 1rem;margin-bottom:1rem;">'
    f'<summary style="cursor:pointer;font-weight:600;color:#1f4e78;">'
    f'Webseiten-Version: {versions_label} &mdash; Stand: {jetzt_de}</summary>'
    '<ul style="margin-top:0.65rem;margin-bottom:0;font-size:0.88rem;line-height:1.45;">'
    '<li><strong>02.12.2026 (v1.4.0):</strong> 24h-Korrelation Bz/Kp mit unteren Bändern (40m / 80m / 160m) ergänzt'
    '<ul>'
    '<li>1h-Maximaldistanzen ab DL vor schattierter Nacht-/Dämmerungszeit</li>'
    '<li>Kp-Verlauf bis zum Ende des 24h-Fensters fortgeführt</li>'
    '</ul>'
    '</li>'
    '<li><strong>02.12.2026 (WSPR-Abrufe):</strong> Umstellung auf GET-Anfragen sowie Entfernung des fehleranfälligen 24h-Einmal-Downloads</li>'
    '</ul>'
    '</details>'
)

versions_box_html = (
    '<details id="versions-changelog" class="card" style="padding:0.7rem 1rem;margin-bottom:1rem;">'
    f'<summary style="cursor:pointer;font-weight:600;color:#1f4e78;">'
    f'Webseiten-Version: {versions_label} &mdash; Stand: {jetzt_de}</summary>'
    '<ul style="margin-top:0.65rem;margin-bottom:0;font-size:0.88rem;line-height:1.45;">'
    '<li><strong>v1.4.0:</strong> 24h-Korrelation Bz/Kp mit unteren Bändern (40m / 80m / 160m) ergänzt'
    '<ul>'
    '<li>1h-Maximaldistanzen ab DL vor schattierter Nacht-/Dämmerungszeit</li>'
    '<li>Kp-Verlauf bis zum Ende des 24h-Fensters fortgeführt</li>'
    '</ul>'
    '</li>'
    '<li><strong>WSPR-Abrufe:</strong> Umstellung auf GET-Anfragen sowie Entfernung des fehleranfälligen 24h-Einmal-Downloads</li>'
    '</ul>'
    '</details>'
)

html_teile = [
    '<!DOCTYPE html><html lang="de"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">',
    '<title>HF-Ausbreitung, Ionosphäre &amp; Weltraumwetter</title>',
    '<style>html{scroll-behavior:smooth}body{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;max-width:1120px;margin:2rem auto;padding:0 1rem;color:#222;background:#f8f9fa}',
    '.info-box-liste{background:#ffffff;border:1px solid #d5e3f2;border-left:4px solid #1f4e78;border-radius:8px;padding:.95rem 1.2rem;margin-bottom:1.5rem;box-shadow:0 2px 4px rgba(0,0,0,.04)}',
    '.info-box-liste h2{margin:0 0 .55rem 0;font-size:1.05rem;color:#1f4e78}',
    '.info-box-liste ul{margin:0;padding-left:1.25rem;line-height:1.5;color:#222;font-size:.92rem}',
    '.info-box-liste li{margin-bottom:.35rem}',
    '.info-box-liste li:last-child{margin-bottom:0}',
    'h1{font-size:1.65rem;color:#1f4e78;margin-bottom:.3rem}p.subtitle{color:#555;margin-top:0;margin-bottom:1.2rem}',
    '.status-bar{display:flex;flex-wrap:wrap;gap:1rem;background:#eef4fa;border-left:4px solid #1f4e78;padding:.9rem 1.2rem;border-radius:6px;margin-bottom:1rem;font-size:.95rem}',
    '.status-item{margin-right:1.5rem}',
    '.toc-bar{display:flex;flex-wrap:wrap;gap:.5rem;align-items:center;background:#e8f1fb;border:1px solid #b8d0eb;border-left:4px solid #1f4e78;padding:.8rem 1rem;border-radius:6px;margin-bottom:1.5rem;font-size:.88rem}',
    '.toc-bar strong{color:#1f4e78;width:100%;margin-bottom:.25rem;font-size:.95rem}',
    '.toc-bar a{text-decoration:none;background:#ffffff;color:#1f4e78;padding:.32rem .68rem;border-radius:4px;border:1px solid #9ec0e6;font-weight:500}',
    '.toc-bar a:hover{background:#1f4e78;color:#fff;border-color:#1f4e78}',
    '.band-grid{display:flex;flex-wrap:wrap;gap:.9rem;margin-bottom:2rem}',
    '.card{background:#fff;border:1px solid #e0e0e0;border-radius:8px;padding:1.2rem;margin-bottom:2rem;box-shadow:0 2px 4px rgba(0,0,0,.04);scroll-margin-top:1rem}',
    '.card-head{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #eef2f6;padding-bottom:.55rem;margin-bottom:.9rem}',
    '.card-head h2{margin:0;font-size:1.15rem;color:#1f4e78}',
    '.card-head a{color:#1f4e78;text-decoration:none;font-size:.85rem;font-weight:500;white-space:nowrap;margin-left:1rem}',
    '.card img{max-width:100%;height:auto;display:block;margin:0 auto}details.diagramm-info{background:#f8fbff;border:1px solid #d5e3f2;border-radius:6px;margin-bottom:.9rem}details.diagramm-info>summary{cursor:pointer;list-style:none;padding:.45rem .75rem;font-size:.86rem;font-weight:600;color:#1f4e78;user-select:none}details.diagramm-info>summary::-webkit-details-marker{display:none}details.diagramm-info>summary::before{content:"▸ ";font-weight:bold}details.diagramm-info[open]>summary::before{content:"▾ "}details.diagramm-info[open]>summary{border-bottom:1px solid #dce8f5}.diagramm-info-inhalt{padding:.65rem .85rem;font-size:.86rem;line-height:1.45;color:#333}.diagramm-info-inhalt p{margin:0 0 .45rem 0}.diagramm-info-inhalt p:last-child{margin-bottom:0}footer{font-size:.85rem;color:#666;text-align:center;margin-top:2rem}</style></head><body id="top">',
    '<h1>HF-Ausbreitung, Ionosphäre &amp; Weltraumwetter</h1>',
    '<p class="subtitle">Live-Ionosonden, Sprungdistanz, WSPR-Ausbreitung ab DL, Solar Flux (F10.7) &amp; Sonnenwind</p>',
    '<div class="status-bar">',
    f'<div class="status-item"><strong>Letzte Aktualisierung:</strong> {jetzt_de}</div>',
    f'<div class="status-item"><strong>Aktueller F10.7 ({letztes_datum.strftime("%d.%m.")} – {f107_quelle_hinweis}):</strong> {aktueller_sfu:.1f} sfu</div>',
    f'<div class="status-item"><strong>Sonnenflecken (SN):</strong> {aktueller_sn}</div>',
    f'<div class="status-item"><strong>Ap-Index:</strong> {aktueller_ap}</div>',
    globals().get("flare_status_html", ""),
    globals().get("sonnenwind_status_html", ""),
    '</div>',
    '<nav class="toc-bar"><strong>Schnellwahl:</strong>',
    '<a href="#baender">Bandprognose</a>',
    '<a href="#europa-sonden">Ionosonden &amp; MUFD-Karte</a>',
    '<a href="#skip-rechner">Tote Zone / Sprung</a>',
    '<a href="#wspr-radar">WSPR-Rad (DL)</a>',
    '<a href="#wspr-karte">WSPR-Karte (DL)</a>',
    '<a href="#topband-160m">160m WSPR &amp; Greyline</a>',
    '<a href="#bz-kp-lowbands">Bz/Kp vs. 40m–160m</a>',
    '<a href="#sporadic-e">Sporadic-E (Es)</a>',
    # '<a href="#muf-vs-wspr-frequenz">MUF vs. WSPR-Freq</a>',
    # '<a href="#muf-vs-wspr-distanz">MUF vs. Distanz</a>',
    '<a href="#f107-30d">F10.7 (30 Tage)</a>',
    '<a href="#weltraum-30d">SN &amp; Ap (30 Tage)</a>',
    '<a href="#kp-30d">Kp-Index (3h / 30d)</a>',
    '<a href="#flares-7d">Solar Flares (7d)</a>',
    '<a href="#sonnenwind-24h">Sonnenwind &amp; Bz (24h)</a>',
    '<a href="#gesamt-2024">Auswertung ab 2024</a>',
    '<a href="#zyklen-1947">Zyklen seit 1947</a>',
    '<a href="#k9la-vergleich">K9LA Zyklusvergleich</a>',
    '<a href="#k9la-stoerungen">K9LA Störtage</a>',
    '</nav>',
    globals().get("info_box_liste_html", ""),
    globals().get("versions_box_html", ""),
    f'<div id="baender" class="band-grid">{band_karten_html}</div>',
    f'<div id="baender" class="band-grid">{band_karten_html}</div>',
    globals().get("ionosonden_block_html", ""),
    globals().get("skip_rechner_html", ""),
    globals().get("wspr_radar_html", ""),
    globals().get("wspr_karte_html", ""),
    globals().get("topband_160m_html", ""),
    globals().get("bz_kp_lowbands_html", ""),
    globals().get("sporadic_e_html", ""),
    globals().get("muf_vs_wspr_freq_html", ""),
    globals().get("muf_vs_wspr_dist_html", ""),
    '<div id="f107-30d" class="card"><div class="card-head"><h2>1. Solar Flux Index F10.7 – Letzte 30 Tage</h2><a href="#top">&uarr; Nach oben</a></div>'
    + _info_details_html(
        'Täglicher Verlauf des solaren Radioflusses F10.7 [sfu] bei 2.800 MHz (10,7 cm Wellenlänge) über die letzten 30 Tage als Maß für die solare EUV-Ionisierung der F₂-Schicht.',
        'Tageswerte des BKG Geodätischen Observatoriums Wettzell (<code>clt_f107_nf_final.txt</code>), für die allerjüngsten Tage ergänzt durch GFZ Potsdam / Penticton (<code>gfz_since_1932.txt</code>).',
        'Aus den Wettzell-Daten wird pro Tag bevorzugt der 12-Uhr-UTC-Stundenwert und sonst das Tagesmittel aller Stunden gebildet; anschließend wird das 30-Tage-Fenster ab dem letzten verfügbaren Datum geplottet.',
        'ToDo : Erklärungen'
    ) +
    '<img src="sfu_30tage.png" alt="Solar Flux F10.7 der letzten 30 Tage"></div>',
    '<div id="weltraum-30d" class="card"><div class="card-head"><h2>2. Sonnenfleckenzahl (SN) &amp; Ap-Index – Letzte 30 Tage</h2><a href="#top">&uarr; Nach oben</a></div>'
    + _info_details_html(
        'Zwei gekoppelte 30-Tage-Zeitreihen: oben die tägliche internationale Sonnenfleckenzahl (SN), unten der tägliche geomagnetische Ap-Index als farbkodierte Balken (grün &lt; 15 ruhig, orange 15–29 unruhig, rot &ge; 30 Sturm).',
        'GFZ Potsdam / SILSO (<code>gfz_since_1932.txt</code>).',
        'Aus der historischen Tagesreihe ab 1947 werden gültige Einträge (<code>SN &ge; 0</code>, <code>Ap &ge; 0</code>) gefiltert und die letzten 30 Tage bis zum jüngsten Datensatz dargestellt.',
        'ToDo : Erklärungen'
    ) +
    '<img src="weltraumwetter_30tage.png" alt="Sonnenfleckenzahl und Geomagnetischer Ap-Index der letzten 30 Tage"></div>',
    '<div id="kp-30d" class="card"><div class="card-head"><h2>3. Planetarer Kp-Index (3-Stunden-Intervalle, 30 Tage)</h2><a href="#top">&uarr; Nach oben</a></div>'
    + _info_details_html(
        'Hochaufgelöster Verlauf der geomagnetischen Unruhe über 30 Tage in 3-Stunden-Schritten (0–9), farbkodiert nach Aktivitätsstufe mit Schwellenlinien bei Kp 4 (unruhig), Kp 5 (G1-Sturm) und Kp 7 (G3-Sturm).',
        'GFZ Potsdam (<code>gfz_since_1932.txt</code>).',
        'Aus den Tageszeilen werden jeweils alle acht 3-Stunden-Kp-Intervalle (00:00 bis 21:00 UTC) einzeln extrahiert, zeitlich sortiert und auf die letzten 30 Tage zugeschnitten.',
        'ToDo : Erklärungen'
    ) +
    '<img src="kp_index_30tage.png" alt="Planetarer Kp-Index der letzten 30 Tage"></div>',
    '<div id="flares-7d" class="card"><div class="card-head"><h2>4. Solar Flares / GOES Röntgenfluss – Letzte 7 Tage</h2><a href="#top">&uarr; Nach oben</a></div>'
    + _info_details_html(
        'Logarithmischer Verlauf des solaren Röntgenflusses (0,1–0,8 nm) über die letzten 7 Tage vor farblich hinterlegten Flare-Klassen (A/B, C, M, X) inkl. Markierung des 7-Tage-Maximums (Indikator für plötzliche Kurzwellen-Blackouts).',
        'NOAA SWPC GOES-Röntgendaten (<code>xrays_7d.json</code>).',
        'Gefiltert auf den Energiekanal <code>0.1-0.8nm</code> mit positiven Flusswerten, sortiert nach UTC-Zeitstempel und auf einer logarithmischen Achse (10⁻⁸ bis 2·10⁻³ W/m²) dargestellt; die Flare-Klasse wird direkt aus dem Spitzenfluss abgeleitet.',
        'ToDo : Erklärungen'
    ) +
    '<img src="solar_flares_7tage.png" alt="Solar Flares und GOES Röntgenfluss der letzten 7 Tage"></div>',
    '<div id="sonnenwind-24h" class="card"><div class="card-head"><h2>5. Sonnenwind &amp; Magnetfeld Bz (L1-Frühwarnung, 24h)</h2><a href="#top">&uarr; Nach oben</a></div>'
    + _info_details_html(
        'Zwei 24-Stunden-Verläufe in Ortszeit (<code>Europe/Berlin</code>): oben die Sonnenwind-Geschwindigkeit [km/s] mit Richtlinie bei 500 km/s, unten die Nord-Süd-Komponente Bz [nT] des interplanetaren Magnetfelds (grün = Nord, rot = Süd, Schwelle bei −7 nT).',
        'NOAA SWPC / DSCOVR-Satellit am Lagrange-Punkt L1 (<code>solarwind_plasma.json</code> und <code>solarwind_mag.json</code>).',
        'Aktive Messpunkte mit gültigen Werten für <code>proton_speed</code> und <code>bz_gsm</code> werden in Ortszeit umgerechnet; die aktuellen Statusanzeigen bilden den Mittelwert der jeweils letzten drei Messwerte.',
        'ToDo : Erklärungen'
    ) +
    '<img src="sonnenwind_24h.png" alt="DSCOVR Sonnenwind und Bz der letzten 24 Stunden"></div>',
    '<div id="gesamt-2024" class="card"><div class="card-head"><h2>6. Gesamtauswertung Solar Flux F10.7 ab 2024</h2><a href="#top">&uarr; Nach oben</a></div>'
    + _info_details_html(
        'Dreiteilige Übersicht seit 01.01.2024: oben Tageswerte von F10.7 samt 27-Tage-Mittel (Sonnenrotation) und 81-Tage-Mittel (F10.7A), unten links Monatsdurchschnitte als Balken und unten rechts Jahres-Boxplots mit Median und Jahresmittel.',
        'Kombinierte Tagesreihe aus BKG Wettzell (<code>clt_f107_nf_final.txt</code>) und GFZ Potsdam (<code>gfz_since_1932.txt</code>).',
        'Rollierende Mittelwerte über 27 Tage (<code>min_periods=10</code>) und 81 Tage (<code>min_periods=20</code>) sowie monatliche und jährliche Aggregationen der Tageswerte ab 2024.',
        'ToDo : Erklärungen'
    ) +
    '<img src="sfu_gesamt_auswertung.png" alt="Solar Flux F10.7 Gesamtauswertung seit 01.01.2024"></div>',
    '<div id="zyklen-1947" class="card"><div class="card-head"><h2>7. Historische Sonnenzyklen 18 bis 25 (seit 1947)</h2><a href="#top">&uarr; Nach oben</a></div>'
    + _info_details_html(
        'Langzeitverlauf des Solar Flux Index F10.7 seit 1947 über acht Sonnenzyklen (Zyklus 18 bis 25) als 81-Tage-Mittel (F10.7A) und 365-Tage-Mittel zur Einordnung der aktuellen Zyklusstärke.',
        'GFZ Potsdam / DRAO Ottawa &amp; Penticton (<code>gfz_since_1932.txt</code>), zusammengeführt mit den Wettzell-Tageswerten.',
        'Doppelte Tagesdaten werden gemittelt und anschließend zentriert über 81 Tage (<code>min_periods=30</code>) sowie 365 Tage (<code>min_periods=150</code>) geglättet.',
        'ToDo : Erklärungen'
    ) +
    '<img src="sfu_zyklen_1947.png" alt="Historischer Solar Flux F10.7 seit 1947"></div>',
    '<div id="k9la-vergleich" class="card"><div class="card-head"><h2>8. K9LA-Zyklusvergleich (Zyklus 25 vs. Zyklus 23 &amp; 24)</h2><a href="#top">&uarr; Nach oben</a></div>'
    + _info_details_html(
        'Überlagerter Vergleich von Sonnenzyklus 25 (ab Dez 2019) mit Zyklus 23 (ab Mai 1996) und Zyklus 24 (ab Dez 2008) über jeweils 96 Monate ab Zyklusminimum, inkl. Richtlinien für 15m (&ge; 95 sfu) und 10m (&ge; 130 sfu).',
        'Monatsmittel aus GFZ Potsdam und BKG Wettzell, Methodik nach Carl Luetzelschwab (K9LA).',
        'Tageswerte werden zu Monatsmitteln zusammengefasst und mit einem zentrierten 13-Monats-Mittel (<code>window=13, min_periods=7, center=True</code>) geglättet; die x-Achse zählt die Monate seit dem jeweiligen Zyklusbeginn.',
        'ToDo : Erklärungen'
    ) +
    '<img src="k9la_zyklus_vergleich.png" alt="K9LA Zyklusvergleich"></div>',
    '<div id="k9la-stoerungen" class="card"><div class="card-head"><h2>9. K9LA-Analyse: Zyklus 25 &amp; Geomagnetische Störtage</h2><a href="#top">&uarr; Nach oben</a></div>'
    + _info_details_html(
        'Gegenüberstellung von geglättetem Solar Flux (13-Monats-Mittel, linke Achse) und der monatlichen Anzahl geomagnetisch gestörter Tage (<code>Ap &ge; 15</code>, rechte Achse) im Verlauf von Sonnenzyklus 25.',
        'F10.7-Reihe von Zyklus 25 (GFZ / Wettzell) und tägliche Ap-Werte ab Dezember 2019 aus <code>gfz_since_1932.txt</code> (GFZ Potsdam).',
        'Pro Kalendermonat wird gezählt, an wie vielen Tagen <code>Ap &ge; 15</code> auftrat, und zusammen mit dem 13-Monats-Mittel von F10.7 aufgetragen (macht u. a. koronale Hochgeschwindigkeitsströme in der abklingenden Zyklusphase sichtbar).',
        'ToDo : Erklärungen'
    ) +
    '<img src="k9la_zyklus_stoerungen.png" alt="K9LA Zyklus 25 und Störtage"></div>',
    '<footer>Quellen: BKG Geodätisches Observatorium Wettzell (WESIS F10.7), GFZ Potsdam, DRAO Ottawa/Penticton &amp; SILSO, NOAA SWPC (GOES Röntgenfluss &amp; DSCOVR Sonnenwind L1), Ionosonden via KC2G (Juliusruh JR055 / IAP Kühlungsborn, Dourbes DB049 u. a.; GIRO / INGV / WWROF), WSPR Live (db1.wspr.live) sowie Natural Earth / schematische Kartenumrisse &bull; Zyklusvergleich nach K9LA &bull; Skript- &amp; Diagramm-Entwicklung sowie ionosphärische Einordnung unterstützt durch Gemini (KI)</footer>',
    '</body></html>'
]

with open("index.html", "w", encoding="utf-8") as f:
    f.write("\n".join(html_teile))

print("Alle Diagramme, Inhaltsverzeichnis und index.html wurden erfolgreich erstellt!")
