# 3h. TAGESVERLAUF (24H): MUF(3000) VS. GRÖSSTE WSPR-DISTANZ
muf_vs_wspr_dist_html = ""
try:
    df_wspr_dist_24h = pd.DataFrame()
    if os.path.exists("wspr_dl_24h.json") and os.path.getsize("wspr_dl_24h.json") > 10:
        df_wspr_dist_24h = pd.read_json("wspr_dl_24h.json", lines=True)
    else:
        try:
            sql_wspr_dist_24h = """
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
            ORDER BY distance DESC
            LIMIT 10000
            FORMAT JSONEachRow
            """
            wspr_dist_url = f"https://db1.wspr.live/?query={quote(sql_wspr_dist_24h.strip())}"
            df_wspr_dist_24h = pd.read_json(wspr_dist_url, lines=True)
        except Exception as e_wdist:
            print("Hinweis WSPR-Distanz 24h Abfrage:", e_wdist)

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
                "Quellen: Ionosonde Juliusruh (JR055) via KC2G & WSPR Live (db1.wspr.live, Senden aus DL, 1h-Spitzendistanz im gleichen 24h-Fenster)",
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
                    "Juliusruh-MUF-Verlauf (<code>JR055</code>) sowie 24h-WSPR-Distanzen (50–20.000 km, Senden aus DL) aus <code>wspr_dl_24h.json</code> bzw. <code>db1.wspr.live</code>.",
                    "Alle gültigen WSPR-Spots im exakten 24h-Zeitraum der Juliusruh-Daten werden in 1-Stunden-Blöcke gruppiert und auf ihre Maximaldistanz (<code>max_km</code>) ausgewertet."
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
