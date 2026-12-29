/* ==========================================================================
   GPS Guardian AI — Interactive HUD Client (Step 3 API Integration)
   Connects the Step 2 dark navy HUD shell directly to web_server.py.
   NOTE: Built-in telemetry is SIMULATED only. Anomaly Risk Score (0-100)
   is NOT a calibrated probability or detection accuracy.
   ========================================================================== */

(function () {
  "use strict";

  const DEFAULT_THRESHOLDS = {
    max_step_distance_m: 100.0,
    max_gps_speed_mps: 60.0,
    max_calculated_accel_mps2: 15.0,
    max_speed_mismatch_mps: 6.0,
    max_rolling_speed_diff_mps: 4.5,
    max_bearing_heading_diff_deg: 25.0,
    max_yaw_rate_mismatch_dps: 4.5,
    max_accel_x_mismatch_mps2: 1.4,
    max_lateral_accel_mismatch_mps2: 2.0,
  };

  const state = {
    activeView: "dashboard",
    scenario: "teleportation",
    numPoints: 150,
    seed: 42,
    thresholds: { ...DEFAULT_THRESHOLDS },
    showBaseline: true,
    alertFilter: "all",
    data: null,
    summaryData: null,
    summaryLoading: false,
    dashboardMap: null,
    dashboardLayer: null,
    liveMap: null,
    liveLayer: null,
  };

  const RISK_COLORS = {
    LOW: "#22C55E",
    MEDIUM: "#F59E0B",
    HIGH: "#EF4444",
    UNSCORED: "#94A3B8",
  };

  const ESRI_SATELLITE_URL =
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}";

  function el(id) {
    return document.getElementById(id);
  }

  function escapeHtml(text) {
    return String(text ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function showError(message) {
    const banner = el("globalErrorBanner");
    if (!banner) return;
    banner.textContent = message;
    banner.classList.remove("hidden");
  }

  function clearError() {
    const banner = el("globalErrorBanner");
    if (!banner) return;
    banner.textContent = "";
    banner.classList.add("hidden");
  }

  function formatCoord(lat, lon) {
    const ns = lat >= 0 ? "N" : "S";
    const ew = lon >= 0 ? "E" : "W";
    return `${Math.abs(lat).toFixed(4)}° ${ns},<br />${Math.abs(lon).toFixed(4)}° ${ew}`;
  }

  function formatTimestampParts(isoStr) {
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) {
      return { date: String(isoStr || "--"), time: "--:--:--", shortTime: "--:--" };
    }
    const date = d.toLocaleDateString("en-US", {
      month: "short",
      day: "2-digit",
      year: "numeric",
      timeZone: "UTC",
    });
    const hh = String(d.getUTCHours()).padStart(2, "0");
    const mm = String(d.getUTCMinutes()).padStart(2, "0");
    const ss = String(d.getUTCSeconds()).padStart(2, "0");
    return { date, time: `${hh}:${mm}:${ss}`, shortTime: `${hh}:${mm}` };
  }

  function riskChip(level) {
    const lv = String(level || "UNSCORED").toUpperCase();
    const cls =
      lv === "HIGH"
        ? "chip-high"
        : lv === "MEDIUM"
          ? "chip-medium"
          : lv === "LOW"
            ? "chip-low"
            : "chip-unscored";
    return `<span class="chip ${cls}">${escapeHtml(lv)}</span>`;
  }

  function boolChip(value, trueText, falseText, naText) {
    if (value === null || value === undefined) {
      return `<span class="chip chip-unscored">${escapeHtml(naText || "UNSCORED")}</span>`;
    }
    return value
      ? `<span class="chip chip-high">${escapeHtml(trueText)}</span>`
      : `<span class="chip chip-low">${escapeHtml(falseText)}</span>`;
  }

  function buildSparklinePath(values, width, height) {
    if (!values || values.length === 0) return "";
    const min = Math.min(...values);
    const max = Math.max(...values);
    const span = max - min || 1;
    const pad = 3;
    return values
      .map((val, idx) => {
        const x =
          values.length === 1 ? width / 2 : pad + (idx / (values.length - 1)) * (width - pad * 2);
        const y = height - pad - ((val - min) / span) * (height - pad * 2);
        return `${idx === 0 ? "M" : "L"} ${x.toFixed(1)} ${y.toFixed(1)}`;
      })
      .join(" ");
  }

  // ==================== VIEW NAVIGATION ====================

  function switchView(viewName) {
    state.activeView = viewName;
    document.querySelectorAll(".nav-item").forEach((link) => {
      link.classList.toggle("active", link.dataset.page === viewName);
    });
    document.querySelectorAll(".view-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.dataset.view === viewName);
    });

    if (viewName === "dashboard" && state.dashboardMap) {
      setTimeout(() => {
        state.dashboardMap.invalidateSize(true);
        if (state.data) renderLeafletMap("dashboard");
      }, 80);
    }
    if (viewName === "live-map" && state.data) {
      setTimeout(() => {
        renderLeafletMap("live");
        if (state.liveMap) {
          state.liveMap.invalidateSize(true);
          renderLeafletMap("live");
        }
      }, 80);
    }
    if (viewName === "analytics" && !state.summaryData) {
      loadScenarioSummary();
    }
  }

  // ==================== API CALLS ====================

  async function loadDashboardData(useSimulatePost = false) {
    clearError();
    try {
      let resp;
      if (useSimulatePost) {
        resp = await fetch("/api/simulate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            scenario: state.scenario,
            num_points: state.numPoints,
            seed: state.seed,
            thresholds: state.thresholds,
          }),
        });
      } else {
        const qs = new URLSearchParams({
          scenario: state.scenario,
          num_points: String(state.numPoints),
          seed: String(state.seed),
        });
        resp = await fetch(`/api/dashboard?${qs.toString()}`);
      }

      const payload = await resp.json();
      if (!resp.ok) {
        throw new Error(payload.error || `API request failed (${resp.status})`);
      }
      state.data = payload;
      syncThresholdInputs(payload.thresholds || DEFAULT_THRESHOLDS);
      renderAll();
      if (!state.summaryData && !state.summaryLoading) {
        loadScenarioSummary();
      }
    } catch (err) {
      showError(`Failed to load telemetry from backend API: ${err.message}`);
    }
  }

  async function uploadCsvFile(file) {
    if (!file) return;
    clearError();
    try {
      const formData = new FormData();
      formData.append("file", file);
      const resp = await fetch("/api/upload", { method: "POST", body: formData });
      const payload = await resp.json();
      if (!resp.ok) {
        throw new Error(payload.error || `CSV upload failed (${resp.status})`);
      }
      state.data = payload;
      renderAll();
    } catch (err) {
      showError(`CSV validation error: ${err.message}`);
    }
  }

  function setAnalyticsTablesMessage(message) {
    const tables = [
      { sel: "#overallMetricsTable tbody", cols: 7 },
      { sel: "#overallCmTable tbody", cols: 5 },
      { sel: "#scenarioMetricsTable tbody", cols: 12 },
    ];
    tables.forEach(({ sel, cols }) => {
      const tbody = document.querySelector(sel);
      if (tbody) {
        tbody.innerHTML = `<tr><td colspan="${cols}" style="text-align:center;color:#94A3B8;padding:16px;">${escapeHtml(message)}</td></tr>`;
      }
    });
  }

  async function loadScenarioSummary() {
    if (state.summaryLoading) return;
    state.summaryLoading = true;
    clearError();
    setAnalyticsTablesMessage("Loading synthetic evaluation metrics across all 4 scenarios...");
    try {
      const qs = new URLSearchParams({
        num_points: String(state.numPoints),
        seed: String(state.seed),
      });
      const resp = await fetch(`/api/scenarios/summary?${qs.toString()}`);
      const payload = await resp.json();
      if (!resp.ok) {
        throw new Error(payload.error || `Analytics request failed (${resp.status})`);
      }
      state.summaryData = payload;
      renderAnalyticsTables();
    } catch (err) {
      const msg = `Failed to load analytics summary: ${err.message}`;
      showError(msg);
      setAnalyticsTablesMessage(msg);
    } finally {
      state.summaryLoading = false;
    }
  }

  function triggerCsvExport(kind) {
    const qs = new URLSearchParams({
      scenario: state.data?.meta?.scenario === "uploaded" ? state.scenario : state.scenario,
      num_points: String(state.numPoints),
      seed: String(state.seed),
      kind,
    });
    window.location.href = `/api/export/csv?${qs.toString()}`;
  }

  // ==================== HEADER & DASHBOARD RENDERING ====================

  function renderHeader(data) {
    const { meta, kpis } = data;
    el("headerSystemStatus").textContent = meta.system_status || "System Online";
    el("headerMonitoringMode").textContent = meta.monitoring_mode || "Simulated Monitoring";

    const ts = formatTimestampParts(kpis.timestamp);
    el("headerDate").textContent = ts.date;
    el("headerTime").textContent = ts.time;

    const pill = el("dataSourceBadge");
    if (pill) {
      const isSim = Boolean(meta.is_simulated);
      pill.textContent = isSim ? `SIMULATED · ${meta.scenario_label}` : `UPLOADED · ${meta.source_name}`;
      pill.classList.toggle("uploaded", !isSim);
    }

    const badge = el("sidebarAlertBadge");
    if (badge) {
      badge.textContent = String(kpis.alert_count);
    }
  }

  function renderDashboardKpis(data) {
    const { kpis } = data;
    el("kpiLocation").innerHTML = formatCoord(kpis.latitude, kpis.longitude);
    el("kpiSpeed").textContent = `${kpis.speed_kmh} km/h`;

    const gpsCard = el("kpiGpsStatusCard");
    const gpsVal = el("kpiGpsStatus");
    gpsVal.textContent = kpis.gps_status;
    gpsCard.classList.remove("kpi-green", "kpi-red", "kpi-amber");
    gpsVal.classList.remove("status-green", "status-red", "status-amber");
    if (kpis.gps_status === "Spoofed") {
      gpsCard.classList.add("kpi-red");
      gpsVal.classList.add("status-red");
    } else if (kpis.gps_status === "Warning") {
      gpsCard.classList.add("kpi-amber");
      gpsVal.classList.add("status-amber");
    } else {
      gpsCard.classList.add("kpi-green");
      gpsVal.classList.add("status-green");
    }

    el("kpiAiMonitor").textContent = kpis.ai_monitor_status || "Active";
  }

  function renderThreatBanner(data) {
    const { threat_banner } = data;
    const card = el("threatAlertCard");
    card.classList.toggle("nominal", !threat_banner.active);
    el("threatHeadline").textContent = threat_banner.headline;
    el("threatSummary").textContent = threat_banner.summary;
  }

  function renderSensors(data) {
    const { sensors } = data;
    el("sensorAccel").textContent = `${sensors.accelerometer_g.toFixed(2)} g`;
    el("sensorGyro").textContent = `${sensors.gyroscope_rad_s.toFixed(2)} rad/s`;
    el("sensorCompass").textContent = `${sensors.compass_deg.toFixed(1)}°`;

    const sparkPaths = document.querySelectorAll(".sensor-metric-col .sparkline-svg path");
    if (sparkPaths.length >= 3) {
      sparkPaths[0].setAttribute("d", buildSparklinePath(sensors.sparklines.accelerometer_g, 110, 26));
      sparkPaths[1].setAttribute("d", buildSparklinePath(sensors.sparklines.gyroscope_rad_s, 110, 26));
      sparkPaths[2].setAttribute("d", buildSparklinePath(sensors.sparklines.compass_deg, 110, 26));
    }
  }

  function renderGauge(data) {
    const { kpis } = data;
    const score = Math.max(0, Math.min(100, Number(kpis.anomaly_risk_score || 0)));
    const arcLen = 245.0; // 260-deg arc at r=54
    const fillLen = (score / 100) * arcLen;

    const arc = el("gaugeProgressArc");
    if (arc) {
      arc.setAttribute("stroke-dasharray", `${fillLen.toFixed(1)} 340`);
      const stroke =
        kpis.anomaly_risk_level === "High Risk"
          ? "#EF4444"
          : kpis.anomaly_risk_level === "Medium Risk"
            ? "#F59E0B"
            : "#22C55E";
      arc.setAttribute("stroke", stroke);
      arc.style.filter = `drop-shadow(0 0 8px ${stroke}aa)`;
    }

    el("gaugeValue").textContent = String(Math.round(score));
    const lbl = el("gaugeRiskLabel");
    lbl.textContent = kpis.anomaly_risk_level;
    lbl.classList.remove("risk-high", "risk-medium", "risk-low");
    if (kpis.anomaly_risk_level === "High Risk") lbl.classList.add("risk-high");
    else if (kpis.anomaly_risk_level === "Medium Risk") lbl.classList.add("risk-medium");
    else lbl.classList.add("risk-low");
  }

  function renderRecentActivity(data) {
    const list = el("recentActivityList");
    if (!list) return;
    const items = data.recent_activity || [];
    list.innerHTML = items
      .slice(-4)
      .map((item) => {
        const iconCls =
          item.status === "threat"
            ? "act-red"
            : item.status === "warning"
              ? "act-amber"
              : item.status === "unscored"
                ? "act-amber"
                : "act-green";
        const symbol = item.status === "normal" ? "✓" : item.status === "unscored" ? "–" : "!";
        const t = formatTimestampParts(item.timestamp).shortTime;
        return `
          <li class="activity-row">
            <span class="activity-icon ${iconCls}" aria-hidden="true">${symbol}</span>
            <span class="activity-time">${escapeHtml(t)}</span>
            <span class="activity-msg" title="${escapeHtml(item.message)}">${escapeHtml(item.message)}</span>
          </li>
        `;
      })
      .join("");
  }

  function renderMovementSvg(data) {
    const svg = el("movementSvg");
    if (!svg) return;
    const mv = data.movement_analysis;
    const n = mv.timestamps.length;
    if (n < 2) {
      svg.innerHTML = "";
      return;
    }

    const W = 500;
    const H = 150;
    const x0 = 40;
    const x1 = 486;
    const yTop = 22;
    const yBot = 115;

    const speeds = mv.speed_kmh;
    const accels = mv.acceleration_mps2;
    const maxSpeed = Math.max(75, ...speeds);
    const maxAccel = Math.max(10, ...accels);
    // Plot capped acceleration on visual scale so normal waves remain legible alongside spikes
    const cappedAccelMax = Math.min(maxAccel, 45);

    const xAt = (i) => x0 + (i / (n - 1)) * (x1 - x0);
    const ySpeed = (v) => yBot - (Math.min(v, maxSpeed) / maxSpeed) * (yBot - yTop);
    const yAccel = (v) => yBot - (Math.min(v, cappedAccelMax) / cappedAccelMax) * (yBot - yTop);

    const speedLine = speeds
      .map((v, i) => `${i === 0 ? "M" : "L"} ${xAt(i).toFixed(1)} ${ySpeed(v).toFixed(1)}`)
      .join(" ");
    const speedArea = `${speedLine} L ${x1} ${yBot} L ${x0} ${yBot} Z`;

    const accelLine = accels
      .map((v, i) => `${i === 0 ? "M" : "L"} ${xAt(i).toFixed(1)} ${yAccel(v).toFixed(1)}`)
      .join(" ");
    const accelArea = `${accelLine} L ${x1} ${yBot} L ${x0} ${yBot} Z`;

    // Highlight peak anomaly row if present
    let spikeMarkup = "";
    let peakIdx = -1;
    let peakVal = -1;
    for (let i = 0; i < n; i++) {
      if (mv.is_scored[i] && (mv.risk_level[i] === "HIGH" || mv.risk_level[i] === "MEDIUM")) {
        const s = (mv.rule_risk_score[i] || 0) + (mv.ml_anomaly_score[i] || 0);
        if (s > peakVal) {
          peakVal = s;
          peakIdx = i;
        }
      }
    }
    if (peakIdx >= 0) {
      const px = xAt(peakIdx).toFixed(1);
      const py = yTop + 4;
      spikeMarkup = `
        <line x1="${px}" y1="${py}" x2="${px}" y2="${yBot}" stroke="rgba(239,68,68,0.65)" stroke-width="1.5" stroke-dasharray="3 3" />
        <circle cx="${px}" cy="${py}" r="4.2" fill="#FCA5A5" stroke="#EF4444" stroke-width="2" />
      `;
    }

    const tickIndices = [0, Math.floor(n * 0.25), Math.floor(n * 0.5), Math.floor(n * 0.75), n - 1];
    const xTicks = tickIndices
      .map((i) => {
        const lbl = formatTimestampParts(mv.timestamps[i]).shortTime;
        return `<text x="${xAt(i).toFixed(1)}" y="138" text-anchor="middle">${escapeHtml(lbl)}</text>`;
      })
      .join("");

    const yTicks = [0, 0.33, 0.66, 1]
      .map((frac) => {
        const val = Math.round(frac * maxSpeed);
        const y = (yBot - frac * (yBot - yTop)).toFixed(1);
        return `
          <line x1="${x0}" y1="${y}" x2="${x1}" y2="${y}" stroke="rgba(148,163,184,0.14)" stroke-width="1" />
          <text x="8" y="${(Number(y) + 4).toFixed(1)}">${val}</text>
        `;
      })
      .join("");

    svg.innerHTML = `
      <defs>
        <linearGradient id="speedFillLive" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="rgba(0, 212, 255, 0.32)" />
          <stop offset="100%" stop-color="rgba(0, 212, 255, 0)" />
        </linearGradient>
        <linearGradient id="accelFillLive" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="rgba(168, 85, 247, 0.28)" />
          <stop offset="100%" stop-color="rgba(168, 85, 247, 0)" />
        </linearGradient>
      </defs>
      <g fill="#7C92B2" font-size="10" font-family="Inter, sans-serif">
        ${yTicks}
        ${xTicks}
      </g>
      <path d="${speedArea}" fill="url(#speedFillLive)" />
      <path d="${speedLine}" fill="none" stroke="#00D4FF" stroke-width="2.2" />
      <path d="${accelArea}" fill="url(#accelFillLive)" />
      <path d="${accelLine}" fill="none" stroke="#A855F7" stroke-width="2.0" />
      ${spikeMarkup}
    `;
  }

  // ==================== INTERACTIVE LEAFLET SATELLITE MAP ====================

  function ensureLeafletLayer(containerId, target) {
    if (typeof window.L === "undefined") {
      return null;
    }
    if (target === "dashboard") {
      if (!state.dashboardMap) {
        const container = el(containerId);
        // Remove static placeholder preview once Leaflet loads
        const preview = container.querySelector(".satellite-preview-backdrop");
        if (preview) preview.remove();
        const mount = document.createElement("div");
        mount.className = "leaflet-dashboard-layer";
        container.prepend(mount);
        state.dashboardMap = L.map(mount, {
          zoomControl: false,
          attributionControl: false,
        }).setView([37.7749, -122.4194], 13);
        L.tileLayer(ESRI_SATELLITE_URL, { maxZoom: 19 }).addTo(state.dashboardMap);
        state.dashboardLayer = L.layerGroup().addTo(state.dashboardMap);
      }
      return { map: state.dashboardMap, layer: state.dashboardLayer };
    } else {
      if (!state.liveMap) {
        state.liveMap = L.map(containerId, {
          zoomControl: true,
          attributionControl: true,
        }).setView([37.7749, -122.4194], 13);
        L.tileLayer(ESRI_SATELLITE_URL, {
          maxZoom: 19,
          attribution: "Tiles &copy; Esri World Imagery",
        }).addTo(state.liveMap);
        state.liveLayer = L.layerGroup().addTo(state.liveMap);
      }
      return { map: state.liveMap, layer: state.liveLayer };
    }
  }

  function renderLeafletMap(target) {
    if (!state.data) return;
    const containerId = target === "dashboard" ? "dashboardMap" : "liveLeafletMap";
    const handles = ensureLeafletLayer(containerId, target);
    if (!handles) return;

    const { map, layer } = handles;
    layer.clearLayers();

    const { map: mapData, meta } = state.data;
    const boundsPoints = [];

    if (state.showBaseline && mapData.baseline_route && mapData.baseline_route.length > 1) {
      L.polyline(mapData.baseline_route, {
        color: "#22C55E",
        weight: 3,
        opacity: 0.85,
        dashArray: "6, 6",
      })
        .bindTooltip("Normal Baseline Route (Same Seed)")
        .addTo(layer);
      boundsPoints.push(...mapData.baseline_route);
    }

    if (mapData.reported_route && mapData.reported_route.length > 1) {
      L.polyline(mapData.reported_route, {
        color: "#00D4FF",
        weight: 4,
        opacity: 0.9,
      })
        .bindTooltip(`Reported Trajectory (${meta.data_source})`)
        .addTo(layer);
      boundsPoints.push(...mapData.reported_route);
    }

    // Plot individual telemetry markers colored by risk level
    const step = target === "dashboard" && mapData.points.length > 80 ? 2 : 1;
    mapData.points.forEach((pt, idx) => {
      const isAlert = pt.risk_level === "HIGH" || pt.risk_level === "MEDIUM";
      if (!isAlert && idx % step !== 0 && idx !== mapData.points.length - 1) return;
      const color = RISK_COLORS[pt.risk_level] || "#94A3B8";
      const popupHtml = `
        <div style="font-size:12px;min-width:200px;">
          <div style="color:#00D4FF;font-weight:700;margin-bottom:4px;">${escapeHtml(meta.data_source)} · ${escapeHtml(pt.risk_level)}</div>
          <div><b>Time:</b> ${escapeHtml(pt.timestamp)}</div>
          <div><b>Lat/Lon:</b> ${pt.latitude.toFixed(5)}, ${pt.longitude.toFixed(5)}</div>
          <div><b>Speed:</b> ${pt.speed_kmh.toFixed(1)} km/h</div>
          <div><b>Rule:</b> ${pt.rule_alert === null ? "UNSCORED" : pt.rule_alert ? "ALERT" : "CLEAR"} (${pt.rule_risk_score ?? "—"})</div>
          <div><b>ML:</b> ${pt.ml_anomaly === null ? "UNSCORED" : pt.ml_anomaly ? "ANOMALY" : "NORMAL"} (${pt.ml_anomaly_score ?? "—"})</div>
        </div>
      `;
      L.circleMarker([pt.latitude, pt.longitude], {
        radius: pt.risk_level === "HIGH" ? 6.5 : pt.risk_level === "MEDIUM" ? 5 : 3.5,
        color,
        fillColor: color,
        fillOpacity: 0.9,
        weight: 1.5,
      })
        .bindPopup(popupHtml)
        .addTo(layer);
    });

    // Latest vehicle glowing marker ("You are here")
    if (mapData.points.length > 0) {
      const latest = mapData.points[mapData.points.length - 1];
      const icon = L.divIcon({
        className: "",
        iconSize: [120, 82],
        iconAnchor: [60, 56],
        html: `
          <div class="map-vehicle-marker">
            <div class="you-are-here-tooltip">
              <span class="tooltip-pin-dot"></span>
              <span>You are here</span>
            </div>
            <div class="vehicle-pulse-ring">
              <div class="vehicle-inner-pin">
                <svg viewBox="0 0 28 32" class="pin-white-svg">
                  <path d="M14 2 C7.9 2 3 6.9 3 13 C3 20.5 14 30 14 30 C14 30 25 20.5 25 13 C25 6.9 20.1 2 14 2 Z"
                        fill="#38BDF8" stroke="#E0F2FE" stroke-width="1.6" />
                  <circle cx="14" cy="12.5" r="4" fill="#041226" />
                </svg>
              </div>
            </div>
          </div>
        `,
      });
      L.marker([latest.latitude, latest.longitude], { icon }).addTo(layer);
    }

    if (boundsPoints.length > 1) {
      map.invalidateSize(false);
      map.fitBounds(boundsPoints, { padding: [26, 26] });
    } else if (mapData.center) {
      map.invalidateSize(false);
      map.setView(mapData.center, 14);
    }
  }

  // ==================== SECONDARY VIEWS RENDERING ====================

  function renderLiveMapView(data) {
    const { meta, kpis, map: mapData } = data;
    el("liveMapSourceSubtitle").textContent =
      `Source: ${meta.data_source} (${meta.scenario_label}) · Esri World Imagery · ${kpis.total_rows} points`;

    const badges = el("liveMapBadges");
    badges.innerHTML = [
      `<span class="chip chip-cyan">${escapeHtml(meta.data_source)}</span>`,
      meta.used_gps_only_model ? `<span class="chip chip-medium">GPS-Only ML Mode</span>` : "",
      `<span class="chip chip-high">HIGH: ${kpis.high_risk_count}</span>`,
      `<span class="chip chip-medium">MED: ${kpis.medium_risk_count}</span>`,
      `<span class="chip chip-unscored">UNSCORED: ${kpis.unscored_rows}</span>`,
    ].join("");

    document.querySelectorAll("#liveScenarioPills .pill-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.scenario === state.scenario);
    });

    const tbody = document.querySelector("#liveReadingsTable tbody");
    const rows = mapData.points.slice(-30).reverse();
    tbody.innerHTML = rows
      .map(
        (pt) => `
        <tr>
          <td>${pt.index}</td>
          <td>${escapeHtml(pt.timestamp)}</td>
          <td>${pt.latitude.toFixed(5)}</td>
          <td>${pt.longitude.toFixed(5)}</td>
          <td>${pt.speed_kmh.toFixed(1)}</td>
          <td>${boolChip(pt.rule_alert, "ALERT", "CLEAR", "UNSCORED")}</td>
          <td>${pt.rule_risk_score ?? "—"}</td>
          <td>${boolChip(pt.ml_anomaly, "ANOMALY", "NORMAL", "UNSCORED")}</td>
          <td>${pt.ml_anomaly_score ?? "—"}</td>
          <td>${riskChip(pt.risk_level)}</td>
          <td>${escapeHtml(pt.combined_reasons)}</td>
        </tr>
      `
      )
      .join("");

    if (state.activeView === "live-map") {
      renderLeafletMap("live");
    }
  }

  function renderAlertsView(data) {
    const { kpis, alerts } = data;
    el("alertsRuleCount").textContent = String(kpis.rule_alert_count);
    el("alertsMlCount").textContent = String(kpis.ml_anomaly_count);
    el("alertsHighCount").textContent = String(kpis.high_risk_count);
    el("alertsUnscoredCount").textContent = String(kpis.unscored_rows);

    let filtered = alerts;
    if (state.alertFilter === "rule") filtered = alerts.filter((a) => a.rule_alert === true);
    else if (state.alertFilter === "ml") filtered = alerts.filter((a) => a.ml_anomaly === true);
    else if (state.alertFilter === "high") filtered = alerts.filter((a) => a.risk_level === "HIGH");

    const tbody = document.querySelector("#alertsTable tbody");
    if (filtered.length === 0) {
      tbody.innerHTML = `<tr><td colspan="8" style="text-align:center;color:#94A3B8;padding:18px;">No alerts match the selected filter.</td></tr>`;
      return;
    }
    tbody.innerHTML = filtered
      .map(
        (a) => `
        <tr>
          <td>${escapeHtml(a.timestamp)}</td>
          <td>${riskChip(a.risk_level)}</td>
          <td>${boolChip(a.rule_alert, "ALERT", "CLEAR", "UNSCORED")}</td>
          <td>${a.rule_risk_score ?? "—"}</td>
          <td>${escapeHtml(a.rule_reasons)}</td>
          <td>${boolChip(a.ml_anomaly, "ANOMALY", "NORMAL", "UNSCORED")}</td>
          <td>${a.ml_anomaly_score ?? "—"}</td>
          <td>${escapeHtml(a.combined_reasons)}</td>
        </tr>
      `
      )
      .join("");
  }

  function renderHistoryView(data) {
    const { meta, map: mapData } = data;
    el("historyMetaLabel").textContent =
      `${meta.data_source} · ${meta.scenario_label} · ${meta.num_points} rows`;
    const tbody = document.querySelector("#historyTable tbody");
    tbody.innerHTML = mapData.points
      .map(
        (pt) => `
        <tr>
          <td>${pt.index}</td>
          <td>${escapeHtml(pt.timestamp)}</td>
          <td>${pt.latitude.toFixed(5)}</td>
          <td>${pt.longitude.toFixed(5)}</td>
          <td>${pt.altitude.toFixed(1)}</td>
          <td>${pt.speed_mps.toFixed(2)}</td>
          <td>${pt.heading.toFixed(1)}°</td>
          <td>${pt.distance_m.toFixed(1)}</td>
          <td>${pt.is_scored ? "Yes" : "No"}</td>
          <td>${boolChip(pt.rule_alert, "ALERT", "CLEAR", "UNSCORED")}</td>
          <td>${pt.ml_prediction}</td>
          <td>${pt.ml_anomaly_score ?? "—"}</td>
          <td>${riskChip(pt.risk_level)}</td>
        </tr>
      `
      )
      .join("");
  }

  function renderAnalyticsScoresChart(data) {
    const svg = el("analyticsScoresSvg");
    if (!svg) return;
    const mv = data.movement_analysis;
    const n = mv.timestamps.length;
    if (n < 2) {
      svg.innerHTML = "";
      return;
    }
    const x0 = 42;
    const x1 = 786;
    const yTop = 18;
    const yBot = 172;
    const xAt = (i) => x0 + (i / (n - 1)) * (x1 - x0);
    const yAt = (v) => yBot - (Math.max(0, Math.min(100, v)) / 100) * (yBot - yTop);

    const buildLine = (arr) => {
      const segs = [];
      let started = false;
      for (let i = 0; i < arr.length; i++) {
        if (arr[i] === null || arr[i] === undefined) {
          started = false;
          continue;
        }
        segs.push(`${started ? "L" : "M"} ${xAt(i).toFixed(1)} ${yAt(arr[i]).toFixed(1)}`);
        started = true;
      }
      return segs.join(" ");
    };

    const y50 = yAt(50).toFixed(1);
    svg.innerHTML = `
      <g stroke="rgba(148,163,184,0.16)" stroke-width="1">
        <line x1="${x0}" y1="${yTop}" x2="${x1}" y2="${yTop}" />
        <line x1="${x0}" y1="${y50}" x2="${x1}" y2="${y50}" stroke="rgba(245,158,11,0.55)" stroke-dasharray="4 4" />
        <line x1="${x0}" y1="${yBot}" x2="${x1}" y2="${yBot}" />
      </g>
      <g fill="#94A3B8" font-size="11" font-family="Inter, sans-serif">
        <text x="6" y="${yTop + 4}">100</text>
        <text x="12" y="${Number(y50) + 4}">50</text>
        <text x="18" y="${yBot + 4}">0</text>
        <text x="54" y="14" fill="#00D4FF">— Rule Risk Score (0–100)</text>
        <text x="235" y="14" fill="#A855F7">— Isolation Forest Anomaly Score (0–100)</text>
      </g>
      <path d="${buildLine(mv.rule_risk_score)}" fill="none" stroke="#00D4FF" stroke-width="2.2" />
      <path d="${buildLine(mv.ml_anomaly_score)}" fill="none" stroke="#A855F7" stroke-width="2.2" />
    `;
  }

  function fmtPct(value) {
    if (value === null || value === undefined || value === "") return "N/A";
    const num = Number(value);
    return Number.isFinite(num) ? `${(num * 100).toFixed(2)}%` : "N/A";
  }

  function renderAnalyticsTables() {
    if (!state.summaryData) return;
    const { overall_metrics = [], overall_confusion_matrices = [], scenario_metrics = [] } =
      state.summaryData;

    const overallTbody = document.querySelector("#overallMetricsTable tbody");
    if (overallTbody) {
      overallTbody.innerHTML = overall_metrics.length
        ? overall_metrics
            .map(
              (m) => `
        <tr>
          <td>${escapeHtml(m.detector)}</td>
          <td>${m.evaluated_rows}</td>
          <td>${m.unscored_rows}</td>
          <td>${fmtPct(m.accuracy)}</td>
          <td>${fmtPct(m.precision)}</td>
          <td>${fmtPct(m.recall)}</td>
          <td>${fmtPct(m.f1_score)}</td>
        </tr>
      `
            )
            .join("")
        : `<tr><td colspan="7" style="text-align:center;color:#94A3B8;padding:16px;">No overall metrics returned.</td></tr>`;
    }

    const cmTbody = document.querySelector("#overallCmTable tbody");
    if (cmTbody) {
      cmTbody.innerHTML = overall_confusion_matrices.length
        ? overall_confusion_matrices
            .map(
              (c) => `
        <tr>
          <td>${escapeHtml(c.detector)}</td>
          <td>${c.tn}</td>
          <td>${c.fp}</td>
          <td>${c.fn}</td>
          <td>${c.tp}</td>
        </tr>
      `
            )
            .join("")
        : `<tr><td colspan="5" style="text-align:center;color:#94A3B8;padding:16px;">No confusion matrix data returned.</td></tr>`;
    }

    const scenTbody = document.querySelector("#scenarioMetricsTable tbody");
    if (scenTbody) {
      scenTbody.innerHTML = scenario_metrics.length
        ? scenario_metrics
            .map(
              (m) => `
        <tr>
          <td>${escapeHtml(m.scenario)}</td>
          <td>${escapeHtml(m.detector)}</td>
          <td>${m.evaluated_rows}</td>
          <td>${m.unscored_rows}</td>
          <td>${fmtPct(m.accuracy)}</td>
          <td>${fmtPct(m.precision)}</td>
          <td>${fmtPct(m.recall)}</td>
          <td>${fmtPct(m.f1_score)}</td>
          <td>${m.tn}</td>
          <td>${m.fp}</td>
          <td>${m.fn}</td>
          <td>${m.tp}</td>
        </tr>
      `
            )
            .join("")
        : `<tr><td colspan="12" style="text-align:center;color:#94A3B8;padding:16px;">No scenario metrics returned.</td></tr>`;
    }
  }

  function syncThresholdInputs(thr) {
    el("thrStepDist").value = thr.max_step_distance_m;
    el("thrMaxSpeed").value = thr.max_gps_speed_mps;
    el("thrMaxAccel").value = thr.max_calculated_accel_mps2;
    el("thrSpeedMismatch").value = thr.max_speed_mismatch_mps;
    el("thrRollingDrift").value = thr.max_rolling_speed_diff_mps;
    el("thrBearingDiff").value = thr.max_bearing_heading_diff_deg;
    el("thrYawMismatch").value = thr.max_yaw_rate_mismatch_dps;
    el("thrAccelXMismatch").value = thr.max_accel_x_mismatch_mps2;
    el("thrLatAccelMismatch").value = thr.max_lateral_accel_mismatch_mps2;
  }

  function readThresholdInputs() {
    return {
      max_step_distance_m: Number(el("thrStepDist").value),
      max_gps_speed_mps: Number(el("thrMaxSpeed").value),
      max_calculated_accel_mps2: Number(el("thrMaxAccel").value),
      max_speed_mismatch_mps: Number(el("thrSpeedMismatch").value),
      max_rolling_speed_diff_mps: Number(el("thrRollingDrift").value),
      max_bearing_heading_diff_deg: Number(el("thrBearingDiff").value),
      max_yaw_rate_mismatch_dps: Number(el("thrYawMismatch").value),
      max_accel_x_mismatch_mps2: Number(el("thrAccelXMismatch").value),
      max_lateral_accel_mismatch_mps2: Number(el("thrLatAccelMismatch").value),
    };
  }

  function renderSettingsSummary(data) {
    const { kpis, meta } = data;
    el("settingsImpactSummary").textContent =
      `Active scenario: ${meta.scenario_label} (${meta.data_source}) · Rule alerts: ${kpis.rule_alert_count} · Isolation Forest anomalies: ${kpis.ml_anomaly_count} · Combined HIGH risk: ${kpis.high_risk_count} · Anomaly Risk Score: ${kpis.anomaly_risk_score}/100 (${kpis.anomaly_risk_level}).`;
  }

  function renderAbout(data) {
    const info = data.model_info || {};
    el("aboutModelMeta").innerHTML = `
      <div class="meta-stat"><div class="label">Model Type</div><div class="val">${escapeHtml(info.model_type || "IsolationForest")}</div></div>
      <div class="meta-stat"><div class="label">Contamination</div><div class="val">${((info.contamination || 0.02) * 100).toFixed(1)}%</div></div>
      <div class="meta-stat"><div class="label">Random State</div><div class="val">${info.random_state ?? 42}</div></div>
      <div class="meta-stat"><div class="label">ML Features</div><div class="val">${(info.feature_columns || []).length}</div></div>
    `;
    el("aboutFeatureChips").innerHTML = (info.feature_columns || [])
      .map((f) => `<span class="chip chip-cyan">${escapeHtml(f)}</span>`)
      .join("");
  }

  function renderAll() {
    if (!state.data) return;
    renderHeader(state.data);
    renderDashboardKpis(state.data);
    renderThreatBanner(state.data);
    renderSensors(state.data);
    renderMovementSvg(state.data);
    renderGauge(state.data);
    renderRecentActivity(state.data);
    renderLeafletMap("dashboard");
    renderLiveMapView(state.data);
    renderAlertsView(state.data);
    renderHistoryView(state.data);
    renderAnalyticsScoresChart(state.data);
    renderSettingsSummary(state.data);
    renderAbout(state.data);
  }

  // ==================== EVENT BINDINGS ====================

  function bindEvents() {
    document.querySelectorAll(".nav-item").forEach((link) => {
      link.addEventListener("click", (evt) => {
        evt.preventDefault();
        switchView(link.dataset.page);
      });
    });

    el("viewDetailsBtn")?.addEventListener("click", () => switchView("alerts"));
    el("viewAllActivityLink")?.addEventListener("click", (evt) => {
      evt.preventDefault();
      switchView("alerts");
    });
    el("dashboardMapExpandBtn")?.addEventListener("click", () => switchView("live-map"));
    el("dashboardZoomInBtn")?.addEventListener("click", () => state.dashboardMap?.zoomIn());
    el("dashboardZoomOutBtn")?.addEventListener("click", () => state.dashboardMap?.zoomOut());

    document.querySelectorAll("#liveScenarioPills .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.scenario = btn.dataset.scenario;
        el("histScenarioSelect").value = state.scenario;
        loadDashboardData(true);
      });
    });

    el("showBaselineToggle")?.addEventListener("change", (evt) => {
      state.showBaseline = Boolean(evt.target.checked);
      renderLeafletMap("dashboard");
      renderLeafletMap("live");
    });

    el("csvUploadInput")?.addEventListener("change", (evt) => {
      const file = evt.target.files?.[0];
      if (file) uploadCsvFile(file);
    });

    document.querySelectorAll("#alertFilterPills .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.alertFilter = btn.dataset.filter;
        document.querySelectorAll("#alertFilterPills .pill-btn").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
        if (state.data) renderAlertsView(state.data);
      });
    });

    el("runHistorySimBtn")?.addEventListener("click", () => {
      const nextPoints = Math.max(10, Math.min(500, Number(el("histPointsInput").value) || 150));
      const nextSeed = Number(el("histSeedInput").value) || 42;
      const paramsChanged = nextPoints !== state.numPoints || nextSeed !== state.seed;
      state.scenario = el("histScenarioSelect").value;
      state.numPoints = nextPoints;
      state.seed = nextSeed;
      if (paramsChanged) {
        state.summaryData = null;
      }
      loadDashboardData(true);
    });

    el("exportRawCsvBtn")?.addEventListener("click", () => triggerCsvExport("raw"));
    el("exportDetectedCsvBtn")?.addEventListener("click", () => triggerCsvExport("detected"));
    el("exportLiveDetectedBtn")?.addEventListener("click", () => triggerCsvExport("detected"));
    el("refreshAnalyticsBtn")?.addEventListener("click", () => loadScenarioSummary());

    el("applyThresholdsBtn")?.addEventListener("click", () => {
      state.thresholds = readThresholdInputs();
      loadDashboardData(true);
    });

    el("resetThresholdsBtn")?.addEventListener("click", () => {
      state.thresholds = { ...DEFAULT_THRESHOLDS };
      syncThresholdInputs(state.thresholds);
      loadDashboardData(true);
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    loadDashboardData(false);
  });
})();
