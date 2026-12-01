// Multi-Game Strategy Arena Spectator UI (Diplomacy · Catan · Liar's Dice · No-Limit Hold'em)

const SVG_NS = "http://www.w3.org/2000/svg";
const POLL_MS = 2500;

const SEAT_PALETTE = ["#38bdf8", "#34d399", "#fbbf24", "#c084fc"];

const DIPLOMACY_COLORS = {
  AUSTRIA: "#ef4444",
  ENGLAND: "#38bdf8",
  FRANCE: "#60a5fa",
  GERMANY: "#94a3b8",
  ITALY: "#34d399",
  RUSSIA: "#c084fc",
  TURKEY: "#fbbf24",
};

const DIPLOMACY_NODES = {
  ENGLAND: { x: 205, y: 125, label: "England" },
  FRANCE: { x: 240, y: 280, label: "France" },
  GERMANY: { x: 440, y: 180, label: "Germany" },
  ITALY: { x: 455, y: 365, label: "Italy" },
  AUSTRIA: { x: 585, y: 265, label: "Austria" },
  RUSSIA: { x: 755, y: 135, label: "Russia" },
  TURKEY: { x: 780, y: 385, label: "Turkey" },
};

const DIPLOMACY_EDGES = [
  ["ENGLAND", "FRANCE"],
  ["ENGLAND", "GERMANY"],
  ["ENGLAND", "RUSSIA"],
  ["FRANCE", "GERMANY"],
  ["FRANCE", "ITALY"],
  ["GERMANY", "AUSTRIA"],
  ["GERMANY", "RUSSIA"],
  ["ITALY", "AUSTRIA"],
  ["ITALY", "TURKEY"],
  ["AUSTRIA", "RUSSIA"],
  ["AUSTRIA", "TURKEY"],
  ["RUSSIA", "TURKEY"],
];

const CATAN_COLORS = {
  red: "#ef4444",
  blue: "#38bdf8",
  white: "#f1f5f9",
  orange: "#fb923c",
};

const CATAN_HEX_STYLE = {
  WOOD: { fill: "#14532d", stroke: "#22c55e", tag: "WOOD" },
  BRICK: { fill: "#7c2d12", stroke: "#f97316", tag: "BRICK" },
  SHEEP: { fill: "#365314", stroke: "#a3e635", tag: "SHEEP" },
  WHEAT: { fill: "#713f12", stroke: "#facc15", tag: "WHEAT" },
  ORE: { fill: "#1e293b", stroke: "#94a3b8", tag: "ORE" },
  DESERT: { fill: "#451a03", stroke: "#d97706", tag: "DESERT" },
};

const CATAN_CORNER_ANGLES = {
  NORTH: -Math.PI / 2,
  NORTHEAST: -Math.PI / 6,
  SOUTHEAST: Math.PI / 6,
  SOUTH: Math.PI / 2,
  SOUTHWEST: (5 * Math.PI) / 6,
  NORTHWEST: (-5 * Math.PI) / 6,
};

function el(tag, className = "", text = null) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== null && text !== undefined) node.textContent = String(text);
  return node;
}

function svgEl(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v !== null && v !== undefined) node.setAttribute(k, String(v));
  }
  if (text !== null && text !== undefined) node.textContent = String(text);
  return node;
}

function gameKeyOf(frame) {
  const sub = String(frame?.subgame || "").toLowerCase();
  const g = String(frame?.game || "").toLowerCase();
  if (sub === "liars_dice" || g === "liars_dice") return "liars_dice";
  if (sub === "holdem" || g === "holdem") return "holdem";
  if (g === "catan") return "catan";
  return "diplomacy";
}

function gameBadgeLabel(key) {
  const labels = {
    diplomacy: "DIPLOMACY",
    catan: "CATAN",
    liars_dice: "LIAR'S DICE",
    holdem: "NO-LIMIT HOLD'EM",
  };
  return labels[key] || String(key).toUpperCase();
}

function seatColor(seat, gameKey) {
  const fid = String(seat?.factionId || "");
  if (gameKey === "diplomacy") {
    const up = fid.toUpperCase();
    if (DIPLOMACY_COLORS[up]) return DIPLOMACY_COLORS[up];
  }
  if (gameKey === "catan") {
    const low = fid.toLowerCase();
    if (CATAN_COLORS[low]) return CATAN_COLORS[low];
  }
  const idx = Number.isFinite(Number(seat?.seat)) ? Number(seat.seat) : 0;
  return SEAT_PALETTE[idx % SEAT_PALETTE.length];
}

function classifyVendor(vendorStr) {
  const v = String(vendorStr || "baseline").trim();
  const low = v.toLowerCase();
  if (low.includes("spark") || low.includes("local") || low.includes("$0")) {
    return { text: v.includes("$0") ? v : `${v} $0`, cls: "local" };
  }
  if (low.includes("xai") || low.includes("cloud") || low.includes("openai") || low.includes("anthropic") || low.includes("gemini")) {
    return { text: `Cloud · ${v}`, cls: "cloud" };
  }
  return { text: v || "baseline", cls: "" };
}

function formatScore(val, gameKey) {
  const n = Number(val ?? 0);
  if (gameKey === "holdem") {
    return (n > 0 ? "+" : "") + n.toLocaleString();
  }
  return n.toLocaleString();
}

function buildSeatColorMap(frame, gameKey) {
  const map = new Map();
  for (const s of frame?.seats || []) {
    const c = seatColor(s, gameKey);
    if (s.factionId) map.set(String(s.factionId), c);
    if (s.model) map.set(String(s.model), c);
    if (s.seat !== undefined) map.set(Number(s.seat), c);
  }
  return map;
}

function renderDiplomacySvg(svg, frame, board) {
  const powers = board?.powers || {};
  const activeSet = new Set((board?.activePowers || []).map((p) => String(p).toUpperCase()));
  const lastOrders = board?.lastOrders || {};

  // Seat lookup by uppercase power id
  const seatByPower = new Map();
  for (const s of frame?.seats || []) {
    seatByPower.set(String(s.factionId || "").toUpperCase(), s);
  }

  // Subtle background grid & Europe theater label
  for (let gx = 100; gx < 1000; gx += 120) {
    svg.appendChild(svgEl("line", { x1: gx, y1: 20, x2: gx, y2: 500, stroke: "rgba(148,163,184,0.06)", "stroke-width": 1 }));
  }
  for (let gy = 80; gy < 500; gy += 100) {
    svg.appendChild(svgEl("line", { x1: 20, y1: gy, x2: 980, y2: gy, stroke: "rgba(148,163,184,0.06)", "stroke-width": 1 }));
  }

  // Stylized Europe theater silhouette
  svg.appendChild(
    svgEl("path", {
      d: "M130,90 L290,70 L530,95 L860,65 L915,215 L895,435 L710,455 L520,415 L395,430 L175,355 L140,210 Z",
      fill: "rgba(15, 35, 68, 0.38)",
      stroke: "rgba(56, 189, 248, 0.16)",
      "stroke-width": 1.5,
      "stroke-dasharray": "6 5",
    })
  );

  // Adjacency connections
  for (const [a, b] of DIPLOMACY_EDGES) {
    const na = DIPLOMACY_NODES[a];
    const nb = DIPLOMACY_NODES[b];
    if (!na || !nb) continue;
    const bothActive = activeSet.has(a) && activeSet.has(b);
    svg.appendChild(
      svgEl("line", {
        x1: na.x,
        y1: na.y,
        x2: nb.x,
        y2: nb.y,
        stroke: bothActive ? "rgba(56, 189, 248, 0.28)" : "rgba(148, 163, 184, 0.12)",
        "stroke-width": bothActive ? 2 : 1.2,
        "stroke-dasharray": bothActive ? "none" : "4 4",
      })
    );
  }

  // Render all 7 power nodes
  for (const [powerKey, pos] of Object.entries(DIPLOMACY_NODES)) {
    const info = powers[powerKey] || {};
    const seat = seatByPower.get(powerKey);
    const scCount = info.count !== undefined ? Number(info.count) : Number(seat?.score ?? 0);
    const centers = Array.isArray(info.centers) ? info.centers : [];
    const isActive = activeSet.size ? activeSet.has(powerKey) || Boolean(info.active) : Boolean(seat);
    const isThinking = frame?.thinkingSeatId && String(frame.thinkingSeatId).toUpperCase() === powerKey;
    const color = DIPLOMACY_COLORS[powerKey] || "#94a3b8";
    const radius = Math.max(24, Math.min(44, 22 + scCount * 2.4));

    const g = svgEl("g", { opacity: isActive ? "1" : "0.52" });

    if (isThinking) {
      g.appendChild(
        svgEl("circle", {
          cx: pos.x,
          cy: pos.y,
          r: radius + 9,
          fill: "none",
          stroke: "#fbbf24",
          "stroke-width": 2.5,
          "stroke-dasharray": "5 4",
        })
      );
    }

    g.appendChild(
      svgEl("circle", {
        cx: pos.x,
        cy: pos.y,
        r: radius + 4,
        fill: "none",
        stroke: color,
        "stroke-opacity": isActive ? 0.35 : 0.16,
        "stroke-width": 1.5,
      })
    );

    g.appendChild(
      svgEl("circle", {
        cx: pos.x,
        cy: pos.y,
        r: radius,
        fill: "rgba(6, 14, 32, 0.94)",
        stroke: color,
        "stroke-width": isActive ? 3 : 1.5,
        "stroke-dasharray": isActive ? "none" : "4 3",
      })
    );

    g.appendChild(
      svgEl(
        "text",
        {
          x: pos.x,
          y: pos.y + 4,
          "text-anchor": "middle",
          fill: "#f8fafc",
          "font-size": 19,
          "font-weight": 900,
          "font-family": "ui-monospace, monospace",
        },
        String(scCount)
      )
    );
    g.appendChild(
      svgEl(
        "text",
        {
          x: pos.x,
          y: pos.y + 17,
          "text-anchor": "middle",
          fill: "#94a3b8",
          "font-size": 9,
          "font-weight": 700,
        },
        "SC"
      )
    );

    // Power title above node
    g.appendChild(
      svgEl(
        "text",
        {
          x: pos.x,
          y: pos.y - radius - 10,
          "text-anchor": "middle",
          fill: color,
          "font-size": 12,
          "font-weight": 800,
          "letter-spacing": "0.06em",
        },
        `${pos.label.toUpperCase()}${isActive ? "" : " · HOLD"}`
      )
    );

    if (seat?.model) {
      g.appendChild(
        svgEl(
          "text",
          {
            x: pos.x,
            y: pos.y - radius - 24,
            "text-anchor": "middle",
            fill: "#e2e8f0",
            "font-size": 10.5,
            "font-weight": 700,
          },
          seat.model.slice(0, 22)
        )
      );
    }

    // Supply center tags below node
    const scLabel = centers.length
      ? centers.slice(0, 5).join(" · ") + (centers.length > 5 ? ` +${centers.length - 5}` : "")
      : `${(info.units || []).length} units`;
    g.appendChild(
      svgEl(
        "text",
        {
          x: pos.x,
          y: pos.y + radius + 16,
          "text-anchor": "middle",
          fill: "#cbd5e1",
          "font-size": 9.5,
          "font-family": "ui-monospace, monospace",
        },
        scLabel
      )
    );

    svg.appendChild(g);
  }

  // Bottom Tactical Orders / Phase footer inside SVG
  const phase = board?.phase || frame?.yearLabel || "1901";
  const seasons = board?.seasonsCompleted !== undefined ? `Seasons ${board.seasonsCompleted}/${board.maxSeasons ?? 12}` : "";
  const orderPairs = Object.entries(lastOrders).slice(0, 3);
  const clashSummary = orderPairs.length
    ? orderPairs.map(([p, ords]) => `${p.slice(0, 3)}: ${(ords || []).slice(0, 2).join(", ")}`).join("  |  ")
    : "Awaiting opening tactical orders";

  svg.appendChild(
    svgEl("rect", {
      x: 24,
      y: 454,
      width: 952,
      height: 46,
      rx: 9,
      fill: "rgba(4, 10, 24, 0.88)",
      stroke: "rgba(56, 189, 248, 0.28)",
      "stroke-width": 1,
    })
  );
  svg.appendChild(
    svgEl(
      "text",
      { x: 40, y: 474, fill: "#38bdf8", "font-size": 10.5, "font-weight": 800, "letter-spacing": "0.06em" },
      `EUROPEAN THEATER · ${String(phase).toUpperCase()} ${seasons ? "· " + seasons.toUpperCase() : ""} · 18 SC SOLO TARGET`
    )
  );
  svg.appendChild(
    svgEl(
      "text",
      { x: 40, y: 491, fill: "#cbd5e1", "font-size": 11, "font-family": "ui-monospace, monospace" },
      clashSummary.slice(0, 128)
    )
  );
}

function catanHexCenter(q, r, cx, cy, size) {
  return {
    x: cx + size * Math.sqrt(3) * (q + r / 2),
    y: cy + size * 1.5 * r,
  };
}

function catanCornerPoint(q, r, corner, cx, cy, size) {
  const c = catanHexCenter(q, r, cx, cy, size);
  const ang = CATAN_CORNER_ANGLES[corner] ?? -Math.PI / 2;
  return {
    x: c.x + size * Math.cos(ang),
    y: c.y + size * Math.sin(ang),
  };
}

function renderCatanSvg(svg, frame, board) {
  const cx = 315;
  const cy = 268;
  const size = 43;
  const hexes = Array.isArray(board?.hexes) ? board.hexes : [];
  const buildings = Array.isArray(board?.buildings) ? board.buildings : [];
  const roads = Array.isArray(board?.roads) ? board.roads : [];
  const playersMap = board?.players || {};

  // Ocean halo around island
  svg.appendChild(
    svgEl("circle", {
      cx,
      cy,
      r: 215,
      fill: "rgba(14, 116, 144, 0.14)",
      stroke: "rgba(56, 189, 248, 0.25)",
      "stroke-width": 2,
      "stroke-dasharray": "6 6",
    })
  );

  // Render 19 hexes (or placeholder 19-hex grid if absent)
  const fallbackCoords = [];
  if (!hexes.length) {
    for (let q = -2; q <= 2; q++) {
      for (let r = Math.max(-2, -q - 2); r <= Math.min(2, -q + 2); r++) {
        fallbackCoords.push({ q, r, s: -q - r, resource: q === 0 && r === 0 ? "DESERT" : "ORE", number: null });
      }
    }
  }
  const drawHexes = hexes.length ? hexes : fallbackCoords;

  for (const h of drawHexes) {
    const center = catanHexCenter(h.q, h.r, cx, cy, size);
    const pts = [];
    for (let i = 0; i < 6; i++) {
      const a = (Math.PI / 180) * (60 * i - 30);
      pts.push(`${(center.x + (size - 1.5) * Math.cos(a)).toFixed(1)},${(center.y + (size - 1.5) * Math.sin(a)).toFixed(1)}`);
    }
    const st = CATAN_HEX_STYLE[String(h.resource || "DESERT").toUpperCase()] || CATAN_HEX_STYLE.DESERT;
    svg.appendChild(
      svgEl("polygon", {
        points: pts.join(" "),
        fill: st.fill,
        stroke: st.stroke,
        "stroke-opacity": 0.72,
        "stroke-width": 1.6,
      })
    );

    if (h.number) {
      const hot = h.number === 6 || h.number === 8;
      svg.appendChild(
        svgEl("circle", {
          cx: center.x,
          cy: center.y,
          r: 13,
          fill: "rgba(2, 6, 23, 0.85)",
          stroke: hot ? "#ef4444" : "rgba(241, 245, 249, 0.45)",
          "stroke-width": hot ? 1.8 : 1,
        })
      );
      svg.appendChild(
        svgEl(
          "text",
          {
            x: center.x,
            y: center.y + 4,
            "text-anchor": "middle",
            fill: hot ? "#fca5a5" : "#f8fafc",
            "font-size": 11.5,
            "font-weight": 900,
            "font-family": "ui-monospace, monospace",
          },
          String(h.number)
        )
      );
    } else {
      svg.appendChild(
        svgEl(
          "text",
          {
            x: center.x,
            y: center.y + 3,
            "text-anchor": "middle",
            fill: "#fbbf24",
            "font-size": 8.5,
            "font-weight": 800,
          },
          st.tag
        )
      );
    }

    if (h.hasRobber) {
      svg.appendChild(
        svgEl("circle", {
          cx: center.x + 15,
          cy: center.y - 14,
          r: 7,
          fill: "#020617",
          stroke: "#f43f5e",
          "stroke-width": 2,
        })
      );
      svg.appendChild(
        svgEl("text", { x: center.x + 15, y: center.y - 11, "text-anchor": "middle", fill: "#fda4af", "font-size": 8, "font-weight": 900 }, "R")
      );
    }
  }

  // Roads
  for (const rd of roads) {
    const [aq, ar, , ac] = rd.a || [];
    const [bq, br, , bc] = rd.b || [];
    if (aq === undefined || bq === undefined) continue;
    const p1 = catanCornerPoint(aq, ar, ac, cx, cy, size);
    const p2 = catanCornerPoint(bq, br, bc, cx, cy, size);
    const col = CATAN_COLORS[String(rd.color).toLowerCase()] || "#f8fafc";
    svg.appendChild(
      svgEl("line", {
        x1: p1.x.toFixed(1),
        y1: p1.y.toFixed(1),
        x2: p2.x.toFixed(1),
        y2: p2.y.toFixed(1),
        stroke: col,
        "stroke-width": 4.2,
        "stroke-linecap": "round",
      })
    );
  }

  // Settlements & Cities
  for (const b of buildings) {
    const pt = catanCornerPoint(b.q, b.r, b.corner, cx, cy, size);
    const col = CATAN_COLORS[String(b.color).toLowerCase()] || "#f8fafc";
    const isCity = String(b.kind).toUpperCase().includes("CITY");
    if (isCity) {
      svg.appendChild(
        svgEl("rect", {
          x: pt.x - 7,
          y: pt.y - 7,
          width: 14,
          height: 14,
          rx: 2,
          fill: col,
          stroke: "#020617",
          "stroke-width": 2,
        })
      );
      svg.appendChild(svgEl("circle", { cx: pt.x, cy: pt.y, r: 2.5, fill: "#020617" }));
    } else {
      svg.appendChild(
        svgEl("circle", {
          cx: pt.x,
          cy: pt.y,
          r: 6,
          fill: col,
          stroke: "#020617",
          "stroke-width": 2,
        })
      );
    }
  }

  // Right-hand VP Progress Panel (toward 10 VP)
  const panelX = 575;
  const panelW = 396;
  svg.appendChild(
    svgEl("rect", {
      x: panelX,
      y: 66,
      width: panelW,
      height: 404,
      rx: 12,
      fill: "rgba(6, 13, 28, 0.88)",
      stroke: "rgba(56, 189, 248, 0.25)",
      "stroke-width": 1.2,
    })
  );
  svg.appendChild(
    svgEl(
      "text",
      { x: panelX + 18, y: 94, fill: "#38bdf8", "font-size": 11.5, "font-weight": 800, "letter-spacing": "0.08em" },
      `CATAN ISLAND · RACE TO 10 VICTORY POINTS`
    )
  );

  const sortedSeats = [...(frame?.seats || [])].sort((a, b) => Number(b.score || 0) - Number(a.score || 0));
  sortedSeats.forEach((s, idx) => {
    const y = 114 + idx * 86;
    const fid = String(s.factionId || "").toLowerCase();
    const pInfo = playersMap[fid] || {};
    const col = CATAN_COLORS[fid] || SEAT_PALETTE[idx % SEAT_PALETTE.length];
    const vp = Number(pInfo.vp ?? s.score ?? 0);
    const pct = Math.max(0, Math.min(1, vp / 10));
    const isLeader = idx === 0;

    svg.appendChild(
      svgEl("rect", {
        x: panelX + 16,
        y,
        width: panelW - 32,
        height: 74,
        rx: 9,
        fill: "rgba(15, 23, 42, 0.85)",
        stroke: isLeader ? "rgba(251, 191, 36, 0.55)" : "rgba(148, 163, 184, 0.2)",
        "stroke-width": isLeader ? 1.5 : 1,
      })
    );

    const titleText = `${isLeader ? "👑 " : ""}${s.faction || fid.toUpperCase()} · ${s.model}`;
    svg.appendChild(
      svgEl(
        "text",
        { x: panelX + 28, y: y + 22, fill: col, "font-size": 12.5, "font-weight": 800 },
        titleText.slice(0, 34)
      )
    );
    svg.appendChild(
      svgEl(
        "text",
        {
          x: panelX + panelW - 28,
          y: y + 23,
          "text-anchor": "end",
          fill: "#f8fafc",
          "font-size": 15,
          "font-weight": 900,
          "font-family": "ui-monospace, monospace",
        },
        `${vp} / 10 VP`
      )
    );

    // Progress bar
    const barW = panelW - 56;
    svg.appendChild(
      svgEl("rect", { x: panelX + 28, y: y + 32, width: barW, height: 10, rx: 5, fill: "rgba(2, 6, 23, 0.9)" })
    );
    if (pct > 0) {
      svg.appendChild(
        svgEl("rect", { x: panelX + 28, y: y + 32, width: Math.max(8, barW * pct), height: 10, rx: 5, fill: col })
      );
    }

    const stats = `🏠 ${pInfo.settlements ?? 0} Settle  ·  🏰 ${pInfo.cities ?? 0} City  ·  🛣️ ${pInfo.roads ?? 0} Road  ·  🃏 ${pInfo.cards ?? 0}` +
      (pInfo.longestRoad ? "  · 🏆LR" : "") +
      (pInfo.largestArmy ? "  · ⚔️LA" : "");
    svg.appendChild(
      svgEl("text", { x: panelX + 28, y: y + 60, fill: "#94a3b8", "font-size": 10.5, "font-family": "ui-monospace, monospace" }, stats)
    );
  });
}

function renderDieFace(parent, x, y, val, size = 22, strokeColor = "#cbd5e1") {
  const num = Number(val);
  const valid = Number.isInteger(num) && num >= 1;
  parent.appendChild(
    svgEl("rect", {
      x,
      y,
      width: size,
      height: size,
      rx: Math.max(3, Math.round(size * 0.22)),
      fill: valid ? "#f8fafc" : "rgba(15, 23, 42, 0.95)",
      stroke: valid ? "#cbd5e1" : strokeColor,
      "stroke-width": 1.4,
    })
  );
  if (!valid) {
    parent.appendChild(svgEl("circle", { cx: x + size / 2, cy: y + size / 2, r: 2.2, fill: "#f8fafc" }));
    return;
  }
  const pipMap = {
    1: [[0.5, 0.5]],
    2: [[0.28, 0.28], [0.72, 0.72]],
    3: [[0.28, 0.28], [0.5, 0.5], [0.72, 0.72]],
    4: [[0.28, 0.28], [0.72, 0.28], [0.28, 0.72], [0.72, 0.72]],
    5: [[0.28, 0.28], [0.72, 0.28], [0.5, 0.5], [0.28, 0.72], [0.72, 0.72]],
    6: [[0.28, 0.24], [0.72, 0.24], [0.28, 0.5], [0.72, 0.5], [0.28, 0.76], [0.72, 0.76]],
  };
  const pips = pipMap[num];
  if (pips) {
    const r = Math.max(1.8, size * 0.1);
    for (const [px, py] of pips) {
      parent.appendChild(
        svgEl("circle", {
          cx: (x + px * size).toFixed(1),
          cy: (y + py * size).toFixed(1),
          r: r.toFixed(1),
          fill: "#0f172a",
        })
      );
    }
  } else {
    parent.appendChild(
      svgEl(
        "text",
        {
          x: x + size / 2,
          y: y + size * 0.68,
          "text-anchor": "middle",
          fill: "#0f172a",
          "font-size": Math.round(size * 0.56),
          "font-weight": 900,
          "font-family": "ui-monospace, monospace",
        },
        String(num)
      )
    );
  }
}

function renderLiarsDiceSvg(svg, frame, board) {
  const cx = 500;
  const cy = 262;
  const seats = frame?.seats || [];
  const numHands = Number(board?.numHands || 5);
  const targetWins = Math.max(1, Math.ceil(numHands / 2));
  const activePair = new Set(board?.activePair || []);
  const winsMap = board?.wins || {};
  const diceMap = board?.dice || {};

  // Outer felt octagon / rounded table
  svg.appendChild(
    svgEl("rect", {
      x: 150,
      y: 74,
      width: 700,
      height: 376,
      rx: 150,
      fill: "rgba(15, 23, 42, 0.95)",
      stroke: "rgba(56, 189, 248, 0.38)",
      "stroke-width": 4,
    })
  );
  svg.appendChild(
    svgEl("rect", {
      x: 174,
      y: 96,
      width: 652,
      height: 332,
      rx: 128,
      fill: "rgba(17, 50, 44, 0.62)",
      stroke: "rgba(52, 211, 153, 0.28)",
      "stroke-width": 2,
    })
  );

  // Center Bid / Bluff Banner
  svg.appendChild(
    svgEl("rect", {
      x: cx - 175,
      y: cy - 64,
      width: 350,
      height: 128,
      rx: 14,
      fill: "rgba(2, 6, 23, 0.88)",
      stroke: "rgba(251, 191, 36, 0.45)",
      "stroke-width": 1.6,
    })
  );
  svg.appendChild(
    svgEl(
      "text",
      { x: cx, y: cy - 35, "text-anchor": "middle", fill: "#38bdf8", "font-size": 11, "font-weight": 800, "letter-spacing": "0.1em" },
      `HAND ${board?.hand ?? 1} / ${numHands} · ${board?.numDice ?? 2}×D${board?.diceSides ?? 6}`
    )
  );
  svg.appendChild(
    svgEl(
      "text",
      {
        x: cx,
        y: cy + 8,
        "text-anchor": "middle",
        fill: "#fde047",
        "font-size": 28,
        "font-weight": 900,
        "font-family": "ui-monospace, monospace",
      },
      String(board?.lastBid || "OPENING BID").slice(0, 22)
    )
  );
  const trail = (board?.bidHistory || []).slice(-5).join("  →  ");
  svg.appendChild(
    svgEl(
      "text",
      { x: cx, y: cy + 40, "text-anchor": "middle", fill: "#94a3b8", "font-size": 10.5, "font-family": "ui-monospace, monospace" },
      (trail || "Waiting for opening bid").slice(0, 48)
    )
  );

  // Seat positions (2 seats: Left/Right; 3-4 seats: around table)
  const positions =
    seats.length <= 2
      ? [
          { x: 148, y: cy },
          { x: 852, y: cy },
        ]
      : [
          { x: cx, y: 78 },
          { x: 858, y: cy },
          { x: cx, y: 446 },
          { x: 142, y: cy },
        ];

  const bySeatIdx = [...seats].sort((a, b) => Number(a.seat ?? 0) - Number(b.seat ?? 0));
  bySeatIdx.forEach((s, i) => {
    const pos = positions[i % positions.length];
    const seatIdx = Number(s.seat ?? i);
    const col = SEAT_PALETTE[seatIdx % SEAT_PALETTE.length];
    const isTurn = board?.currentSeat === seatIdx;
    const isDuel = activePair.size === 0 || activePair.has(seatIdx);
    const wins = Number(winsMap[s.factionId] ?? s.score ?? 0);

    const cardW = 224;
    const cardH = 96;
    const gx = Math.max(18, Math.min(1000 - cardW - 18, pos.x - cardW / 2));
    const gy = Math.max(20, Math.min(520 - cardH - 16, pos.y - cardH / 2));

    const g = svgEl("g", { opacity: isDuel ? "1" : "0.52" });
    g.appendChild(
      svgEl("rect", {
        x: gx,
        y: gy,
        width: cardW,
        height: cardH,
        rx: 11,
        fill: "rgba(6, 13, 28, 0.96)",
        stroke: isTurn ? "#fbbf24" : col,
        "stroke-width": isTurn ? 2.6 : 1.6,
      })
    );

    g.appendChild(
      svgEl("text", { x: gx + 12, y: gy + 21, fill: col, "font-size": 11, "font-weight": 800 }, `${s.faction || "Seat " + (seatIdx + 1)}`)
    );
    g.appendChild(
      svgEl("text", { x: gx + 12, y: gy + 45, fill: "#f8fafc", "font-size": 13, "font-weight": 800 }, String(s.model).slice(0, 22))
    );

    // Rolled dice faces (when exported for spectators) or fallback dice cup icons
    const seatDice = Array.isArray(diceMap[s.factionId]) ? diceMap[s.factionId] : [];
    if (seatDice.length > 0) {
      const dieSize = 22;
      const gap = 5;
      const shown = seatDice.slice(0, 4);
      const startX = gx + cardW - 12 - (shown.length * dieSize + (shown.length - 1) * gap);
      shown.forEach((val, dIdx) => {
        renderDieFace(g, startX + dIdx * (dieSize + gap), gy + 10, val, dieSize, col);
      });
    } else {
      for (let d = 0; d < Math.min(3, Number(board?.numDice || 2)); d++) {
        renderDieFace(g, gx + cardW - 29 - d * 22, gy + 12, null, 17, col);
      }
    }

    // Round win progress pips
    const pipTotal = Math.min(10, Math.max(targetWins, numHands));
    for (let p = 0; p < pipTotal; p++) {
      g.appendChild(
        svgEl("circle", {
          cx: gx + 18 + p * 15,
          cy: gy + 72,
          r: 4.5,
          fill: p < wins ? "#34d399" : "rgba(148, 163, 184, 0.2)",
          stroke: p < wins ? "#6ee7b7" : "rgba(148, 163, 184, 0.35)",
          "stroke-width": 1,
        })
      );
    }
    g.appendChild(
      svgEl(
        "text",
        {
          x: gx + cardW - 12,
          y: gy + 76,
          "text-anchor": "end",
          fill: "#e2e8f0",
          "font-size": 11,
          "font-weight": 800,
          "font-family": "ui-monospace, monospace",
        },
        `${wins} WIN${wins === 1 ? "" : "S"}`
      )
    );

    svg.appendChild(g);
  });
}

function renderCardRect(parent, x, y, code, opts = {}) {
  const w = Number(opts.width || 48);
  const h = Number(opts.height || 68);
  const rx = opts.rx ?? (w < 42 ? 5 : 7);
  const dimmed = Boolean(opts.dimmed);
  const rawRank = code ? code.slice(0, -1).toUpperCase() : "?";
  const rank = rawRank === "T" ? "10" : rawRank;
  const suitRaw = code ? code.slice(-1).toLowerCase() : "";
  const suitMap = { s: "♠", h: "♥", d: "♦", c: "♣" };
  const suit = suitMap[suitRaw] || suitRaw;
  const isRed = suitRaw === "h" || suitRaw === "d";

  parent.appendChild(
    svgEl("rect", {
      x,
      y,
      width: w,
      height: h,
      rx,
      fill: code ? (dimmed ? "#cbd5e1" : "#f8fafc") : "rgba(15, 23, 42, 0.72)",
      stroke: code ? (dimmed ? "#64748b" : "#cbd5e1") : "rgba(148, 163, 184, 0.3)",
      "stroke-width": 1.5,
      "stroke-dasharray": code ? "none" : "4 3",
    })
  );
  if (code) {
    const ink = dimmed ? (isRed ? "#991b1b" : "#334155") : isRed ? "#dc2626" : "#0f172a";
    const rankSize = w < 42 ? (rank === "10" ? 13 : 14.5) : 18;
    const suitSize = w < 42 ? 16 : 20;
    parent.appendChild(
      svgEl(
        "text",
        {
          x: x + w / 2,
          y: y + Math.round(h * 0.44),
          "text-anchor": "middle",
          fill: ink,
          "font-size": rankSize,
          "font-weight": 900,
          "font-family": "ui-monospace, monospace",
        },
        rank
      )
    );
    parent.appendChild(
      svgEl(
        "text",
        {
          x: x + w / 2,
          y: y + Math.round(h * 0.8),
          "text-anchor": "middle",
          fill: ink,
          "font-size": suitSize,
        },
        suit
      )
    );
  }
}

function renderHoldemSvg(svg, frame, board) {
  const cx = 500;
  const cy = 262;
  const seats = frame?.seats || [];
  const boardCards = Array.isArray(board?.boardCards) ? board.boardCards : [];
  const holeCardsMap = board?.holeCards || {};
  const foldedMap = board?.folded || {};
  const pot = Number(board?.pot ?? 0);
  const chipsMap = board?.chips || {};
  const spentMap = board?.spent || {};
  const dealerSeat = Number(board?.dealerSeat ?? 0);

  // Dark emerald poker felt oval
  svg.appendChild(
    svgEl("ellipse", {
      cx,
      cy,
      rx: 356,
      ry: 168,
      fill: "#0f172a",
      stroke: "rgba(148, 163, 184, 0.35)",
      "stroke-width": 5,
    })
  );
  svg.appendChild(
    svgEl("ellipse", {
      cx,
      cy,
      rx: 332,
      ry: 146,
      fill: "rgba(6, 78, 59, 0.58)",
      stroke: "rgba(52, 211, 153, 0.45)",
      "stroke-width": 2,
    })
  );

  // Street & Pot badge
  svg.appendChild(
    svgEl(
      "text",
      { x: cx, y: cy - 64, "text-anchor": "middle", fill: "#6ee7b7", "font-size": 11.5, "font-weight": 800, "letter-spacing": "0.1em" },
      `HAND ${board?.hand ?? 1}/${board?.numHands ?? 10} · ${String(board?.street || "PRE-FLOP").toUpperCase()} · BLINDS ${board?.smallBlind ?? 50}/${board?.bigBlind ?? 100}`
    )
  );

  svg.appendChild(
    svgEl("rect", {
      x: cx - 76,
      y: cy - 52,
      width: 152,
      height: 28,
      rx: 14,
      fill: "rgba(2, 6, 23, 0.86)",
      stroke: "rgba(251, 191, 36, 0.6)",
      "stroke-width": 1.3,
    })
  );
  svg.appendChild(
    svgEl(
      "text",
      {
        x: cx,
        y: cy - 33,
        "text-anchor": "middle",
        fill: "#fde047",
        "font-size": 13,
        "font-weight": 900,
        "font-family": "ui-monospace, monospace",
      },
      `POT  ${pot.toLocaleString()}`
    )
  );

  // 5 Community card slots
  const startCardX = cx - (5 * 48 + 4 * 8) / 2;
  for (let i = 0; i < 5; i++) {
    renderCardRect(svg, startCardX + i * 56, cy - 12, boardCards[i] || "");
  }

  // Seats around poker oval
  const seatPos =
    seats.length <= 2
      ? [
          { x: 145, y: cy },
          { x: 855, y: cy },
        ]
      : [
          { x: 195, y: 112 },
          { x: 805, y: 112 },
          { x: 805, y: 416 },
          { x: 195, y: 416 },
        ];

  const bySeatIdx = [...seats].sort((a, b) => Number(a.seat ?? 0) - Number(b.seat ?? 0));
  bySeatIdx.forEach((s, i) => {
    const seatIdx = Number(s.seat ?? i);
    const pos = seatPos[i % seatPos.length];
    const col = SEAT_PALETTE[seatIdx % SEAT_PALETTE.length];
    const isTurn = board?.currentSeat === seatIdx;
    const isDealer = dealerSeat === seatIdx;
    const isFolded = Boolean(foldedMap[s.factionId]);
    const holeCards = Array.isArray(holeCardsMap[s.factionId]) ? holeCardsMap[s.factionId] : [];
    const hasCards = holeCards.length > 0;
    const net = Number(chipsMap[s.factionId] ?? s.score ?? 0);
    const spent = Number(spentMap[s.factionId] ?? 0);
    const baseStack = Number(board?.startingStack ?? 2000);
    const liveStack = Math.max(0, baseStack - spent);

    const cardW = hasCards ? 288 : 224;
    const cardH = 88;
    const gx = Math.max(16, Math.min(1000 - cardW - 16, pos.x - cardW / 2));
    const gy = Math.max(46, Math.min(520 - cardH - 12, pos.y - cardH / 2));

    const g = svgEl("g", { opacity: isFolded ? "0.52" : "1" });
    g.appendChild(
      svgEl("rect", {
        x: gx,
        y: gy,
        width: cardW,
        height: cardH,
        rx: 10,
        fill: "rgba(6, 13, 28, 0.95)",
        stroke: isTurn ? "#fbbf24" : isFolded ? "rgba(148, 163, 184, 0.35)" : col,
        "stroke-width": isTurn ? 2.5 : 1.5,
      })
    );

    if (isDealer) {
      const dx = hasCards ? gx + 174 : gx + cardW - 16;
      g.appendChild(svgEl("circle", { cx: dx, cy: gy + 16, r: 9, fill: "#fbbf24" }));
      g.appendChild(svgEl("text", { x: dx, y: gy + 20, "text-anchor": "middle", fill: "#020617", "font-size": 10.5, "font-weight": 900 }, "D"));
    }

    g.appendChild(
      svgEl("text", { x: gx + 12, y: gy + 20, fill: col, "font-size": 10.5, "font-weight": 800 }, `${s.faction || "Seat " + (seatIdx + 1)}`)
    );
    if (isFolded) {
      g.appendChild(
        svgEl("rect", {
          x: gx + 94,
          y: gy + 9,
          width: 44,
          height: 14,
          rx: 4,
          fill: "rgba(148, 163, 184, 0.18)",
          stroke: "rgba(148, 163, 184, 0.4)",
          "stroke-width": 1,
        })
      );
      g.appendChild(
        svgEl("text", { x: gx + 116, y: gy + 19, "text-anchor": "middle", fill: "#cbd5e1", "font-size": 8.5, "font-weight": 800 }, "FOLD")
      );
    }

    g.appendChild(
      svgEl("text", { x: gx + 12, y: gy + 39, fill: "#f8fafc", "font-size": 13, "font-weight": 800 }, String(s.model).slice(0, hasCards ? 19 : 22))
    );

    const netColor = net > 0 ? "#34d399" : net < 0 ? "#fda4af" : "#cbd5e1";
    g.appendChild(
      svgEl(
        "text",
        { x: gx + 12, y: gy + 59, fill: netColor, "font-size": 12.5, "font-weight": 900, "font-family": "ui-monospace, monospace" },
        `NET ${net > 0 ? "+" : ""}${net.toLocaleString()}`
      )
    );
    g.appendChild(
      svgEl(
        "text",
        {
          x: hasCards ? gx + 12 : gx + cardW - 12,
          y: hasCards ? gy + 76 : gy + 59,
          "text-anchor": hasCards ? "start" : "end",
          fill: "#94a3b8",
          "font-size": 10.5,
          "font-family": "ui-monospace, monospace",
        },
        `STK ${liveStack.toLocaleString()}${spent > 0 ? " · BET " + spent : ""}`
      )
    );

    if (hasCards) {
      const cardStartX = gx + cardW - 92;
      holeCards.slice(0, 2).forEach((code, cIdx) => {
        renderCardRect(g, cardStartX + cIdx * 44, gy + 18, code, {
          width: 38,
          height: 52,
          rx: 5,
          dimmed: isFolded,
        });
      });
    }

    svg.appendChild(g);
  });
}

function buildSparklineSvg(seat, allSeries, seatColorHex, colorMap) {
  const w = 200;
  const h = 44;
  const svg = svgEl("svg", { class: "ma-spark-svg", viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: "none" });

  // Global min/max across all series so race curves share scale
  let minVal = Infinity;
  let maxVal = -Infinity;
  let maxLen = 1;
  for (const pts of allSeries.values()) {
    maxLen = Math.max(maxLen, pts.length);
    for (const v of pts) {
      if (v < minVal) minVal = v;
      if (v > maxVal) maxVal = v;
    }
  }
  if (!Number.isFinite(minVal) || !Number.isFinite(maxVal)) {
    minVal = 0;
    maxVal = 10;
  }
  if (minVal === maxVal) {
    minVal -= 1;
    maxVal += 1;
  }

  const padX = 4;
  const padY = 5;
  const spanX = w - padX * 2;
  const spanY = h - padY * 2;

  const toXY = (idx, len, val) => {
    const x = len <= 1 ? padX + spanX : padX + (idx / (len - 1)) * spanX;
    const y = padY + (1 - (val - minVal) / (maxVal - minVal)) * spanY;
    return [x, y];
  };

  // Faint rival lines
  const ownKey = String(seat.factionId || seat.model || "");
  for (const [k, pts] of allSeries.entries()) {
    if (k === ownKey || pts.length < 2) continue;
    const d = pts.map((v, i) => `${i === 0 ? "M" : "L"}${toXY(i, pts.length, v).map((n) => n.toFixed(1)).join(",")}`).join(" ");
    svg.appendChild(
      svgEl("path", {
        d,
        fill: "none",
        stroke: colorMap.get(k) || "rgba(148,163,184,0.3)",
        "stroke-opacity": 0.24,
        "stroke-width": 1.2,
      })
    );
  }

  // Own glowing series
  const ownPts = allSeries.get(ownKey) || [Number(seat.score || 0)];
  if (ownPts.length === 1) {
    const [, y] = toXY(0, 1, ownPts[0]);
    svg.appendChild(svgEl("line", { x1: padX, y1: y, x2: w - padX, y2: y, stroke: seatColorHex, "stroke-width": 2 }));
  } else {
    const coords = ownPts.map((v, i) => toXY(i, ownPts.length, v));
    const lineD = coords.map((p, i) => `${i === 0 ? "M" : "L"}${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
    const areaD = `${lineD} L${coords[coords.length - 1][0].toFixed(1)},${h - 1} L${coords[0][0].toFixed(1)},${h - 1} Z`;
    svg.appendChild(svgEl("path", { d: areaD, fill: seatColorHex, "fill-opacity": 0.14 }));
    svg.appendChild(svgEl("path", { d: lineD, fill: "none", stroke: seatColorHex, "stroke-width": 2.2, "stroke-linecap": "round", "stroke-linejoin": "round" }));
    const last = coords[coords.length - 1];
    svg.appendChild(svgEl("circle", { cx: last[0].toFixed(1), cy: last[1].toFixed(1), r: 3, fill: seatColorHex, stroke: "#020617", "stroke-width": 1 }));
  }

  return svg;
}

function buildScoreSeries(frame) {
  const map = new Map();
  const keyByModel = new Map();
  for (const s of frame?.seats || []) {
    const k = String(s.factionId || s.model || "");
    if (s.model) keyByModel.set(String(s.model), k);
    map.set(k, []);
  }
  const hist = [...(frame?.scoreHistory || [])].sort((a, b) => Number(a.turn || 0) - Number(b.turn || 0));
  for (const h of hist) {
    const k = String(h.factionId || keyByModel.get(String(h.model || "")) || h.model || "");
    if (!map.has(k)) map.set(k, []);
    map.get(k).push(Number(h.score || 0));
  }
  for (const s of frame?.seats || []) {
    const k = String(s.factionId || s.model || "");
    const arr = map.get(k) || [];
    if (!arr.length) arr.push(Number(s.score || 0));
    map.set(k, arr);
  }
  return map;
}

function synthesizeReplayFrames(data) {
  if (Array.isArray(data?.frames) && data.frames.length) {
    return data.frames.map((fr) => ({
      ...data,
      ...fr,
      scoreHistory: (data.scoreHistory || []).filter((h) => Number(h.turn || 0) <= Number(fr.turn || 0)),
      feed: (data.feed || []).filter((ev) => Number(ev.turn || 0) <= Number(fr.turn || 0)).slice(-30),
      winner: Number(fr.turn || 0) >= Number(data.turn || 0) ? data.winner : null,
      status: Number(fr.turn || 0) >= Number(data.turn || 0) ? (data.status || "finished") : "live",
    }));
  }

  // Fallback for older dirl.arena-replay.v1 files without `frames`
  const hist = data?.scoreHistory || [];
  const turns = [...new Set(hist.map((h) => Number(h.turn || 0)))].sort((a, b) => a - b);
  if (!turns.length) return [data];

  return turns.map((t, idx) => {
    const sliceHist = hist.filter((h) => Number(h.turn || 0) <= t);
    const latestByModel = new Map();
    for (const h of sliceHist) latestByModel.set(h.model, Number(h.score || 0));
    const seats = (data.seats || []).map((s) => ({
      ...s,
      score: latestByModel.has(s.model) ? latestByModel.get(s.model) : s.score,
    }));
    seats.sort((a, b) => Number(b.score || 0) - Number(a.score || 0));
    seats.forEach((s, r) => {
      s.rank = r + 1;
    });
    const isFinal = idx === turns.length - 1;
    return {
      ...data,
      turn: t,
      status: isFinal ? (data.status || "finished") : "live",
      winner: isFinal ? data.winner : null,
      seats,
      scoreHistory: sliceHist,
      feed: (data.feed || []).filter((ev) => Number(ev.turn || 0) <= t).slice(-30),
      board: isFinal ? data.board : data.board,
    };
  });
}

function createSpectatorApp() {
  const modeBadge = document.getElementById("ma-mode-badge");
  const gameBadge = document.getElementById("ma-game-badge");
  const turnMeta = document.getElementById("ma-turn-meta");
  const replaySelect = document.getElementById("ma-replay-select");
  const btnPrev = document.getElementById("ma-btn-prev");
  const scrub = document.getElementById("ma-scrub");
  const btnNext = document.getElementById("ma-btn-next");
  const btnPlay = document.getElementById("ma-btn-play");
  const scrubLbl = document.getElementById("ma-scrub-lbl");
  const clashPill = document.getElementById("ma-clash-pill");
  const winPill = document.getElementById("ma-win-pill");
  const boardSvg = document.getElementById("ma-board-svg");
  const dock = document.getElementById("ma-dock");
  const heroKicker = document.getElementById("ma-hero-kicker");
  const heroTitle = document.getElementById("ma-hero-title");
  const railCount = document.getElementById("ma-rail-count");
  const lockBtn = document.getElementById("ma-lock-btn");
  const chronicle = document.getElementById("ma-chronicle");

  const state = {
    viewingReplay: false,
    replayFrames: [],
    replayIdx: 0,
    playTimer: null,
    pollTimer: null,
    thinkingTimer: null,
    inFlight: false,
    lastEtag: "",
    lastKey: "",
    lastSeqKey: "",
    lastSeqChangedAt: Date.now(),
    currentLiveFrame: null,
    scrollLocked: false,
    liveFrames: [],
    liveMatchId: null,
  };

  let thinkingPill = document.getElementById("ma-thinking-pill");
  let thinkingLabel = null;
  if (!thinkingPill && modeBadge && modeBadge.parentNode) {
    thinkingPill = el("span", "ma-pill");
    thinkingPill.id = "ma-thinking-pill";
    thinkingPill.style.display = "none";
    thinkingPill.style.borderColor = "rgba(251, 191, 36, 0.65)";
    thinkingPill.style.background = "rgba(251, 191, 36, 0.14)";
    thinkingPill.style.color = "#fde047";
    thinkingPill.style.boxShadow = "0 0 12px rgba(251, 191, 36, 0.22)";
    const dot = el("span");
    dot.style.cssText =
      "width:7px;height:7px;border-radius:50%;background:#fbbf24;box-shadow:0 0 8px #fbbf24;animation:maPulse 1.4s ease-in-out infinite;flex-shrink:0;";
    thinkingLabel = el("span");
    thinkingPill.append(dot, thinkingLabel);
    modeBadge.insertAdjacentElement("afterend", thinkingPill);
  }

  function resolveThinkingModel(frame) {
    if (!frame) return "";
    const tid = frame.thinkingSeatId || frame.thinkingFactionId || frame.thinking_faction_id;
    if (!tid) return "";
    const target = String(tid).toLowerCase();
    const seats = Array.isArray(frame.seats) ? frame.seats : [];
    const match = seats.find(
      (s) =>
        String(s.factionId || "").toLowerCase() === target ||
        String(s.faction || "").toLowerCase() === target ||
        String(s.seat ?? "") === String(tid)
    );
    return match?.model || String(tid);
  }

  function updateThinkingPill() {
    if (!thinkingPill || !thinkingLabel) return;
    const frame = state.currentLiveFrame;
    const isLive = Boolean(frame) && !frame.winner && frame.status === "live";
    if (state.viewingReplay || !isLive) {
      thinkingPill.style.display = "none";
      return;
    }
    const elapsedSec = Math.max(0, Math.floor((Date.now() - state.lastSeqChangedAt) / 1000));
    const model = resolveThinkingModel(frame);
    thinkingLabel.textContent = model
      ? `⏳ Thinking: ${model} (${elapsedSec}s)`
      : `⏳ Thinking (${elapsedSec}s)`;
    thinkingPill.style.display = "inline-flex";
  }

  lockBtn.onclick = () => {
    state.scrollLocked = !state.scrollLocked;
    lockBtn.textContent = state.scrollLocked ? "🔓 Auto-Scroll" : "🔒 Auto-Scroll";
  };

  function setScrubEnabled(enabled) {
    btnPrev.disabled = !enabled;
    scrub.disabled = !enabled;
    btnNext.disabled = !enabled;
    btnPlay.disabled = !enabled;
  }

  function renderFrame(frame) {
    if (!frame) return;
    const gameKey = gameKeyOf(frame);
    const colorMap = buildSeatColorMap(frame, gameKey);
    const scoreSeries = buildScoreSeries(frame);
    const isFinished = Boolean(frame.winner) || frame.status === "finished";

    // Top bar badges
    modeBadge.className = "ma-pill " + (state.viewingReplay ? "replay" : isFinished ? "finished" : "live");
    modeBadge.textContent = state.viewingReplay ? "REPLAY" : isFinished ? "FINISHED" : "LIVE";
    gameBadge.textContent = gameBadgeLabel(gameKey);
    turnMeta.textContent = `T${frame.turn ?? 0} · ${frame.yearLabel || "—"} · ${frame.matchId || ""}`;
    state.currentLiveFrame = state.viewingReplay ? null : frame;
    updateThinkingPill();

    // Overlay banners
    const feed = Array.isArray(frame.feed) ? frame.feed : [];
    const lastEv = feed.length ? feed[feed.length - 1] : null;
    if (lastEv) {
      clashPill.textContent = `T${lastEv.turn} · ${lastEv.faction || ""} (${lastEv.model}): ${lastEv.move}`;
    } else {
      clashPill.textContent = `${gameBadgeLabel(gameKey)} · ${frame.yearLabel || "Match Ready"}`;
    }

    if (frame.winner) {
      winPill.hidden = false;
      winPill.textContent = `🏆 ${frame.winner.model} (${frame.winner.faction}) · ${frame.winner.victory_type}`;
    } else {
      winPill.hidden = true;
    }

    // Center SVG Board
    boardSvg.innerHTML = "";
    const board = frame.board || {};
    if (gameKey === "diplomacy") renderDiplomacySvg(boardSvg, frame, board);
    else if (gameKey === "catan") renderCatanSvg(boardSvg, frame, board);
    else if (gameKey === "liars_dice") renderLiarsDiceSvg(boardSvg, frame, board);
    else renderHoldemSvg(boardSvg, frame, board);

    // Bottom 4-Seat Scorecards
    dock.innerHTML = "";
    const seats = [...(frame.seats || [])].sort((a, b) => Number(a.rank || 99) - Number(b.rank || 99));
    for (let i = 0; i < 4; i++) {
      const s = seats[i];
      if (!s) {
        dock.appendChild(el("div", "ma-card empty", "OPEN SEAT"));
        continue;
      }
      const col = seatColor(s, gameKey);
      const tid = frame.thinkingSeatId || frame.thinkingFactionId || frame.thinking_faction_id;
      const isThinking = tid && String(tid) === String(s.factionId);
      const card = el("div", "ma-card" + (isThinking ? " thinking" : ""));
      card.style.borderTopColor = col;

      const head = el("div", "ma-card-head");
      const idCol = el("div", "ma-card-id");
      const rankRow = el("div", "ma-card-rank-row");
      const rankBadge = el("span", "ma-rank" + (s.rank === 1 ? " r1" : ""), `#${s.rank || i + 1}`);
      const facTag = el("span", "ma-faction-tag", s.faction || s.factionId || `Seat ${i + 1}`);
      rankRow.append(rankBadge, facTag);
      const modelEl = el("div", "ma-model", s.model || "unknown");
      modelEl.title = String(s.model || "");
      idCol.append(rankRow, modelEl);

      const scoreBox = el("div", "ma-score-box");
      scoreBox.appendChild(el("div", "ma-score-val", formatScore(s.score, gameKey)));
      scoreBox.appendChild(el("div", "ma-score-lbl", frame.score_label || "Score"));
      head.append(idCol, scoreBox);

      const badges = el("div", "ma-badges");
      const vend = classifyVendor(s.vendor);
      badges.appendChild(el("span", `ma-chip ${vend.cls}`, vend.text));
      badges.appendChild(el("span", "ma-chip", `${Number(s.tokPerSec || 0).toFixed(1)} tok/s`));
      const inv = Number(s.invalid || 0);
      badges.appendChild(el("span", `ma-chip ${inv === 0 ? "inv-ok" : "inv-warn"}`, `${inv} inv`));

      const sparkBox = el("div", "ma-spark-box");
      const sparkHdr = el("div", "ma-spark-hdr");
      sparkHdr.append(el("span", "", "SCORE RACE"), el("span", "", `${s.moves ?? 0} moves`));
      sparkBox.append(sparkHdr, buildSparklineSvg(s, scoreSeries, col, colorMap));

      const lastMove = el("div", "ma-last-move", s.lastMove ? `Last: ${s.lastMove}` : "Awaiting move");
      lastMove.title = String(s.lastMove || "");

      card.append(head, badges, sparkBox, lastMove);
      dock.appendChild(card);
    }

    // Right-Hand Turn Chronicle
    if (frame.winner) {
      heroKicker.textContent = `FINAL · TURN ${frame.winner.turn} · ${frame.yearLabel || ""}`;
      heroTitle.textContent = `🏆 ${frame.winner.model} wins — ${frame.winner.summary || frame.winner.victory_type}`;
    } else if (lastEv) {
      heroKicker.textContent = `TURN ${lastEv.turn} · ${String(lastEv.faction || "").toUpperCase()}`;
      heroTitle.textContent = `${lastEv.model}: ${lastEv.move}`;
    } else {
      heroKicker.textContent = "TURN CHRONICLE";
      heroTitle.textContent = "Match initialized — awaiting first move";
    }
    railCount.textContent = `${feed.length} recent move${feed.length === 1 ? "" : "s"}`;

    const prevTop = chronicle.scrollTop;
    chronicle.innerHTML = "";
    if (!feed.length) {
      chronicle.appendChild(el("div", "ma-empty-state", "No moves logged yet."));
    } else {
      for (let idx = feed.length - 1; idx >= 0; idx--) {
        const ev = feed[idx];
        const col = colorMap.get(String(ev.factionId || "")) || colorMap.get(String(ev.model || "")) || "#38bdf8";
        const item = el("article", "ma-ev");
        item.style.borderLeftColor = col;
        const hdr = el("div", "ma-ev-hdr");
        hdr.appendChild(el("span", "ma-ev-who", `${ev.faction || "Seat " + ev.seat} · ${ev.model}`));
        hdr.appendChild(el("span", "ma-ev-turn", `T${ev.turn}`));
        item.appendChild(hdr);
        item.appendChild(el("div", "ma-ev-move", ev.move || "—"));
        if (ev.reason) {
          item.appendChild(el("div", "ma-ev-reason", ev.reason));
        }
        chronicle.appendChild(item);
      }
    }
    if (state.scrollLocked) chronicle.scrollTop = prevTop;
  }

  function showReplayIndex(idx) {
    if (!state.replayFrames.length) return;
    const clamped = Math.max(0, Math.min(state.replayFrames.length - 1, idx));
    state.replayIdx = clamped;
    const fr = state.replayFrames[clamped];
    const lastFr = state.replayFrames[state.replayFrames.length - 1];
    scrub.value = String(clamped);
    scrubLbl.textContent = `T${fr.turn ?? clamped}/${lastFr.turn ?? state.replayFrames.length - 1}`;
    renderFrame(fr);
  }

  function stopPlay() {
    if (state.playTimer) {
      clearInterval(state.playTimer);
      state.playTimer = null;
    }
    btnPlay.textContent = "⏯";
    btnPlay.classList.remove("on");
  }

  btnPrev.onclick = () => {
    stopPlay();
    showReplayIndex(state.replayIdx - 1);
  };
  btnNext.onclick = () => {
    stopPlay();
    showReplayIndex(state.replayIdx + 1);
  };
  scrub.oninput = () => {
    stopPlay();
    showReplayIndex(Number(scrub.value));
  };
  btnPlay.onclick = () => {
    if (!state.replayFrames.length) return;
    if (state.playTimer) {
      stopPlay();
      return;
    }
    if (state.replayIdx >= state.replayFrames.length - 1) {
      showReplayIndex(0);
    }
    btnPlay.textContent = "⏸";
    btnPlay.classList.add("on");
    state.playTimer = setInterval(() => {
      if (state.replayIdx >= state.replayFrames.length - 1) {
        stopPlay();
        return;
      }
      showReplayIndex(state.replayIdx + 1);
    }, 550);
  };

  async function pollLive() {
    if (state.viewingReplay || state.inFlight || document.hidden) return;
    state.inFlight = true;
    try {
      const headers = state.lastEtag ? { "If-None-Match": state.lastEtag } : {};
      const resp = await fetch("./arena-live-multi.json", { cache: "no-store", headers });
      if (resp.status === 304 || !resp.ok) return;
      const etag = resp.headers.get("etag");
      if (etag) state.lastEtag = etag;
      const data = await resp.json();
      const tid = data.thinkingSeatId || data.thinkingFactionId || data.thinking_faction_id || "";
      const key = `${data.matchId}|${data.seq}|${data.turn}|${data.status}|${tid}`;
      if (key === state.lastKey) return;
      state.lastKey = key;

      const seqKey = `${data.matchId || ""}:${data.seq ?? data.turn ?? ""}`;
      if (seqKey !== state.lastSeqKey) {
        state.lastSeqKey = seqKey;
        state.lastSeqChangedAt = Date.now();
      }

      if (data.matchId && data.matchId !== state.liveMatchId) {
        state.liveMatchId = data.matchId;
        state.liveFrames = [];
      }
      state.liveFrames.push(data);
      if (state.liveFrames.length > 600) state.liveFrames.shift();

      scrub.max = "0";
      scrub.value = "0";
      scrubLbl.textContent = `T${data.turn ?? 0}`;
      setScrubEnabled(false);
      renderFrame(data);
    } catch {
      // Silent retry on next interval
    } finally {
      state.inFlight = false;
    }
  }

  async function loadReplayList() {
    let items = [];
    try {
      const r = await fetch("../api/multi-replays", { cache: "no-store" });
      if (r.ok) {
        const payload = await r.json();
        items = Array.isArray(payload.replays) ? payload.replays : [];
      }
    } catch {}

    if (!items.length) {
      try {
        const r2 = await fetch("./replays/", { cache: "no-store" });
        if (r2.ok) {
          const text = await r2.text();
          const matches = [...text.matchAll(/href="([^"]*arena-replay-[^"]+\.json)"/g)];
          items = matches.map((m) => ({
            name: m[1].split("/").pop(),
            file: `replays/${m[1].split("/").pop()}`,
          }));
        }
      } catch {}
    }

    for (const it of items) {
      const opt = document.createElement("option");
      opt.value = it.file;
      opt.textContent = String(it.name || it.file)
        .replace(/^arena-replay-/, "")
        .replace(/\.json$/, "");
      replaySelect.appendChild(opt);
    }
  }

  replaySelect.onchange = async () => {
    stopPlay();
    if (!replaySelect.value) {
      state.viewingReplay = false;
      state.replayFrames = [];
      state.lastEtag = "";
      state.lastKey = "";
      state.lastSeqKey = "";
      setScrubEnabled(false);
      updateThinkingPill();
      pollLive();
      return;
    }
    state.viewingReplay = true;
    updateThinkingPill();
    try {
      const rel = replaySelect.value.replace(/^\/+/, "");
      const r = await fetch(`./${rel}`, { cache: "no-store" });
      if (!r.ok) return;
      const data = await r.json();
      state.replayFrames = synthesizeReplayFrames(data);
      scrub.max = String(Math.max(0, state.replayFrames.length - 1));
      setScrubEnabled(state.replayFrames.length > 1);
      showReplayIndex(state.replayFrames.length - 1);
    } catch {}
  };

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden && !state.viewingReplay) {
      pollLive();
    }
  });

  loadReplayList();
  pollLive();
  state.pollTimer = setInterval(pollLive, POLL_MS);
  state.thinkingTimer = setInterval(updateThinkingPill, 1000);
}

createSpectatorApp();
