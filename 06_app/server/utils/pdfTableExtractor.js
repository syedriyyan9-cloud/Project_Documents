let pdfjsLib = null;

async function getPdfjs() {
  if (!pdfjsLib) {
    pdfjsLib = await import("pdfjs-dist/legacy/build/pdf.mjs");
  }
  return pdfjsLib;
}

async function extractTextWithCoords(buffer) {
  const pdfjs = await getPdfjs();
  const uint8 = new Uint8Array(buffer);
  const loadingTask = pdfjs.getDocument({ data: uint8 });
  const doc = await loadingTask.promise;
  const pages = [];

  for (let i = 1; i <= doc.numPages; i++) {
    const page = await doc.getPage(i);
    const viewport = page.getViewport({ scale: 1.0 });
    const content = await page.getTextContent();
    const items = content.items
      .filter((it) => it.str && it.str.trim().length > 0)
      .map((it) => ({
        str: it.str.trim(),
        x: it.transform[4],
        y: it.transform[5],
        width: it.width || 0,
        height: it.height || 0,
      }));
    pages.push({ width: viewport.width, height: viewport.height, items });
  }

  await loadingTask.destroy();
  return { pages };
}

function groupIntoRows(items, yTolerance = 4) {
  const sorted = [...items].sort((a, b) => b.y - a.y);
  const rows = [];
  let current = [];
  let currentY = null;
  for (const item of sorted) {
    if (currentY === null || Math.abs(item.y - currentY) <= yTolerance) {
      current.push(item);
      currentY = currentY === null ? item.y : (currentY + item.y) / 2;
    } else {
      if (current.length > 0) rows.push(current.sort((a, b) => a.x - b.x));
      current = [item];
      currentY = item.y;
    }
  }
  if (current.length > 0) rows.push(current.sort((a, b) => a.x - b.x));
  return rows;
}

const DATE_LIKE =
  /\b(?:19|20)\d{2}\b|\b\d{1,2}[\/\-.]\d{1,2}[\/\-.]\d{2,4}\b|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b/i;

function parseDateHeader(str) {
  if (!str) return null;
  const direct = Date.parse(str);
  if (!Number.isNaN(direct)) return direct;
  const m = str.match(
    /(\d{1,2})\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\s+(\d{2,4})/i,
  );
  if (m) {
    let year = parseInt(m[3], 10);
    if (year < 100) year += 2000;
    const ts = Date.parse(`${m[1]} ${m[2]} ${year}`);
    if (!Number.isNaN(ts)) return ts;
  }
  return null;
}

function findColumnHeaders(rows) {
  const HEADER_KEYWORDS = [
    "test",
    "reference",
    "range",
    "unit",
    "result",
    "value",
    "observation",
    "parameter",
    "investigation",
  ];

  let bestRow = null;
  let bestScore = 0;
  let bestIdx = -1;

  for (let i = 0; i < rows.length; i++) {
    const row = rows[i];
    const text = row.map((it) => it.str.toLowerCase()).join(" ");
    let score = 0;
    for (const kw of HEADER_KEYWORDS) if (text.includes(kw)) score++;
    if (DATE_LIKE.test(text)) score += 2;
    if (score > bestScore && row.length >= 2) {
      bestScore = score;
      bestRow = row;
      bestIdx = i;
    }
  }

  if (!bestRow) return { columns: [], headerRowIdx: -1 };

  const columns = bestRow.map((item, idx) => ({
    header: item.str.toLowerCase(),
    isDate: DATE_LIKE.test(item.str),
    x0: item.x,
    x1: idx < bestRow.length - 1 ? bestRow[idx + 1].x : Infinity,
    sortKey: item.str,
  }));

  return { columns, headerRowIdx: bestIdx };
}

/**
 * Merge two-line headers: if a header cell has no date but a nearby row
 * (within ±3 rows) has a date at roughly the same x, merge them.
 */
function mergeTwoLineHeaders(columns, allRows, headerRowIdx) {
  if (headerRowIdx < 0) return columns;

  for (const col of columns) {
    if (col.isDate) continue;
    for (let dy = 1; dy <= 3; dy++) {
      const row = allRows[headerRowIdx + dy];
      if (!row) break;
      const nearby = row.find((it) => Math.abs(it.x - col.x0) < 20);
      if (nearby && parseDateHeader(nearby.str) !== null) {
        col.header = `${col.header} ${nearby.str.toLowerCase()}`;
        col.isDate = true;
        col.sortKey = nearby.str;
        break;
      }
    }
  }
  return columns;
}

function extractRowValues(rowItems, columns) {
  const result = {};
  const numericPattern = /^-?\d+(?:[.,]\d+)?$/;

  for (const item of rowItems) {
    const cleaned = item.str.replace(/[<>=]/g, "").trim();
    if (!numericPattern.test(cleaned)) continue;

    for (const col of columns) {
      if (item.x >= col.x0 - 2 && item.x < col.x1) {
        if (
          !(col.header in result) ||
          /result|value|observation/.test(col.header)
        ) {
          result[col.header] = parseFloat(cleaned.replace(",", "."));
        }
        break;
      }
    }
  }

  return Object.keys(result).length > 0 ? result : null;
}

async function extractLabResults(buffer) {
  const { pages } = await extractTextWithCoords(buffer);
  const allRows = [];
  for (const page of pages) {
    allRows.push(...groupIntoRows(page.items));
  }

  // ---- Find the header row: any row containing "test"+"reference" or "unit"+"date" ----
  let headerRowIdx = -1;
  for (let i = 0; i < allRows.length; i++) {
    const text = allRows[i]
      .map((it) => it.str)
      .join(" ")
      .toLowerCase();
    if (
      /(?:test|parameter)/.test(text) &&
      /(?:reference|range|unit|result)/.test(text)
    ) {
      headerRowIdx = i;
      break;
    }
    // Single-line header with date
    if (/(?:test|reference|unit)/.test(text) && DATE_LIKE.test(text)) {
      headerRowIdx = i;
      break;
    }
  }

  if (headerRowIdx < 0) {
    return { error: "Could not identify header row in PDF" };
  }

  // ---- Scan rows 0..headerRowIdx+2 for any date strings ----
  // We scan a wide range because some PDFs split the header across 2-3 rows.
  const headerItems = [];
  for (let dy = -1; dy <= 2; dy++) {
    const row = allRows[headerRowIdx + dy];
    if (row) headerItems.push(...row);
  }

  // Find date columns by grouping close-x items and joining their text
  const dateCandidates = [];
  for (const item of headerItems) {
    // Try single-item date
    let ts = parseDateHeader(item.str);
    if (ts !== null) {
      dateCandidates.push({ x: item.x, ts, label: item.str });
    }
  }

  // Deduplicate by x-bucket (multiple items in same date string)
  const seenX = new Set();
  const dateColumns = [];
  for (const c of dateCandidates.sort((a, b) => a.x - b.x)) {
    const xKey = Math.round(c.x / 40) * 40;
    if (seenX.has(xKey)) continue;
    seenX.add(xKey);
    dateColumns.push(c);
  }

  console.log(
    "DATE COLUMNS:",
    dateColumns.map((c) => ({ label: c.label, x: Math.round(c.x), ts: c.ts })),
  );

  // ---- Decide how to extract values ----
  let latestDateX = null;
  let latestDateLabel = null;

  if (dateColumns.length > 0) {
    const latest = dateColumns.reduce((a, b) => (b.ts > a.ts ? b : a));
    latestDateX = latest.x;
    latestDateLabel = latest.label;
    console.log(
      "LATEST DATE COLUMN:",
      latestDateLabel,
      "at x =",
      Math.round(latestDateX),
    );
  } else {
    console.log(
      "NO DATE COLUMN FOUND — falling back to rightmost numeric column per row",
    );
  }

  // ---- Extract values ----
  const results = {};
  const EPS = 40;

  for (let i = headerRowIdx + 1; i < allRows.length; i++) {
    const row = allRows[i];
    if (!row || row.length < 3) continue;

    const firstNumericIdx = row.findIndex((it) => /^-?\d/.test(it.str.trim()));
    if (firstNumericIdx <= 0) continue;

    const testName = row
      .slice(0, firstNumericIdx)
      .map((it) => it.str)
      .join(" ")
      .trim()
      .toLowerCase();
    if (!testName) continue;

    let value = null;

    if (latestDateX !== null) {
      // Match by x-position to the latest date column
      let bestDist = Infinity;
      for (const item of row) {
        if (!/^-?\d+(?:[.,]\d+)?$/.test(item.str.replace(/[<>=]/g, "").trim()))
          continue;
        const dist = Math.abs(item.x - latestDateX);
        if (dist < EPS && dist < bestDist) {
          bestDist = dist;
          value = parseFloat(item.str.replace(",", "."));
        }
      }
    } else {
      // Fallback: rightmost numeric in the row
      // (single-result PDFs put the result last)
      for (let j = row.length - 1; j >= 0; j--) {
        const s = row[j].str.replace(/[<>=]/g, "").trim();
        if (/^-?\d+(?:[.,]\d+)?$/.test(s)) {
          value = parseFloat(s.replace(",", "."));
          break;
        }
      }
    }

    if (value !== null && !(testName in results)) {
      results[testName] = value;
    }
  }

  return {
    results,
    dateColumns: dateColumns.map((c) => ({
      label: c.label,
      x: Math.round(c.x),
    })),
    latestDateColumn: latestDateLabel,
    mode: latestDateLabel ? "date-column" : "rightmost-fallback",
  };
}

module.exports = { extractLabResults, extractTextWithCoords, groupIntoRows };
